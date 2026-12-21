import time

import hydra
import numpy as np
import torch
import wandb
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration
from omegaconf import OmegaConf
from torch import nn
from tqdm import tqdm

from mapperatorinator.config import TrainConfig
from mapperatorinator.dataset.data_utils import STEPS_PER_MILLISECOND, LABEL_IGNORE_ID
from mapperatorinator.tokenizer import ContextType
from mapperatorinator.tokenizer import EventType
from mapperatorinator.resources import config_dir
from mapperatorinator.model.loading import load_model
from mapperatorinator.training.averager import Averager
from mapperatorinator.training.data import get_dataloaders, get_shared_training_state
from mapperatorinator.training.loop import add_prefix, calc_loss, get_stats
from mapperatorinator.training.setup import setup_args

logger = get_logger(__name__)


def test(args: TrainConfig, accelerator: Accelerator, model, tokenizer, preprefix: str):
    setup_args(args)

    shared = get_shared_training_state()
    shared.current_train_step = args.optim.total_steps

    _, test_dataloader = get_dataloaders(tokenizer, args, shared)

    # noinspection PyTypeChecker
    test_dataloader = accelerator.prepare(test_dataloader)

    class_weights = torch.ones(tokenizer.vocab_size_out)
    class_weights[tokenizer.event_start[EventType.TIME_SHIFT]:tokenizer.event_end[EventType.TIME_SHIFT]] = args.data.rhythm_weight
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="none", ignore_index=LABEL_IGNORE_ID)
    loss_fn = loss_fn.to(accelerator.device)

    all_in_contexts = set()
    for cts in args.data.context_types:
        if isinstance(cts, str):
            all_in_contexts.add(cts)
        else:
            all_in_contexts.update(cts["in"])

    with torch.no_grad():
        start_time = time.time()
        averager = Averager()

        max_time = 1000 * args.data.src_seq_len * args.model.spectrogram.hop_length / args.model.spectrogram.sample_rate
        n_bins = 100
        bins = np.linspace(0, max_time, n_bins + 1)[1:]
        bin_totals = {}
        bin_counts = {}
        precision_bin_range = 3
        precision_bins = np.arange(-precision_bin_range, precision_bin_range + 1)
        precision_bin_totals = {}
        precision_bin_counts = {}

        for batch_id, batch in enumerate(tqdm(test_dataloader), start=1):  # type: int, dict[str, torch.Tensor]
            if batch_id == args.eval.steps * args.optim.grad_acc:
                break

            outputs = model(**batch)
            loss = outputs.loss
            preds = torch.argmax(outputs.logits, dim=-1)
            labels = batch["labels"]

            def gather_metrics(loss, preds, labels, prefix=''):
                # Calculate accuracy metrics
                stats = get_stats(loss, preds, labels, tokenizer, args)
                stats = add_prefix(prefix, stats)

                averager.update(stats)

                # Initialize bin totals for this prefix
                if prefix not in bin_totals:
                    bin_totals[prefix] = np.zeros(n_bins)
                    bin_counts[prefix] = np.zeros(n_bins)
                    precision_bin_totals[prefix] = np.zeros(2 * precision_bin_range + 1)
                    precision_bin_counts[prefix] = np.zeros(2 * precision_bin_range + 1)

                # Calculate timing precision histogram
                index = (tokenizer.event_start[EventType.TIME_SHIFT] <= labels) & (labels < tokenizer.event_end[EventType.TIME_SHIFT])
                range_labels = labels[index]
                range_preds = preds[index]
                timing_diffs = (range_preds - range_labels).detach().cpu().numpy()
                for i, n in enumerate(precision_bins):  # type: int, int
                    accs = timing_diffs == n
                    precision_bin_totals[prefix][i] += np.sum(accs)
                    # noinspection PyTypeChecker
                    precision_bin_counts[prefix][i] += len(accs)

                # Bin labels by time and calculate accuracy
                preds = preds.detach().cpu().numpy()
                labels = labels.detach().cpu().numpy()
                label_times = np.empty(labels.shape, dtype=np.float32)
                for j in range(len(labels)):
                    t = 0
                    for i, l in enumerate(labels[j]):
                        if tokenizer.event_start[EventType.TIME_SHIFT] <= l < tokenizer.event_end[EventType.TIME_SHIFT]:
                            time_event = tokenizer.decode(l)
                            t = time_event.value / STEPS_PER_MILLISECOND
                        label_times[j, i] = t

                binned_labels = np.digitize(label_times, bins)
                for i in range(n_bins):
                    bin_preds = preds[binned_labels == i]
                    bin_labels = labels[binned_labels == i]
                    index = (bin_labels != LABEL_IGNORE_ID) & (bin_labels != tokenizer.eos_id)
                    bin_preds = bin_preds[index]
                    bin_labels = bin_labels[index]
                    bin_totals[prefix][i] += np.sum(bin_preds == bin_labels)
                    bin_counts[prefix][i] += len(bin_preds)

            if len(args.data.context_types) > 0:
                for cts in args.data.context_types:
                    if isinstance(cts, str):
                        cts = {"out": [ContextType.MAP], "in": [cts]}

                    ct_index = torch.ones_like(batch['decoder_input_ids'][:, 0], dtype=torch.bool)
                    for c in cts["in"]:
                        ct_index &= torch.max(batch['decoder_input_ids'] ==
                                              tokenizer.context_sos[c], dim=1).values
                    for c in all_in_contexts - set(cts["in"]):
                        ct_index &= ~torch.max(batch['decoder_input_ids'] ==
                                               tokenizer.context_sos[c], dim=1).values

                    if not ct_index.any():
                        continue

                    ct_logits = outputs.logits[ct_index]
                    ct_preds = preds[ct_index]
                    ct_labels = labels[ct_index]
                    ct_weights = batch["sample_weights"][ct_index] if "sample_weights" in batch else None
                    ct_loss = calc_loss(loss_fn, ct_logits, ct_labels, ct_weights)

                    # noinspection PyUnresolvedReferences
                    c_prefix = f"{'+'.join(c.value for c in cts['in'])}"
                    gather_metrics(ct_loss, ct_preds, ct_labels, prefix=c_prefix)
            else:
                gather_metrics(loss, preds, labels)

        def plot_bins(bin_totals, bin_counts, bins, y_name, x_name, prefixes):
            if wandb.run is None:  # Binned curves are wandb-only; skip under other trackers
                return
            for prefix in reversed(prefixes):
                if prefix == '':
                    continue

                y_name = f"{prefix}/{y_name}"

            bin_accs = bin_totals / bin_counts
            wandb.define_metric(y_name, step_metric=x_name)

            # Log the plot
            for (bin_x, bin_acc) in zip(bins, bin_accs):
                if not np.isnan(bin_acc):
                    wandb.log({y_name: bin_acc, x_name: bin_x})

        for prefix in bin_totals.keys():
            prefixes = [preprefix, prefix]

            # Plot timing precision
            plot_bins(precision_bin_totals[prefix], precision_bin_counts[prefix], precision_bins, "timing_precision", "offset", prefixes)

            # Plot bin accuracies
            plot_bins(bin_totals[prefix], bin_counts[prefix], bins, "acc_over_time", "bin_time", prefixes)

        averager.update({"time": time.time() - start_time})
        averaged_stats = averager.average()
        averaged_stats = add_prefix(preprefix, averaged_stats)
        accelerator.log(averaged_stats)
        logger.info(averaged_stats)


@hydra.main(config_path=config_dir("train"), config_name="v32", version_base="1.1")
def main(args: TrainConfig):
    args = OmegaConf.to_object(args)

    accelerator = Accelerator(
        cpu=args.device == "cpu",
        mixed_precision=args.mixed_precision,
        log_with=args.logging.log_with,
        project_config=ProjectConfiguration(
            project_dir="", logging_dir="tensorboard_logs"
        ),
    )
    accelerator.init_trackers(
        "osuT5",
        init_kwargs={
            "wandb": {
                "job_type": "testing",
                "mode": args.logging.mode,
            }
        }
    )

    model, tokenizer = load_model(args.checkpoint_path, args, device=accelerator.device,
                                  attn_implementation=args.attn_implementation, eval_mode=True)

    # noinspection PyTypeChecker
    model = accelerator.prepare(model)

    test(args, accelerator, model, tokenizer, "test_noise")

    args.data.timing_random_offset = 0
    args.data.timing_random_offset_2 = 0
    test(args, accelerator, model, tokenizer, "test")


if __name__ == "__main__":
    main()
