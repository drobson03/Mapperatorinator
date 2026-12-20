"""Single-device V32 LoRA fine-tuning on short osu!standard map continuations."""
import argparse
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

from osuT5.grpo import hits, map_window, reward, sample, update
from osuT5.utils import setup_args
from osuT5.utils.model_utils import get_dataset, load_model, save_lora_checkpoint_metadata
from osuT5.dataset.osu_parser import OsuParser


def config(dataset, tracks, device):
    root = Path(__file__).resolve().parents[1] / "configs/train"
    with initialize_config_dir(config_dir=str(root), version_base="1.1"):
        args = OmegaConf.to_object(compose(config_name="lora_v32"))
    args.device = "gpu" if device == "cuda" else "cpu"
    args.data.train_dataset_path = str(dataset.resolve())
    args.data.train_dataset_end = tracks
    args.data.timing_random_offset = args.data.timing_random_offset_2 = 0
    args.data.snapping_random_prob = 0
    # The reference must be the unmodified checkpoint, even with adapters disabled.
    args.lora.update(init_lora_weights=True, lora_dropout=0.0)
    return args


def rate(notes):
    print("Candidate (time in ms, x, y, type):", [(h.ms, h.x, h.y, h.kind) for h in notes])
    while True:
        value = input("Preference [0-5]: ").strip()
        if value in ("0", "1", "2", "3", "4", "5"):
            return int(value) / 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Local MMRS dataset directory")
    parser.add_argument("output", type=Path, help="New directory for the adapter")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--tracks", type=int, default=10, help="Exclusive dataset end index")
    parser.add_argument("--steps", type=int, default=10, help="Maximum groups, including ties")
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=2, help="Policy updates per rollout group")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=.04, help="KL penalty")
    parser.add_argument("--rate", action="store_true", help="Blend manual ratings with automatic rewards")
    opts = parser.parse_args()
    if opts.group < 2 or min(opts.tracks, opts.steps, opts.tokens, opts.epochs) < 1:
        parser.error("Use at least two candidates and positive counts")
    if not 0 < opts.lr < 1 or not 0 <= opts.beta < float("inf"):
        parser.error("Invalid learning rate or KL penalty")
    if opts.output.exists() or not opts.dataset.is_dir():
        parser.error("Provide an existing dataset directory and a new output path")
    if not (opts.dataset / "metadata.parquet").is_file():
        parser.error("Expected metadata.parquet in the MMRS dataset directory")
    if opts.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available")
    args = config(opts.dataset, opts.tracks, opts.device)
    setup_args(args)
    base, tokenizer = load_model(args.pretrained_path, args, device=torch.device(opts.device),
                                 attn_implementation="sdpa", gamemode=0)
    model = get_peft_model(base, LoraConfig(**args.lora))
    model.eval()  # Keep dropout disabled for both sampling and differentiable rescoring.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=opts.lr, weight_decay=0)
    dataset = get_dataset(args, test=False, parser=OsuParser(args, tokenizer), tokenizer=tokenizer)
    dataset.end = min(dataset.end, dataset.metadata.index.get_level_values(0).nunique())
    if not dataset.end:
        parser.error("Empty MMRS dataset")
    groups = updates = 0
    for batch in DataLoader(dataset, batch_size=1):
        window = map_window(batch, tokenizer, opts.tokens)
        if window is None:
            continue
        prefix, conditions, target = window
        reference, _ = hits(target, tokenizer, args.data)
        if len(reference) < 2:
            continue
        prefix = prefix.to(opts.device)
        conditions = {k: v.to(opts.device) for k, v in conditions.items()}
        group = sample(model, prefix, conditions, tokenizer, opts.group, len(target))
        scores = []
        for actions in group:
            notes, errors = hits(actions.tolist(), tokenizer, args.data)
            score = reward(notes, errors, reference)
            if opts.rate:
                score = .5 * (score + rate(notes))
            scores.append(score)
        changed = update(model, optimizer, prefix, conditions, group, scores,
                         tokenizer.pad_id, opts.beta, opts.epochs)
        groups += 1
        updates += int(changed)
        print(f"group={groups} updated={changed} rewards={scores}", flush=True)
        if groups >= opts.steps:
            break
    if not updates:
        raise SystemExit("No informative groups. Check the MMRS data or increase --tokens/--group.")
    opts.output.mkdir(parents=True)
    model.save_pretrained(opts.output)
    save_lora_checkpoint_metadata(opts.output, args)
    print(f"Saved adapter from {updates} informative groups to {opts.output}")


if __name__ == "__main__":
    main()
