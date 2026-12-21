import hydra
import os
import re
import torch
import wandb
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration
from omegaconf import OmegaConf

from mapperatorinator.config import TrainConfig
from mapperatorinator.resources import config_dir
from mapperatorinator.model.loading import load_model
from mapperatorinator.training.data import get_dataloaders, get_shared_training_state
from mapperatorinator.training.loop import train
from mapperatorinator.training.optim import get_optimizer, get_scheduler
from mapperatorinator.training.setup import setup_args


def print_model_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())  # Total parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Trainable params
    frozen_params = total_params - trainable_params  # Non-trainable (frozen) params

    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Frozen Parameters: {frozen_params:,}")


def get_next_checkpoint_iteration(checkpoint_root: str = "checkpoints") -> int:
    if not os.path.isdir(checkpoint_root):
        return 0

    checkpoint_indices = []
    for entry in os.listdir(checkpoint_root):
        match = re.fullmatch(r"checkpoint_(\d+)", entry)
        if match is not None and os.path.isdir(os.path.join(checkpoint_root, entry)):
            checkpoint_indices.append(int(match.group(1)))

    if not checkpoint_indices:
        return 0

    return max(checkpoint_indices) + 1


@hydra.main(config_path=config_dir("train"), config_name="v32", version_base="1.1")
def main(args: TrainConfig):
    args: TrainConfig = OmegaConf.to_object(args)
    checkpoint_iteration = get_next_checkpoint_iteration()

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        cpu=args.device == "cpu",
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.optim.grad_acc,
        log_with=args.logging.log_with,
        project_config=ProjectConfiguration(
            project_dir=".",
            logging_dir="tensorboard_logs",
            automatic_checkpoint_naming=True,
            total_limit=args.checkpoint.local_total_limit,
            iteration=checkpoint_iteration,
        ),
        kwargs_handlers=[ddp_kwargs],
    )
    wandb_kwargs = {
        "job_type": "training",
        "mode": args.logging.mode,
        "settings": wandb.Settings(x_graphql_timeout_seconds=120),
    }
    if args.logging.run_name:
        wandb_kwargs["name"] = args.logging.run_name

    accelerator.init_trackers(
        "osuT5",
        init_kwargs={
            "wandb": wandb_kwargs,
        }
    )

    setup_args(args)

    shared = get_shared_training_state()
    model, tokenizer = load_model(args.pretrained_path, args, device=accelerator.device, precision=args.precision,
                                  attn_implementation=args.attn_implementation, eval_mode=False,
                                  gamemode=args.pretrained_gamemode)
    train_dataloader, test_dataloader = get_dataloaders(tokenizer, args, shared)

    if args.enable_lora:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(**args.lora)
        model = get_peft_model(model, lora_config)
        # lora_params = {n: p for n, p in model.named_parameters() if "lora" in n}
        # for n, p in lora_params.items():
        #     print(n, p.sum())
        model.print_trainable_parameters()

    optimizer = get_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args, accelerator)

    print(model)
    print_model_parameters(model)

    # noinspection PyTypeChecker
    (
        model,
        optimizer,
        scheduler,
        train_dataloader,
        test_dataloader,
    ) = accelerator.prepare(
        model, optimizer, scheduler, train_dataloader, test_dataloader
    )

    accelerator.register_for_checkpointing(tokenizer)

    if args.checkpoint_path:
        accelerator.load_state(args.checkpoint_path)
        shared.current_train_step = scheduler.scheduler.last_epoch // accelerator.num_processes + 1

    if args.compile:
        model = torch.compile(model)

    train(
        model,
        train_dataloader,
        test_dataloader,
        accelerator,
        scheduler,
        optimizer,
        tokenizer,
        args,
        shared,
    )


if __name__ == "__main__":
    main()
