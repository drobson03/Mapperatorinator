"""Common start-up for the training entry points (argument checks, env info, TF32, seeding)."""
import os

import torch
from accelerate.utils import set_seed
from omegaconf import DictConfig, open_dict


def setup_args(args) -> None:
    """Validate a training config (dataclass or DictConfig), record run env info, and seed everything."""
    assert args.optim.batch_size % args.optim.grad_acc == 0
    # Train log must happen before eval log
    assert args.eval.every_steps % args.logging.every_steps == 0
    if args.device == "gpu":
        assert torch.cuda.is_available(), "We use GPU to train/eval the model"

    env = {"slurm_id": os.getenv("SLURM_JOB_ID", "none"), "working_dir": os.getcwd()}
    if isinstance(args, DictConfig):
        with open_dict(args):
            args.update(env)
    else:
        for key, value in env.items():
            setattr(args, key, value)

    # Reduces training step time by ~2.4x on Ampere+.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.seed is not None:
        set_seed(args.seed)
