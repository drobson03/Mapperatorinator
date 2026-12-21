"""Optimizer and learning-rate schedule construction for pre-training / fine-tuning."""
import torch
from torch.optim import AdamW, Muon, Optimizer
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR

from mapperatorinator.config import TrainConfig
from mapperatorinator.model.modeling_mapperatorinator import Mapperatorinator


class MuonWithAdamW(Optimizer):
    """``torch.optim.Muon`` for hidden weight matrices plus ``torch.optim.AdamW`` for the rest, stepped as one.

    Muon only accepts 2-D parameters, and is not meant for embeddings or the output head, so those, norms,
    biases and conv kernels go to AdamW. ``param_groups`` are the inner optimizers' own group dicts (Muon's
    first), so LR schedulers and logging see and adjust both learning rates.
    """

    def __init__(self, muon: Muon, adamw: AdamW):
        self.muon = muon
        self.adamw = adamw
        super().__init__([*muon.param_groups, *adamw.param_groups], defaults={})

    def _sync_groups(self) -> None:
        self.param_groups = [*self.muon.param_groups, *self.adamw.param_groups]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none)
        self.adamw.zero_grad(set_to_none)

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict: dict) -> None:
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])
        # Loading replaces the inner group dicts; point at the new ones so schedulers keep driving them.
        self._sync_groups()


def _use_muon(name: str, param: torch.Tensor) -> bool:
    return param.ndim == 2 and param.size(0) < 10000 and not any(kw in name.lower() for kw in ("embed", "proj_out"))


def get_optimizer(model: Mapperatorinator, args: TrainConfig) -> Optimizer:
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    if args.optim.name == 'adamw':
        no_decay = ["bias", "LayerNorm", "layernorm", "layer_norm", "ln"]
        return AdamW(
            [
                {"params": [p for n, p in params if not any(nd in n for nd in no_decay)],
                 "weight_decay": args.optim.weight_decay},
                {"params": [p for n, p in params if any(nd in n for nd in no_decay)],
                 "weight_decay": 0.0},
            ],
            lr=args.optim.base_lr,
        )

    if args.optim.name == 'muon':
        muon_params = [p for n, p in params if _use_muon(n, p)]
        adamw_params = [p for n, p in params if not _use_muon(n, p)]
        print(f"Number of parameters for Muon: {len(muon_params)}")
        print(f"Number of parameters for AdamW: {len(adamw_params)}")
        return MuonWithAdamW(
            Muon(muon_params, lr=args.optim.base_lr, weight_decay=0.0, momentum=0.95, nesterov=True, ns_steps=6),
            AdamW(adamw_params, lr=args.optim.base_lr_2, betas=(0.9, 0.95), weight_decay=args.optim.weight_decay),
        )

    raise NotImplementedError(f"Unknown optimizer {args.optim.name!r} (expected muon/adamw)")


def get_scheduler(optimizer: Optimizer, args: TrainConfig, accelerator) -> LRScheduler:
    step = 0
    schedulers = []
    milestones = []

    if args.optim.warmup_steps > 0:
        schedulers.append(LinearLR(
            optimizer,
            start_factor=0.5,
            end_factor=1,
            total_iters=args.optim.warmup_steps * accelerator.num_processes,
        ))
        step += args.optim.warmup_steps * accelerator.num_processes
        milestones.append(step)

    if args.optim.sustain_steps > 0:
        schedulers.append(ConstantLR(
            optimizer,
            factor=1.0,
            total_iters=args.optim.sustain_steps * accelerator.num_processes,
        ))
        step += args.optim.sustain_steps * accelerator.num_processes
        milestones.append(step)

    if args.optim.lr_scheduler == "cosine":
        schedulers.append(CosineAnnealingLR(
            optimizer,
            T_max=args.optim.total_steps * accelerator.num_processes - step,
            eta_min=args.optim.final_cosine,
        ))
    elif args.optim.lr_scheduler == "linear":
        schedulers.append(LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=args.optim.final_cosine / args.optim.base_lr,
            total_iters=args.optim.total_steps * accelerator.num_processes - step,
        ))

    scheduler = SequentialLR(
        optimizer,
        schedulers=schedulers,
        milestones=milestones,
    )

    return scheduler
