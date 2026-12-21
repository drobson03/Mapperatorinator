"""Optimizer and learning-rate schedule construction for pre-training / fine-tuning."""
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR

from mapperatorinator.config import TrainConfig
from mapperatorinator.model.modeling_mapperatorinator import Mapperatorinator


def get_optimizer(model: Mapperatorinator, args: TrainConfig) -> Optimizer:
    no_decay = ["bias", "LayerNorm", "layernorm", "layer_norm", "ln"]

    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": args.optim.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optim.name == 'adamw':
        from torch.optim import AdamW
        optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=args.optim.base_lr,
        )
    elif args.optim.name == 'muon':
        from mapperatorinator.training.muon import Muon
        """
        Muon is intended to optimize only the internal ≥2D parameters of a network. 
        Embeddings, classifier heads, and scalar or vector parameters should be optimized using AdamW.
        """
        adamw_params = [
            param for name, param in model.named_parameters()
            if (any(kw in name.lower() for kw in {'embed', 'proj_out'}) or param.ndim <= 1)
        ]
        
        adamw_param_set = set(adamw_params)
        muon_params = [
            param for _, param in model.named_parameters()
            if param not in adamw_param_set
        ]
        print(f"Number of parameters for Muon: {len(muon_params)}")
        print(f"Number of parameters for AdamW: {len(adamw_params)}")

        optimizer = Muon(
            muon_params=muon_params,
            lr=args.optim.base_lr,
            adamw_lr=args.optim.base_lr_2,
            adamw_params=adamw_params,
            adamw_betas=(0.90, 0.95),
            adamw_wd=args.optim.weight_decay,
        )
    else:
        raise NotImplementedError(f"Unknown optimizer {args.optim.name!r} (expected muon/adamw)")

    return optimizer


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
