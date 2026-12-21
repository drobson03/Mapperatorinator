from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf, MISSING

from mapperatorinator.event import ContextType


# Structured schema for the train configs (configs/train/*.yaml). Defaults follow the V32 model.

@dataclass
class SpectrogramConfig:  # torchaudio log-mel spectrogram
    sample_rate: int = 16000
    hop_length: int = 128
    n_fft: int = 1024
    n_mels: int = 128
    f_min: int = 20
    f_max: int = 8000
    pad_mode: str = "reflect"


@dataclass
class ModelConfig:
    name: str = "OliBomby/varwhisper-small"  # VarWhisper backbone (OliBomby/varwhisper-{tiny,base,small,...})
    rope_scaling: dict = field(default_factory=lambda: { "factor": 1.0, "rope_type": "default" })
    deterministic_flash_attn: bool = False
    attention_bias: bool = False
    global_attn_every_n_layers: int = 1
    local_attention: int = 128
    local_rope_theta: int = 10000
    global_rope_theta: int = 10000
    spectrogram: SpectrogramConfig = field(default_factory=SpectrogramConfig)
    overwrite: dict = field(default_factory=lambda: {})  # Overwrite model config
    add_config: dict = field(default_factory=lambda: {})  # Add to model config


# Which special prefix tokens, event types and context tokens exist is fixed to V32's vocabulary layout (see tokenizer.py).
@dataclass
class DataConfig:
    dataset_type: str = "mmrs"   # Dataset type (mmrs/web)
    train_dataset_path: str = "/workspace/datasets/MMRS39389"  # Training dataset directory
    train_dataset_start: int = 0  # Training dataset start index
    train_dataset_end: int = 38689  # Training dataset end index
    test_dataset_path: str = "/workspace/datasets/MMRS39389"  # Testing/validation dataset directory
    test_dataset_start: int = 38689  # Testing/validation dataset start index
    test_dataset_end: int = 39389  # Testing/validation dataset end index
    src_seq_len: int = 1024
    tgt_seq_len: int = 2048
    sample_rate: int = 16000
    hop_length: int = 128
    cycle_length: int = 16
    num_diff_classes: int = 24  # Number of difficulty classes
    max_diff: int = 12  # Maximum difficulty of difficulty classes
    num_cs_classes: int = 21  # Number of circle size classes
    diff_dropout_prob: float = 0.2
    mapper_dropout_prob: float = 0.2
    cs_dropout_prob: float = 0.2
    year_dropout_prob: float = 0.2
    descriptor_dropout_prob: float = 0.2
    timing_random_offset: int = 2
    timing_random_offset_2: int = 0
    timing_random_offset_prob: float = 1.0  # Probability of using random timing offset
    min_difficulty: float = 0  # Minimum difficulty to consider including in the dataset
    max_difficulty: float = 100  # Maximum difficulty to consider including in the dataset
    sample_weights_path: str = ''  # Path to sample weights
    rhythm_weight: float = 3.0  # Weight of rhythm tokens in the loss calculation
    label_smoothing: float = 0.0  # Label smoothing for the loss calculation
    lookback: float = 0  # Fraction of audio sequence to fill with tokens from previous inference window
    lookahead: float = 0  # Fraction of audio sequence to skip at the end of the audio window
    lookback_prob: float = 0.0  # Probability of using the lookback augmentation for a beatmap in the dataset
    context_types: list[dict[str, list[ContextType]]] = field(default_factory=lambda: [
        {"in": [], "out": [ContextType.TIMING, ContextType.MAP, ContextType.SV]},
    ])  # List of context types to include in the dataset
    context_weights: list[float] = field(default_factory=lambda: [1])  # List of weights for each context type. Determines how often each context type is sampled
    descriptors_path: str = ''  # Path to file with all beatmap descriptors
    mappers_path: str = ''  # Path to file with all beatmap mappers
    position_precision: int = 32  # Precision of hit object coordinates
    position_range: list[int] = field(default_factory=lambda: [-256, 768, -256, 640])  # Range of hit object coordinates
    dt_augment_prob: float = 0.5  # Probability of augmenting the dataset with DT
    dt_augment_range: list[float] = field(default_factory=lambda: [1.25, 1.5])  # Range of DT augmentation
    dt_augment_sqrt: bool = False  # Sample DT augmentation from a square root distribution
    flip_horizontal_prob: float = 0.0  # Probability of horizontally flipping beatmap positions during training
    flip_vertical_prob: float = 0.0  # Probability of vertically flipping beatmap positions during training
    min_year: Optional[int] = None  # Minimum year of the beatmap to include in the dataset
    max_year: Optional[int] = None  # Maximum year of the beatmap to include in the dataset
    frame_offset_augment_prob: float = 1.0  # Probability of augmenting beatmap sequences with frame offset
    snapping_random_prob: float = 0.0  # Probability of randomizing hit object snapping in the dataset
    sustain_interval: Optional[int] = None
    position_refinement: Optional[int] = None
    descriptor_source: str = 'web'  # Source of beatmap descriptors (web/user_tags)
    min_top_tag_count: int = 2
    tags_metadata_path: str = ''
    ranked_statuses: list[int] = field(default_factory=lambda: [1, 2])
    dataset_subset: Optional[str] = None
    train_dataset_streaming: bool = True  # Use streaming mode for training dataset
    test_dataset_streaming: bool = False  # Use streaming mode for testing/validation dataset


@dataclass
class DataloaderConfig:
    num_workers: int = 8
    pin_memory: bool = True
    drop_last: bool = False
    balancer_buffer_size: int = 0
    balancer_prefetch_factor: float = 0.5


@dataclass
class OptimizerConfig:  # Optimizer settings
    name: str = "adamwscale"  # Optimizer
    base_lr: float = 1e-2
    base_lr_2: float = 3e-4        # Secondary learning rate for the internal optimizer
    batch_size: int = 128  # Batch size per GPU
    total_steps: int = 65536
    warmup_steps: int = 10000
    sustain_steps: int = 0  # Steps to sustain the learning rate after warmup
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    grad_acc: int = 8
    final_cosine: float = 1e-5


@dataclass
class EvalConfig:
    every_steps: int = 1000
    steps: int = 500


@dataclass
class CheckpointConfig:
    every_steps: int = 5000
    local_total_limit: int = 2
    cleanup_wandb_cache_before_save: bool = True
    wandb_cache_cleanup_size: str = "1GB"


@dataclass
class LoggingConfig:
    log_with: str = 'wandb'     # Logging service (wandb/tensorboard)
    every_steps: int = 10
    grad_l2: bool = True
    weights_l2: bool = True
    mode: str = 'online'
    run_name: Optional[str] = None  # Custom run name for the wandb tracker


@dataclass
class LoraMetadataConfig:
    ckpt_subfolders: Optional[list[str]] = None  # Compatible checkpoint subfolders, e.g. ["gamemode=0"] or ["", "gamemode=0"]. None means unrestricted.


@dataclass
class TrainConfig:
    compile: bool = True
    device: str = "gpu"
    mixed_precision: Optional[str] = "bf16"
    precision: Optional[str] = None
    attn_implementation: str = "sdpa"
    seed: int = 42
    checkpoint_path: str = ""
    pretrained_path: str = ""
    pretrained_gamemode: Optional[int] = None
    enable_lora: bool = False
    lora: dict = field(default_factory=lambda: {})
    lora_metadata: LoraMetadataConfig = field(default_factory=LoraMetadataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    hydra: Any = MISSING
    mode: str = "train"


OmegaConf.register_new_resolver("context_type", lambda x: ContextType(x.lower()))
cs = ConfigStore.instance()
cs.store(group="train", name="base", node=TrainConfig)

