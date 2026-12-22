from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from mapperatorinator.config import TrainConfig
from mapperatorinator.tokenizer import ContextType


# Inference settings for the osu!standard V32 model

@dataclass
class InferenceConfig:
    model_path: str = ''  # Path to trained model
    audio_path: Optional[str] = None  # Path to input audio
    output_path: Optional[str] = None  # Path to output directory
    beatmap_path: Optional[str] = None  # Path to .osu file to autofill metadata and use as reference
    lora_path: Optional[str] = None  # Path to LoRA weights
    auto_select_gamemode_model: bool = True  # Use the gamemode=0 (osu!standard) subdirectory of a checkpoint or Hugging Face repo when available

    # Conditional generation settings
    beatmap_id: Optional[int] = None  # Beatmap ID to use as style
    difficulty: Optional[float] = None  # Difficulty star rating to map
    mapper_id: Optional[int] = None  # Mapper ID to use as style
    year: Optional[int] = None  # Year to use as style
    hitsounded: Optional[bool] = None  # Whether the beatmap has hitsounds
    descriptors: Optional[list[str]] = None  # List of descriptors to use for style
    negative_descriptors: Optional[list[str]] = None  # List of descriptors to avoid when using classifier-free guidance

    # Difficulty settings
    hp_drain_rate: Optional[float] = None  # HP drain rate (HP)
    circle_size: Optional[float] = None  # Circle size (CS)
    overall_difficulty: Optional[float] = None  # Overall difficulty (OD)
    approach_rate: Optional[float] = None  # Approach rate (AR)
    slider_multiplier: Optional[float] = None  # Multiplier for slider velocity
    slider_tick_rate: Optional[float] = None  # Rate of slider ticks

    # Inference settings
    seed: Optional[int] = None  # Random seed
    device: str = 'auto'  # Inference device (cpu/cuda/mps/auto)
    precision: str = 'fp32'         # Lower precision for speed (fp32/bf16/fp16/amp); auto-falls back to fp32 where bf16 is unsupported
    attn_implementation: str = 'auto'  # Attention implementation (auto=sdpa/sdpa/eager/flex_attention)
    add_to_beatmap: bool = False  # Add generated content to the reference beatmap
    overwrite_reference_beatmap: bool = False  # Overwrite the reference beatmap instead of creating a new one
    export_osz: bool = False  # Export beatmap as .osz file
    start_time: Optional[int] = None  # Start time of audio to generate beatmap for
    end_time: Optional[int] = None  # End time of audio to generate beatmap for
    lookback: float = 0.5  # Fraction of audio sequence to fill with tokens from previous inference window
    lookahead: float = 0.4  # Fraction of audio sequence to skip at the end of the audio window
    timing_leniency: int = 20  # Number of milliseconds of error to allow for timing generation
    in_context: list[ContextType] = field(default_factory=lambda: [ContextType.NONE])  # Context types of other beatmap(s)
    output_type: list[ContextType] = field(default_factory=lambda: [ContextType.MAP])  # Output type (map, timing)
    cfg_scale: float = 1.0  # Scale of classifier-free guidance
    temperature: float = 1.0  # Sampling temperature
    timeshift_bias: float = 0.0  # Logit bias for sampling timeshift tokens
    top_p: float = 0.95  # Top-p sampling threshold
    top_k: int = 0  # Top-k sampling threshold
    parallel: bool = False  # Use parallel sampling
    do_sample: bool = True  # Use sampling
    num_beams: int = 1  # Number of beams for beam search
    super_timing: bool = True  # Use super timing generator (slow but accurate timing)
    merge_redundant_redlines: bool = True  # Drop generated red lines that don't move any beat (same/double/half BPM on the same grid)
    refine_timing_audio: bool = True  # Phase-lock generated redlines directly to 2ms percussive / drum-stem audio onsets
    export_osz_zero_delay_ogg: bool = True  # Transcode MP3s with LAME priming delay to zero-delay OGG inside exported .osz files
    add_breaks: bool = True  # Write break periods into gaps between objects
    break_min_gap_ms: float = 5000.0  # Minimum gap between objects (ms) that gets a break period
    timer_num_beams: int = 2  # Number of beams for beam search
    timer_bpm_threshold: float = 0.7  # Threshold requirement for BPM change in timer, higher values will result in less BPM changes
    timer_cfg_scale: float = 1.0  # Scale of classifier-free guidance for timer
    timer_iterations: int = 20  # Number of iterations for timer
    use_server: bool = True  # Use server for optimized multiprocess inference
    max_batch_size: int = 16  # Maximum batch size for inference (only used for parallel sampling or super timing)
    resnap_events: bool = True  # Resnap notes to the timing after generation
    snap_near_perfect_overlaps: bool = True  # Snap nearly overlapping positions to each other
    fast_decoder_loop: bool = False  # Replace HF generate with a CUDA-graph decode loop; ~2-6x faster decode (fp16/bf16 > fp32), quality-equivalent. Requires CUDA; falls back to the stock loop where unsupported.
    super_timing_fast_loop: bool = False  # Generate super timing one overlapping window at a time instead of batching all iterations; slower but uses less VRAM.
    sr_candidates: int = 1  # Generate N map candidates (reusing timing) and pick the one closest to target rosu-pp Star Rating
    window_candidates: int = 1  # Batched Best-of-K continuations per MAP window scored by the playability verifier before committing to lookback
    playability_guardrails: bool = False  # Online decode-time physics guardrails on TIME_SHIFT and POS logits during MAP generation

    # Metadata settings
    bpm: Optional[int] = None  # Beats per minute of input audio
    offset: Optional[int] = None  # Start of beat, in miliseconds, from the beginning of input audio
    title: Optional[str] = None  # Song title
    title_unicode: Optional[str] = None  # Song title in Unicode/Japanese
    artist: Optional[str] = None  # Song artist
    artist_unicode: Optional[str] = None  # Song artist in Unicode/Japanese
    creator: Optional[str] = None  # Beatmap creator
    version: Optional[str] = None  # Beatmap version
    source: Optional[str] = None  # Source (anime, game, etc.)
    tags: Optional[str] = None  # Tags for searching and categorizing
    background: Optional[str] = None  # Full path to background image
    preview_time: Optional[int] = None  # Time in milliseconds to start previewing the song

    # Training settings
    train: TrainConfig = field(default_factory=TrainConfig)  # Training settings for osuT5 model
    hydra: Any = MISSING


cs = ConfigStore.instance()
cs.store(group="inference", name="base", node=InferenceConfig)
