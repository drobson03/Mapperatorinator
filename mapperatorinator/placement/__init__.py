"""Stage 2: Full-Song Bidirectional 2D Placement DiT (Rectified Flow Matching)."""
from mapperatorinator.placement.schema import (
    GLOBAL_COND_DIM,
    OBJ_CIRCLE,
    OBJ_COND_DIM,
    OBJ_SLIDER,
    OBJ_SPINNER,
    PLAYFIELD_H,
    PLAYFIELD_W,
    TARGET_DIM,
    PlacementBeatmap,
    compute_end_positions,
    denormalize_head_xy,
    extract_placement_beatmap,
    normalize_head_xy,
)

__all__ = [
    "GLOBAL_COND_DIM",
    "OBJ_CIRCLE",
    "OBJ_COND_DIM",
    "OBJ_SLIDER",
    "OBJ_SPINNER",
    "PLAYFIELD_H",
    "PLAYFIELD_W",
    "TARGET_DIM",
    "PlacementBeatmap",
    "compute_end_positions",
    "denormalize_head_xy",
    "extract_placement_beatmap",
    "normalize_head_xy",
]
