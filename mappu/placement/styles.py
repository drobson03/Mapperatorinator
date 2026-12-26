"""Mapper ID hashing and osu!std community descriptor tag loading for PlacementDiT v2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from mappu.resources import ASSETS_DIR

MAPPER_VOCAB_SIZE = 4096  # Bucket 0 reserved for unknown / CFG-dropped mapper

# Load canonical osu!std + shared tags from assets/tags_2026.json
def _load_std_tag_names() -> tuple[str, ...]:
    path = ASSETS_DIR / "tags_2026.json"
    if not path.is_file():
        return ()
    data = json.loads(path.read_text(encoding="utf-8"))
    tags = data.get("tags", [])
    names = [str(t["name"]).strip() for t in tags if t.get("ruleset_id") in (None, 0)]
    return tuple(names)


STD_TAG_NAMES: tuple[str, ...] = _load_std_tag_names()
TAG_DIM: int = len(STD_TAG_NAMES)
TAG_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(STD_TAG_NAMES)}

# Sensible defaults for Positive / Negative style CFG at inference (all verified in STD_TAG_NAMES)
DEFAULT_POS_TAGS: tuple[str, ...] = ("style/clean", "streams/flow aim")
DEFAULT_NEG_TAGS: tuple[str, ...] = ("style/messy", "expression/chaotic", "reading/overlaps")


def hash_mapper_id(user_id: int | str | None, vocab_size: int = MAPPER_VOCAB_SIZE) -> int:
    """Deterministic hash of osu! UserId into [1, vocab_size - 1]; 0 = unknown/dropped."""
    if user_id is None:
        return 0
    try:
        uid = int(user_id)
    except (TypeError, ValueError):
        return 0
    if uid <= 0:
        return 0
    digest = hashlib.blake2b(str(uid).encode("ascii"), digest_size=4).digest()
    val = int.from_bytes(digest, "little")
    return 1 + (val % max(1, vocab_size - 1))


def encode_tag_names(names: Iterable[str] | None) -> np.ndarray:
    """Encode a list of tag names into a float32 multi-hot vector of length TAG_DIM."""
    vec = np.zeros((TAG_DIM,), dtype=np.float32)
    if not names:
        return vec
    for raw in names:
        idx = TAG_TO_IDX.get(str(raw).strip())
        if idx is not None:
            vec[idx] = 1.0
    return vec


def load_beatmapset_tags_map(
    *,
    repo_id: str = "project-riz/osu-beatmap-tags",
    min_votes: float = 2.0,
) -> dict[int, np.ndarray]:
    """Load community tag vectors keyed by beatmapset_id (cached in HF hub; empty dict on offline miss)."""
    if TAG_DIM == 0:
        return {}
    try:
        from huggingface_hub import hf_hub_download

        csv_path = hf_hub_download(repo_id, "tags.csv", repo_type="dataset")
    except Exception:
        return {}

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {}

    id_col = None
    for cand in ("beatmapset_id", "BeatmapSetId", "beatmap_id"):
        if cand in df.columns:
            id_col = cand
            break
    if id_col is None:
        return {}

    matched_cols = [(col, TAG_TO_IDX[col.strip()]) for col in df.columns if col.strip() in TAG_TO_IDX]
    if not matched_cols:
        return {}

    col_names = [c for c, _ in matched_cols]
    col_idxs = np.array([i for _, i in matched_cols], dtype=np.int64)
    ids = df[id_col].fillna(-1).astype(np.int64).to_numpy()
    vals = df[col_names].fillna(0.0).to_numpy(dtype=np.float32)

    # Normalize vote counts softly into [0, 1] for tags with >= min_votes
    active = vals >= float(min_votes)
    # Soft vote weight: min_votes -> 0.65, >= 6 votes -> 1.0
    weights = np.where(active, np.clip(0.5 + 0.1 * vals, 0.65, 1.0), 0.0).astype(np.float32)

    out: dict[int, np.ndarray] = {}
    row_has_any = active.any(axis=1)
    for row_i in np.flatnonzero(row_has_any):
        sid = int(ids[row_i])
        if sid <= 0:
            continue
        vec = np.zeros((TAG_DIM,), dtype=np.float32)
        vec[col_idxs] = weights[row_i]
        out[sid] = vec
    return out
