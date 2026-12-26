"""Dataset indexes: MMRS/lazer metadata parquet and Hugging Face web-dataset rows, with their filters."""
from datetime import datetime
from pathlib import Path
from typing import Optional, Any, Iterable

import numpy as np
import pandas as pd
from pandas import DataFrame


def load_mmrs_metadata(path) -> DataFrame:
    # Loads the metadata parquet from the dataset path
    df = pd.read_parquet(Path(path) / "metadata.parquet")
    df["BeatmapIdx"] = df.index
    df.set_index(["BeatmapSetId", "Id"], inplace=True)
    df.sort_index(inplace=True)
    return df


def filter_mmrs_metadata(
        df: DataFrame,
        *,
        start: Optional[int] = None,
        end: Optional[int] = None,
        subset_ids: Optional[list[int]] = None,
        ranked_statuses: Optional[list[int]] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        min_difficulty: Optional[float] = None,
        max_difficulty: Optional[float] = None,
) -> DataFrame:
    """Filter the MMRs metadata DataFrame to osu!standard beatmaps matching the given criteria.

    Args:
        df: DataFrame containing the metadata.
        start: Start split index.
        end: End split index.
        subset_ids: List of beatmap IDs to filter by.
        ranked_statuses: List of ranked statuses to filter by.
        min_year: Minimum year to filter by.
        max_year: Maximum year to filter by.
        min_difficulty: Minimum difficulty star rating to filter by.
        max_difficulty: Maximum difficulty star rating to filter by.

    Returns:
        Filtered DataFrame.
    """
    if start is not None and end is not None:
        first_level_labels = df.index.get_level_values(0).unique()
        start_label = first_level_labels[start]
        end_label = first_level_labels[end - 1]
        df = df.loc[start_label:end_label]

    if subset_ids is not None:
        df = df.loc[subset_ids]

    df = df[df["ModeInt"] == 0]

    if ranked_statuses is not None:
        df = df[df["Ranked"].isin(ranked_statuses)]

    if min_year is not None:
        df = df[df["RankedDate"] >= datetime(min_year, 1, 1)]

    if max_year is not None:
        df = df[df["RankedDate"] < datetime(max_year + 1, 1, 1)]

    if min_difficulty is not None:
        df = df[df["DifficultyRating"] >= min_difficulty]

    if max_difficulty is not None:
        df = df[df["DifficultyRating"] <= max_difficulty]

    return df


def parse_web_datetime(value: Any) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value
    value = str(value).strip()
    if not value:
        return None
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def get_web_ranked_date(beatmap_metadata: dict[str, Any]) -> Optional[datetime]:
    return parse_web_datetime(beatmap_metadata.get("approved_date")) or parse_web_datetime(beatmap_metadata.get("submit_date"))


def get_web_submitted_date(beatmap_metadata: dict[str, Any]) -> Optional[datetime]:
    return parse_web_datetime(beatmap_metadata.get("submit_date")) or get_web_ranked_date(beatmap_metadata)


def filter_web_beatmaps(
        beatmaps: Iterable[dict[str, Any]],
        *,
        subset_ids: Optional[list[int]] = None,
        ranked_statuses: Optional[list[int]] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        min_difficulty: Optional[float] = None,
        max_difficulty: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Filter web dataset beatmap metadata to osu!standard beatmaps matching the given criteria."""
    subset_ids_set = set(subset_ids) if subset_ids is not None else None
    filtered = []

    for beatmap in beatmaps:
        beatmapset_id = beatmap.get("beatmapset_id")
        if subset_ids_set is not None and beatmapset_id not in subset_ids_set:
            continue

        if beatmap.get("mode") != 0:
            continue

        status = beatmap.get("approved")
        if ranked_statuses is not None and status not in ranked_statuses:
            continue

        ranked_date = get_web_ranked_date(beatmap)
        if min_year is not None and (ranked_date is None or ranked_date < datetime(min_year, 1, 1)):
            continue
        if max_year is not None and (ranked_date is None or ranked_date >= datetime(max_year + 1, 1, 1)):
            continue

        difficulty = beatmap.get("difficultyrating")
        if min_difficulty is not None and (difficulty is None or difficulty < min_difficulty):
            continue
        if max_difficulty is not None and (difficulty is None or difficulty > max_difficulty):
            continue

        filtered.append(beatmap)

    return filtered
