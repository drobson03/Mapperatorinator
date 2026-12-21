"""Build a metadata-only MMRS view of a closed osu!lazer library."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd

from mapperatorinator.atomic_io import atomic_write
from mapperatorinator.beatmap.metrics import compute_beatmap_metrics


def _enrich_row_with_rosu(beatmap_path: str, realm_stars: float, *, use_rosu: bool = True) -> dict:
    """Compute current-rework rosu_pp_py 7-speed SR and SS PP, falling back to Realm SR if invalid."""
    metrics = (
        compute_beatmap_metrics(path=beatmap_path, lazer=True, compute_speeds=True, include_strains=False)
        if use_rosu
        else None
    )
    if metrics is None:
        return dict(
            DifficultyRating=float(realm_stars),
            RealmDifficultyRating=float(realm_stars),
            StarRating=[float(realm_stars)] * 7,
            AimRating=0.0,
            SpeedRating=0.0,
            ReadingRating=0.0,
            PP=0.0,
            AimPP=0.0,
            SpeedPP=0.0,
            AccPP=0.0,
            ReadingPP=0.0,
            PPRating=[0.0] * 7,
        )
    return dict(
        DifficultyRating=float(metrics.stars),
        RealmDifficultyRating=float(realm_stars),
        StarRating=[float(x) for x in metrics.star_ratings],
        AimRating=float(metrics.aim),
        SpeedRating=float(metrics.speed),
        ReadingRating=float(metrics.reading),
        PP=float(metrics.pp),
        AimPP=float(metrics.pp_aim),
        SpeedPP=float(metrics.pp_speed),
        AccPP=float(metrics.pp_accuracy),
        ReadingPP=float(metrics.pp_reading),
        PPRating=[float(x) for x in metrics.pp_ratings],
    )


def enrich_metadata_parquet(dataset_path: Path, *, force: bool = False) -> tuple[int, int]:
    """Backfill exact rosu_pp_py 7-speed SR & PP columns into an existing MMRS metadata.parquet."""
    dataset_path = Path(dataset_path)
    index = dataset_path / "metadata.parquet"
    frame = pd.read_parquet(index)
    if not force and {
        "PP", "PPRating", "AimRating", "SpeedRating", "ReadingRating", "ReadingPP", "RealmDifficultyRating",
    }.issubset(frame.columns):
        return len(frame), 0

    updated = 0
    enriched_cols: dict[str, list] = {
        k: []
        for k in (
            "DifficultyRating", "RealmDifficultyRating", "StarRating", "AimRating", "SpeedRating", "ReadingRating",
            "PP", "AimPP", "SpeedPP", "AccPP", "ReadingPP", "PPRating",
        )
    }
    for row in frame.itertuples():
        folder = str(getattr(row, "BeatmapSetFolder", "") or "")
        bm_file = str(row.BeatmapFile)
        bm_path = str(dataset_path / "data" / folder / bm_file) if folder else bm_file
        realm_stars = float(getattr(row, "RealmDifficultyRating", row.DifficultyRating))
        vals = _enrich_row_with_rosu(bm_path, realm_stars, use_rosu=True)
        if vals["PP"] > 0.0:
            updated += 1
        for k, v in vals.items():
            enriched_cols[k].append(v)

    for k, v in enriched_cols.items():
        frame[k] = v

    atomic_write(index, frame.to_parquet)
    return len(frame), updated


def index_lazer(root: Path, refresh=False, *, use_rosu: bool = True) -> Path:
    root = root.expanduser().resolve()
    db = root / "client.realm"
    if not db.is_file() or not (root / "files").is_dir():
        raise ValueError(f"Expected client.realm and files/ in {root}")
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    stamp = db.stat()
    version = "v4-20260706" if use_rosu else "v2"
    key = hashlib.sha256(f"{version}:{root}:{stamp.st_size}:{stamp.st_mtime_ns}".encode()).hexdigest()
    output = cache / "mapperatorinator" / "lazer" / key
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = output / "metadata.parquet"
    if index.is_file() and not refresh:
        return output

    # Never give Realm the live database, even for read-only opens (lock files).
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        snapshot = Path(tmp) / "client.realm"
        shutil.copyfile(db, snapshot)
        if db.stat().st_mtime_ns != stamp.st_mtime_ns:
            raise ValueError("Database changed during copy. Close osu!lazer and retry.")
        result = subprocess.run(["lazer-index", str(snapshot), str(root)],
                                capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Cannot read lazer database: {result.stderr.strip()}")
        rows = []
        tracks = {}
        for line in result.stdout.splitlines():
            item = json.loads(line)
            # MMRS loads one audio file per group. Local sets can share an online ID.
            group = (item["set"], item["audio"])
            rosu_fields = _enrich_row_with_rosu(item["beatmap"], item["stars"], use_rosu=use_rosu)
            rows.append(dict(
                BeatmapSetId=tracks.setdefault(group, len(tracks) + 1),
                Id=item["id"] if item["id"] > 0 else -len(rows) - 1,
                BeatmapSetFolder="", BeatmapFile=item["beatmap"], AudioFile=item["audio"],
                ModeInt=0, Ranked=item["ranked"], UserId=item["user"],
                SubmittedDate=pd.Timestamp(item["submitted"]),
                **rosu_fields,
            ))
        if not rows:
            raise ValueError("No osu!standard maps with local audio and a positive star rating found")
        frame = pd.DataFrame(rows)
        frame.to_parquet(Path(tmp) / index.name)
        os.replace(Path(tmp) / index.name, index)
    return output
