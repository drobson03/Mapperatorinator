"""Build a metadata-only MMRS view of a closed osu!lazer library."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd


def index_lazer(root: Path, refresh=False) -> Path:
    root = root.expanduser().resolve()
    db = root / "client.realm"
    if not db.is_file() or not (root / "files").is_dir():
        raise ValueError(f"Expected client.realm and files/ in {root}")
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    stamp = db.stat()
    key = hashlib.sha256(f"v2:{root}:{stamp.st_size}:{stamp.st_mtime_ns}".encode()).hexdigest()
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
            rows.append(dict(
                BeatmapSetId=tracks.setdefault(group, len(tracks) + 1),
                Id=item["id"] if item["id"] > 0 else -len(rows) - 1,
                BeatmapSetFolder="", BeatmapFile=item["beatmap"], AudioFile=item["audio"],
                ModeInt=0, Ranked=item["ranked"], UserId=item["user"],
                SubmittedDate=pd.Timestamp(item["submitted"]), DifficultyRating=item["stars"],
                StarRating=[item["stars"]] * 7,
            ))
        if not rows:
            raise ValueError("No osu!standard maps with local audio and a positive star rating found")
        frame = pd.DataFrame(rows)
        frame.to_parquet(Path(tmp) / index.name)
        os.replace(Path(tmp) / index.name, index)
    return output
