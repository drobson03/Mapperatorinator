"""Datasets for LoRA fine-tuning: config, status filters, track splits, MAP windows and held-out eval windows."""
import random
from pathlib import Path
import queue
import threading

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from slider import Beatmap
from torch.utils.data import DataLoader

from mapperatorinator.dataset.mmrs_dataset import BeatmapDatasetIterable
from mapperatorinator.beatmap.parser import OsuParser
from mapperatorinator.resources import CONFIG_DIR
from mapperatorinator.rl.grpo import encode_conditions, hits, is_rest_window, map_window, sft_window, target_sr_of
from mapperatorinator.training.data import get_dataset

DEFAULT_LAZER_RANKED_STATUSES = [1, 2, 3, 4]  # ranked, approved, qualified, loved

_STATUS_ALIASES = {
    "graveyard": [-2],
    "wip": [-1],
    "pending": [0],
    "ranked": [1],
    "approved": [2],
    "qualified": [3],
    "loved": [4],
    "rql": [1, 2, 3, 4],
}


def parse_ranked_statuses(spec):
    """Parse --ranked-statuses into a list of osu! status ints, or None for all statuses."""
    if spec is None:
        return None
    text = str(spec).strip().lower()
    if not text or text in ("all", "any", "none"):
        return None
    statuses = []
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            continue
        if token in _STATUS_ALIASES:
            statuses.extend(_STATUS_ALIASES[token])
        else:
            try:
                statuses.append(int(token))
            except ValueError as error:
                raise ValueError(
                    f"Invalid status {raw!r} in --ranked-statuses "
                    "(use integers like 1,2,3,4, names like ranked,qualified,loved, or 'all')"
                ) from error
    if not statuses:
        return None
    return sorted(set(statuses))

def resolve_ranked_statuses(spec, *, is_lazer=False):
    """Resolve effective ranked_statuses list (lazer defaults to Ranked/Approved/Qualified/Loved)."""
    if spec is None:
        return list(DEFAULT_LAZER_RANKED_STATUSES) if is_lazer else None
    return parse_ranked_statuses(spec)

def apply_data_filters(args, opts, dataset_path=None):
    """Apply speed augmentation and --ranked-statuses to `args.data`, then report the filtered map count.

    Lazer libraries keep 1.0x speed by default so auxiliary feature caches stay warm.
    """
    dt_augment = getattr(opts, "dt_augment", None)
    if dt_augment is not None:
        args.data.dt_augment_prob = float(dt_augment)
    elif opts.lazer:
        args.data.dt_augment_prob = 0
    ranked_statuses = resolve_ranked_statuses(opts.ranked_statuses, is_lazer=opts.lazer)
    if opts.lazer or opts.ranked_statuses is not None:
        args.data.ranked_statuses = ranked_statuses
    if dataset_path is not None and args.data.ranked_statuses is not None:
        import pandas as pd
        meta = pd.read_parquet(Path(dataset_path) / "metadata.parquet", columns=["BeatmapSetId", "Ranked"])
        kept = meta[meta["Ranked"].isin(args.data.ranked_statuses)]
        print(
            f"Ranked status filter {args.data.ranked_statuses}: "
            f"{len(kept)}/{len(meta)} map(s) across {kept.BeatmapSetId.nunique()}/{meta.BeatmapSetId.nunique()} track(s)",
            flush=True,
        )

def load_config(dataset, tracks, device, *, eval_start=0, eval_end=0, seed=None, cycle_length=16):
    root = CONFIG_DIR / "train"
    with initialize_config_dir(config_dir=str(root), version_base="1.1"):
        args = OmegaConf.to_object(compose(config_name="lora_v32"))
    args.device = "gpu" if device == "cuda" else "cpu"
    resolved = str(dataset.resolve())
    args.data.train_dataset_path = resolved
    args.data.train_dataset_start = 0
    args.data.train_dataset_end = tracks
    args.data.test_dataset_path = resolved
    args.data.test_dataset_start = eval_start
    args.data.test_dataset_end = eval_end
    args.data.cycle_length = max(1, min(cycle_length, tracks))
    args.data.timing_random_offset = args.data.timing_random_offset_2 = 0
    args.data.snapping_random_prob = 0
    # Evaluate both cold-start windows and 50%-lookback mid-song continuations (matching inference).
    args.data.eval_lookback = 0.5
    # The reference must be the unmodified checkpoint, even with adapters disabled.
    args.lora.update(init_lora_weights=True, lora_dropout=0.0)
    if seed is not None:
        args.seed = seed
    return args

def replace_iterable(dataset, make_cls):
    """Make MMRSDataset build its per-worker iterables from a composable BeatmapDatasetIterable subclass."""
    base_cls = getattr(dataset, "_iterable_cls", BeatmapDatasetIterable)
    iterable_cls = make_cls(base_cls) if isinstance(make_cls, type) is False else make_cls
    dataset._iterable_cls = iterable_cls

    def factory(metadata):
        return iterable_cls(
            metadata,
            dataset.args,
            dataset.path,
            dataset.parser,
            dataset.tokenizer,
            dataset.test,
            dataset.shared,
            dataset.sample_weights,
        )

    dataset._iterable_factory = factory
    return dataset

def build_dataset(args, tokenizer, *, test=False, windows_per_map=0, audio_meta=False):
    dataset = get_dataset(args, test=test, parser=OsuParser(args), tokenizer=tokenizer)
    if not test:
        dataset.end = min(dataset.end, dataset.metadata.index.get_level_values(0).nunique())
    dataset = limit_windows_per_map(dataset, windows_per_map)
    if audio_meta:
        dataset = attach_audio_metadata(dataset)
    return dataset

def prefetch_batches(iterable, maxsize=6):
    """Overlap CPU audio decoding and beatmap parsing with GPU work, keeping the exact order."""
    q = queue.Queue(maxsize=max(1, int(maxsize)))
    stop = threading.Event()
    sentinel = object()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def producer():
        try:
            for item in iterable:
                put((True, item))
                if stop.is_set():
                    return
        except BaseException as exc:
            put((False, exc))
        finally:
            put((True, sentinel))

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    try:
        while True:
            ok, payload = q.get()
            if not ok:
                raise payload
            if payload is sentinel:
                return
            yield payload
    finally:
        stop.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=1.0)


def iter_windows(batches, tokenizer, data_args, tokens, *, min_hits=2):
    """Yield (batch, prefix, conditions, target token ids, reference hits) for usable MAP windows."""
    for batch in batches:
        window = map_window(batch, tokenizer, tokens)
        if window is None:
            continue
        prefix, conditions, target = window
        reference, _ = hits(target, tokenizer, data_args)
        if len(reference) < min_hits:
            continue
        yield batch, prefix, conditions, target, reference

def limit_windows_per_map(dataset, max_windows_per_map: int):
    """Wrap MMRSDataset so each beatmap yields at most N randomly sampled windows per pass.

    This prevents long songs / large mapsets from saturating training with hundreds of
    consecutive windows from the first `cycle_length` tracks before ever visiting the rest
    of the library.
    """
    if not max_windows_per_map or max_windows_per_map <= 0:
        return dataset

    def _wrap(base_cls):
        class _BalancedBeatmapIterable(base_cls):
            def _get_next_beatmap(self, audio_samples, i, beatmap_metadata, set_metadata, speed, flip=(False, False)):
                seqs = list(super()._get_next_beatmap(audio_samples, i, beatmap_metadata, set_metadata, speed, flip))
                if len(seqs) <= max_windows_per_map:
                    yield from seqs
                    return
                for idx in sorted(random.sample(range(len(seqs)), max_windows_per_map)):
                    yield seqs[idx]

        return _BalancedBeatmapIterable

    return replace_iterable(dataset, _wrap)

def collect_eval_windows(
    dataset,
    tokenizer,
    args,
    *,
    max_windows,
    tokens,
    device,
    base_encoder=None,
    features=None,
    precompute=False,
):
    windows = []
    count = 0

    def record(window):
        nonlocal count
        _, prefix, conditions, target, reference = window
        count += 1
        if precompute:
            if features is not None and features.names:
                feat_kwargs = {}
                if "audio_path" in conditions:
                    feat_kwargs["audio_paths"] = conditions["audio_path"]
                if "window_start_ms" in conditions:
                    feat_kwargs["window_starts_ms"] = conditions["window_start_ms"]
                if "audio_speed" in conditions:
                    feat_kwargs["audio_speeds"] = conditions["audio_speed"]
                features(conditions["frames"].to(device), **feat_kwargs)
            print(f"Cached eval window {count}", flush=True)
            return
        target_sr = target_sr_of(conditions)
        conditions = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in conditions.items()}
        if base_encoder is not None:
            conditions = encode_conditions(base_encoder, conditions, features)
        if target_sr is not None:
            conditions["target_sr"] = target_sr
        windows.append((prefix.to(device), conditions, target, reference))

    def usable(dataset):
        return iter_windows(DataLoader(dataset, batch_size=1), tokenizer, args.data, tokens)

    if hasattr(dataset, "start") and hasattr(dataset, "end") and dataset.end - dataset.start > 1:
        # Spread held-out windows evenly across distinct tracks instead of exhausting the first song.
        orig_start, orig_end = dataset.start, dataset.end
        per_track = max(1, -(-max_windows // (orig_end - orig_start)))
        try:
            for track_idx in range(orig_start, orig_end):
                dataset.start, dataset.end = track_idx, track_idx + 1
                for taken, window in enumerate(usable(dataset), 1):
                    record(window)
                    if count >= max_windows or taken >= per_track:
                        break
                if count >= max_windows:
                    break
        finally:
            dataset.start, dataset.end = orig_start, orig_end
    else:
        for window in usable(dataset):
            record(window)
            if count >= max_windows:
                break
    return count if precompute else windows

def filter_eval_windows(windows, names):
    """Project shared eval windows down to a specific variant's auxiliary feature subset."""
    filtered = []
    for prefix, conditions, target, reference in windows:
        if "encoder_outputs" in conditions:
            cond = {k: conditions[k] for k in ("encoder_outputs", "diff_params", "target_sr") if k in conditions}
            if names:
                cond["aux_features"] = {n: conditions["aux_features"][n] for n in names}
        else:
            cond = conditions
        filtered.append((prefix, cond, target, reference))
    return filtered

def resolve_track_splits(dataset_path, *, train_tracks, eval_tracks, eval_start, eval_only):
    import pandas as pd
    total_tracks = pd.read_parquet(dataset_path / "metadata.parquet", columns=["BeatmapSetId"])["BeatmapSetId"].nunique()
    if not total_tracks:
        raise ValueError("Empty MMRS dataset")
    train_end = min(train_tracks, total_tracks)
    if eval_tracks == 0:
        return train_end, 0, 0
    if eval_start is None:
        start = 0 if eval_only else train_end
    else:
        start = eval_start
    if not eval_only and start < train_end:
        raise ValueError(
            f"Held-out --eval-start ({start}) overlaps training tracks [0, {train_end})"
        )
    if start >= total_tracks:
        raise ValueError(
            f"Dataset has {total_tracks} track(s); reduce --tracks or --eval-start so held-out tracks exist"
        )
    end = min(start + eval_tracks, total_tracks)
    return train_end, start, end

def print_lazer_index_summary(dataset):
    import pandas as pd
    columns = pd.read_parquet(dataset / "metadata.parquet").columns
    cols = ["BeatmapSetId", "Ranked", "DifficultyRating"]
    cols += [extra for extra in ("PP", "RealmDifficultyRating") if extra in columns]
    maps = pd.read_parquet(dataset / "metadata.parquet", columns=cols)
    rql = maps[maps["Ranked"].isin(DEFAULT_LAZER_RANKED_STATUSES)]
    print(
        f"{len(maps)} osu!standard map(s) across {maps.BeatmapSetId.nunique()} audio group(s) "
        f"({len(rql)} map(s) across {rql.BeatmapSetId.nunique()} group(s) ranked/approved/qualified/loved)"
    )
    valid_pp = rql[rql["PP"] > 0] if "PP" in rql.columns else rql.iloc[:0]
    if len(valid_pp):
        sr_drift = (
            (valid_pp["DifficultyRating"] - valid_pp["RealmDifficultyRating"]).abs().mean()
            if "RealmDifficultyRating" in valid_pp.columns
            else 0.0
        )
        print(
            f"rosu-pp (lazer) computed on {len(valid_pp)}/{len(rql)} R/Q/L map(s): "
            f"SR median={valid_pp['DifficultyRating'].median():.2f}★, "
            f"SS PP median={valid_pp['PP'].median():.1f}pp, "
            f"mean |rosu - realm|={sr_drift:.3f}★"
        )


def collect_rest_probe(dataset, tokenizer, args, *, max_each):
    """Held-out (decoder_input_ids, raw conditions, is_rest) windows for the rest probe.

    Takes up to ``max_each`` rest windows (human map left empty) and as many normally mapped
    windows, at most one mapped window per track so the comparison spans many songs.
    """
    items = []
    n_rest = n_mapped = 0
    orig_start, orig_end = dataset.start, dataset.end
    try:
        for track_idx in range(orig_start, orig_end):
            dataset.start, dataset.end = track_idx, track_idx + 1
            mapped_from_track = 0
            for batch in DataLoader(dataset, batch_size=1):
                rest_window = is_rest_window(batch, tokenizer, args.data)
                if rest_window and n_rest >= max_each:
                    continue
                if not rest_window and (n_mapped >= max_each or mapped_from_track >= 1):
                    continue
                if not rest_window and map_window(batch, tokenizer, len(batch["labels"][0])) is None:
                    continue
                sft_ex = sft_window(batch)
                if sft_ex is None:
                    continue
                ids, _, conditions = sft_ex
                items.append((ids, conditions, rest_window))
                if rest_window:
                    n_rest += 1
                else:
                    n_mapped += 1
                    mapped_from_track += 1
                if n_rest >= max_each and n_mapped >= max_each:
                    return items
    finally:
        dataset.start, dataset.end = orig_start, orig_end
    return items


def attach_audio_metadata(dataset):
    """Wrap MMRSDataset's iterable factory so batches carry original audio path, offset, and song title."""
    def _wrap(base_cls):
        class _AudioMetaIterable(base_cls):
            def _get_next_beatmap(self, audio_samples, i, beatmap_metadata, set_metadata, speed, flip=(False, False)):
                track_path = self.path / "data" / beatmap_metadata["BeatmapSetFolder"]
                self._cur_audio_path = str(track_path / beatmap_metadata["AudioFile"])
                self._cur_audio_speed = float(speed)
                beatmap_path = track_path / beatmap_metadata["BeatmapFile"]
                try:
                    bm = Beatmap.from_path(beatmap_path)
                    self._cur_song_title = f"{bm.artist} - {bm.title} [{bm.version}]"
                except Exception:
                    self._cur_song_title = ""
                yield from super()._get_next_beatmap(audio_samples, i, beatmap_metadata, set_metadata, speed, flip)

            def _create_sequences(self, frames, frame_times, out_context, in_context, extra_data=None):
                seqs = super()._create_sequences(frames, frame_times, out_context, in_context, extra_data)
                for seq in seqs:
                    seq["audio_path"] = getattr(self, "_cur_audio_path", "")
                    seq["audio_speed"] = torch.tensor(getattr(self, "_cur_audio_speed", 1.0), dtype=torch.float32)
                    seq["window_start_ms"] = torch.tensor(float(seq["special"]["time"]), dtype=torch.float32)
                    seq["song_title"] = getattr(self, "_cur_song_title", "")
                return seqs

        return _AudioMetaIterable

    return replace_iterable(dataset, _wrap)
