from __future__ import annotations

import random
from multiprocessing.managers import Namespace
from typing import Optional, Any

from huggingface_hub import list_repo_files
from datasets import load_dataset, Audio
import torch
from slider import Beatmap
from torch.utils.data import IterableDataset

from mapperatorinator.config import DataConfig
from mapperatorinator.beatmap.parser import OsuParser
from mapperatorinator.tokenizer import Tokenizer, ContextType
from mapperatorinator.dataset.sequences import SequenceDatasetMixin, get_speed_augment, get_flip_augment
from mapperatorinator.audio import load_web_audio, get_song_length
from mapperatorinator.dataset.metadata import filter_web_beatmaps, get_web_submitted_date
from mapperatorinator.beatmap.events import get_hitsounded_status
from mapperatorinator.beatmap.metrics import calculate_difficulty


class WebDataset(SequenceDatasetMixin, IterableDataset):
    __slots__ = (
        "args",
        "parser",
        "tokenizer",
        "subset_ids",
        "test",
        "repo_id",
        "files_split",
        "frame_seq_len",
    )

    def __init__(
            self,
            args: DataConfig,
            parser: OsuParser,
            tokenizer: Tokenizer,
            subset_ids: Optional[list[int]] = None,
            test: bool = False,
            shared: Namespace = None,
    ):
        super().__init__()
        self._validate_args(args)
        self.args = args
        self.parser = parser
        self.tokenizer = tokenizer
        self.subset_ids = subset_ids
        self.test = test
        self.shared = shared
        self.repo_id = args.test_dataset_path if test else args.train_dataset_path
        dataset_start = args.test_dataset_start if test else args.train_dataset_start
        dataset_end = args.test_dataset_end if test else args.train_dataset_end

        if args.dataset_subset is not None:
            subset_prefix = args.dataset_subset if args.dataset_subset.startswith('/') else args.dataset_subset + "/"
            all_files = [f for f in list_repo_files(self.repo_id, repo_type="dataset") if f.startswith(subset_prefix)]
        else:
            all_files = [f for f in list_repo_files(self.repo_id, repo_type="dataset")]

        all_files.sort()
        self.files_split = all_files[dataset_start:dataset_end]

        self.frame_seq_len = args.src_seq_len - 1

    @staticmethod
    def _validate_args(args: DataConfig):
        if args.cycle_length > 1:
            raise ValueError("Web dataset does not support cycle_length > 1")

    def __iter__(self):
        streaming = self.args.test_dataset_streaming if self.test else self.args.train_dataset_streaming
        dataset = load_dataset(self.repo_id, data_files=self.files_split, streaming=streaming, split="train")

        if not self.test:
            if streaming:
                dataset = dataset.shuffle(seed=42, buffer_size=100)
                dataset.set_epoch(self.shared.current_epoch)
            else:
                dataset = dataset.shuffle(seed=42 + self.shared.current_epoch)

        dataset = dataset.cast_column("opus", Audio(sampling_rate=self.args.sample_rate, num_channels=1))

        return self._iter_rows(dataset)

    def _iter_rows(self, dataset):
        for row in dataset:
            beatmaps = filter_web_beatmaps(
                (row.get("json") or {}).get("beatmaps") or [],
                subset_ids=self.subset_ids,
                ranked_statuses=self.args.ranked_statuses,
                min_year=self.args.min_year,
                max_year=self.args.max_year,
                min_difficulty=self.args.min_difficulty,
                max_difficulty=self.args.max_difficulty,
            )
            if not beatmaps:
                continue

            parsed_entries = []
            for beatmap_metadata in beatmaps:
                content = beatmap_metadata.get("content")
                if not content:
                    continue
                try:
                    parsed_entries.append({
                        "metadata": beatmap_metadata,
                        "beatmap": Beatmap.parse(content),
                    })
                except Exception as e:
                    beatmap_id = beatmap_metadata.get("beatmap_id", "unknown")
                    print(f"Failed to parse web beatmap {beatmap_id}")
                    print(e)

            if not parsed_entries:
                continue

            speed = get_speed_augment(
                self.test,
                self.args.dt_augment_prob,
                self.args.dt_augment_range,
                self.args.dt_augment_sqrt,
            )
            flip = get_flip_augment(
                self.test,
                self.args.flip_horizontal_prob,
                self.args.flip_vertical_prob,
            )

            try:
                audio_samples = load_web_audio(row["opus"], self.args.sample_rate, speed)
            except Exception as e:
                print(f"Failed to decode web audio for sample {row.get('__key__', 'unknown')}")
                print(e)
                continue

            frames, frame_times = self._get_frames(audio_samples)
            for i, entry in enumerate(parsed_entries):
                yield from self._get_next_beatmap(audio_samples, frames, frame_times, parsed_entries, i, entry, speed, flip)

    def _get_context_info(self, set_size: int) -> dict[str, list[ContextType]]:
        return random.choices(self.args.context_types, weights=self.args.context_weights)[0].copy()

    def _get_difficulty(self, beatmap_metadata: dict[str, Any], speed: float = 1.0) -> float:
        if speed != 1.0:
            content = beatmap_metadata.get("content")
            if content:
                difficulty = calculate_difficulty(content=content, speed=speed)
                if difficulty is not None:
                    return difficulty
        difficulty = beatmap_metadata.get("difficultyrating")
        return float(difficulty) if difficulty is not None else 0.0

    def _add_special_data(self, data: dict[str, Any], beatmap_metadata: dict[str, Any], beatmap: Beatmap, audio_samples, speed: float = 1.0) -> None:
        beatmap_id = int(beatmap_metadata["beatmap_id"])
        submitted_date = get_web_submitted_date(beatmap_metadata)

        data["gamemode"] = int(beatmap_metadata["mode"])
        data["beatmap_id"] = beatmap_id
        data["difficulty"] = self._get_difficulty(beatmap_metadata, speed)
        if submitted_date is not None:
            data["year"] = submitted_date.year
        data["hitsounded"] = get_hitsounded_status(beatmap)
        data["song_length"] = get_song_length(audio_samples, self.args.sample_rate)
        data["global_sv"] = beatmap.slider_multiplier
        data["circle_size"] = beatmap.circle_size

    def _get_next_beatmap(
            self,
            audio_samples,
            frames,
            frame_times,
            set_entries: list[dict[str, Any]],
            index: int,
            entry: dict[str, Any],
            speed: float = 1.0,
            flip: tuple[bool, bool] = (False, False),
    ):
        beatmap_metadata = entry["metadata"]
        osu_beatmap = entry["beatmap"]
        context_info = self._get_context_info(len(set_entries)) if len(self.args.context_types) > 0 else {"in": [], "out": [ContextType.MAP]}

        def get_context(context: ContextType, identifier, add_type=True):
            data = {"extra": {"context_type": context, "add_type": add_type, "id": identifier + '_' + context.value}}
            if context == ContextType.NONE:
                data["events"], data["event_times"] = [], []
            elif context == ContextType.TIMING:
                data["events"], data["event_times"] = self.parser.parse_timing(osu_beatmap, speed)
            elif context == ContextType.MAP:
                data["events"], data["event_times"] = self.parser.parse(osu_beatmap, speed, None, flip)
            elif context == ContextType.SV:
                # osu!standard SVs are part of the map context; a standalone SV context is empty
                data["events"], data["event_times"] = [], []
            return data

        beatmap_id = int(beatmap_metadata["beatmap_id"])
        extra_data = {
            "difficulty": torch.tensor(self._get_difficulty(beatmap_metadata, speed), dtype=torch.float32),
            "special": {},
        }
        self._add_special_data(extra_data["special"], beatmap_metadata, osu_beatmap, audio_samples, speed)

        out_context = [get_context(context, "out") for context in context_info["out"]]
        in_context = [get_context(context, "in") for context in context_info["in"]]

        beatmap_path = f"web://{beatmap_metadata.get('beatmapset_id', 'unknown')}/{beatmap_id}"
        sequences = self._create_sequences(
            frames,
            frame_times,
            out_context,
            in_context,
            extra_data,
        )

        for sequence in self.process_sequences(sequences, beatmap_path):
            yield sequence
