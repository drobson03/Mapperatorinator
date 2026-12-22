"""Turning a beatmap's audio frames and event contexts into model training sequences, with DT/flip augmentation."""
import random
from typing import Optional, Any, Iterable, Generator

import numpy as np
import torch

import numpy.typing as npt

from mapperatorinator.event import Event, EventType, ContextType, LABEL_IGNORE_ID, MILISECONDS_PER_SECOND, STEPS_PER_MILLISECOND


def get_speed_augment(
        test: bool,
        dt_augment_prob: float,
        dt_augment_range: list[float],
        dt_augment_sqrt: bool = False,
) -> float:
    """Sample a speed augmentation factor.

    Args:
        test: Whether we are in test/eval mode (always returns 1.0).
        dt_augment_prob: Probability of applying speed augmentation.
        dt_augment_range: [min, max] range for the speed multiplier.
        dt_augment_sqrt: If True, sample from a sqrt distribution biased towards higher speeds.

    Returns:
        Speed multiplier (1.0 means no change).
    """
    if test or random.random() >= dt_augment_prob:
        return 1.0

    mi, ma = dt_augment_range
    base = random.random()
    if dt_augment_sqrt:
        base = np.power(base, 0.5)
    return mi + (ma - mi) * base


def get_flip_augment(
        test: bool,
        flip_horizontal_prob: float,
        flip_vertical_prob: float,
) -> tuple[bool, bool]:
    """Sample a position flip augmentation mode.

    Args:
        test: Whether we are in test/eval mode (always returns (False, False)).
        flip_horizontal_prob: Probability of applying a horizontal flip.
        flip_vertical_prob: Probability of applying a vertical flip.

    Returns:
        Tuple of (horizontal_flip, vertical_flip).
    """
    if test:
        return False, False

    horizontal = random.random() < flip_horizontal_prob
    vertical = random.random() < flip_vertical_prob
    return horizontal, vertical


class SequenceDatasetMixin:
    args: Any
    tokenizer: Any
    test: bool
    shared: Any
    frame_seq_len: int

    def _get_frames(self, samples: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        samples = np.pad(samples, [0, self.args.hop_length - len(samples) % self.args.hop_length])
        frames = np.reshape(samples, (-1, self.args.hop_length))
        frames_per_milisecond = self.args.sample_rate / self.args.hop_length / MILISECONDS_PER_SECOND
        frame_times = np.arange(len(frames)) / frames_per_milisecond
        return frames, frame_times

    def _create_sequences(
            self,
            frames: npt.NDArray,
            frame_times: npt.NDArray,
            out_context: list[dict],
            in_context: list[dict],
            extra_data: Optional[dict] = None,
    ) -> list[dict[str, int | npt.NDArray | list[Event] | list[dict]]]:
        extra_data = {} if extra_data is None else extra_data

        def get_event_indices(events2: list[Event], event_times2: list[int]) -> tuple[list[int], list[int]]:
            start_indices = []
            event_index = 0

            for current_time in frame_times:
                while event_index < len(events2) and event_times2[event_index] < current_time:
                    event_index += 1
                start_indices.append(event_index)

            end_indices = start_indices[1:] + [start_indices[-1]]
            return start_indices, end_indices

        start_indices, end_indices = {}, {}
        for context in in_context + out_context:
            start_indices[context["extra"]["id"]], end_indices[context["extra"]["id"]] = get_event_indices(
                context["events"], context["event_times"])

        sequences = []
        n_frames = len(frames)
        offset = random.randint(0, min(self.frame_seq_len, 2000)) if not self.test and random.random() < self.args.frame_offset_augment_prob else 0
        eval_lookback = float(getattr(self.args, "eval_lookback", 0.0) or 0.0)
        eval_lookback_x = int(round(eval_lookback * self.frame_seq_len)) if self.test and eval_lookback > 0.0 else 0
        gen_start_frame_x = int(round(self.args.lookback * self.frame_seq_len)) if not self.test and random.random() < self.args.lookback_prob else 0
        gen_end_frame_x = int(round((1 - self.args.lookahead) * self.frame_seq_len))
        last_sv = {}

        for seq_idx, frame_start_idx in enumerate(range(offset, n_frames - gen_start_frame_x, self.frame_seq_len)):
            frame_end_idx = min(frame_start_idx + self.frame_seq_len, n_frames)

            gen_end_frame = min(frame_start_idx + gen_end_frame_x, n_frames)
            # When eval_lookback > 0, alternate cold-start (even) and mid-song lookback (odd) windows deterministically.
            if eval_lookback_x > 0 and seq_idx % 2 == 1 and frame_start_idx + eval_lookback_x < gen_end_frame:
                seq_start_x = eval_lookback_x
            else:
                seq_start_x = gen_start_frame_x
            gen_start_frame = min(frame_start_idx + seq_start_x, n_frames - 1)

            def slice_events(context, start_idx, end_idx):
                if len(context["events"]) == 0:
                    return []
                identifier = context["extra"]["id"]
                event_start_idx = start_indices[identifier][start_idx]
                event_end_idx = end_indices[identifier][end_idx - 1]
                return context["events"][event_start_idx:event_end_idx]

            def slice_context(context, start_idx, end_idx):
                result = {"events": slice_events(context, start_idx, end_idx)} | context["extra"]
                result["time"] = frame_times[start_idx]
                result["labels_offset"] = start_indices[context["extra"]["id"]][gen_start_frame] - start_indices[context["extra"]["id"]][start_idx]
                return result

            sequence: dict[str, str | int | list[Event] | dict] = {
                "frames": frames[frame_start_idx:frame_end_idx],
                "out_context": [slice_context(context, frame_start_idx, gen_end_frame) for context in out_context],
                "in_context": [slice_context(context, frame_start_idx, frame_end_idx) for context in in_context],
            } | extra_data

            sequence["special"] = sequence["special"].copy()
            sequence["special"]["time"] = frame_times[frame_start_idx]

            def add_last_sv(sequence_context, state):
                if sequence_context["context_type"] not in (ContextType.SV, ContextType.MAP):
                    return
                sequence_context["last_sv"] = state.get(sequence_context["id"], Event(EventType.SCROLL_SPEED, 100))
                for event in reversed(sequence_context["events"]):
                    if event.type == EventType.SCROLL_SPEED:
                        state[sequence_context["id"]] = event
                        break

            for sequence_context in sequence["in_context"]:
                add_last_sv(sequence_context, last_sv)
            for sequence_context in sequence["out_context"]:
                add_last_sv(sequence_context, last_sv)
                if "last_sv" in sequence_context:
                    sequence["special"]["last_sv"] = sequence_context["last_sv"]

            sequences.append(sequence)

        return sequences

    def _normalize_time_shifts(self, sequence: dict, beatmap_path) -> dict:
        min_t = self.tokenizer.event_range[EventType.TIME_SHIFT].min_value
        max_t = self.tokenizer.event_range[EventType.TIME_SHIFT].max_value

        def process(events: list[Event], start_time) -> list[Event]:
            for i, event in enumerate(events):
                if event.type == EventType.TIME_SHIFT:
                    t = int((event.value - start_time) * STEPS_PER_MILLISECOND)
                    if t < min_t or t > max_t:
                        print(f"WARNING: Time shift out of range ({t}) in beatmap {beatmap_path}")
                        t = np.clip(t, min_t, max_t)
                    events[i] = Event(EventType.TIME_SHIFT, t)
            return events

        for context in sequence["in_context"] + sequence["out_context"]:
            context["events"] = process(context["events"], context["time"])

        return sequence

    def _get_special_tokens(self, context: dict) -> list[int]:
        special_tokens = []

        if "beatmap_id" in context:
            special_tokens.append(self.tokenizer.encode_gamemode(context["gamemode"]))
            special_tokens.append(self.tokenizer.encode_diff(context["difficulty"])
                                  if self.test or random.random() >= self.args.diff_dropout_prob else self.tokenizer.diff_unk)
            special_tokens.append(self.tokenizer.encode_mapper(context["beatmap_id"])
                                  if self.test or random.random() >= self.args.mapper_dropout_prob else self.tokenizer.mapper_unk)
            special_tokens.append(self.tokenizer.encode_year(context["year"])
                                  if self.test or random.random() >= self.args.year_dropout_prob else self.tokenizer.year_unk)
            special_tokens.append(self.tokenizer.encode(Event(EventType.HITSOUNDED, int(context["hitsounded"]))))
            special_tokens.append(self.tokenizer.encode_song_length(context["song_length"]))
            if "global_sv" in context:
                special_tokens.append(self.tokenizer.encode_global_sv(context["global_sv"]))
            if "circle_size" in context:
                special_tokens.append(self.tokenizer.encode_cs(context["circle_size"])
                                      if self.test or random.random() >= self.args.cs_dropout_prob else self.tokenizer.cs_unk)
            special_tokens.extend(self.tokenizer.encode_descriptor(context["beatmap_id"])
                                  if self.test or random.random() >= self.args.descriptor_dropout_prob else [self.tokenizer.descriptor_unk])
            if "last_sv" in context:
                special_tokens.append(self.tokenizer.encode(context["last_sv"]))
            special_tokens.append(self.tokenizer.encode_song_position(context["time"], context["song_length"]))

        return special_tokens

    def _tokenize_sequence(self, sequence: dict) -> dict:
        sequence["special_tokens"] = self._get_special_tokens(sequence["special"])

        for context in sequence["in_context"] + sequence["out_context"]:
            tokens = torch.empty(len(context["events"]), dtype=torch.long)
            for i, event in enumerate(context["events"]):
                tokens[i] = self.tokenizer.encode(event)
            context["tokens"] = tokens
            context["special_tokens"] = self._get_special_tokens(context)

        return sequence

    def _pad_and_split_token_sequence(self, sequence: dict) -> dict:
        stl = 1
        stl += len(sequence["special_tokens"])
        for context in sequence["in_context"] + sequence["out_context"]:
            if context["add_type"]:
                stl += 2
            stl += len(context["special_tokens"])

        num_tokens = sum(len(context["tokens"]) for context in sequence["out_context"])
        num_other_tokens = sum(len(context["tokens"]) for context in sequence["in_context"])

        # Out-context tokens take priority over in-context tokens; everything is left-aligned.
        n = min(self.args.tgt_seq_len - stl, num_tokens)
        o = min(self.args.tgt_seq_len - stl - n, num_other_tokens)
        si = 0

        input_tokens = torch.full((self.args.tgt_seq_len,), self.tokenizer.pad_id, dtype=torch.long)
        label_tokens = torch.full((self.args.tgt_seq_len,), LABEL_IGNORE_ID, dtype=torch.long)

        def add_special_tokens(special_tokens, start_index):
            for token in special_tokens:
                input_tokens[start_index] = token
                start_index += 1
            return start_index

        def add_context(context, start_index, max_tokens, add_labels=False):
            if context["add_type"]:
                input_tokens[start_index] = self.tokenizer.context_sos[context["context_type"]]
                if add_labels:
                    label_tokens[start_index - 1] = self.tokenizer.context_sos[context["context_type"]]
                start_index += 1

            start_label_index = start_index + context["labels_offset"]
            start_index = add_special_tokens(context["special_tokens"], start_index)

            num_other_tokens_to_add = min(len(context["tokens"]), max_tokens)
            input_tokens[start_index:start_index + num_other_tokens_to_add] = context["tokens"][:num_other_tokens_to_add]
            start_index += num_other_tokens_to_add
            max_tokens -= num_other_tokens_to_add

            if context["add_type"]:
                input_tokens[start_index] = self.tokenizer.context_eos[context["context_type"]]
                start_index += 1

            if add_labels:
                label_tokens[start_label_index - 1:start_index - 1] = input_tokens[start_label_index:start_index]

            return start_index, max_tokens

        for context in sequence["in_context"]:
            si, o = add_context(context, si, o)

        si = add_special_tokens(sequence["special_tokens"], si)
        start_random_index = si

        input_tokens[si] = self.tokenizer.sos_id
        si += 1
        for context in sequence["out_context"]:
            si, n = add_context(context, si, n, True)
        end_index = si
        label_tokens[end_index - 1] = self.tokenizer.eos_id

        def randomize_tokens(tokens):
            offset_tokens = tokens.clone()
            if random.random() < self.args.timing_random_offset_prob:
                offset_tokens += torch.randint(low=-self.args.timing_random_offset, high=self.args.timing_random_offset + 1, size=tokens.shape)
            if random.random() < self.args.timing_random_offset_prob:
                offset_tokens += torch.randint(low=-self.args.timing_random_offset_2, high=self.args.timing_random_offset_2 + 1, size=(1,))
            return torch.where(
                (self.tokenizer.event_start[EventType.TIME_SHIFT] <= tokens) & (tokens < self.tokenizer.event_end[EventType.TIME_SHIFT]),
                torch.clamp(offset_tokens, self.tokenizer.event_start[EventType.TIME_SHIFT], self.tokenizer.event_end[EventType.TIME_SHIFT] - 1),
                tokens,
            )

        if self.args.timing_random_offset > 0 or self.args.timing_random_offset_2 > 0:
            input_tokens[start_random_index:end_index] = randomize_tokens(input_tokens[start_random_index:end_index])

        if self.args.snapping_random_prob > 0:
            random_snappings = torch.randint_like(input_tokens, low=self.tokenizer.event_start[EventType.SNAPPING], high=self.tokenizer.event_end[EventType.SNAPPING])
            mask = (self.tokenizer.event_start[EventType.SNAPPING] <= input_tokens) & (input_tokens < self.tokenizer.event_end[EventType.SNAPPING])
            mask &= torch.rand_like(input_tokens, dtype=torch.float32) < self.args.snapping_random_prob
            input_tokens = torch.where(mask, random_snappings, input_tokens)

        sequence["decoder_input_ids"] = input_tokens
        sequence["decoder_attention_mask"] = input_tokens != self.tokenizer.pad_id
        sequence["labels"] = label_tokens

        del sequence["out_context"]
        del sequence["in_context"]
        del sequence["special_tokens"]
        del sequence["special"]

        return sequence

    def _pad_frame_sequence(self, sequence: dict) -> dict:
        frames = torch.from_numpy(sequence["frames"]).to(torch.float32)
        if frames.shape[0] != self.frame_seq_len:
            n = min(self.frame_seq_len, len(frames))
            padded_frames = torch.zeros(self.frame_seq_len, frames.shape[-1], dtype=frames.dtype, device=frames.device)
            padded_frames[:n] = frames[:n]
            sequence["frames"] = torch.flatten(padded_frames)
        else:
            sequence["frames"] = torch.flatten(frames)
        return sequence

    def process_sequences(self, sequences: Iterable[dict], beatmap_path: Any) -> Generator[dict, None, None]:
        for sequence in sequences:
            sequence = self._normalize_time_shifts(sequence, beatmap_path)
            sequence = self._tokenize_sequence(sequence)
            sequence = self._pad_frame_sequence(sequence)
            yield self._pad_and_split_token_sequence(sequence)
