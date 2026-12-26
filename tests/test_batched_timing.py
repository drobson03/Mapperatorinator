"""Offline CPU tests for batched super timing. No pretrained weights required."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from mappu.inference import compiled_decode
from mappu.inference.generation import model_generate
from mappu.inference.processor import Processor
from mappu.inference.super_timing_generator import SuperTimingGenerator
from mappu.model.configuration_mapperatorinator import MapperatorinatorConfig, VarWhisperConfig
from mappu.model.modeling_mapperatorinator import Mapperatorinator
from mappu.tokenizer import ContextType, Event, EventType

SOS, EOS, TIMING_SOS, TIMING_EOS = 1, 2, 3, 4


class EagerDecoder:
    """CPU stand-in for CUDAGraphDecoder: the same single-token step, without capturing a graph."""

    def __init__(self, model, batch_size, enc_shape, dtype):
        self.model, self.batch_size, self.steps = model, batch_size, 0
        self.static_enc_hidden = torch.zeros(enc_shape, dtype=dtype)

    def capture(self, cache):
        self.cache = cache

    def set_encoder_hidden(self, hidden):
        self.static_enc_hidden.copy_(hidden)

    def replay(self, token, cache_position):
        self.steps += 1
        inputs = self.model.prepare_inputs_for_generation(
            token, past_key_values=self.cache, use_cache=True, cache_position=cache_position,
            encoder_outputs=BaseModelOutput(last_hidden_state=self.static_enc_hidden), decoder_attention_mask=None)
        return self.model(**inputs).logits[:, -1].float()


def tiny_tokenizer():
    return SimpleNamespace(
        pad_id=0, sos_id=SOS, eos_id=EOS,
        context_sos={ContextType.TIMING: TIMING_SOS}, context_eos={ContextType.TIMING: TIMING_EOS},
        event_start={EventType.TIME_SHIFT: 6}, event_end={EventType.TIME_SHIFT: 14},
    )


class CompiledBatchTests(unittest.TestCase):
    @torch.no_grad()
    def test_batch_matches_stock_generate(self):
        torch.manual_seed(3)
        backbone = VarWhisperConfig(d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                                    decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32)
        with patch.object(VarWhisperConfig, "from_pretrained", return_value=backbone):
            config = MapperatorinatorConfig(
                backbone_model_name="OliBomby/varwhisper-small", vocab_size_in=16, vocab_size_out=16,
                src_seq_len=16, tgt_seq_len=32, n_mels=4, n_fft=256, hop_length=128, project_encoder_input=False,
                spectrogram_implementation="torchaudio", attn_implementation="sdpa")
        model = Mapperatorinator(config).eval()
        tokenizer = tiny_tokenizer()
        hidden = 6 * torch.randn(12, 8, 16)
        prompt = torch.tensor([[SOS, TIMING_SOS]]).expand(12, -1)

        def inputs():
            return (dict(encoder_outputs=hidden, decoder_input_ids=prompt,
                         decoder_attention_mask=torch.ones_like(prompt, dtype=torch.bool)),
                    dict(do_sample=False, num_beams=1, top_p=1, top_k=50, max_length=32, context_type="timing"))

        with patch.object(VarWhisperConfig, "from_pretrained", return_value=backbone):
            stock = model_generate(model, tokenizer, *inputs())[0]
        with patch.object(compiled_decode, "CUDAGraphDecoder", EagerDecoder):
            compiled = compiled_decode.model_generate_compiled(model, tokenizer, *inputs())[0]
            self.assertTrue(any(key[0] == id(model) for key in compiled_decode._decoder_cache))
            compiled_decode.clear_decoder_cache(model, min_batch_size=13)
            self.assertTrue(any(key[0] == id(model) for key in compiled_decode._decoder_cache))
            compiled_decode.clear_decoder_cache(model, min_batch_size=2)
            self.assertFalse(any(key[0] == id(model) for key in compiled_decode._decoder_cache))
        lengths = compiled.ne(0).sum(1)
        self.assertGreater(len(lengths.unique()), 1)  # rows must end at different steps for this to mean anything
        self.assertEqual(compiled.tolist(), stock.tolist())

        with self.assertRaises(ValueError):
            kwargs, gen = inputs()
            kwargs["decoder_input_ids"] = torch.tensor([[0, SOS]]).expand(12, -1)
            compiled_decode.model_generate_compiled(model, tokenizer, kwargs, gen)


class WindowBatchTests(unittest.TestCase):
    def processor(self, max_batch_size=4):
        processor = Processor.__new__(Processor)
        processor.model = SimpleNamespace()
        processor.tokenizer = tiny_tokenizer()
        processor.max_batch_size, processor.num_beams, processor.cfg_scale = max_batch_size, 1, 1.0
        processor.last_generation_stats = None
        return processor

    @staticmethod
    def windows(n):
        # Window i holds audio "i"; times are not in order.
        return [({}, torch.full((8,), float(i)), (i * 7) % n * 100.0, torch.tensor([[SOS, TIMING_SOS]]), None, {})
                for i in range(n)]

    def test_order_and_out_of_memory(self):
        processor, sizes = self.processor(), []

        def generate(batch, batch_size, stop_context):
            sizes.append((len(batch), batch_size))
            if batch_size > 2:
                raise torch.OutOfMemoryError("too big")
            return [w[1] for w in batch], {"generated_tokens": len(batch), "elapsed_seconds": 1.0}

        processor._generate_window_batch = generate
        with patch("builtins.print"):
            rows = processor._generate_window_rows(self.windows(5), ContextType.TIMING)
        self.assertEqual([int(row[0]) for row in rows], [0, 1, 2, 3, 4])
        self.assertEqual(sizes, [(4, 4), (2, 2), (2, 2), (1, 2)])
        self.assertEqual(processor.last_generation_stats["generated_tokens"], 5)

        processor.max_batch_size = 1

        def fail(*_):
            raise torch.OutOfMemoryError("too big")

        processor._generate_window_batch = fail
        with self.assertRaises(torch.OutOfMemoryError):
            processor._generate_window_rows(self.windows(2), ContextType.TIMING)

    def test_fast_loop_gets_a_fixed_batch_size(self):
        processor, shapes = self.processor(), []
        processor.fast_decoder_loop = True
        processor._generate_kwargs = lambda **kwargs: kwargs

        def compiled(model, tokenizer, model_kwargs, generate_kwargs):
            shapes.append(tuple(model_kwargs["decoder_input_ids"].shape))
            rows = torch.cat((model_kwargs["decoder_input_ids"], model_kwargs["encoder_outputs"][:, :1].long()), 1)
            return rows, {"generated_tokens_per_sample": [1] * len(rows), "elapsed_seconds": 1.0}

        module = "mappu.inference.processor"
        with patch(f"{module}.model_generate_compiled", compiled), \
                patch(f"{module}.precompute_encoder_outputs", lambda model, frames, dp, batch_size: frames):
            rows = processor._generate_window_rows(self.windows(6), ContextType.TIMING)
        self.assertEqual(shapes, [(4, 2), (4, 2)])  # the last batch only has two real windows
        self.assertEqual([int(row[-1]) for row in rows], [0, 1, 2, 3, 4, 5])
        self.assertEqual(processor.last_generation_stats["generated_tokens"], 6)


class SuperTimingTests(unittest.TestCase):
    def test_batches_iterations_in_bounded_groups(self):
        generator = SuperTimingGenerator.__new__(SuperTimingGenerator)
        generator.sample_rate, generator.samples_per_sequence, generator.miliseconds_per_sequence = 1000, 1000, 1000
        generator.iterations, generator.fast_loop, generator.max_buffered_windows = 5, False, 8
        generator.preprocessor = SimpleNamespace(
            segment=lambda audio, pad, _: (torch.zeros(3, 4), torch.zeros(3), float(len(audio) + pad)))
        groups = []

        def generate_batched(*, sequences, **_):
            groups.append(len(sequences))
            return [[([Event(EventType.BEAT, int(length))], [0])] for _, _, length in sequences]

        generator.processor = SimpleNamespace(generate_batched=generate_batched)
        np.random.seed(0)
        out = list(generator._generate_iterations(np.zeros(2000), None, False))
        self.assertEqual(groups, [2, 2, 1])  # four windows are reserved per iteration
        np.random.seed(0)
        self.assertEqual([offset for offset, _ in out], [np.random.randint(-500, 500) for _ in range(5)])
        for offset, events in out:
            self.assertEqual(events[0].value, 2000 + offset)


if __name__ == "__main__":
    unittest.main()
