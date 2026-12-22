"""Offline CPU tests for batched window generation."""
import unittest
from types import SimpleNamespace

import torch

from mapperatorinator.inference.generation import get_eos_token_id
from mapperatorinator.inference.processor import Processor
from mapperatorinator.tokenizer import ContextType

TIMING_SOS, TIMING_EOS, MAP_SOS, MAP_EOS = 3, 4, 5, 6
STREAM = [10, 11, TIMING_EOS, MAP_SOS, 12, 13, MAP_EOS, 2]


class ParallelGenerationTests(unittest.TestCase):
    def run_parallel(self, context_types):
        tokenizer = SimpleNamespace(
            eos_id=2, pad_id=0,
            context_sos={ContextType.TIMING: TIMING_SOS, ContextType.MAP: MAP_SOS},
            context_eos={ContextType.TIMING: TIMING_EOS, ContextType.MAP: MAP_EOS},
        )
        processor = Processor.__new__(Processor)
        processor.tokenizer, processor.max_batch_size, processor.num_beams, processor.cfg_scale = tokenizer, 8, 1, 1.0
        found, sampled = [], []

        def generate(model_kwargs, context_type=None):
            stop = get_eos_token_id(tokenizer, context_type=ContextType(context_type) if context_type else None)
            row = []
            for token in STREAM:
                row.append(token)
                if token in stop:
                    break
            sampled.append(row)
            prompt = model_kwargs["decoder_input_ids"]
            return torch.cat((prompt, torch.tensor([row]).expand(len(prompt), -1)), dim=1), None

        processor.model_generate = generate
        processor._prepare_parallel_inputs = lambda **_: ([torch.tensor([[1, TIMING_SOS]])] * 2, [None] * 2, [{}] * 2)
        processor.add_predicted_tokens_to_context = lambda context, tokens, time: found.append(
            (context["context_type"], tokens.tolist()))
        processor.generate_parallel(
            sequences=(torch.zeros(2, 8), torch.tensor([0, 100]), 200.0), in_context=[],
            out_context=[{"context_type": c} for c in context_types],
            model_kwargs={}, req_special_tokens=[], verbose=False,
        )
        return sampled, found

    def test_stops_after_last_requested_context(self):
        sampled, found = self.run_parallel([ContextType.TIMING])
        self.assertEqual(sampled, [[10, 11, TIMING_EOS]])
        self.assertEqual(found, [(ContextType.TIMING, [10, 11])] * 2)

        sampled, found = self.run_parallel([ContextType.TIMING, ContextType.MAP])
        self.assertEqual(sampled, [STREAM[:-1]])
        self.assertEqual(found, [(ContextType.TIMING, [10, 11]), (ContextType.MAP, [12, 13])] * 2)


if __name__ == "__main__":
    unittest.main()
