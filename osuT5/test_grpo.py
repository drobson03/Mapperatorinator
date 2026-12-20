"""Offline CPU tests. No pretrained weights or dataset required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from train_grpo import config
from osuT5.auxiliary import Fusion
from osuT5.grpo import Hit, hits, map_window, reward, sample, update, log_probs
from osuT5.event import ContextType, Event, EventType as E
from osuT5.model.custom_transformers.configuration_varwhisper import VarWhisperConfig
from osuT5.model.custom_transformers.modeling_varwhisper import VarWhisperForConditionalGeneration


class Tokens:
    pad_id, eos_id = 0, 2
    context_sos = {ContextType.MAP: 3}
    context_eos = {ContextType.MAP: 4}

    def decode(self, token):
        return {5: Event(E.TIME_SHIFT, 10), 6: Event(E.POS, 8 + 33 * 8),
                7: Event(E.POS_REFINE, 17), 8: Event(E.CIRCLE)}[token]


class Tests(unittest.TestCase):
    def test_map(self):
        batch = dict(labels=torch.tensor([[-100, 3, -100, 5, 6, 7, 8, 4, 2]]),
                     decoder_input_ids=torch.tensor([[1, 1, 3, 1, 5, 6, 7, 8, 4]]))
        prefix, _, target = map_window(batch, Tokens(), 20)
        self.assertEqual(prefix.tolist(), [[1, 1, 3, 1]])
        self.assertEqual(target, [5, 6, 7, 8])
        args = config(Path("."), 1, "cpu")
        notes, errors = hits(target, Tokens(), args.data)
        self.assertEqual(notes, [Hit(100, 2, 2, "circle")])
        self.assertEqual(errors, 0)
        notes.append(Hit(200, 64, 64, "circle"))
        self.assertAlmostEqual(reward(notes, 0, notes), 1)
        self.assertLess(reward(notes[::-1], 0, notes), 1)
        self.assertLess(reward([], 0, notes), 0)

    def test_update(self):
        torch.manual_seed(42)
        cfg = VarWhisperConfig(vocab_size=9, d_model=16, encoder_layers=1, decoder_layers=1,
                               encoder_attention_heads=2, decoder_attention_heads=2,
                               encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=4,
                               max_source_positions=8, max_target_positions=16,
                               pad_token_id=0, bos_token_id=1, eos_token_id=2,
                               decoder_start_token_id=1, attn_implementation="sdpa")
        base = VarWhisperForConditionalGeneration(cfg)
        from copy import deepcopy
        original = deepcopy(base)
        model = get_peft_model(base, LoraConfig(r=2, target_modules=["Wq", "Wkv", "Wqkv", "Wo"])).eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        prefix = torch.tensor([[1, 3]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        draws = sample(model, prefix, cond, Tokens(), 8, 6)
        self.assertEqual(len(draws), 8)
        for row in draws:
            self.assertTrue(1 <= len(row) <= 6)
            self.assertTrue(all(t not in (2, 4) for t in row[:-1].tolist()))
        group = [torch.tensor([5]), torch.tensor([6])]
        before = log_probs(model, prefix, cond, group[0], 0).detach()
        self.assertFalse(update(model, optimizer, prefix, cond, group, [1, 1], 0, .04, 2))
        self.assertFalse(optimizer.state)
        self.assertTrue(update(model, optimizer, prefix, cond, group, [1, 0], 0, .04, 2))
        after = log_probs(model, prefix, cond, group[0], 0).detach()
        self.assertGreater((after - before)[0, 5], (after - before)[0, 6])
        with model.disable_adapter():
            torch.testing.assert_close(before, log_probs(model, prefix, cond, group[0], 0))
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = PeftModel.from_pretrained(original, path).eval()
            torch.testing.assert_close(after, log_probs(restored, prefix, cond, group[0], 0))

        # Auxiliary training shares one frozen encoding across the entire group.
        model.audio_fusion = Fusion(["parakeet"], 16)
        with torch.no_grad():
            encoded = base.get_encoder()(**cond, return_dict=True)
        features = {"encoder_outputs": encoded, "aux_features": {"parakeet": torch.randn(1, 3, 1024)}}
        torch.testing.assert_close(after, log_probs(model, prefix, features, group[0], 0))
        self.assertEqual(len(sample(model, prefix, features, Tokens(), 2, 3)), 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        update(model, optimizer, prefix, features, group, [1, 0], 0, .04, 2)
        self.assertNotEqual(model.audio_fusion.gates["parakeet"].item(), 0)


if __name__ == "__main__":
    unittest.main()
