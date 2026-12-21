"""flex_attention must match SDPA on every real (non-padding) token, so V32 weights behave the same under both."""
import unittest

import torch

from mapperatorinator.model.custom_transformers.configuration_varwhisper import VarWhisperConfig
from mapperatorinator.model.custom_transformers.modeling_varwhisper import VarWhisperForConditionalGeneration


def tiny(impl, every=1):
    cfg = VarWhisperConfig(vocab_size=32, num_mel_bins=4, d_model=32, encoder_layers=1, decoder_layers=2,
                           encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                           decoder_ffn_dim=64, max_source_positions=16, max_target_positions=160,
                           pad_token_id=0, decoder_start_token_id=1, global_attn_every_n_layers=every,
                           local_attention=32, use_cache=False)
    cfg._attn_implementation = impl
    return VarWhisperForConditionalGeneration(cfg)


class FlexAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.sdpa = tiny("sdpa")
        self.flex = tiny("flex_attention")
        self.flex.load_state_dict(self.sdpa.state_dict())
        self.feats = torch.randn(2, 4, 32)
        self.ids = torch.randint(2, 32, (2, 160))
        self.right = torch.arange(160)[None] < torch.tensor([160, 41])[:, None]

    def run_both(self, mask, labels=None):
        return [m(input_features=self.feats, decoder_input_ids=self.ids, decoder_attention_mask=mask, labels=labels)
                for m in (self.sdpa, self.flex)]

    def test_padding_matches_sdpa(self):
        for mask in (self.right, self.right.flip(-1), torch.ones_like(self.right)):
            with torch.no_grad():
                a, b = self.run_both(mask)
            torch.testing.assert_close(a.logits[mask], b.logits[mask], atol=1e-5, rtol=1e-5)

    def test_gradients_match_sdpa(self):
        a, b = self.run_both(self.right, labels=self.ids.masked_fill(~self.right, -100))
        a.loss.backward()
        b.loss.backward()
        for p, q in zip(self.sdpa.parameters(), self.flex.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)

    def test_sliding_window_needs_flex(self):
        with self.assertRaises(NotImplementedError):
            tiny("sdpa", every=2)
        model = tiny("flex_attention", every=2)
        out = model(input_features=self.feats, decoder_input_ids=self.ids, decoder_attention_mask=self.right,
                    labels=self.ids.masked_fill(~self.right, -100))
        out.loss.backward()
        self.assertTrue(torch.isfinite(out.loss))


if __name__ == "__main__":
    unittest.main()
