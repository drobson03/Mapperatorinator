import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from mapperatorinator.conditioning.difficulty import (
    ACOUSTIC_DIM,
    DifficultyParamsPredictor,
    FEATURE_DIM,
    PARAM_NAMES,
    PARAM_SPECS,
    build_predictor_features,
    extract_acoustic_summary,
    has_diff_cond,
    load_diff_cond,
    load_diff_params_predictor,
    pack_diff_params,
)
from mapperatorinator.rl.grpo import build_sft_optimizers, evaluate_ablation, parameter_groups, sft_step
from test_grpo import Tokens, tiny_base
from mapperatorinator.rl.checkpoint import load_or_init_model, unwrap_base_model
from mapperatorinator.rl.data import load_config


class DifficultyParamsTests(unittest.TestCase):
    def test_predictor_features_bounds_and_roundtrip(self):
        sr = 16000
        t = torch.linspace(0, 4.0, sr * 4)
        wave = 0.5 * torch.sin(2 * np.pi * 440.0 * t) + 0.2 * torch.sin(2 * np.pi * 110.0 * t)
        acoustic = extract_acoustic_summary(wave, sample_rate=sr)
        self.assertEqual(acoustic.shape, (ACOUSTIC_DIM,))
        self.assertTrue(np.all(np.isfinite(acoustic)))

        feats = build_predictor_features(5.8, 210.0, 175.0, acoustic)
        self.assertEqual(feats.shape, (FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(feats)))

        torch.manual_seed(7)
        predictor = DifficultyParamsPredictor()
        predictor.set_normalization(np.zeros(FEATURE_DIM, dtype=np.float32), np.ones(FEATURE_DIM, dtype=np.float32))
        pred = predictor.predict(target_difficulty=6.0, audio=wave, sample_rate=sr, bpm=180.0)
        self.assertEqual(set(pred.keys()), set(PARAM_NAMES))
        for name, val in pred.items():
            lo, hi, _, _, _ = PARAM_SPECS[name]
            self.assertGreaterEqual(val, lo)
            self.assertLessEqual(val, hi)

        with tempfile.TemporaryDirectory() as tmp:
            predictor.save(tmp)
            reloaded = load_diff_params_predictor(tmp)
            self.assertIsNotNone(reloaded)
            pred2 = reloaded.predict(target_difficulty=6.0, audio=wave, sample_rate=sr, bpm=180.0)
            self.assertEqual(pred, pred2)

    def test_diff_cond_zero_init_training_and_ablation(self):
        torch.manual_seed(11)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(
            base, args, names=[], decoder_only=True, device="cpu", use_diff_cond=True
        )
        self.assertTrue(hasattr(model, "diff_cond"))

        hidden = torch.randn(2, 6, base.config.hidden_size)
        dp = pack_diff_params(4.2, 9.4, 8.8, 5.5, 1.85).unsqueeze(0)
        # Zero-init gate leaves hidden bit-identical.
        torch.testing.assert_close(model.diff_cond(hidden, dp), hidden)

        # Verify parameter_groups partitions diff_cond net/norm into proj_params and gate into gate_params.
        lora_p, proj_p, gate_p = parameter_groups(model)
        self.assertGreater(len(lora_p), 0)
        self.assertGreater(len(proj_p), 0)
        self.assertEqual(len(gate_p), 1)

        with torch.no_grad():
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        dec_in = torch.tensor([[1, 3, 4, 5, 6]])
        labels = torch.tensor([[-100, 4, 5, 6, 7]])
        examples = [(dec_in, labels, {"encoder_outputs": encoded, "diff_params": dp})]

        opts, _ = build_sft_optimizers(model, target="all", optim="muon", lr=1e-2, proj_lr=1e-2, gate_lr=5e-2)
        m1 = sft_step(model, opts, examples, 0)
        self.assertIn("diff_cond", m1.gates)
        self.assertNotEqual(m1.gates["diff_cond"], 0.0)
        m2 = sft_step(model, opts, examples, 0)
        self.assertGreater(m2.proj_grad_norm, 0.0)

        # Save & reload diff_cond cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            model.diff_cond.save(tmp)
            self.assertTrue(has_diff_cond(tmp))
            clean_base = tiny_base()
            self.assertTrue(load_diff_cond(clean_base, tmp, trainable=False))
            torch.testing.assert_close(clean_base.diff_cond(hidden, dp), model.diff_cond(hidden, dp))

        # Verify evaluate_ablation runs lora_only and lora+diff_cond cleanly.
        tok = Tokens()
        win = [(torch.tensor([[1, 2]]), {"encoder_outputs": encoded, "diff_params": dp}, [3, 4, 5], [])]
        res = evaluate_ablation(model, win, tok, args.data, samples_per_window=1, seed=0)
        self.assertIn("base", res)
        self.assertIn("lora_only", res)
        self.assertIn("lora+diff_cond", res)

        # Clean unwrap removes diff_cond.
        unwrapped = unwrap_base_model(model)
        self.assertFalse(hasattr(unwrapped, "diff_cond"))


if __name__ == "__main__":
    unittest.main()
