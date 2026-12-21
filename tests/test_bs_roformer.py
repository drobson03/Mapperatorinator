"""Offline CPU unit tests for BS-RoFormer-SW architecture, 6-stem dynamics features, and 3-branch fusion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from mapperatorinator.conditioning.auxiliary import Features, SONG_SOURCES, SOURCES, load_fusion, read_fusion_sources, slice_song_track
from mapperatorinator.conditioning.bs_roformer import (
    BSRoformer,
    SONG_STEM_FEATURE_DIM,
    STEM_FEATURE_DIM,
    STEM_NAMES,
    extract_song_stem_features,
    extract_stem_features,
    gate_vocal_states,
    modulate_topline_states,
    separate_stereo_44k_to_16k,
)
from mapperatorinator.rl.grpo import log_probs
from test_grpo import tiny_base
from mapperatorinator.rl.checkpoint import aux_names, load_or_init_model, save_checkpoint, unwrap_base_model
from mapperatorinator.rl.data import load_config


class TestBSRoformerAndStems(unittest.TestCase):
    def _tiny_config(self):
        return {
            "dim": 16,
            "depth": 1,
            "dim_head": 8,
            "heads": 2,
            "freq_transformer_depth": 1,
            "time_transformer_depth": 1,
            "mask_estimator_depth": 2,
            "mlp_expansion_factor": 2,
            "num_stems": 6,
            "instruments": list(STEM_NAMES),
            "stereo": True,
            "sample_rate": 16000,
            "chunk_size": 1024,
            "num_overlap": 2,
            "stft_n_fft": 64,
            "stft_hop_length": 16,
            "stft_win_length": 64,
            "stft_normalized": False,
            "zero_dc": True,
            "freqs_per_bands": [8, 8, 8, 9],  # sum = 33 = 64//2 + 1
            "rotary_base": 10000.0,
        }

    def test_tiny_bs_roformer_forward_and_overlap_add(self):
        torch.manual_seed(0)
        model = BSRoformer(self._tiny_config()).eval()
        # Single chunk
        audio_short = torch.randn(2, 800)
        out_short = model.separate(audio_short)
        self.assertEqual(tuple(out_short.shape), (6, 2, 800))
        self.assertTrue(out_short.isfinite().all())
        # Multi-chunk overlap-add
        audio_long = torch.randn(2, 2300)
        out_long = model.separate(audio_long, overlap=2)
        self.assertEqual(tuple(out_long.shape), (6, 2, 2300))
        self.assertTrue(out_long.isfinite().all())

    def test_extract_stem_features_preserves_loudness_and_dominance(self):
        sr = 16000
        t = torch.linspace(0, 1.0, sr)
        # Quiet verse vs loud chorus with same spectral shape: unnormalized features must be larger for chorus.
        tone = torch.sin(2 * torch.pi * 440.0 * t)
        quiet_stems = torch.zeros(6, sr)
        quiet_stems[3] = 0.05 * tone  # vocals quiet
        loud_stems = torch.zeros(6, sr)
        loud_stems[3] = 0.50 * tone   # vocals 10x louder

        f_quiet = extract_stem_features(quiet_stems, quiet_stems.sum(dim=0))
        f_loud = extract_stem_features(loud_stems, loud_stems.sum(dim=0))
        self.assertEqual(f_quiet.shape[1], STEM_FEATURE_DIM)
        self.assertEqual(f_loud.shape[1], STEM_FEATURE_DIM)
        self.assertTrue(f_quiet.isfinite().all() and f_loud.isfinite().all())
        self.assertGreater(f_loud.mean().item(), f_quiet.mean().item() * 1.4)
        # Vocal log_rms (stem idx=3, offset 38) and mix log_rms (offset 252) jump sharply with loudness (log scale).
        self.assertGreater(f_loud[:, 3 * 42 + 38].mean().item(), f_quiet[:, 3 * 42 + 38].mean().item() + 0.5)
        self.assertGreater(f_loud[:, 252].mean().item(), f_quiet[:, 252].mean().item() + 0.5)

        # Stem dominance distinguishes sax/other (idx=2) from vocals (idx=3).
        other_stems = torch.zeros(6, sr)
        other_stems[2] = 0.4 * tone
        f_other = extract_stem_features(other_stems, other_stems.sum(dim=0))
        # Per-stem block size = 42 (38 mel + log_rms + flux + share + contrast); share is offset 40.
        other_share_on_other = f_other[:, 2 * 42 + 40].mean().item()
        vocal_share_on_other = f_other[:, 3 * 42 + 40].mean().item()
        self.assertGreater(other_share_on_other, 0.8)
        self.assertLess(vocal_share_on_other, 0.1)

    def test_topline_modulation_and_vocal_gating(self):
        sr = 16000
        t = torch.linspace(0, 1.0, sr)
        tone = torch.sin(2 * torch.pi * 440.0 * t)
        states_768 = torch.randn(100, 768)
        quiet_top = modulate_topline_states(states_768, 0.01 * tone)
        loud_top = modulate_topline_states(states_768, 0.25 * tone)
        self.assertGreater(loud_top.norm().item(), quiet_top.norm().item() * 1.8)

        states_1024 = torch.randn(50, 1024)
        # First half silent (sax solo / instrumental), second half active vocals.
        vocal_wav = torch.cat([torch.zeros(sr // 2), 0.15 * tone[:sr // 2]])
        gated = gate_vocal_states(states_1024, vocal_wav)
        self.assertLess(gated[:15].abs().max().item(), 1e-5)
        self.assertGreater(gated[35:].pow(2).mean().sqrt().item(), 0.8)

    def test_aux_names_and_superset_resume_expansion(self):
        self.assertEqual(aux_names("both"), ["parakeet", "muscriptor"])
        self.assertEqual(aux_names("all"), list(SOURCES))
        self.assertEqual(aux_names("stems"), ["stems"])
        self.assertEqual(aux_names("parakeet,stems"), ["parakeet", "stems"])
        with self.assertRaises(ValueError):
            aux_names("unknown_encoder")

        torch.manual_seed(5)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, names, _ = load_or_init_model(
            base, args, names=["parakeet", "muscriptor"], decoder_only=False, device="cpu", fusion_proj="mlp"
        )
        with torch.no_grad():
            model.audio_fusion.gates["parakeet"].fill_(0.3)
            model.audio_fusion.gates["muscriptor"].fill_(-0.2)

        prefix = torch.tensor([[1, 3]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        with torch.no_grad():
            encoded = base.get_encoder()(**cond, return_dict=True)
        feats_2 = {
            "encoder_outputs": encoded,
            "aux_features": {
                "parakeet": torch.randn(1, 3, 1024),
                "muscriptor": torch.randn(1, 3, 768),
            },
        }
        feats_3 = {
            "encoder_outputs": encoded,
            "aux_features": {
                **feats_2["aux_features"],
                "stems": torch.rand(1, 4, STEM_FEATURE_DIM),
            },
        }
        actions = torch.tensor([5])
        expected_lp = log_probs(model, prefix, feats_2, actions, 0).detach()

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt2"
            save_checkpoint(
                ckpt, model, torch.optim.SGD(model.parameters(), lr=1e-3), args,
                groups=0, updates=0, seed=1, names=names, generator=None, pending_metrics=[],
            )
            clean_base = unwrap_base_model(model)
            # Resume 2-branch checkpoint with --aux parakeet,muscriptor,stems -> attaches zero-init stems!
            expanded, exp_names, _ = load_or_init_model(
                clean_base, args, names=aux_names("parakeet,muscriptor,stems"), decoder_only=False, device="cpu", resume=ckpt
            )
            self.assertEqual(exp_names, ["parakeet", "muscriptor", "stems"])
            self.assertEqual(expanded.audio_fusion.proj_type, "mlp")
            self.assertEqual(expanded.audio_fusion.gates["stems"].item(), 0.0)
            torch.testing.assert_close(log_probs(expanded, prefix, feats_3, actions, 0).detach(), expected_lp)

            # Opening stems gate shifts output proportionally to stems amplitude (no per-frame LayerNorm).
            with torch.no_grad():
                expanded.audio_fusion.gates["stems"].fill_(0.5)
            h = torch.zeros(1, 4, 16)
            r_small = expanded.audio_fusion._residual("stems", h, {"stems": torch.full((1, 4, STEM_FEATURE_DIM), 0.1)})
            r_large = expanded.audio_fusion._residual("stems", h, {"stems": torch.full((1, 4, STEM_FEATURE_DIM), 1.0)})
            self.assertGreater(r_large.norm().item(), r_small.norm().item() * 2.0)

            ckpt3 = Path(tmp) / "ckpt3"
            expanded.audio_fusion.save(ckpt3)
            self.assertEqual(read_fusion_sources(ckpt3), ["parakeet", "muscriptor", "stems"])
            reloaded_base = unwrap_base_model(expanded)
            load_fusion(reloaded_base, ckpt3, trainable=False)
            self.assertEqual(list(reloaded_base.audio_fusion.projections), ["parakeet", "muscriptor", "stems"])

    def test_song_stereo_separation_macro_dynamics_and_caching(self):
        import wave
        from unittest.mock import patch
        import numpy as np

        sr = 16000
        # 6s synthetic song: 3s quiet verse followed by 3s loud chorus.
        t_half = torch.linspace(0, 3.0, 3 * sr)
        tone = torch.sin(2 * torch.pi * 440.0 * t_half)
        stems = torch.zeros(6, 6 * sr)
        stems[3, :3 * sr] = 0.04 * tone
        stems[3, 3 * sr:] = 0.45 * tone
        stems[1, 3 * sr:] = 0.25 * torch.sin(2 * torch.pi * 110.0 * t_half)
        mix = stems.sum(dim=0)

        feats = extract_song_stem_features(stems, mix)
        self.assertEqual(feats.shape[1], SONG_STEM_FEATURE_DIM)
        self.assertTrue(feats.isfinite().all())
        # Macro channels [256:260]: song_rel_rms, song_rms_pct, song_top_pct, energy_slope.
        verse_pct = feats[50:200, 257].mean().item()
        chorus_pct = feats[380:530, 257].mean().item()
        self.assertGreater(chorus_pct, verse_pct + 0.35)
        # Transition around t=3.0s (frame 300) has strongly positive energy slope.
        transition_slope = feats[270:330, 259].mean().item()
        self.assertGreater(transition_slope, 0.15)

        # Tiny BSRoformer stereo separation to 16 kHz.
        tiny_sep = BSRoformer(self._tiny_config()).eval()
        sep16, mix16 = separate_stereo_44k_to_16k(tiny_sep, torch.randn(2, 1600), target_sample_rate=16000)
        self.assertEqual(tuple(sep16.shape), (6, 1600))
        self.assertEqual(tuple(mix16.shape), (1600,))

        # Window slicing handles exact lengths and tail padding cleanly.
        win_verse = slice_song_track(feats, 6000.0, 0.0, 2 * sr)
        win_tail = slice_song_track(feats, 6000.0, 5000.0, 2 * sr)
        self.assertEqual(win_verse.shape, (200, SONG_STEM_FEATURE_DIM))
        self.assertEqual(win_tail.shape, (200, SONG_STEM_FEATURE_DIM))
        self.assertTrue(torch.all(win_tail[110:] == 0.0))

        # Features computes full-song stereo separation ONCE across multiple windows and caches on disk.
        self.assertIn("song_stems", SONG_SOURCES)
        self.assertEqual(aux_names("song_all"), ["song_stems", "song_topline", "song_vocal"])
        with TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "song.wav"
            stereo_int16 = (np.random.default_rng(0).standard_normal((1600, 2)) * 8000).clip(-32767, 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(stereo_int16.tobytes())

            cache_dir = Path(tmp) / "cache"
            calls = {"sep": 0}

            def fake_load_sep(device, **_kw):
                calls["sep"] += 1
                return tiny_sep

            store = Features(["song_stems"], cache_dir)
            frames = torch.randn(2, 800)
            starts = torch.tensor([0.0, 25.0])
            with patch("mapperatorinator.conditioning.auxiliary.load_bs_roformer_sw", side_effect=fake_load_sep):
                out1 = store(frames, audio_paths=[str(wav_path), str(wav_path)], window_starts_ms=starts)
            self.assertEqual(calls["sep"], 1)
            self.assertEqual(out1["song_stems"].shape[0], 2)
            self.assertEqual(out1["song_stems"].shape[2], SONG_STEM_FEATURE_DIM)

            # Cold cache reload needs no model at all.
            cold = Features(["song_stems"], cache_dir, require_cached=True)
            out2 = cold(frames, audio_paths=[str(wav_path), str(wav_path)], window_starts_ms=starts)
            torch.testing.assert_close(out1["song_stems"], out2["song_stems"])


if __name__ == "__main__":
    unittest.main()
