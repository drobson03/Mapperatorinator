"""Offline CPU tests for rosu_pp_py SR/PP metrics, indexer enrichment, and SFT-anchored GRPO."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import torch

from mapperatorinator.dataset.lazer import enrich_metadata_parquet
from mapperatorinator.rl.grpo import (
    Hit,
    RefPolicySnapshot,
    build_optimizer,
    log_probs,
    reward_breakdown,
    update,
)
from mapperatorinator.beatmap.metrics import SPEED_RATIOS, compute_beatmap_metrics, compute_window_metrics, format_beatmap_metrics, hits_to_osu_content, sr_pp_reward
from test_grpo import tiny_base
from mapperatorinator.rl.checkpoint import load_or_init_model
from mapperatorinator.rl.data import load_config


class TestRosuMetricsAndAnchor(unittest.TestCase):
    def _easy_hits(self):
        return [Hit(1000 + i * 400, 128 + (i % 4) * 60, 192, "circle") for i in range(24)]

    def _jump_hits(self):
        return [
            Hit(1000 + i * 167, 80 if i % 2 == 0 else 432, 80 if (i // 2) % 2 == 0 else 304, "circle")
            for i in range(48)
        ]

    def test_window_metrics_and_speed_curves(self):
        easy = self._easy_hits()
        jumps = self._jump_hits()
        easy_m = compute_window_metrics(easy)
        jump_m = compute_window_metrics(jumps)
        self.assertIsNotNone(easy_m)
        self.assertIsNotNone(jump_m)
        self.assertGreater(jump_m.stars, easy_m.stars + 2.0)
        self.assertGreater(jump_m.pp, easy_m.pp * 3.0)
        self.assertGreater(jump_m.max_aim_strain, easy_m.max_aim_strain)

        content = hits_to_osu_content(jumps, cs=4.2, ar=9.4, od=8.5, hp=5.5, sv=1.7)
        full_m = compute_beatmap_metrics(content=content, lazer=True, compute_speeds=True)
        self.assertIsNotNone(full_m)
        self.assertEqual(len(full_m.star_ratings), len(SPEED_RATIOS))
        self.assertEqual(len(full_m.pp_ratings), len(SPEED_RATIOS))
        # Star rating & SS PP should increase monotonically across 0.5x -> 1.0x -> 1.5x -> 2.0x.
        self.assertLess(full_m.star_ratings[0], full_m.star_ratings[2])
        self.assertLess(full_m.star_ratings[2], full_m.star_ratings[4])
        self.assertLess(full_m.star_ratings[4], full_m.star_ratings[6])
        self.assertLess(full_m.pp_ratings[0], full_m.pp_ratings[2])
        self.assertLess(full_m.pp_ratings[2], full_m.pp_ratings[4])

        summary = format_beatmap_metrics(full_m, target_sr=5.5)
        self.assertIn("rosu-pp (lazer):", summary)
        self.assertIn("read ", summary)
        self.assertIn("SS ", summary)
        self.assertIn("target 5.50", summary)

    def test_rosu_2026_q2_reading_and_mods(self):
        import rosu_pp_py as rosu

        content = hits_to_osu_content(self._jump_hits(), cs=4.2, ar=9.0, od=8.5, hp=5.5, sv=1.7)
        bm = rosu.Beatmap(content=content)
        nm = rosu.Difficulty().calculate(bm)
        hd = rosu.Difficulty(mods="HD").calculate(bm)
        pa_nm = rosu.Performance().calculate(nm)
        pa_hd = rosu.Performance(mods="HD").calculate(hd)
        self.assertIsNotNone(nm.reading)
        self.assertIsNotNone(nm.reading_difficult_note_count)
        self.assertIsNotNone(pa_nm.pp_reading)
        self.assertGreater(hd.reading, nm.reading)
        self.assertGreater(hd.stars, nm.stars)
        self.assertGreater(pa_hd.pp_reading, pa_nm.pp_reading)

    def test_hits_to_osu_content_serializes_sliders(self):
        import rosu_pp_py as rosu

        slider_notes = [
            Hit(
                1000 + i * 350,
                100 if i % 2 == 0 else 360,
                140,
                "slider_head",
                end_ms=1000 + i * 350 + 200,
                end_x=320 if i % 2 == 0 else 140,
                end_y=240,
                slides=1,
                curve=((100.0 if i % 2 == 0 else 360.0, 140.0), (320.0 if i % 2 == 0 else 140.0, 240.0)),
                curve_type="L",
            )
            for i in range(12)
        ]
        content = hits_to_osu_content(slider_notes, cs=4.0, ar=9.2, od=8.5, hp=5.0, sv=1.6)
        bm = rosu.Beatmap(content=content)
        da = rosu.Difficulty().calculate(bm)
        self.assertEqual(da.n_sliders, 12)
        self.assertEqual(da.n_circles, 0)
        self.assertGreater(da.stars, 1.0)
        self.assertGreater(da.max_combo, 12)

    def test_sr_pp_reward_and_breakdown(self):
        easy = self._easy_hits()
        jumps = self._jump_hits()
        easy_m = compute_window_metrics(easy)
        jump_m = compute_window_metrics(jumps)

        exact = sr_pp_reward(easy_m, easy_m, target_sr=easy_m.stars)
        self.assertAlmostEqual(exact["sr_score"], 1.0, places=6)
        self.assertAlmostEqual(exact["pp_score"], 1.0, places=6)
        self.assertAlmostEqual(exact["sr_err"], 0.0, places=6)

        mismatch = sr_pp_reward(jump_m, easy_m, target_sr=easy_m.stars)
        self.assertLess(mismatch["sr_score"], 0.2)
        self.assertLess(mismatch["pp_score"], 0.6)
        self.assertGreater(mismatch["sr_err"], 2.0)

        # Undershooting a harder reference/target SR is also sharply penalized.
        undershoot = sr_pp_reward(easy_m, jump_m, target_sr=jump_m.stars)
        self.assertLess(undershoot["sr_score"], 0.1)
        self.assertLess(undershoot["sr_err"], -2.0)

        # reward_breakdown stays 1.0 for identical hit sequence and drops sharply on SR mismatch.
        exact_bd = reward_breakdown(easy, 0, easy, target_sr=easy_m.stars)
        self.assertAlmostEqual(exact_bd["total"], 1.0, places=6)
        self.assertAlmostEqual(exact_bd["sr"], 1.0, places=6)
        self.assertAlmostEqual(exact_bd["pp"], 1.0, places=6)

        bad_bd = reward_breakdown(jumps, 0, easy, target_sr=easy_m.stars)
        self.assertLess(bad_bd["sr"], 0.2)
        self.assertLess(bad_bd["total"], 0.5)

    def test_sft_anchored_kl_snapshot(self):
        torch.manual_seed(123)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(
            base, args, names=["parakeet"], decoder_only=False, device="cpu"
        )
        # Simulate an SFT-trained checkpoint far from stock V32.
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.25)
            model.audio_fusion.gates["parakeet"].fill_(0.5)

        prefix = torch.tensor([[1, 3]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        with torch.no_grad():
            encoded = base.get_encoder()(**cond, return_dict=True)
        features = {
            "encoder_outputs": encoded,
            "aux_features": {"parakeet": torch.randn(1, 3, 1024)},
        }
        group = [torch.tensor([5]), torch.tensor([6])]
        sft_lp = log_probs(model, prefix, features, group[0], 0).detach()

        snapshot = RefPolicySnapshot(model)
        # Mutate live weights slightly, confirm active() reproduces exact SFT log-probs and restores live weights.
        with torch.no_grad():
            model.audio_fusion.gates["parakeet"].fill_(0.9)
        shifted_lp = log_probs(model, prefix, features, group[0], 0).detach()
        with snapshot.active():
            restored_sft_lp = log_probs(model, prefix, features, group[0], 0).detach()
        torch.testing.assert_close(restored_sft_lp, sft_lp)
        torch.testing.assert_close(log_probs(model, prefix, features, group[0], 0).detach(), shifted_lp)

        # Reset back to SFT state and compare KL on first GRPO update: sft anchor ~0 vs base anchor >> 0.
        with snapshot.active():
            sft_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(sft_state)
        opt_sft = build_optimizer(model, lr=1e-4, proj_lr=1e-4, gate_lr=1e-4)
        m_sft = update(model, opt_sft, prefix, features, group, [1.0, 0.0], 0, 0.04, 1, ref_snapshot=snapshot)

        model.load_state_dict(sft_state)
        opt_base = build_optimizer(model, lr=1e-4, proj_lr=1e-4, gate_lr=1e-4)
        m_base = update(model, opt_base, prefix, features, group, [1.0, 0.0], 0, 0.04, 1, ref_snapshot=None)

        self.assertTrue(m_sft.updated and m_base.updated)
        self.assertLess(m_sft.kl, 1e-4)
        self.assertGreater(m_base.kl, m_sft.kl + 1e-2)

    def test_enrich_metadata_parquet(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_osu = root / "real.osu"
            dummy_osu = root / "dummy.osu"
            real_osu.write_text(hits_to_osu_content(self._jump_hits()))
            dummy_osu.write_text("fixture")
            pd.DataFrame([
                dict(
                    BeatmapSetId=1, Id=10, BeatmapSetFolder="", BeatmapFile=str(real_osu),
                    AudioFile="a.mp3", ModeInt=0, Ranked=1, UserId=1,
                    SubmittedDate=pd.Timestamp("2024-01-01"), DifficultyRating=1.0, StarRating=[1.0] * 7,
                ),
                dict(
                    BeatmapSetId=2, Id=11, BeatmapSetFolder="", BeatmapFile=str(dummy_osu),
                    AudioFile="b.mp3", ModeInt=0, Ranked=1, UserId=2,
                    SubmittedDate=pd.Timestamp("2024-01-01"), DifficultyRating=4.2, StarRating=[4.2] * 7,
                ),
            ]).to_parquet(root / "metadata.parquet")

            total, updated = enrich_metadata_parquet(root)
            self.assertEqual((total, updated), (2, 1))
            df = pd.read_parquet(root / "metadata.parquet")
            # Real beatmap got exact rosu-pp SR & 7-speed curve & positive SS PP.
            r0 = df.iloc[0]
            self.assertGreater(r0["DifficultyRating"], 4.0)
            self.assertEqual(r0["RealmDifficultyRating"], 1.0)
            self.assertGreater(r0["PP"], 50.0)
            self.assertEqual(len(r0["StarRating"]), 7)
            self.assertLess(r0["StarRating"][0], r0["StarRating"][4])
            # Fixture beatmap preserved its Realm SR cleanly.
            r1 = df.iloc[1]
            self.assertAlmostEqual(r1["DifficultyRating"], 4.2, places=5)
            self.assertAlmostEqual(r1["PP"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
