"""Unit tests for Stage 1: Full-Song Beat-Grid Rhythm Conformer (Exact NLL / MDLM)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.placement.model import ensure_triton_libcuda_env
from mapperatorinator.placement.styles import DEFAULT_NEG_TAGS, DEFAULT_POS_TAGS, TAG_DIM, encode_tag_names
from mapperatorinator.rhythm.data import PackedRhythmBatcher, SongFeatureStore
from mapperatorinator.rhythm.grid import (
    TOK_CIRCLE,
    TOK_EMPTY,
    TOK_SLIDER_HEAD,
    TOK_SLIDER_REPEAT,
    TOK_SLIDER_TAIL,
    TOK_SPINNER,
    extract_beat_grid_map,
    grid_to_osu_text,
)
from mapperatorinator.rhythm.loss import RhythmLossWeights, compute_rhythm_loss
from mapperatorinator.rhythm.model import RhythmConformer, RhythmConformerConfig
from mapperatorinator.rhythm.sampler import sample_rhythm_batch


SYNTHETIC_RHYTHM_OSU = """osu file format v14

[General]
AudioFilename: audio.ogg
AudioLeadIn: 0
PreviewTime: 0
Countdown: 0
SampleSet: Normal
StackLeniency: 0.7
Mode: 0

[Metadata]
Title: Rhythm Test
Artist: Tester
Creator: Tester
Version: Insane

[Difficulty]
HPDrainRate:5
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:1.6
SliderTickRate:1

[TimingPoints]
1000,333.333333333333,4,1,0,100,1,0
3000,-80,4,1,0,100,0,1

[HitObjects]
100,100,1000,5,0,0:0:0:0:
200,120,1167,1,0,0:0:0:0:
300,140,1333,2,0,L|460:140,1,160,0|0,0:0|0:0,0:0:0:0:
400,200,1833,1,0,0:0:0:0:
300,260,2000,6,0,L|140:260,2,160,0|0|0,0:0|0:0|0:0,0:0:0:0:
260,200,2833,1,0,0:0:0:0:
220,160,3000,1,0,0:0:0:0:
180,140,3167,1,0,0:0:0:0:
256,192,3500,12,0,4500,0:0:0:0:
200,200,4833,5,0,0:0:0:0:
"""


class RhythmConformerTests(unittest.TestCase):
    def test_grid_extract_and_fsm_roundtrip_valid_rosu(self):
        with tempfile.TemporaryDirectory() as tmp:
            osu_path = Path(tmp) / "rhythm.osu"
            osu_path.write_text(SYNTHETIC_RHYTHM_OSU, encoding="utf-8")

            gm = extract_beat_grid_map(osu_path, target_sr=5.0, aim_sr=2.5, speed_sr=2.4)
            self.assertIsNotNone(gm)
            assert gm is not None
            self.assertGreater(gm.n_slots, 100)
            self.assertEqual(int((gm.tokens == TOK_CIRCLE).sum()), 7)
            self.assertEqual(int((gm.tokens == TOK_SLIDER_HEAD).sum()), 2)
            self.assertEqual(int((gm.tokens == TOK_SLIDER_TAIL).sum()), 2)
            self.assertGreaterEqual(int((gm.tokens == TOK_SLIDER_REPEAT).sum()), 1)
            self.assertGreater(int((gm.tokens == TOK_SPINNER).sum()), 0)

            osu_out, n_objs = grid_to_osu_text(
                gm.tokens,
                gm.new_combo,
                gm.sv_log,
                gm.slot_time_ms,
                gm.beat_pos,
                gm.redlines,
                slider_multiplier=gm.slider_multiplier,
            )
            self.assertEqual(n_objs, 10)
            m = compute_beatmap_metrics(content=osu_out, lazer=True, compute_speeds=False, include_strains=False)
            self.assertIsNotNone(m)
            assert m is not None
            self.assertEqual(m.n_objects, 10)
            self.assertGreater(m.stars, 0.0)

    def test_conformer_packed_equivalence_nll_loss_and_sampling(self):
        ensure_triton_libcuda_env()
        with tempfile.TemporaryDirectory() as tmp:
            osu_path = Path(tmp) / "rhythm.osu"
            osu_path.write_text(SYNTHETIC_RHYTHM_OSU, encoding="utf-8")
            gm = extract_beat_grid_map(osu_path, target_sr=5.0)
            assert gm is not None

            rec = {
                "slot_time_ms": gm.slot_time_ms,
                "beat_pos": gm.beat_pos,
                "subdiv": gm.subdiv,
                "grid_cond": gm.grid_cond.astype(np.float16),
                "tokens": gm.tokens,
                "new_combo": gm.new_combo,
                "sv_log": gm.sv_log.astype(np.float16),
                "redlines": gm.redlines,
                "global_cond": gm.global_cond,
                "circle_size": gm.circle_size,
                "approach_rate": gm.approach_rate,
                "overall_difficulty": gm.overall_difficulty,
                "hp_drain_rate": gm.hp_drain_rate,
                "slider_multiplier": gm.slider_multiplier,
                "target_sr": gm.target_sr,
                "aim_sr": gm.aim_sr,
                "speed_sr": gm.speed_sr,
                "beatmap_id": 1,
                "beatmap_set_id": 1,
                "mapper_id": 5,
                "tag_vec": encode_tag_names(DEFAULT_POS_TAGS).astype(np.float16),
                "audio_digest": "",
                "audio_path": "",
                "beatmap_path": str(osu_path),
            }

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            store = SongFeatureStore(None, use_stems=False, use_topline=False)
            packer = PackedRhythmBatcher(
                [rec, rec], store, pack_tokens=512, max_slots=512, max_docs_per_pack=8, augment=False, device=device
            )
            pbatch = next(packer.iter_batches(seed=0, use_flex_mask=(device.type == "cuda")))

            cfg = RhythmConformerConfig(
                d_model=64, n_layers=2, n_heads=4, conv_kernel=15,
                stems_dim=0, topline_dim=0, mapper_vocab_size=32, tag_dim=TAG_DIM, dropout=0.0,
            )
            torch.manual_seed(0)
            model = RhythmConformer(cfg).to(device).eval()

            # Check packed flex_attention + conv-gap matches unpacked single-song SDPA identically
            n0 = gm.n_slots
            p_docs = torch.full((pbatch["global_cond"].shape[0],), 0.5, device=device)
            with torch.no_grad():
                rl_p, nc_p, sv_p = model(
                    pbatch["tokens"], p_docs, pbatch["subdiv"], pbatch["grid_cond"], pbatch["beat_pos"],
                    pbatch["global_cond"], mask=pbatch["mask"], mapper_id=pbatch["mapper_id"],
                    tag_vec=pbatch["tag_vec"], doc_id=pbatch["doc_id"], pos_idx=pbatch["pos_idx"],
                    block_mask=pbatch.get("block_mask"),
                )
                rl_u, nc_u, sv_u = model(
                    pbatch["tokens"][:, :n0], p_docs[:1], pbatch["subdiv"][:, :n0], pbatch["grid_cond"][:, :n0],
                    pbatch["beat_pos"][:, :n0], pbatch["global_cond"][:1], mask=pbatch["mask"][:, :n0],
                    mapper_id=pbatch["mapper_id"][:1], tag_vec=pbatch["tag_vec"][:1],
                )
            self.assertTrue(torch.isfinite(rl_p).all())
            max_diff = (rl_p[:, :n0] - rl_u).abs().max().item()
            self.assertLess(max_diff, 1e-3, f"Packed Conformer vs unpacked mismatch: {max_diff}")

            # Check exact NLL loss + backward gradients
            model.train()
            loss, metrics = compute_rhythm_loss(model, pbatch, RhythmLossWeights())
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(metrics["nll"], 0.0)
            loss.backward()
            gnorm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            self.assertGreater(gnorm, 0.0)

            # Check cosine masked diffusion sampling + FSM export
            toks_s, nc_s, sv_s = sample_rhythm_batch(
                model,
                gm.beat_pos,
                gm.subdiv,
                gm.grid_cond,
                gm.global_cond,
                num_candidates=2,
                num_steps=4,
                cfg_scale=1.5,
                pos_tags=DEFAULT_POS_TAGS,
                neg_tags=DEFAULT_NEG_TAGS,
                device=device,
                seed=7,
                use_bf16=(device.type == "cuda"),
            )
            self.assertEqual(toks_s.shape, (2, gm.n_slots))
            self.assertTrue(np.all((toks_s >= 0) & (toks_s < 7)))
            osu_gen, _n_obj = grid_to_osu_text(
                toks_s[0], nc_s[0], sv_s[0], gm.slot_time_ms, gm.beat_pos, gm.redlines
            )
            self.assertIn("[HitObjects]", osu_gen)

    def test_stereo_hpss_spec_and_zero_init_transfer(self):
        from mapperatorinator.rhythm.audio_spec import (
            AUDIO_SPEC_DIM,
            SPEC_SAMPLE_RATE,
            compute_stereo_hpss_spec,
            dequantize_spec_int8,
            sample_spec_3tap_int8,
        )

        # Synthetic 2-second stereo audio (harmonic sine in L+R + panned transient click in R)
        n_samp = SPEC_SAMPLE_RATE * 2
        t = np.arange(n_samp, dtype=np.float32) / float(SPEC_SAMPLE_RATE)
        left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        right = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        right[11025 : 11025 + 64] += 0.9  # transient click on right channel
        stereo = np.stack([left, right], axis=0)

        spec_i8 = compute_stereo_hpss_spec(stereo, quantize_int8=True)
        self.assertEqual(spec_i8.dtype, torch.int8)
        self.assertEqual(spec_i8.shape[1], AUDIO_SPEC_DIM)
        self.assertGreater(spec_i8.shape[0], 180)
        self.assertGreater(int(spec_i8.abs().sum().item()), 0)

        slot_times = np.linspace(0.0, 1900.0, 48, dtype=np.float32)
        sampled = sample_spec_3tap_int8(spec_i8, 2000.0, slot_times)
        self.assertEqual(sampled.shape, (48, AUDIO_SPEC_DIM))
        self.assertEqual(sampled.dtype, np.int8)

        # Verify spec-only pretrained model transfers with exact step-0 parity when stems+topline adapters are added
        torch.manual_seed(0)
        cfg_pre = RhythmConformerConfig(
            d_model=64, n_layers=2, n_heads=4, conv_kernel=7,
            spec_dim=AUDIO_SPEC_DIM, stems_dim=0, topline_dim=0,
        )
        m_pre = RhythmConformer(cfg_pre).eval()

        cfg_ft = RhythmConformerConfig(
            d_model=64, n_layers=2, n_heads=4, conv_kernel=7,
            spec_dim=AUDIO_SPEC_DIM, stems_dim=32, topline_dim=48,
        )
        m_ft = RhythmConformer(cfg_ft).eval()
        missing, unexpected = m_ft.load_state_dict(m_pre.state_dict(), strict=False)
        self.assertEqual(len(unexpected), 0)
        self.assertGreater(len(missing), 0)

        toks = torch.zeros((1, 48), dtype=torch.long)
        p_vec = torch.tensor([0.5])
        sub = torch.arange(48, dtype=torch.long).unsqueeze(0) % 12
        gcg = torch.zeros((1, 48, 13))
        bp = torch.linspace(0.0, 4.0, 48).unsqueeze(0)
        g_cond = torch.zeros((1, 9))
        sp_f = dequantize_spec_int8(torch.from_numpy(sampled), dtype=torch.float32).unsqueeze(0)
        fake_stems = torch.randn(1, 48, 32)
        fake_top = torch.randn(1, 48, 48)

        with torch.no_grad():
            rl_pre, nc_pre, sv_pre = m_pre(toks, p_vec, sub, gcg, bp, g_cond, audio_spec=sp_f)
            rl_ft, nc_ft, sv_ft = m_ft(
                toks, p_vec, sub, gcg, bp, g_cond,
                audio_spec=sp_f, audio_stems=fake_stems, audio_topline=fake_top,
            )
        self.assertLess((rl_pre - rl_ft).abs().max().item(), 1e-5)
        self.assertLess((nc_pre - nc_ft).abs().max().item(), 1e-5)
        self.assertLess((sv_pre - sv_ft).abs().max().item(), 1e-5)

    def test_canonical_12_snap_union_represents_exact_1_8_and_1_3(self):
        from mapperatorinator.rhythm.grid import build_beat_grid_from_redlines

        # 115 BPM: 1 beat = 521.73913 ms -> 1/8 = 65.217 ms, 1/3 = 173.913 ms
        mpb = 60000.0 / 115.0
        reds = [(0.0, mpb, 4)]
        slot_t, _bp, sub, _gc = build_beat_grid_from_redlines(reds, 0.0, mpb * 4.0)

        # Verify every 1/8 beat (0..7/8) AND every 1/3 beat (1/3, 2/3) exists with < 0.2 ms error
        for frac in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 6.0, 5.0 / 6.0):
            target_t = frac * mpb
            err = float(np.min(np.abs(slot_t - target_t)))
            self.assertLess(err, 0.2, f"Missing exact snap {frac:.4f} (min err={err:.2f}ms)")


if __name__ == "__main__":
    unittest.main()
