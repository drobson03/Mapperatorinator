"""Comprehensive unit & round-trip tests for Gen-3 (Beat-Grid + Polar-Flow Transformer)."""
from __future__ import annotations

import math
import unittest

import numpy as np
from slider import Beatmap
import torch

from mappu.gen3.data import (
    Gen3Dataset,
    _apply_dihedral_augment,
    _seq_to_compact_dict,
    collate_gen3_batch,
)
from mappu.gen3.model import Gen3Config, Gen3Model, compute_gen3_loss
from mappu.gen3.sampler import sample_gen3_candidates, select_best_gen3_candidate
from mappu.gen3.schema import (
    ANGLE_BIN_CENTERS,
    ANGLE_VOCAB,
    C_PERP_VOCAB,
    DIST_BIN_CENTERS,
    PLAYFIELD_H,
    PLAYFIELD_W,
    SLIDER_EXIT_VOCAB,
    compute_valid_polar_masks,
    compute_valid_slider_exit_mask,
    decode_gen3_to_osu,
    decode_slider_local_curve,
    dequantize_angle,
    dequantize_dist,
    encode_beatmap_to_gen3,
    encode_cursor_state,
    encode_slider_local_curve,
    quantize_angle,
    quantize_dist,
    sequence_to_events,
    wrap_angle,
)
from mappu.rhythm.grid import SLOTS_PER_BEAT


def _make_synthetic_osu() -> str:
    """Valid osu! v14 beatmap exercising jumps, exact stacks, streams, linear/curved/repeat sliders, break, spinner."""
    lines = [
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: audio.mp3",
        "Mode: 0",
        "",
        "[Metadata]",
        "Title:SyntheticTest",
        "Artist:UnitTest",
        "Creator:Test",
        "Version:Insane",
        "",
        "[Difficulty]",
        "HPDrainRate:5",
        "CircleSize:4",
        "OverallDifficulty:8",
        "ApproachRate:9",
        "SliderMultiplier:1.6",
        "SliderTickRate:1",
        "",
        "[Events]",
        "",
        "[TimingPoints]",
        "0,375,4,2,0,70,1,0",
        "",
        "[HitObjects]",
        # 1/2 jumps (187.5 ms = 6 slots) + exact stack + 1/4 stream (93.75 ms = 3 slots)
        "120,120,0,5,0,0:0:0:0:",
        "260,120,188,1,0,0:0:0:0:",
        "260,120,375,1,0,0:0:0:0:",  # exact stack!
        "380,220,563,1,0,0:0:0:0:",
        # Linear slider (1/2 beat = 80 px at SM 1.6)
        "340,260,750,6,0,L|260:260,1,80",
        # Curved slider with 2 repeats (returns to head!)
        "200,260,1125,2,0,B|150:210|150:150|200:110,2,160",
        # 1/4 stream of 5 circles
        "240,140,2063,5,0,0:0:0:0:",
        "272,155,2156,1,0,0:0:0:0:",
        "302,175,2250,1,0,0:0:0:0:",
        "326,202,2344,1,0,0:0:0:0:",
        "340,234,2438,1,0,0:0:0:0:",
        # Long break (> 8 beats = > 3000 ms -> tests SKIP_48 tokens!)
        "180,200,6750,5,0,0:0:0:0:",
        "320,200,6938,1,0,0:0:0:0:",
        # Spinner at end
        "256,192,7500,12,0,9000,0:0:0:0:",
    ]
    return "\n".join(lines) + "\n"


class TestGen3(unittest.TestCase):
    def test_polar_quantizers_precision_and_exact_stack(self):
        # Exact stack -> bin 0
        b0, r0 = quantize_dist(0.0)
        self.assertEqual(b0, 0)
        self.assertEqual(dequantize_dist(b0, r0), 0.0)
        self.assertEqual(quantize_dist(1.5)[0], 0)

        # Sub-pixel precision across full playfield distances
        for d in [8.0, 28.5, 42.3, 115.7, 210.2, 340.9, 445.0]:
            b, r = quantize_dist(d)
            rec = dequantize_dist(b, r)
            self.assertLess(abs(rec - d), 1.5, f"dist {d} -> {rec}")

        # Sub-degree precision across [-pi, pi)
        for deg in [-179.0, -135.4, -45.2, 0.0, 12.7, 90.0, 174.8]:
            rad = math.radians(deg)
            b, r = quantize_angle(rad)
            rec = dequantize_angle(b, r)
            err = abs(wrap_angle(rec - rad))
            self.assertLess(math.degrees(err), 0.3, f"deg {deg} -> {math.degrees(rec)}")

    def test_dihedral_symmetry_is_involution(self):
        rng = np.random.default_rng(7)
        cs = np.stack([encode_cursor_state(120.0, 290.0, 0.7, 1, False, 80.0) for _ in range(5)], axis=0)
        ang = rng.integers(0, ANGLE_VOCAB, size=5)
        ares = rng.uniform(-0.5, 0.5, size=5).astype(np.float32)
        exa = rng.integers(0, SLIDER_EXIT_VOCAB, size=5)
        c1p = rng.integers(0, C_PERP_VOCAB, size=5)
        c2p = rng.integers(0, C_PERP_VOCAB, size=5)

        for fh, fv in [(True, False), (False, True), (True, True)]:
            t1 = _apply_dihedral_augment(cs, ang, ares, exa, c1p, c2p, flip_h=fh, flip_v=fv)
            t2 = _apply_dihedral_augment(*t1, flip_h=fh, flip_v=fv)
            np.testing.assert_allclose(t2[0], cs, atol=1e-5)
            np.testing.assert_array_equal(t2[1], ang)
            np.testing.assert_allclose(t2[2], ares, atol=1e-5)
            np.testing.assert_array_equal(t2[3], exa)
            np.testing.assert_array_equal(t2[4], c1p)
            np.testing.assert_array_equal(t2[5], c2p)

    def test_boundary_and_physics_masks_guarantee_safety(self):
        # Corner cursor + fast slider-tail gap (80 ms)
        for ex, ey in [(24.0, 24.0), (488.0, 360.0), (256.0, 192.0)]:
            vd, vp = compute_valid_polar_masks(
                ex, ey, theta=0.4, dt_tail_ms=80.0, prev_was_slider=True, margin=24.0, apply_physics=True
            )
            self.assertTrue(vd.any())
            di, ai = np.where(vp)
            for d_idx, a_idx in zip(di, ai):
                dist = float(DIST_BIN_CENTERS[d_idx])
                ang = 0.4 + float(ANGLE_BIN_CENTERS[a_idx])
                hx = ex + dist * math.cos(ang)
                hy = ey + dist * math.sin(ang)
                self.assertGreaterEqual(hx, 23.9)
                self.assertLessEqual(hx, PLAYFIELD_W - 23.9)
                self.assertGreaterEqual(hy, 23.9)
                self.assertLessEqual(hy, PLAYFIELD_H - 23.9)
                self.assertLessEqual(dist, 155.1)
                if dist >= 28.0:
                    self.assertLess(abs(math.degrees(float(ANGLE_BIN_CENTERS[a_idx]))), 145.1)

        # Slider exit mask keeps endpoints in bounds
        ex_m = compute_valid_slider_exit_mask(30.0, 30.0, 0.0, 180.0, margin=12.0)
        self.assertTrue(ex_m.any())

    def test_beatmap_round_trip_codec(self):
        bm = Beatmap.parse(_make_synthetic_osu())
        seq = encode_beatmap_to_gen3(bm, target_sr=5.0, aim_sr=2.6, speed_sr=2.4)
        self.assertIsNotNone(seq)
        assert seq is not None

        # Verify exact stack was captured as dist_tok == 0
        self.assertTrue((seq.dist_tok[seq.is_placed] == 0).any())
        # Verify SKIP_48 was emitted for the 4.3s break
        self.assertTrue((seq.delta_tok == 96).any())

        events = sequence_to_events(seq)
        orig_objs = list(bm.hit_objects(stacking=False))
        self.assertEqual(len(events), len(orig_objs))

        # Verify 2D head reconstruction precision (< 3 px median error!)
        errs = []
        for ev, obj in zip(events, orig_objs):
            errs.append(math.hypot(ev["x"] - float(obj.position.x), ev["y"] - float(obj.position.y)))
        self.assertLess(float(np.median(errs)), 3.0)

        # Export back to .osu and re-parse with slider
        osu_out = decode_gen3_to_osu(
            slot_time_ms=seq.slot_time_ms,
            beat_pos=seq.beat_pos,
            redlines=seq.redlines,
            events=events,
            slider_multiplier=seq.slider_multiplier,
        )
        bm2 = Beatmap.parse(osu_out)
        self.assertEqual(len(list(bm2.hit_objects(stacking=False))), len(orig_objs))

    def test_model_forward_backward_and_kv_cache_equivalence(self):
        torch.manual_seed(0)
        bm = Beatmap.parse(_make_synthetic_osu())
        seq = encode_beatmap_to_gen3(bm, target_sr=5.0, aim_sr=2.6, speed_sr=2.4)
        assert seq is not None
        rec = _seq_to_compact_dict(seq)
        ds = Gen3Dataset([rec, rec], max_slots=512, max_steps=64, augment=False)
        batch = collate_gen3_batch([ds[0], ds[1]])

        cfg = Gen3Config(
            d_model=64,
            n_heads=4,
            enc_fine_layers=2,
            enc_coarse_layers=2,
            enc_window=24,
            enc_conv_kernel=5,
            dec_layers=2,
            dec_mlp_ratio=2.0,
            d_inner=64,
            inner_layers=2,
            inner_heads=4,
            dropout=0.0,
        )
        model = Gen3Model(cfg)

        # 1. Forward + loss + backward
        model.train()
        preds = model(batch, cond_drop_prob=0.1, style_drop_prob=0.1)
        loss, stats = compute_gen3_loss(preds, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

        # 2. Exact KV-cache numerical equivalence vs parallel forward!
        model.eval()
        with torch.no_grad():
            b1 = collate_gen3_batch([ds[0]])
            L = b1["delta_tok"].shape[1]
            # Parallel pass
            p_full = model(b1)

            # Step-by-step KV-cached pass
            enc_cache = model.encode_song(b1["spec"], b1["grid_cond"], b1["beat_pos"], b1["slot_mask"])
            cond = model.build_cond(b1["global_cond"], b1["mapper_id"], b1["tag_vec"])
            kv_caches = [{} for _ in range(cfg.dec_layers)]
            all_obj_emb = model.embed_object_summary(
                b1["delta_tok"], b1["type_nc"], b1["span_tok"], b1["repeat_tok"],
                b1["sv_tok"], b1["dist_tok"], b1["angle_tok"], b1["exit_ang_tok"],
                b1["chord_ratio_tok"], b1["c1_perp_tok"], b1["c2_perp_tok"],
            )
            delta_logits_kv = []
            for i in range(L):
                prev_emb = model.bos_obj_emb[:, 0, :] if i == 0 else all_obj_emb[:, i - 1, :]
                z_i = model.decode_step(
                    step_idx=i,
                    prev_obj_emb=prev_emb,
                    cursor_state=b1["cursor_state"][:, i],
                    prev_end_slot=b1["prev_end_slot"][:, i],
                    step_beat_pos=b1["step_beat_pos"][:, i],
                    cond=cond,
                    enc_cache=enc_cache,
                    kv_caches=kv_caches,
                )
                s0 = model.micro_head.z_proj(z_i).unsqueeze(1)
                h0 = model.micro_head.run_prefix(s0)[:, -1]
                delta_logits_kv.append(model.micro_head.head_delta(h0))

            delta_kv = torch.stack(delta_logits_kv, dim=1)
            max_diff = float((delta_kv - p_full["delta"]).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"KV cache mismatch: {max_diff}")

    def test_end_to_end_sampler_produces_valid_inbounds_osu(self):
        torch.manual_seed(1)
        bm = Beatmap.parse(_make_synthetic_osu())
        seq = encode_beatmap_to_gen3(bm, target_sr=5.0, aim_sr=2.6, speed_sr=2.4)
        assert seq is not None
        cfg = Gen3Config(
            d_model=64,
            n_heads=4,
            enc_fine_layers=2,
            enc_coarse_layers=2,
            enc_window=24,
            enc_conv_kernel=5,
            dec_layers=2,
            dec_mlp_ratio=2.0,
            d_inner=64,
            inner_layers=2,
            inner_heads=4,
            dropout=0.0,
        )
        model = Gen3Model(cfg).eval()
        spec = np.zeros((seq.n_slots, cfg.spec_dim), dtype=np.float32)

        cands = sample_gen3_candidates(
            model,
            spec=spec,
            grid_cond=seq.grid_cond,
            beat_pos=seq.beat_pos,
            slot_time_ms=seq.slot_time_ms,
            global_cond=seq.global_cond,
            slider_multiplier=seq.slider_multiplier,
            num_candidates=2,
            temperature=0.9,
            top_p=0.95,
            cfg_scale=1.25,
            apply_physics=True,
            max_steps=80,
            seed=42,
            device="cpu",
        )
        self.assertEqual(len(cands), 2)
        for evs in cands:
            for ev in evs:
                self.assertGreaterEqual(ev["x"], 8.0)
                self.assertLessEqual(ev["x"], PLAYFIELD_W - 8.0)
                self.assertGreaterEqual(ev["y"], 8.0)
                self.assertLessEqual(ev["y"], PLAYFIELD_H - 8.0)

        best_osu, _, _ = select_best_gen3_candidate(
            cands,
            slot_time_ms=seq.slot_time_ms,
            beat_pos=seq.beat_pos,
            redlines=seq.redlines,
            target_sr=5.0,
            osu_kwargs={"slider_multiplier": seq.slider_multiplier},
        )
        parsed = Beatmap.parse(best_osu)
        self.assertIsNotNone(parsed)

    def test_redline_resets_sv_and_prevents_slider_overlap(self):
        """Crossing an uninherited redline must re-emit inherited SV so sliders never elongate and overlap."""
        from mappu.gen3.schema import OBJ_CIRCLE, OBJ_SLIDER

        redlines = [(100.0, 363.6363636364, 4), (5000.0, 521.7391304348, 4)]
        slot_time = np.linspace(100.0, 10000.0, 200, dtype=np.float32)
        beat_pos = np.linspace(0.0, 20.0, 200, dtype=np.float32)
        u_lin = np.array([[0.33, 0.0], [0.66, 0.0], [1.0, 0.0]], dtype=np.float32)
        # Slider before redline uses 2.1x SV; slider AT/AFTER redline ALSO uses 2.1x SV.
        # At 115 BPM (mpb=521.74), SM=1.75, SV=2.1: 0.5 beat = 260.87 ms -> pl = 0.5 * 100 * 1.75 * 2.1 = 183.75 px.
        # Without re-emitting 2.1x after the redline at 5000 ms, osu! runs it at 1.0x -> 548 ms -> crashes into 5261 ms circle!
        events = [
            {"obj_type": OBJ_SLIDER, "new_combo": True, "time_ms": 1000.0, "end_time_ms": 1182.0,
             "x": 160.0, "y": 192.0, "pixel_length": 183.75, "repeats": 1, "sv_mult": 2.1, "u_vec": u_lin},
            {"obj_type": OBJ_CIRCLE, "new_combo": False, "time_ms": 1300.0, "end_time_ms": 1300.0,
             "x": 280.0, "y": 192.0},
            {"obj_type": OBJ_SLIDER, "new_combo": True, "time_ms": 5000.0, "end_time_ms": 5261.0,
             "x": 160.0, "y": 192.0, "pixel_length": 183.75, "repeats": 1, "sv_mult": 2.1, "u_vec": u_lin},
            {"obj_type": OBJ_CIRCLE, "new_combo": False, "time_ms": 5300.0, "end_time_ms": 5300.0,
             "x": 320.0, "y": 192.0},
        ]
        osu_txt = decode_gen3_to_osu(
            slot_time_ms=slot_time,
            beat_pos=beat_pos,
            redlines=redlines,
            events=events,
            slider_multiplier=1.75,
        )
        bm = Beatmap.parse(osu_txt)
        objs = list(bm.hit_objects(stacking=False))
        self.assertEqual(len(objs), 4)
        # Slider at 5000 ms must end around 5261 ms, strictly BEFORE the circle at 5300 ms!
        s2_end = objs[2].end_time.total_seconds() * 1000.0
        c2_start = objs[3].time.total_seconds() * 1000.0
        self.assertLess(s2_end, c2_start - 1.0, f"Slider overlapped next object: {s2_end} >= {c2_start}")

    def test_safetensors_roundtrip_and_hf_hub_loader(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from mappu.gen3.pipeline import (
            CONFIG_FILENAME,
            SAFETENSORS_FILENAME,
            load_gen3_checkpoint,
            save_gen3_safetensors,
        )

        torch.manual_seed(7)
        cfg = Gen3Config(
            d_model=32,
            n_heads=4,
            enc_fine_layers=1,
            enc_coarse_layers=1,
            enc_window=16,
            enc_conv_kernel=5,
            dec_layers=1,
            dec_mlp_ratio=2.0,
            d_inner=32,
            inner_layers=1,
            inner_heads=4,
            dropout=0.0,
            stems_dim=16,
            topline_dim=16,
        )
        model = Gen3Model(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mappu-gen3"
            w_path, c_path = save_gen3_safetensors(out_dir, model)
            self.assertTrue(w_path.is_file())
            self.assertTrue(c_path.is_file())

            # 1. Load from local directory
            loaded_dir = load_gen3_checkpoint(out_dir, device="cpu")
            # 2. Load from direct .safetensors file (also works without config.json via embedded metadata)
            c_path.unlink()
            loaded_file = load_gen3_checkpoint(w_path, device="cpu")
            # 3. Load via mocked HF Hub repo ID
            save_gen3_safetensors(out_dir, model)
            def _fake_download(repo_id, filename, revision=None):
                self.assertEqual(repo_id, "drobson03/mappu-gen3")
                return str(out_dir / filename)

            with patch("huggingface_hub.hf_hub_download", side_effect=_fake_download):
                loaded_hf = load_gen3_checkpoint("drobson03/mappu-gen3", device="cpu")

            for other in (loaded_dir, loaded_file, loaded_hf):
                for k, v in model.state_dict().items():
                    self.assertTrue(torch.equal(v, other.state_dict()[k]), f"Mismatch on {k}")

    def test_optional_aux_features_fallback_when_muscriptor_gated(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from mappu.gen3.pipeline import _resolve_optional_aux_features

        with tempfile.TemporaryDirectory() as tmp:
            audio_p = Path(tmp) / "song.wav"
            audio_p.write_bytes(b"RIFF0000WAVEfmt ")
            feat_dir = Path(tmp) / "features"

            with patch("librosa.get_duration", return_value=12.5):
                # Default aux_mode='none' skips all external encoders cleanly
                digest, dur_ms, use_stems, use_topline = _resolve_optional_aux_features(
                    audio_p,
                    feat_dir,
                    model_has_stems=True,
                    model_has_topline=True,
                    aux_mode="none",
                    device=torch.device("cpu"),
                )
                self.assertTrue(len(digest) > 0)
                self.assertAlmostEqual(dur_ms, 12500.0)
                self.assertFalse(use_stems)
                self.assertFalse(use_topline)

                # aux_mode='full' gracefully degrades to stems-only when MuScriptor is gated/missing
                def _fake_extract(audio, fdir, *, need_topline, device):
                    if need_topline:
                        raise OSError("401 Client Error: Gated repo MuScriptor/muscriptor-small")
                    return digest, 12500.0

                with patch("mappu.gen3.pipeline._ensure_cached_song_features", side_effect=_fake_extract):
                    _, dur2, use_s2, use_t2 = _resolve_optional_aux_features(
                        audio_p,
                        feat_dir,
                        model_has_stems=True,
                        model_has_topline=True,
                        aux_mode="full",
                        device=torch.device("cpu"),
                    )
                    self.assertAlmostEqual(dur2, 12500.0)
                    self.assertTrue(use_s2)
                    self.assertFalse(use_t2)

    def test_auto_difficulty_params_and_filename_metadata(self):
        from pathlib import Path
        from mappu.gen3.pipeline import auto_difficulty_params, read_audio_metadata

        low = auto_difficulty_params(3.0)
        mid = auto_difficulty_params(5.5)
        high = auto_difficulty_params(7.5)
        self.assertLess(low["approach_rate"], mid["approach_rate"])
        self.assertLess(mid["approach_rate"], high["approach_rate"])
        self.assertLess(low["overall_difficulty"], high["overall_difficulty"])
        self.assertLess(low["slider_multiplier"], high["slider_multiplier"])

        artist, title = read_audio_metadata(Path("/nonexistent/Eidola - Niflheimr.mp3"))
        self.assertEqual(artist, "Eidola")
        self.assertEqual(title, "Niflheimr")

    def test_cross_platform_device_selection_and_rosu_py_fallback(self):
        import sys
        import types
        from unittest.mock import patch
        from mappu.beatmap import rosu_blood
        from mappu.beatmap.metrics import compute_beatmap_metrics
        from mappu.gen3.pipeline import select_torch_device

        self.assertEqual(select_torch_device("cpu").type, "cpu")
        with patch("torch.cuda.is_available", return_value=False):
            fake_mps = types.SimpleNamespace(is_available=lambda: True)
            with patch.object(torch.backends, "mps", fake_mps, create=True):
                self.assertEqual(select_torch_device("auto").type, "mps")
            fake_no_mps = types.SimpleNamespace(is_available=lambda: False)
            with patch.object(torch.backends, "mps", fake_no_mps, create=True):
                self.assertEqual(select_torch_device("auto").type, "cpu")

        # Simulate Windows/macOS where Blood librosu_blood.so cannot load -> falls back to rosu_pp_py
        fake_mod = types.ModuleType("rosu_pp_py")

        class _FakeBeatmap:
            def __init__(self, bytes=None, content=None):
                self.mode = 0
                self.n_circles = 20
                self.n_sliders = 5
                self.n_spinners = 0

        class _FakeDiff:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def calculate(self, bm):
                return types.SimpleNamespace(
                    stars=5.42, aim=2.81, speed=2.55, reading=0.9,
                    n_circles=20, n_sliders=5, n_spinners=0, max_combo=35,
                    speed_note_count=12.0, reading_difficult_note_count=4.0, aim_difficult_slider_count=2.0,
                )

            def strains(self, bm):
                return types.SimpleNamespace(aim=[1.0, 3.0, 2.0], speed=[0.5, 1.5])

        class _FakePerf:
            def __init__(self, **kwargs):
                pass

            def calculate(self, diff):
                return types.SimpleNamespace(pp=271.5, pp_aim=130.0, pp_speed=110.0, pp_accuracy=31.5, pp_reading=8.0)

        fake_mod.Beatmap = _FakeBeatmap
        fake_mod.Difficulty = _FakeDiff
        fake_mod.Performance = _FakePerf
        fake_mod.GameMode = types.SimpleNamespace(Osu=0)

        with patch.object(rosu_blood, "_library", side_effect=ImportError("no linux .so on win32")):
            with patch.dict(sys.modules, {"rosu_pp_py": fake_mod}):
                self.assertEqual(rosu_blood.active_backend(), "rosu-pp-py")
                m = compute_beatmap_metrics(content=_make_synthetic_osu(), lazer=True)
                self.assertIsNotNone(m)
                self.assertAlmostEqual(m.stars, 5.42)
                self.assertAlmostEqual(m.pp, 271.5)
                self.assertAlmostEqual(m.max_aim_strain, 3.0)
                self.assertAlmostEqual(m.mean_aim_strain, 2.0)


if __name__ == "__main__":
    unittest.main()
