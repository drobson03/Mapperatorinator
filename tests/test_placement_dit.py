"""Unit tests for Stage 2: Full-Song Bidirectional 2D Placement DiT."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mapperatorinator.beatmap.metrics import compute_beatmap_metrics
from mapperatorinator.placement.data import PlacementDataset, collate_placement_batch
from mapperatorinator.placement.export import reconstruct_slider_curve, replace_osu_hit_objects
from mapperatorinator.placement.loss import PlacementLossWeights, compute_placement_loss
from mapperatorinator.placement.model import PlacementDiT, PlacementDiTConfig
from mapperatorinator.placement.sampler import audit_placement_prediction, sample_placement_batch
from mapperatorinator.placement.schema import (
    OBJ_CIRCLE,
    OBJ_SLIDER,
    OBJ_SPINNER,
    apply_flip_augmentation,
    compute_end_positions,
    extract_placement_beatmap,
)
from mapperatorinator.placement.styles import (
    DEFAULT_NEG_TAGS,
    DEFAULT_POS_TAGS,
    TAG_DIM,
    encode_tag_names,
    hash_mapper_id,
)


SYNTHETIC_OSU = """osu file format v14

[General]
AudioFilename: audio.mp3
AudioLeadIn: 0
PreviewTime: 0
Countdown: 0
SampleSet: Normal
StackLeniency: 0.7
Mode: 0
LetterboxInBreaks: 0
WidescreenStoryboard: 1

[Metadata]
Title: Test Song
TitleUnicode: Test Song
Artist: Test Artist
ArtistUnicode: Test Artist
Creator: Tester
Version: Hard
BeatmapID:12345

[Difficulty]
HPDrainRate:5
CircleSize:4
OverallDifficulty:8
ApproachRate:9
SliderMultiplier:1.6
SliderTickRate:1

[TimingPoints]
1000,333.333333333333,4,1,0,100,1,0
5000,-100,4,1,0,100,0,1

[HitObjects]
100,100,1000,5,0,0:0:0:0:
220,120,1167,1,0,0:0:0:0:
320,180,1333,2,0,B|380:160|420:220|440:280,1,160,0|0,0:0|0:0,0:0:0:0:
400,300,1833,1,0,0:0:0:0:
260,260,2000,6,0,L|140:260,2,120,0|0|0,0:0|0:0|0:0,0:0:0:0:
260,180,2667,1,0,0:0:0:0:
256,192,3000,12,0,4000,0:0:0:0:
180,140,4333,5,0,0:0:0:0:
"""


class PlacementDiTTests(unittest.TestCase):
    def test_extract_and_roundtrip_export_valid_rosu(self):
        with tempfile.TemporaryDirectory() as tmp:
            osu_path = Path(tmp) / "test.osu"
            osu_path.write_text(SYNTHETIC_OSU, encoding="utf-8")

            pm = extract_placement_beatmap(osu_path, target_sr=4.5, aim_sr=2.2, speed_sr=2.1)
            self.assertIsNotNone(pm)
            assert pm is not None
            self.assertEqual(pm.n_objects, 8)
            self.assertEqual(
                pm.obj_type.tolist(),
                [
                    OBJ_CIRCLE, OBJ_CIRCLE, OBJ_SLIDER, OBJ_CIRCLE,
                    OBJ_SLIDER, OBJ_CIRCLE, OBJ_SPINNER, OBJ_CIRCLE,
                ],
            )
            self.assertEqual(int(pm.repeats[2]), 1)
            self.assertEqual(int(pm.repeats[4]), 2)
            self.assertTrue(np.all(np.isfinite(pm.obj_cond)))
            self.assertTrue(np.all(np.isfinite(pm.target)))

            x_t = torch.from_numpy(pm.target).unsqueeze(0)
            pl = torch.from_numpy(pm.pixel_length).unsqueeze(0)
            is_sl = torch.from_numpy((pm.obj_type == OBJ_SLIDER).astype(np.float32)).unsqueeze(0)
            is_odd = torch.from_numpy(((pm.obj_type == OBJ_SLIDER) & (pm.repeats % 2 == 1)).astype(np.float32)).unsqueeze(0)
            head_px, end_px = compute_end_positions(x_t, pl, is_sl, is_odd)
            # Odd repeat (index 2) finishes at slider tail; even repeat (index 4) returns to head
            self.assertGreater(torch.linalg.norm(end_px[0, 2] - head_px[0, 2]).item(), 50.0)
            self.assertLess(torch.linalg.norm(end_px[0, 4] - head_px[0, 4]).item(), 1e-4)

            replaced = replace_osu_hit_objects(SYNTHETIC_OSU, pm.target, pm, version_suffix="(DiT)")
            self.assertIn("Version:Hard (DiT)", replaced)
            self.assertIn("BeatmapID:0", replaced)
            metrics = compute_beatmap_metrics(content=replaced, lazer=True, compute_speeds=False, include_strains=False)
            self.assertIsNotNone(metrics)
            assert metrics is not None
            self.assertEqual(metrics.n_objects, 8)
            self.assertGreater(metrics.stars, 0.0)

    def test_slider_curve_reconstruction_stays_in_bounds(self):
        ctype, anchors = reconstruct_slider_curve(
            np.array([490.0, 200.0]),
            np.array([0.4, 0.2, 0.8, 0.3, 1.0, 0.0], dtype=np.float32),
            140.0,
        )
        self.assertIn(ctype, ("L", "B"))
        self.assertGreaterEqual(len(anchors), 1)
        for ax, ay in anchors:
            self.assertTrue(0 <= ax <= 512)
            self.assertTrue(0 <= ay <= 384)

        ctype_l, anchors_l = reconstruct_slider_curve(
            np.array([150.0, 150.0]),
            np.array([1.0 / 3.0, 0.0, 2.0 / 3.0, 0.0, 1.0, 0.0], dtype=np.float32),
            120.0,
        )
        self.assertEqual(ctype_l, "L")
        self.assertEqual(len(anchors_l), 1)
        self.assertLessEqual(abs(anchors_l[0][0] - 270), 2)

    def test_flip_augmentation_equivariance(self):
        rng = np.random.default_rng(0)
        tgt = rng.uniform(-0.8, 0.8, size=(12, 8)).astype(np.float32)
        flipped_both = apply_flip_augmentation(tgt, True, True)
        self.assertTrue(np.allclose(flipped_both, -tgt))
        restored = apply_flip_augmentation(apply_flip_augmentation(tgt, True, False), True, False)
        self.assertTrue(np.allclose(restored, tgt))

    def test_dit_forward_loss_and_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            osu_path = Path(tmp) / "test.osu"
            osu_path.write_text(SYNTHETIC_OSU, encoding="utf-8")
            pm = extract_placement_beatmap(osu_path, target_sr=4.5, aim_sr=2.2, speed_sr=2.1)
            self.assertIsNotNone(pm)
            assert pm is not None

            rec = {
                "obj_type": pm.obj_type.astype(np.uint8),
                "obj_cond": pm.obj_cond.astype(np.float16),
                "target": pm.target.astype(np.float32),
                "time_ms": pm.time_ms.astype(np.float32),
                "end_time_ms": pm.end_time_ms.astype(np.float32),
                "beat_pos": pm.beat_pos.astype(np.float32),
                "pixel_length": pm.pixel_length.astype(np.float32),
                "repeats": pm.repeats.astype(np.int16),
                "new_combo": pm.new_combo.astype(np.uint8),
                "dt_prev_tail_ms": pm.dt_prev_tail_ms.astype(np.float32),
                "global_cond": pm.global_cond.astype(np.float32),
                "circle_size": pm.circle_size,
                "target_sr": pm.target_sr,
                "aim_sr": pm.aim_sr,
                "speed_sr": pm.speed_sr,
                "slider_multiplier": pm.slider_multiplier,
                "beatmap_id": 1,
                "beatmap_set_id": 1,
                "mapper_id": hash_mapper_id(4452992),
                "tag_vec": encode_tag_names(DEFAULT_POS_TAGS).astype(np.float16),
                "audio_path": "",
                "beatmap_path": str(osu_path),
                "audio_stems": np.zeros((pm.n_objects, 260), dtype=np.float16),
                "has_audio": True,
            }
            ds = PlacementDataset([rec, rec], max_seq_len=64, augment=True, use_audio=True)
            batch = collate_placement_batch([ds[0], ds[1]])

            cfg = PlacementDiTConfig(
                d_model=64, n_layers=2, n_heads=4, audio_dim=260,
                coord_freq_dim=32, mapper_vocab_size=128, tag_dim=TAG_DIM,
            )
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = PlacementDiT(cfg).to(device)
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            batch_dev["mapper_id"] = batch_dev["mapper_id"] % 128

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, metrics = compute_placement_loss(model, batch_dev, PlacementLossWeights())
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(loss.item(), 0.0)
            self.assertIn("loss_flow", metrics)
            self.assertIn("loss_stack", metrics)
            loss.backward()
            grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            self.assertGreater(grad_norm, 0.0)

            preds = sample_placement_batch(
                model,
                pm,
                num_candidates=2,
                num_steps=4,
                cfg_scale=1.75,
                audio_stems=rec["audio_stems"],
                mapper_id=1,
                pos_tags=DEFAULT_POS_TAGS,
                neg_tags=DEFAULT_NEG_TAGS,
                device=device,
                seed=123,
                use_bf16=(device.type == "cuda"),
            )
            self.assertEqual(preds.shape, (2, pm.n_objects, 8))
            self.assertTrue(np.all(np.isfinite(preds)))
            self.assertTrue(np.allclose(preds[:, 6, :], 0.0))

            osu_out = replace_osu_hit_objects(SYNTHETIC_OSU, preds[0], pm)
            audit = audit_placement_prediction(preds[0], pm, osu_text=osu_out, target_sr=4.5)
            self.assertGreater(audit.stars, 0.0)

    def test_export_snaps_near_stacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            osu_path = Path(tmp) / "test.osu"
            osu_path.write_text(SYNTHETIC_OSU, encoding="utf-8")
            pm = extract_placement_beatmap(osu_path, target_sr=4.5)
            assert pm is not None
            pred = pm.target.copy()
            # Put circle 1 just 3 px away from circle 0 (within 5 px snap threshold)
            pred[1, 0] = pred[0, 0] + 3.0 / 256.0
            pred[1, 1] = pred[0, 1] + 2.0 / 192.0
            out = replace_osu_hit_objects(SYNTHETIC_OSU, pred, pm, snap_near_stacks=True, stack_snap_px=5.0)
            ho_lines = [l for l in out.split("[HitObjects]")[1].strip().splitlines() if l.strip()]
            xy0 = ho_lines[0].split(",")[:2]
            xy1 = ho_lines[1].split(",")[:2]
            self.assertEqual(xy0, xy1)

    def test_packed_flex_matches_unpacked_sdpa_and_grads(self):
        """Packed (1, T) flex_attention path must match unpacked batched SDPA identically on real tokens."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for flex_attention equivalence test")
        from mapperatorinator.placement.model import ensure_triton_libcuda_env
        from mapperatorinator.placement.packed import PackedPlacementBatcher, build_doc_block_mask

        ensure_triton_libcuda_env()
        with tempfile.TemporaryDirectory() as tmp:
            osu_path = Path(tmp) / "test.osu"
            osu_path.write_text(SYNTHETIC_OSU, encoding="utf-8")
            pm = extract_placement_beatmap(osu_path, target_sr=4.5, aim_sr=2.2, speed_sr=2.1)
            assert pm is not None
            rec = {
                "obj_type": pm.obj_type.astype(np.uint8),
                "obj_cond": pm.obj_cond.astype(np.float16),
                "target": pm.target.astype(np.float32),
                "time_ms": pm.time_ms.astype(np.float32),
                "end_time_ms": pm.end_time_ms.astype(np.float32),
                "beat_pos": pm.beat_pos.astype(np.float32),
                "pixel_length": pm.pixel_length.astype(np.float32),
                "repeats": pm.repeats.astype(np.int16),
                "new_combo": pm.new_combo.astype(np.uint8),
                "dt_prev_tail_ms": pm.dt_prev_tail_ms.astype(np.float32),
                "global_cond": pm.global_cond.astype(np.float32),
                "circle_size": pm.circle_size,
                "target_sr": pm.target_sr,
                "aim_sr": pm.aim_sr,
                "speed_sr": pm.speed_sr,
                "slider_multiplier": pm.slider_multiplier,
                "beatmap_id": 1,
                "beatmap_set_id": 1,
                "mapper_id": 3,
                "tag_vec": encode_tag_names(DEFAULT_POS_TAGS).astype(np.float16),
                "audio_path": "",
                "beatmap_path": str(osu_path),
                "audio_stems": np.zeros((pm.n_objects, 260), dtype=np.float16),
                "has_audio": True,
            }
            device = torch.device("cuda")
            cfg = PlacementDiTConfig(
                d_model=64, n_layers=2, n_heads=4, audio_dim=260,
                coord_freq_dim=16, mapper_vocab_size=32, tag_dim=TAG_DIM,
            )
            torch.manual_seed(0)
            model = PlacementDiT(cfg).to(device).eval()

            # Build packed batch of 2 copies (length 8 each -> 16 real tokens inside T=128)
            packer = PackedPlacementBatcher([rec, rec], pack_tokens=128, max_docs_per_pack=8, augment=False, use_audio=True, device=device)
            pbatch = next(packer.iter_batches(seed=0, use_flex_mask=True))
            x_pack = torch.randn_like(pbatch["target"])
            t_docs = torch.full((pbatch["global_cond"].shape[0],), 0.5, device=device)

            with torch.no_grad():
                y_pack = model(
                    x_pack, t_docs, pbatch["obj_type"], pbatch["obj_cond"], pbatch["beat_pos"],
                    pbatch["global_cond"], mask=pbatch["mask"], audio_stems=pbatch["audio_stems"],
                    mapper_id=pbatch["mapper_id"], tag_vec=pbatch["tag_vec"],
                    doc_id=pbatch["doc_id"], pos_idx=pbatch["pos_idx"], block_mask=pbatch["block_mask"],
                )
                # Compare song 0 (indices 0..7) against unpacked single-song forward
                n0 = pm.n_objects
                y_unpacked = model(
                    x_pack[:, :n0], t_docs[:1], pbatch["obj_type"][:, :n0], pbatch["obj_cond"][:, :n0],
                    pbatch["beat_pos"][:, :n0], pbatch["global_cond"][:1], mask=pbatch["mask"][:, :n0],
                    audio_stems=pbatch["audio_stems"][:, :n0], mapper_id=pbatch["mapper_id"][:1],
                    tag_vec=pbatch["tag_vec"][:1],
                )
            self.assertTrue(torch.isfinite(y_pack).all())
            max_diff = (y_pack[:, :n0] - y_unpacked).abs().max().item()
            self.assertLess(max_diff, 1e-3, f"Packed vs unpacked mismatch: {max_diff}")

            # Verify packed loss + backward produces finite non-zero gradients
            model.train()
            loss, _m = compute_placement_loss(model, pbatch, PlacementLossWeights())
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            gnorm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
            self.assertGreater(gnorm, 0.0)

    def test_web_beatmap_entry_parser(self):
        from mapperatorinator.placement.web_pretrain import _parse_web_beatmap_entry

        meta = {
            "beatmap_id": 999,
            "beatmapset_id": 888,
            "mode": 0,
            "approved": 1,
            "creator_id": 4452992,
            "approved_date": "2021-06-15 12:00:00",
            "difficultyrating": 3.5,
            "content": SYNTHETIC_OSU,
        }
        rec = _parse_web_beatmap_entry(
            meta,
            ranked_statuses={1, 2, 3, 4},
            min_year=2014,
            max_year=2026,
            min_sr=0.1,
            max_sr=12.0,
            min_objects=4,
            use_rosu=True,
            tag_vec=np.zeros((TAG_DIM,), dtype=np.float32),
        )
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["beatmap_id"], 999)
        self.assertEqual(len(rec["obj_type"]), 8)
        self.assertGreater(rec["target_sr"], 0.0)

    def test_snap_near_stacks_preserves_tight_streams(self):
        from mapperatorinator.placement.export import _snap_near_stacks

        # Tight 1/4 stream curving near an earlier note (dt to i-2 is 172ms > 145ms):
        # must NEVER snap i back onto i-2 to create 180-deg ping-pong blobs.
        heads = np.array(
            [
                [236.0, 44.0],
                [251.0, 37.0],
                [245.0, 46.0],  # 9.2 px from [0] (dt=172ms), 10.8 px from [1] (dt=86ms)
                [260.0, 52.0],
            ],
            dtype=np.float32,
        )
        times = np.array([1000.0, 1086.0, 1172.0, 1258.0], dtype=np.float32)
        otypes = np.array([OBJ_CIRCLE, OBJ_CIRCLE, OBJ_CIRCLE, OBJ_CIRCLE], dtype=np.int64)
        snapped = _snap_near_stacks(heads, times, otypes)
        # Note [2] must remain at (245, 46), NOT snapped back to [0] (236, 44)
        self.assertEqual((int(snapped[2, 0]), int(snapped[2, 1])), (245, 46))

        # Meanwhile, a true non-stream jump (dt=350ms) 9 px off-center MUST still snap cleanly to [0]
        jump_heads = np.array([[200.0, 200.0], [208.0, 204.0]], dtype=np.float32)
        jump_times = np.array([1000.0, 1350.0], dtype=np.float32)
        jump_snapped = _snap_near_stacks(jump_heads, jump_times, np.array([OBJ_CIRCLE, OBJ_CIRCLE]))
        self.assertEqual((int(jump_snapped[1, 0]), int(jump_snapped[1, 1])), (200, 200))


if __name__ == "__main__":
    unittest.main()
