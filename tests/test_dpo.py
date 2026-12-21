"""Offline CPU tests for RLHF playfield decoding, DPO training, and the blind A/B rater API."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from urllib.request import Request, urlopen
import wave

import torch

from mapperatorinator.rl.audio_clips import extract_hq_audio_segment, write_wav_segment
from mapperatorinator.rl.dpo import dpo_loss, dpo_step, sample_candidates, segments_logp, sequence_logp, simpo_loss
from mapperatorinator.event import ContextType, Event, EventType as E
from mapperatorinator.rl.grpo import build_optimizer
from mapperatorinator.rl.playfield import decode_playfield
from mapperatorinator.rl.cli import build_parser
from mapperatorinator.rl.rlhf import load_active_ratings, make_rater_handler
from test_grpo import tiny_base
from mapperatorinator.rl.checkpoint import load_or_init_model
from mapperatorinator.rl.data import load_config


class RichTokens:
    pad_id, eos_id = 0, 2
    context_sos = {ContextType.MAP: 3}
    context_eos = {ContextType.MAP: 4}

    def decode(self, token):
        table = {
            5: Event(E.TIME_SHIFT, 10),         # 100 ms
            6: Event(E.POS, 8 + 33 * 8),        # (0, 0) + refine
            7: Event(E.POS_REFINE, 17),
            8: Event(E.CIRCLE),
            9: Event(E.NEW_COMBO),
            10: Event(E.TIME_SHIFT, 30),        # 300 ms
            11: Event(E.SLIDER_HEAD),
            12: Event(E.POS, 12 + 33 * 10),
            13: Event(E.BEZIER_ANCHOR),
            14: Event(E.POS, 16 + 33 * 12),
            15: Event(E.TIME_SHIFT, 50),        # 500 ms (span = 200 ms)
            16: Event(E.LAST_ANCHOR),
            17: Event(E.TIME_SHIFT, 70),        # 700 ms (total = 400 ms -> 2 slides)
            18: Event(E.SLIDER_END),
            19: Event(E.TIME_SHIFT, 90),        # 900 ms
            20: Event(E.SPINNER),
            21: Event(E.TIME_SHIFT, 140),       # 1400 ms
            22: Event(E.SPINNER_END),
        }
        if token not in table:
            raise ValueError(f"Unknown token: {token}")
        return table[token]


class DpoTests(unittest.TestCase):
    def test_decode_playfield_and_wav(self):
        args = load_config(Path("."), 1, "cpu")
        tok = RichTokens()
        seq = [
            9, 5, 6, 7, 8,                 # NC circle at 100 ms
            10, 6, 7, 11,                  # slider head at 300 ms
            12, 13,                        # bezier anchor
            15, 14, 16,                    # last anchor at 500 ms
            17, 14, 18,                    # slider end at 700 ms (2 slides)
            19, 20, 21, 22,                # spinner 900..1400 ms
        ]
        objects, errors = decode_playfield(seq, tok, args.data)
        self.assertEqual(errors, 0)
        self.assertEqual([o["kind"] for o in objects], ["circle", "slider", "spinner"])
        self.assertTrue(objects[0]["new_combo"])
        self.assertEqual(objects[0]["ms"], 100)
        self.assertEqual(objects[1]["ms"], 300)
        self.assertEqual(objects[1]["end_ms"], 700)
        self.assertEqual(objects[1]["slides"], 2)
        self.assertGreaterEqual(len(objects[1]["curve"]), 20)
        self.assertEqual(objects[2]["ms"], 900)
        self.assertEqual(objects[2]["end_ms"], 1400)

        with TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "clip.wav"
            audio = torch.sin(torch.linspace(0, 20, 16000)) * 1.5
            start_ms, dur_ms = write_wav_segment(wav_path, audio, sample_rate=16000, start_ms=250, end_ms=750)
            self.assertAlmostEqual(start_ms, 250.0, places=1)
            self.assertAlmostEqual(dur_ms, 500.0, places=1)
            with wave.open(str(wav_path), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getframerate(), 16000)
                self.assertEqual(handle.getnframes(), 8000)

            # Verify HQ stereo ffmpeg extraction preserves 44.1 kHz stereo channels.
            src_stereo = Path(tmp) / "stereo_44k.wav"
            with wave.open(str(src_stereo), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(44100)
                handle.writeframes((torch.zeros(44100 * 2, dtype=torch.int16)).numpy().tobytes())
            hq_out = Path(tmp) / "hq_slice.wav"
            hq_start, hq_dur = extract_hq_audio_segment(
                hq_out,
                src_stereo,
                start_ms=200,
                end_ms=700,
                fallback_wave=audio,
                fallback_start_ms=100,
                fallback_end_ms=600,
            )
            self.assertAlmostEqual(hq_start, 100.0, places=1)
            self.assertAlmostEqual(hq_dur, 500.0, delta=15.0)
            with wave.open(str(hq_out), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 2)
                self.assertEqual(handle.getframerate(), 44100)

    def test_dpo_loss_and_step(self):
        torch.manual_seed(23)
        loss_good, acc_good, margin_good, _, _ = dpo_loss(
            torch.tensor(-1.0), torch.tensor(-2.0),
            torch.tensor(-1.5), torch.tensor(-1.5),
            beta=2.0, label_smoothing=0.05,
        )
        self.assertEqual(acc_good.item(), 1.0)
        self.assertGreater(margin_good.item(), 0.0)
        self.assertGreater(loss_good.item(), 0.0)

        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(
            base, args, names=["parakeet", "muscriptor"], decoder_only=True, device="cpu"
        )
        with torch.no_grad():
            model.audio_fusion.gates["parakeet"].fill_(0.05)
            model.audio_fusion.gates["muscriptor"].fill_(0.05)
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        cond = {
            "encoder_outputs": encoded,
            "aux_features": {
                "parakeet": torch.randn(1, 3, 1024),
                "muscriptor": torch.randn(1, 3, 768),
            },
        }
        prefix = torch.tensor([[1, 3]])
        chosen = torch.tensor([5, 6, 7, 8])
        rejected = torch.tensor([6, 5, 8, 7])
        with torch.no_grad():
            _, ref_w = sequence_logp(model, prefix, cond, chosen, 0)
            _, ref_l = sequence_logp(model, prefix, cond, rejected, 0)
            draws = sample_candidates(model, prefix, cond, RichTokens(), 2, 4, temperature=1.0, top_p=0.9)
        self.assertEqual(len(draws), 2)

        optimizer = build_optimizer(model, lr=1e-2, proj_lr=1e-2, gate_lr=5e-2)
        pair = {
            "prefix": prefix,
            "conditions": cond,
            "chosen": chosen,
            "rejected": rejected,
            "ref_chosen_logp": ref_w.item(),
            "ref_rejected_logp": ref_l.item(),
        }
        m1 = dpo_step(model, optimizer, [pair], 0, beta=2.0, label_smoothing=0.05)
        m2 = dpo_step(model, optimizer, [pair], 0, beta=2.0, label_smoothing=0.05)
        self.assertGreater(m1.lora_grad_norm, 0.0)
        self.assertGreater(m1.proj_grad_norm, 0.0)
        self.assertGreater(m1.gate_grad_norm, 0.0)
        self.assertGreater(m2.margin, m1.margin)
        self.assertLess(m2.loss, m1.loss)

    def test_simpo_loss_and_anchored_step(self):
        torch.manual_seed(29)
        loss_win, acc_win, margin_win, _, _ = simpo_loss(
            torch.tensor(-1.0), torch.tensor(-1.5), beta=2.0, gamma=0.3
        )
        loss_lose, acc_lose, _, _, _ = simpo_loss(
            torch.tensor(-1.5), torch.tensor(-1.0), beta=2.0, gamma=0.3
        )
        self.assertEqual(acc_win.item(), 1.0)
        self.assertEqual(acc_lose.item(), 0.0)
        self.assertAlmostEqual(margin_win.item(), 1.0, places=5)
        self.assertLess(loss_win.item(), loss_lose.item())
        # gamma keeps a nonzero loss even when the chosen map is already ahead.
        loss_tied, _, _, _, _ = simpo_loss(torch.tensor(-1.0), torch.tensor(-1.0), beta=2.0, gamma=0.3)
        self.assertGreater(loss_tied.item(), float(torch.log(torch.tensor(2.0))))

        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(base, args, names=["parakeet"], decoder_only=True, device="cpu")
        with torch.no_grad():
            model.audio_fusion.gates["parakeet"].fill_(0.05)
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        cond = {"encoder_outputs": encoded, "aux_features": {"parakeet": torch.randn(1, 3, 1024)}}
        prefix = torch.tensor([[1, 3]])
        # Unequal lengths: SimPO must not need reference log-probs and must stay length-normalized.
        pair = {
            "prefix": prefix,
            "conditions": cond,
            "chosen": torch.tensor([5, 6, 7, 8, 5, 6]),
            "rejected": torch.tensor([6, 5, 8]),
        }
        optimizer = build_optimizer(model, lr=1e-2, proj_lr=1e-2, gate_lr=5e-2)
        m1 = dpo_step(model, optimizer, [pair], 0, beta=2.0, label_smoothing=0.0,
                      loss_type="simpo", gamma=0.3, nll_weight=0.1)
        m2 = dpo_step(model, optimizer, [pair], 0, beta=2.0, label_smoothing=0.0,
                      loss_type="simpo", gamma=0.3, nll_weight=0.1)
        self.assertGreater(m1.lora_grad_norm, 0.0)
        self.assertGreater(m1.nll_chosen, 0.0)
        self.assertEqual(m1.kl_chosen, 0.0)
        self.assertGreater(m2.margin, m1.margin)
        self.assertLess(m2.loss, m1.loss)
        self.assertLess(m2.nll_chosen, m1.nll_chosen)
        with self.assertRaises(ValueError):
            dpo_step(model, optimizer, [pair], 0, loss_type="dpo")

    def test_segmented_pair_gradient_matches_single_pass(self):
        torch.manual_seed(31)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(base, args, names=[], decoder_only=True, device="cpu")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_(0, 0.05)
            enc1 = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
            enc2 = base.get_encoder()(input_features=torch.full((1, 4, 16), 0.5), return_dict=True)
        seg = lambda enc, prefix, acts: {
            "prefix": torch.tensor([prefix]), "conditions": {"encoder_outputs": enc}, "actions": torch.tensor(acts)
        }
        chosen = [seg(enc1, [1, 3], [5, 6, 7]), seg(enc2, [1, 3, 5], [8, 5, 6, 7])]
        rejected = [seg(enc1, [1, 3], [6, 5]), seg(enc2, [1, 3, 6], [7, 8, 8])]
        kw = dict(beta=2.0, label_smoothing=0.0, loss_type="simpo", gamma=0.3, nll_weight=0.1)

        def grads_after(pair):
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0)
            dpo_step(model, optimizer, [pair], 0, max_grad_norm=1e9, **kw)
            return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        g_seg = grads_after({"chosen_segments": chosen, "rejected_segments": rejected})
        # Reference: same loss computed in one differentiable pass.
        model.zero_grad(set_to_none=True)
        sw, mw = segments_logp(model, chosen, 0)
        sl, ml = segments_logp(model, rejected, 0)
        loss, *_ = simpo_loss(mw, ml, beta=2.0, gamma=0.3, label_smoothing=0.0)
        (loss + 0.1 * -mw).backward()
        g_ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        self.assertTrue(g_ref)
        self.assertEqual(set(g_seg), set(g_ref))
        for name in g_ref:
            torch.testing.assert_close(g_seg[name], g_ref[name], rtol=1e-4, atol=1e-6)

    def test_dpo_cli_accepts_multiple_pair_dirs(self):
        opts = build_parser().parse_args(["dpo", "pairs-v1", "pairs-v2", "pairs-v3", "out", "--aux", "all"])
        self.assertEqual([p.name for p in opts.pairs_dirs], ["pairs-v1", "pairs-v2", "pairs-v3"])
        self.assertEqual(opts.output.name, "out")
        self.assertEqual(opts.loss, "simpo")
        self.assertAlmostEqual(opts.nll_weight, 0.1)

    def test_rater_server_blind_swap_and_undo(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_wav_segment(root / "audio" / "0001.wav", torch.zeros(1600), sample_rate=16000)
            pair = {
                "id": "0001",
                "swapped": True,
                "difficulty": 5.5,
                "audio_start_ms": 0.0,
                "audio_duration_ms": 100.0,
                "objects_a": [{"kind": "circle", "ms": 50, "end_ms": 50, "x": 100, "y": 100, "new_combo": True}],
                "objects_b": [{"kind": "circle", "ms": 50, "end_ms": 50, "x": 400, "y": 200, "new_combo": True}],
                "objects_ref": [],
            }
            (root / "pairs.jsonl").write_text(json.dumps(pair) + "\n", encoding="utf-8")

            server = ThreadingHTTPServer(("127.0.0.1", 0), make_rater_handler(root))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                with urlopen(f"{base_url}/api/next") as resp:
                    nxt = json.loads(resp.read().decode("utf-8"))
                # Because swapped=True, UI Candidate A must correspond to canonical objects_b (x=400).
                self.assertEqual(nxt["pair"]["objects_a"][0]["x"], 400)
                self.assertEqual(nxt["stats"]["total"], 1)

                # Verify audio serving with cache-busting query string and HTTP Range requests.
                with urlopen(f"{base_url}/audio/0001.wav?t=123456") as resp:
                    full_wav = resp.read()
                self.assertTrue(full_wav.startswith(b"RIFF"))
                range_req = Request(f"{base_url}/audio/0001.wav?t=123456", headers={"Range": "bytes=0-43"})
                with urlopen(range_req) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.read(), full_wav[:44])

                req = Request(
                    f"{base_url}/api/rate",
                    data=json.dumps({"id": "0001", "choice": "A"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as resp:
                    voted = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(voted["ok"])
                self.assertEqual(voted["stats"]["dpo_pairs"], 1)

                active, _ = load_active_ratings(root)
                self.assertEqual(len(active), 1)
                self.assertEqual(active[0]["winner"], "b")  # UI "A" with swapped=True -> canonical "b"

                # Undo restores pair 0001 to unrated.
                undo_req = Request(f"{base_url}/api/undo", data=b"{}", method="POST")
                with urlopen(undo_req) as resp:
                    undone = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(undone["stats"]["rated"], 0)
                with urlopen(f"{base_url}/api/next") as resp:
                    again = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(again["pair"]["id"], "0001")
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
