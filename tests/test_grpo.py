"""Offline CPU tests. No pretrained weights or dataset required."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from mapperatorinator.rl.checkpoint import load_or_init_model, restore_optimizer, save_checkpoint, unwrap_base_model
from mapperatorinator.rl.data import load_config, parse_ranked_statuses, resolve_ranked_statuses, resolve_track_splits
from mapperatorinator.conditioning.auxiliary import Fusion
from mapperatorinator.inference.cache_utils import get_cache
from mapperatorinator.rl import grpo
from mapperatorinator.rl.grpo import (
    Hit,
    _clip_param_groups,
    build_optimizer,
    build_sft_optimizers,
    evaluate_ablation,
    evaluate_windows,
    format_eval_table,
    hits,
    load_training_state,
    log_probs,
    map_window,
    parameter_groups,
    reward,
    reward_breakdown,
    sample,
    set_cosine_lrs,
    sft_step,
    sft_window,
    update,
)
from mapperatorinator.event import ContextType, Event, EventType as E
from mapperatorinator.model.custom_transformers.configuration_varwhisper import VarWhisperConfig
from mapperatorinator.model.custom_transformers.modeling_varwhisper import VarWhisperForConditionalGeneration


class Tokens:
    pad_id, eos_id = 0, 2
    context_sos = {ContextType.MAP: 3}
    context_eos = {ContextType.MAP: 4}

    def decode(self, token):
        table = {5: Event(E.TIME_SHIFT, 10), 6: Event(E.POS, 8 + 33 * 8),
                 7: Event(E.POS_REFINE, 17), 8: Event(E.CIRCLE)}
        if token not in table:
            raise ValueError(f"Unknown token: {token}")
        return table[token]


def tiny_base():
    cfg = VarWhisperConfig(vocab_size=9, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2,
                           encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=4,
                           max_source_positions=8, max_target_positions=16,
                           pad_token_id=0, bos_token_id=1, eos_token_id=2,
                           decoder_start_token_id=1, attn_implementation="sdpa")
    return VarWhisperForConditionalGeneration(cfg)


class Tests(unittest.TestCase):
    def test_map(self):
        batch = dict(labels=torch.tensor([[-100, 3, -100, 5, 6, 7, 8, 4, 2]]),
                     decoder_input_ids=torch.tensor([[1, 1, 3, 1, 5, 6, 7, 8, 4]]))
        prefix, _, target = map_window(batch, Tokens(), 20)
        self.assertEqual(prefix.tolist(), [[1, 1, 3, 1]])
        self.assertEqual(target, [5, 6, 7, 8])
        args = load_config(Path("."), 1, "cpu")
        notes, errors = hits(target, Tokens(), args.data)
        self.assertEqual(notes, [Hit(100, 2, 2, "circle")])
        self.assertEqual(errors, 0)
        notes.append(Hit(200, 64, 64, "circle"))
        breakdown = reward_breakdown(notes, 0, notes)
        self.assertAlmostEqual(breakdown["total"], 1)
        self.assertAlmostEqual(breakdown["valid"], 1)
        self.assertAlmostEqual(reward(notes, 0, notes), 1)
        self.assertLess(reward(notes[::-1], 0, notes), 1)
        empty = reward_breakdown([], 0, notes)
        self.assertEqual(empty["total"], -1.0)
        self.assertEqual(empty["valid"], 0.0)

    def test_update_and_differential_lrs(self):
        torch.manual_seed(42)
        base = tiny_base()
        original = deepcopy(base)
        model = get_peft_model(base, LoraConfig(r=2, target_modules=["Wq", "Wkv", "Wqkv", "Wo"])).eval()
        optimizer = build_optimizer(model, lr=.01)
        self.assertEqual([g["name"] for g in optimizer.param_groups], ["lora"])
        prefix = torch.tensor([[1, 3]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        draws = sample(model, prefix, cond, Tokens(), 8, 6)
        self.assertEqual(len(draws), 8)
        for row in draws:
            self.assertTrue(1 <= len(row) <= 6)
            self.assertTrue(all(t not in (2, 4) for t in row[:-1].tolist()))
        group = [torch.tensor([5]), torch.tensor([6])]
        before = log_probs(model, prefix, cond, group[0], 0).detach()

        skipped = update(model, optimizer, prefix, cond, group, [1, 1], 0, .04, 2)
        self.assertFalse(skipped)
        self.assertFalse(optimizer.state)

        metrics = update(model, optimizer, prefix, cond, group, [1, 0], 0, .04, 2)
        self.assertTrue(metrics)
        self.assertGreater(metrics.grad_norm, 0)
        self.assertGreater(metrics.lora_grad_norm, 0)
        self.assertGreaterEqual(metrics.kl, 0)
        self.assertTrue(0.0 <= metrics.clip_frac <= 1.0)

        after = log_probs(model, prefix, cond, group[0], 0).detach()
        self.assertGreater((after - before)[0, 5], (after - before)[0, 6])
        with model.disable_adapter():
            torch.testing.assert_close(before, log_probs(model, prefix, cond, group[0], 0))
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = PeftModel.from_pretrained(original, path).eval()
            torch.testing.assert_close(after, log_probs(restored, prefix, cond, group[0], 0))

        # Auxiliary training with separate learning rates for LoRA, projections, and gates.
        model.audio_fusion = Fusion(["parakeet", "muscriptor"], 16)
        optimizer = build_optimizer(model, lr=1e-5, proj_lr=1e-4, gate_lr=1e-3)
        by_name = {g["name"]: g for g in optimizer.param_groups}
        self.assertEqual(set(by_name), {"lora", "fusion_proj", "fusion_gate"})
        self.assertEqual(by_name["lora"]["lr"], 1e-5)
        self.assertEqual(by_name["fusion_proj"]["lr"], 1e-4)
        self.assertEqual(by_name["fusion_gate"]["lr"], 1e-3)
        trainable = [id(p) for p in model.parameters() if p.requires_grad]
        grouped = [id(p) for g in optimizer.param_groups for p in g["params"]]
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(set(grouped), set(trainable))

        with torch.no_grad():
            encoded = base.get_encoder()(**cond, return_dict=True)
        features = {
            "encoder_outputs": encoded,
            "aux_features": {
                "parakeet": torch.randn(1, 3, 1024),
                "muscriptor": torch.randn(1, 3, 768),
            },
        }
        torch.testing.assert_close(after, log_probs(model, prefix, features, group[0], 0))
        self.assertEqual(len(sample(model, prefix, features, Tokens(), 2, 3)), 2)

        aux_metrics = update(model, optimizer, prefix, features, group, [1, 0], 0, .04, 2)
        self.assertTrue(aux_metrics)
        self.assertGreater(aux_metrics.gate_grad_norm, 0)
        self.assertEqual(set(aux_metrics.gates), {"parakeet", "muscriptor"})
        self.assertNotEqual(model.audio_fusion.gates["parakeet"].item(), 0)
        self.assertNotEqual(model.audio_fusion.gates["muscriptor"].item(), 0)

    def test_checkpoint_resume_and_legacy_adapter(self):
        torch.manual_seed(7)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, names, state = load_or_init_model(
            base, args, names=["parakeet", "muscriptor"], decoder_only=False, device="cpu"
        )
        self.assertIsNone(state)
        self.assertEqual(names, ["parakeet", "muscriptor"])
        optimizer = build_optimizer(model, lr=1e-5, proj_lr=1e-4, gate_lr=1e-3)
        prefix = torch.tensor([[1, 3]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        with torch.no_grad():
            encoded = base.get_encoder()(**cond, return_dict=True)
        features = {
            "encoder_outputs": encoded,
            "aux_features": {
                "parakeet": torch.randn(1, 3, 1024),
                "muscriptor": torch.randn(1, 3, 768),
            },
        }
        group = [torch.tensor([5]), torch.tensor([6])]
        gen = torch.Generator(device="cpu").manual_seed(42)
        update(model, optimizer, prefix, features, group, [1, 0], 0, .04, 2)
        expected_lp = log_probs(model, prefix, features, group[0], 0).detach()

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            pending = [{"type": "train", "group": 1, "updated": True}]
            save_checkpoint(
                ckpt, model, optimizer, args,
                groups=1, updates=1, seed=42, names=names, generator=gen, pending_metrics=pending,
            )
            self.assertEqual(pending, [])
            lines = (ckpt / "metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["group"], 1)

            # Resume full checkpoint with new CLI learning rates.
            fresh_base = unwrap_base_model(model)
            resumed, resumed_names, resumed_state = load_or_init_model(
                fresh_base, args, names=[], decoder_only=False, device="cpu", resume=ckpt
            )
            self.assertEqual(resumed_names, ["parakeet", "muscriptor"])
            self.assertEqual(resumed_state["groups"], 1)
            self.assertEqual(resumed_state["updates"], 1)
            torch.testing.assert_close(expected_lp, log_probs(resumed, prefix, features, group[0], 0))

            resumed_opt = build_optimizer(resumed, lr=2e-5, proj_lr=2e-4, gate_lr=2e-3)
            self.assertTrue(restore_optimizer(resumed_opt, resumed_state, lr=2e-5, proj_lr=2e-4, gate_lr=2e-3))
            self.assertTrue(bool(resumed_opt.state))
            lrs = {g["name"]: g["lr"] for g in resumed_opt.param_groups}
            self.assertEqual(lrs, {"lora": 2e-5, "fusion_proj": 2e-4, "fusion_gate": 2e-3})

            # Conflicting --aux on resume should fail loudly without mutating base.
            clean_for_legacy = unwrap_base_model(resumed)
            with self.assertRaises(ValueError):
                load_or_init_model(
                    clean_for_legacy, args, names=["parakeet"],
                    decoder_only=False, device="cpu", resume=ckpt,
                )

            # Weight-only legacy adapter (no grpo_state.pt) resumes cleanly and stays trainable.
            (ckpt / "grpo_state.pt").unlink()
            self.assertIsNone(load_training_state(ckpt))
            legacy, legacy_names, legacy_state = load_or_init_model(
                clean_for_legacy, args, names=[], decoder_only=False, device="cpu", resume=ckpt
            )
            self.assertIsNone(legacy_state)
            self.assertEqual(legacy_names, ["parakeet", "muscriptor"])
            self.assertTrue(all(p.requires_grad for p in legacy.audio_fusion.parameters()))
            torch.testing.assert_close(expected_lp, log_probs(legacy, prefix, features, group[0], 0))
            legacy_opt = build_optimizer(legacy, lr=1e-5, proj_lr=1e-4, gate_lr=1e-3)
            self.assertTrue(update(legacy, legacy_opt, prefix, features, group, [1, 0], 0, .04, 1))

    def test_eval_ablation_and_unwrap(self):
        torch.manual_seed(11)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        snap = {k: v.clone() for k, v in base.state_dict().items()}
        model, _, _ = load_or_init_model(
            base, args, names=["parakeet", "muscriptor"], decoder_only=False, device="cpu"
        )
        prefix = torch.tensor([[1, 3]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        with torch.no_grad():
            encoded = base.get_encoder()(**cond, return_dict=True)
        aux = {
            "parakeet": torch.randn(1, 3, 1024),
            "muscriptor": torch.randn(1, 3, 768),
        }
        target = [5, 6, 7, 8]
        reference = [Hit(100, 2, 2, "circle"), Hit(200, 64, 64, "circle")]
        windows = [(prefix, {"encoder_outputs": encoded, "aux_features": aux}, target, reference)]

        # Zero gates: all auxiliary modes match lora_only exactly.
        zero_res = evaluate_ablation(model, windows, Tokens(), args.data, samples_per_window=2, seed=42)
        self.assertEqual(list(zero_res), ["base", "lora_only", "lora+parakeet", "lora+muscriptor", "full"])
        for mode in ("lora+parakeet", "lora+muscriptor", "full"):
            self.assertAlmostEqual(zero_res[mode]["nll"], zero_res["lora_only"]["nll"], places=6)
            self.assertAlmostEqual(zero_res[mode]["reward"], zero_res["lora_only"]["reward"], places=6)

        # Nonzero gates: individual branches shift NLL and report positive relative RMS.
        with torch.no_grad():
            model.audio_fusion.gates["parakeet"].fill_(0.8)
            model.audio_fusion.gates["muscriptor"].fill_(-0.6)
        active_res = evaluate_ablation(model, windows, Tokens(), args.data, samples_per_window=2, seed=42)
        self.assertNotAlmostEqual(active_res["lora+parakeet"]["nll"], active_res["lora_only"]["nll"], places=5)
        self.assertNotAlmostEqual(active_res["lora+muscriptor"]["nll"], active_res["lora_only"]["nll"], places=5)
        self.assertGreater(active_res["full"]["relative_rms"]["parakeet"], 0)
        self.assertGreater(active_res["full"]["relative_rms"]["muscriptor"], 0)
        table = format_eval_table(active_res)
        self.assertIn("lora+parakeet", table)
        self.assertIn("lora+muscriptor", table)
        self.assertIn("full", table)

        # Unwrap restores exact base weights with no residual PEFT or fusion attributes.
        clean = unwrap_base_model(model)
        self.assertFalse(hasattr(clean, "audio_fusion"))
        self.assertFalse(hasattr(clean, "peft_config"))
        for k, v in snap.items():
            torch.testing.assert_close(clean.state_dict()[k], v)
        # Re-evaluating plain unwrapped base works without disable_adapter.
        plain_windows = [(prefix, {"encoder_outputs": encoded}, target, reference)]
        plain_res = evaluate_windows(clean, plain_windows, Tokens(), args.data, samples_per_window=2, seed=42, disable_adapter=True)
        self.assertAlmostEqual(plain_res["nll"], zero_res["base"]["nll"], places=6)

    def test_track_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"BeatmapSetId": [1, 1, 2, 3, 4, 5]}).to_parquet(root / "metadata.parquet")
            self.assertEqual(
                resolve_track_splits(root, train_tracks=3, eval_tracks=2, eval_start=None, eval_only=False),
                (3, 3, 5),
            )
            self.assertEqual(
                resolve_track_splits(root, train_tracks=10, eval_tracks=2, eval_start=None, eval_only=True),
                (5, 0, 2),
            )
            self.assertEqual(
                resolve_track_splits(root, train_tracks=10, eval_tracks=2, eval_start=3, eval_only=True),
                (5, 3, 5),
            )
            with self.assertRaises(ValueError):
                resolve_track_splits(root, train_tracks=4, eval_tracks=2, eval_start=2, eval_only=False)
            with self.assertRaises(ValueError):
                resolve_track_splits(root, train_tracks=5, eval_tracks=2, eval_start=None, eval_only=False)

    def test_sft_warmup_and_independent_clipping(self):
        torch.manual_seed(19)
        batch = dict(
            labels=torch.tensor([[-100, 3, -100, 5, 6, 7, 8, -100, -100]]),
            decoder_input_ids=torch.tensor([[1, 1, 3, 1, 5, 6, 7, 0, 0]]),
            frames=torch.ones(1, 4, 16),
        )
        dec_in, labels, cond = sft_window(batch)
        self.assertEqual(dec_in.shape, (1, 7))
        self.assertEqual(labels.shape, (1, 7))
        self.assertIn("frames", cond)
        self.assertIsNone(sft_window({"labels": torch.tensor([[-100, 5, -100]]), "decoder_input_ids": torch.tensor([[1, 1, 0]])}))

        # Verify scalar gate clipping does not shrink LoRA or projection gradients.
        lora_p = torch.nn.Parameter(torch.zeros(2, 2))
        proj_p = torch.nn.Parameter(torch.zeros(2, 2))
        gate_p = torch.nn.Parameter(torch.zeros(()))
        lora_p.grad = torch.full((2, 2), 0.2)   # norm = 0.4 < 1.0
        proj_p.grad = torch.full((2, 2), 0.25)  # norm = 0.5 < 1.0
        gate_p.grad = torch.tensor(10.0)        # norm = 10.0 > 1.0
        total_g, lora_g, proj_g, gate_g = _clip_param_groups([lora_p], [proj_p], [gate_p], max_norm=1.0)
        self.assertAlmostEqual(lora_g, 0.4, places=5)
        self.assertAlmostEqual(proj_g, 0.5, places=5)
        self.assertAlmostEqual(gate_g, 10.0, places=5)
        self.assertGreater(total_g, 10.0)
        torch.testing.assert_close(lora_p.grad, torch.full((2, 2), 0.2))
        torch.testing.assert_close(proj_p.grad, torch.full((2, 2), 0.25))
        self.assertAlmostEqual(gate_p.grad.item(), 1.0, places=5)

        # Fusion-only SFT with AdamW leaves LoRA untouched while training gates & projections.
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(
            base, args, names=["parakeet", "muscriptor"], decoder_only=False, device="cpu"
        )
        lora_params, _, _ = parameter_groups(model)
        lora_before = [p.detach().clone() for p in lora_params]
        with torch.no_grad():
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        examples = [
            (
                dec_in,
                labels,
                {
                    "encoder_outputs": encoded,
                    "aux_features": {
                        "parakeet": torch.randn(1, 3, 1024),
                        "muscriptor": torch.randn(1, 3, 768),
                    },
                },
            )
            for _ in range(2)
        ]

        optimizers, base_lrs = build_sft_optimizers(
            model, target="fusion", optim="adamw", proj_lr=1e-2, gate_lr=5e-2
        )
        self.assertEqual(len(optimizers), 1)
        first = sft_step(model, optimizers, examples, 0)
        self.assertGreater(first.loss, 0)
        self.assertEqual(first.lora_grad_norm, 0.0)
        self.assertGreater(first.gate_grad_norm, 0.0)
        self.assertEqual(first.tokens, 10)
        # Second step now has non-zero gates, so projections also receive gradients.
        set_cosine_lrs(optimizers, base_lrs, 1, 3)
        second = sft_step(model, optimizers, examples, 0)
        self.assertGreater(second.proj_grad_norm, 0.0)
        for before, param in zip(lora_before, lora_params):
            torch.testing.assert_close(before, param)

        # Muon + AdamW hybrid SFT with target="all" updates both 2D matrices and scalar gates.
        muon_opts, muon_base_lrs = build_sft_optimizers(
            model, target="all", optim="muon", lr=1e-2, proj_lr=1e-2, gate_lr=5e-2
        )
        self.assertEqual(len(muon_opts), 2)
        self.assertIsInstance(muon_opts[0], torch.optim.Muon)
        self.assertIsInstance(muon_opts[1], torch.optim.AdamW)
        set_cosine_lrs(muon_opts, muon_base_lrs, 0, 2)
        muon_metrics = sft_step(model, muon_opts, examples, 0)
        self.assertGreater(muon_metrics.lora_grad_norm, 0.0)
        self.assertGreater(muon_metrics.proj_grad_norm, 0.0)
        self.assertTrue(any(not torch.equal(b, p) for b, p in zip(lora_before, lora_params)))

    def test_ranked_statuses_parsing(self):
        self.assertEqual(resolve_ranked_statuses(None, is_lazer=True), [1, 2, 3, 4])
        self.assertIsNone(resolve_ranked_statuses(None, is_lazer=False))
        self.assertIsNone(resolve_ranked_statuses("all", is_lazer=True))
        self.assertEqual(parse_ranked_statuses("ranked,qualified,loved"), [1, 3, 4])
        self.assertEqual(parse_ranked_statuses("rql"), [1, 2, 3, 4])
        self.assertEqual(parse_ranked_statuses("1, 2, 3, 4"), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            parse_ranked_statuses("ranked,bogus")

    def test_fusion_mlp_and_decoder_all_lora_scope(self):
        torch.manual_seed(23)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(
            base,
            args,
            names=["parakeet", "muscriptor"],
            decoder_only=True,
            device="cpu",
            fusion_proj="mlp",
            lora_scope="decoder_all",
        )
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(any(".decoder." in n and ".fc1." in n for n in trainable_names))
        self.assertTrue(any(".decoder." in n and ".fc2." in n for n in trainable_names))
        self.assertFalse(any(".encoder." in n for n in trainable_names))
        self.assertEqual(model.audio_fusion.proj_type, "mlp")

        hidden = torch.randn(1, 4, base.config.hidden_size)
        aux = {"parakeet": torch.randn(1, 3, 1024), "muscriptor": torch.randn(1, 3, 768)}
        torch.testing.assert_close(model.audio_fusion(hidden, aux), hidden)
        with torch.no_grad():
            model.audio_fusion.gates["parakeet"].fill_(0.25)
            model.audio_fusion.gates["muscriptor"].fill_(-0.2)
        out = model.audio_fusion(hidden, aux)
        stats = model.audio_fusion.stats(hidden, aux)
        self.assertGreater(stats["parakeet"]["proj_norm"], 0.0)
        self.assertGreater(stats["parakeet"]["relative_rms"], 0.0)

        with TemporaryDirectory() as tmp:
            model.audio_fusion.save(tmp)
            from mapperatorinator.conditioning.auxiliary import load_fusion
            clean = tiny_base()
            load_fusion(clean, tmp, trainable=False)
            self.assertEqual(clean.audio_fusion.proj_type, "mlp")
            torch.testing.assert_close(clean.audio_fusion(hidden, aux), out)

    def test_sft_map_only_masking_rest_window_and_rhythm_weight(self):
        # Timing tokens (before MAP_SOS=3) and trailing tokens (after MAP_EOS=4) are masked out.
        batch = dict(
            decoder_input_ids=torch.tensor([[1, 8, 8, 3, 5, 6, 7, 8, 4, 1, 2]]),
            labels=torch.tensor([[8, 8, 3, 5, 6, 7, 8, 4, 1, 2, -100]]),
            frames=torch.ones(1, 4, 16),
        )
        dec_in, labels, _ = sft_window(batch, Tokens(), map_only=True)
        self.assertEqual(labels[0, :3].tolist(), [-100, -100, -100])
        self.assertEqual(labels[0, 3:].tolist(), [5, 6, 7, 8, 4])
        self.assertEqual(dec_in.shape, labels.shape)

        # Rest window: single supervised MAP_EOS token right after MAP_SOS must be preserved.
        rest_batch = dict(
            decoder_input_ids=torch.tensor([[1, 8, 3, 4, 2]]),
            labels=torch.tensor([[8, 3, 4, 2, -100]]),
            frames=torch.ones(1, 4, 16),
        )
        r_in, r_labels, _ = sft_window(rest_batch, Tokens(), map_only=True)
        self.assertEqual(r_labels[0].tolist(), [-100, -100, 4])
        self.assertEqual(r_in.shape, (1, 3))

        # Rhythm-weighted SFT step runs cleanly and updates parameters.
        torch.manual_seed(31)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(base, args, names=[], decoder_only=True, device="cpu")
        with torch.no_grad():
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        opts, _ = build_sft_optimizers(model, target="all", optim="adamw", lr=1e-2)
        m = sft_step(
            model,
            opts,
            [(dec_in, labels, {"encoder_outputs": encoded})],
            0,
            rhythm_weight=3.0,
            rhythm_token_range=(5, 6),
        )
        self.assertGreater(m.loss, 0.0)
        self.assertEqual(m.tokens, 5)

        # Token-normalized loss: mixing a 5-token example and a 1-token rest example weights by total tokens (6),
        # not per-example mean (which would give the 1-token rest window 50% of the batch gradient).
        with torch.no_grad():
            l_map = torch.nn.functional.cross_entropy(
                model(encoder_outputs=encoded, decoder_input_ids=dec_in, decoder_attention_mask=dec_in.ne(0)).logits.float().reshape(-1, 9),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
            l_rest = torch.nn.functional.cross_entropy(
                model(encoder_outputs=encoded, decoder_input_ids=r_in, decoder_attention_mask=r_in.ne(0)).logits.float().reshape(-1, 9),
                r_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
        m_mix = sft_step(
            model,
            opts,
            [(dec_in, labels, {"encoder_outputs": encoded}), (r_in, r_labels, {"encoder_outputs": encoded})],
            0,
        )
        self.assertEqual(m_mix.tokens, 6)
        self.assertAlmostEqual(m_mix.loss, (l_map + l_rest) / 6.0, places=5)

        # MapperatorinatorConfig preserves configured label_smoothing instead of hardcoding 0.0.
        from unittest.mock import patch
        from mapperatorinator.model.configuration_mapperatorinator import MapperatorinatorConfig
        backbone = VarWhisperConfig(d_model=16, encoder_layers=1, decoder_layers=1,
                                    encoder_attention_heads=2, decoder_attention_heads=2,
                                    encoder_ffn_dim=32, decoder_ffn_dim=32)
        with patch.object(VarWhisperConfig, "from_pretrained", return_value=backbone):
            cfg = MapperatorinatorConfig(
                backbone_model_name="OliBomby/varwhisper-small",
                label_smoothing=0.15,
                attn_implementation="sdpa",
            )
        self.assertAlmostEqual(cfg.label_smoothing, 0.15, places=6)

    def test_rhythm_stacking_reward_penalizes_burst_spam_and_general_stacking(self):
        from mapperatorinator.rl.grpo import Hit, reward_breakdown

        # Clean 1/2-beat reference (200 ms spacing, well-spaced ~3R positions).
        ref = [Hit(1000 + i * 200, 80 + (i % 4) * 110, 90 + (i // 4) * 90, "circle") for i in range(16)]
        exact = reward_breakdown(ref, 0, ref, use_rosu=False)
        self.assertAlmostEqual(exact["rhythm"], 1.0, places=6)
        self.assertAlmostEqual(exact["flow"], 1.0, places=6)
        self.assertAlmostEqual(exact["total"], 1.0, places=6)

        # Unsolicited 1/4-beat doubles/triples/streams spam on the same time range.
        spam = []
        for i in range(8):
            t0 = 1000 + i * 400
            for j in range(4):
                spam.append(Hit(t0 + j * 90, 80 + ((i + j) % 4) * 100, 100 + (i % 3) * 90, "circle"))
        bd_spam = reward_breakdown(spam, 0, ref, use_rosu=False)
        self.assertGreater(bd_spam["fast_rate"], 0.6)
        self.assertLess(bd_spam["rhythm"], 0.4)

        # Non-zero-px (20px ≈ 0.55R) overlapping stacks on normal 1/2-beat gaps must ALSO be sharply penalized.
        sloppy_overlap = [
            Hit(1000 + i * 200, 200 + (i % 2) * 20, 180 + ((i // 2) % 2) * 15, "circle")
            for i in range(16)
        ]
        bd_sloppy = reward_breakdown(sloppy_overlap, 0, ref, use_rosu=False)
        self.assertGreater(bd_sloppy["stack_rate"], 0.8)
        self.assertLess(bd_sloppy["rhythm"], 0.25)
        self.assertLess(bd_sloppy["flow"], 0.7)

        # Identical burst timings, but collapsed into tight overlaps (<0.5R) vs spaced stream (>1.5R).
        spaced_burst = [
            Hit(1000 + i * 90, 40 + (i % 7) * 65, 140 + (i // 7) * 80, "circle")
            for i in range(10)
        ]
        tight_burst = [
            Hit(1000 + i * 90, 200 + (i % 2) * 18, 180, "circle")
            for i in range(10)
        ]
        bd_spaced = reward_breakdown(spaced_burst, 0, spaced_burst, use_rosu=False)
        bd_tight = reward_breakdown(tight_burst, 0, spaced_burst, use_rosu=False)
        self.assertAlmostEqual(bd_spaced["rhythm"], 1.0, places=6)
        self.assertGreater(bd_tight["stack_rate"], 0.9)
        self.assertLess(bd_tight["rhythm"], 0.25)
        self.assertLess(bd_tight["total"], bd_spaced["total"] - 0.15)

        # Slider-tail stacking: placing the next circle directly on top of a slider's tail is caught!
        clean_slider_seq = [
            Hit(1000, 100, 100, "slider_head", end_ms=1300, end_x=300, end_y=100, slides=1, curve=((100.0, 100.0), (300.0, 100.0)), curve_type="L"),
            Hit(1500, 300, 260, "circle"),
            Hit(1700, 140, 260, "circle"),
        ]
        tail_stacked_seq = [
            Hit(1000, 100, 100, "slider_head", end_ms=1300, end_x=300, end_y=100, slides=1, curve=((100.0, 100.0), (300.0, 100.0)), curve_type="L"),
            Hit(1500, 305, 105, "circle"),  # stacked onto slider tail (300, 100), far from slider head (100, 100)!
            Hit(1700, 140, 260, "circle"),
        ]
        bd_clean_s = reward_breakdown(clean_slider_seq, 0, clean_slider_seq, use_rosu=False)
        bd_tail_s = reward_breakdown(tail_stacked_seq, 0, clean_slider_seq, use_rosu=False)
        self.assertAlmostEqual(bd_clean_s["stack_rate"], 0.0, places=6)
        self.assertGreater(bd_tail_s["stack_rate"], 0.4)
        self.assertLess(bd_tail_s["rhythm"], 0.5)

    def test_equal_time_span_truncation_vs_premature_eos(self):
        from mapperatorinator.rl.grpo import is_truncated

        ref = [Hit(1000 + i * 200, 80 + (i % 4) * 110, 90 + (i // 4) * 90, "circle") for i in range(12)]
        first_half = ref[:6]

        # When token-truncated (hit token budget without EOS), comparing on the shared time span
        # must NOT penalize the candidate for unreached later reference objects.
        bd_trunc = reward_breakdown(first_half, 0, ref, use_rosu=False, truncated=True)
        self.assertAlmostEqual(bd_trunc["timing"], 1.0, places=6)
        self.assertAlmostEqual(bd_trunc["density"], 1.0, places=6)
        self.assertAlmostEqual(bd_trunc["total"], 1.0, places=6)

        # Premature MAP_EOS (truncated=False) MUST still be penalized against the full reference.
        bd_eos = reward_breakdown(first_half, 0, ref, use_rosu=False, truncated=False)
        self.assertLess(bd_eos["density"], 0.6)
        self.assertLess(bd_eos["timing"], 0.7)
        self.assertLess(bd_eos["total"], bd_trunc["total"] - 0.15)

        tok = Tokens()
        self.assertTrue(is_truncated(torch.tensor([5, 6, 7, 8]), tok, 4))
        self.assertFalse(is_truncated(torch.tensor([5, 6, 7, 4]), tok, 4))  # MAP_EOS
        self.assertFalse(is_truncated(torch.tensor([5, 6, 7, 2]), tok, 4))  # EOS
        self.assertFalse(is_truncated(torch.tensor([5, 6]), tok, 4))       # shorter than budget

    def test_monotonic_time_shift_sampling(self):
        class MonoTokens(Tokens):
            sos_id = 1
            event_start = {E.TIME_SHIFT: 5}
            event_end = {E.TIME_SHIFT: 9}  # tokens 5, 6, 7, 8 represent increasing TIME_SHIFT

        torch.manual_seed(77)
        base = tiny_base().eval()
        # Prefix ends with TIME_SHIFT token 7 after MAP_SOS (3) -> tokens 5 and 6 must be masked!
        prefix = torch.tensor([[1, 3, 7]])
        cond = {"input_features": torch.ones(1, 4, 16)}
        gen = torch.Generator(device="cpu").manual_seed(123)
        draws = sample(base, prefix, cond, MonoTokens(), 12, 8, gen, temperature=1.0, top_p=1.0, monotonic_time=True)
        for row in draws:
            last_ts = 7
            for tok in row.tolist():
                if 5 <= tok < 9:
                    self.assertGreaterEqual(tok, last_ts)
                    last_ts = tok

    def test_graph_sampling_failure_warns_and_restarts_cleanly(self):
        class MonoTokens(Tokens):
            sos_id = 1
            event_start = {E.TIME_SHIFT: 5}
            event_end = {E.TIME_SHIFT: 9}

        base = tiny_base().eval()
        with torch.no_grad():
            base.proj_out.weight.zero_()  # uniform logits: the graph attempt below decides which tokens it picks
        prefix = torch.tensor([[1, 3, 5]])
        encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        cond = {"encoder_outputs": encoded}

        class FailingDecoder:
            static_enc_hidden = encoded.last_hidden_state.detach().expand(16, -1, -1)

            def set_encoder_hidden(self, hidden):
                pass

            def replay(self, token, step_pos):
                raise RuntimeError("replay failed")

        cache = get_cache(base, 16, 1, 1.0, max_cache_len=16)
        output = StringIO()
        with patch.object(grpo, "_can_use_grpo_graph", return_value=True), \
                patch.object(grpo, "_get_grpo_graph_decoder", return_value=(FailingDecoder(), cache)), \
                patch.object(grpo, "_grpo_graph_unsupported", False), redirect_stdout(output):
            draws = sample(base, prefix, cond, MonoTokens(), 16, 1 + 1, torch.Generator().manual_seed(0),
                           temperature=1.0, top_p=1.0)
            self.assertTrue(grpo._grpo_graph_unsupported)
        self.assertIn("RuntimeError: replay failed", output.getvalue())

        # The first attempt consumed one draw. The eager retry must match a fresh run from that generator state,
        # i.e. it must not inherit TIME_SHIFT positions from the abandoned attempt.
        generator = torch.Generator().manual_seed(0)
        torch.multinomial(torch.ones(16, 9), 1, generator=generator)
        fresh = sample(base, prefix, cond, MonoTokens(), 16, 2, generator, temperature=1.0, top_p=1.0)
        self.assertEqual([r.tolist() for r in draws], [r.tolist() for r in fresh])

    def test_grpo_noise_floor_and_persistent_anchor(self):
        from mapperatorinator.rl.grpo import REF_ANCHOR_FILENAME, RefPolicySnapshot
        from mapperatorinator.beatmap.metrics import hits_to_osu_content, osu_content_stack_metrics

        torch.manual_seed(91)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, names, _ = load_or_init_model(
            base, args, names=["parakeet"], decoder_only=False, device="cpu"
        )
        opt = build_optimizer(model, lr=1e-4, proj_lr=1e-4, gate_lr=1e-3)
        prefix = torch.tensor([[1, 3]])
        with torch.no_grad():
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        features = {"encoder_outputs": encoded, "aux_features": {"parakeet": torch.randn(1, 3, 1024)}}
        group = [torch.tensor([5]), torch.tensor([6])]

        # Near-tie rewards (std=0.005 < min_std=0.02) must skip optimization instead of amplifying noise.
        near_tie = update(model, opt, prefix, features, group, [0.500, 0.510], 0, 0.04, 1)
        self.assertFalse(near_tie.updated)
        self.assertFalse(opt.state)

        # Save persistent KL anchor before policy drifts, then mutate weights and verify reload restores original anchor.
        anchor = RefPolicySnapshot(model)
        lp_anchor = log_probs(model, prefix, features, group[0], 0).detach()
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            anchor.save(ckpt)
            self.assertTrue((ckpt / REF_ANCHOR_FILENAME).is_file())
            with torch.no_grad():
                model.audio_fusion.gates["parakeet"].fill_(0.7)
            lp_drifted = log_probs(model, prefix, features, group[0], 0).detach()

            reloaded = RefPolicySnapshot.load(model, ckpt)
            self.assertIsNotNone(reloaded)
            with reloaded.active():
                torch.testing.assert_close(log_probs(model, prefix, features, group[0], 0).detach(), lp_anchor)
            torch.testing.assert_close(log_probs(model, prefix, features, group[0], 0).detach(), lp_drifted)

            # Persist best_grpo_reward and best_sft_nll alongside grpo_state.pt.
            pending = []
            save_checkpoint(
                ckpt, model, opt, args,
                groups=40, updates=30, seed=42, names=names, generator=None, pending_metrics=pending,
                best_grpo_reward=0.5141, best_sft_nll=1.4488,
            )
            st = load_training_state(ckpt)
            self.assertAlmostEqual(st["best_grpo_reward"], 0.5141, places=5)
            self.assertAlmostEqual(st["best_sft_nll"], 1.4488, places=5)

        # osu_content_stack_metrics catches stacked slider tails in serialized .osu content.
        clean_osu = hits_to_osu_content([
            Hit(1000, 100, 100, "slider_head", end_ms=1300, end_x=300, end_y=100, slides=1, curve=((100.0, 100.0), (300.0, 100.0)), curve_type="L"),
            Hit(1500, 300, 260, "circle"),
        ])
        stacked_osu = hits_to_osu_content([
            Hit(1000, 100, 100, "slider_head", end_ms=1300, end_x=300, end_y=100, slides=1, curve=((100.0, 100.0), (300.0, 100.0)), curve_type="L"),
            Hit(1500, 304, 104, "circle"),
        ])
        self.assertEqual(osu_content_stack_metrics(clean_osu)["overlap_1r"], 0.0)
        self.assertEqual(osu_content_stack_metrics(stacked_osu)["overlap_1r"], 1.0)

    def test_sft_distance_aware_soft_targets(self):
        from mapperatorinator.rl.grpo import SoftTargetSpec, _per_token_sft_nll

        # Vocab size 15: TIME_SHIFT in [2, 5), POS (2x2 grid, width=2) in [5, 9), CIRCLE=10.
        spec = SoftTargetSpec(time_range=(2, 5), pos_range=(5, 9), pos_width=2, time_alpha=0.10, pos_alpha=0.20)
        # Predict neighbor of target TIME_SHIFT (target=3, neighbor=4 vs far token=12) and neighbor of POS (target=5 -> (0,0), right=6, down=7 vs diagonal=8).
        logits_near = torch.zeros(3, 15)
        logits_far = torch.zeros(3, 15)
        logits_near[0, 4] = 5.0  # +1 tick TIME_SHIFT neighbor
        logits_far[0, 12] = 5.0  # unrelated token
        logits_near[1, 6] = 5.0  # orthogonal POS neighbor (1, 0)
        logits_far[1, 8] = 5.0   # diagonal POS cell (1, 1)
        logits_near[2, 11] = 5.0 # non-smoothed token (target=10)
        logits_far[2, 12] = 5.0
        labels = torch.tensor([3, 5, 10])

        nll_near = _per_token_sft_nll(logits_near, labels, soft_targets=spec)
        nll_far = _per_token_sft_nll(logits_far, labels, soft_targets=spec)
        self.assertLess(nll_near[0].item(), nll_far[0].item())
        self.assertLess(nll_near[1].item(), nll_far[1].item())
        # Non-TIME_SHIFT / non-POS token stays exact one-hot (both misses equal).
        self.assertAlmostEqual(nll_near[2].item(), nll_far[2].item(), places=5)

    def test_batched_log_probs_matches_sequential_and_base_cache(self):
        from mapperatorinator.rl.grpo import batched_log_probs, evaluate_against_base

        torch.manual_seed(101)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base = tiny_base()
        model, _, _ = load_or_init_model(
            base, args, names=["parakeet"], decoder_only=False, device="cpu"
        )
        prefix = torch.tensor([[1, 3]])
        with torch.no_grad():
            encoded = base.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
        cond = {"encoder_outputs": encoded, "aux_features": {"parakeet": torch.randn(1, 3, 1024)}}
        group = [torch.tensor([5, 6, 7]), torch.tensor([5, 8]), torch.tensor([6, 7, 8, 4])]

        with torch.no_grad():
            batched, lengths = batched_log_probs(model, prefix, cond, group, 0)
            self.assertEqual(lengths, [3, 2, 4])
            for i, actions in enumerate(group):
                seq = log_probs(model, prefix, cond, actions, 0)
                torch.testing.assert_close(batched[i, :len(actions)], seq, atol=1e-5, rtol=1e-5)

        # base_cache reuses stock V32 evaluation cleanly across repeated calls.
        windows = [(prefix, cond, [5, 6, 7, 8], [Hit(100, 2, 2, "circle"), Hit(200, 64, 64, "circle")])]
        cache = {}
        r1 = evaluate_against_base(model, windows, Tokens(), args.data, samples_per_window=2, seed=42, base_cache=cache)
        self.assertIn("base", cache)
        self.assertIn("full", r1)
        r2 = evaluate_against_base(model, windows, Tokens(), args.data, samples_per_window=2, seed=42, base_cache=cache)
        self.assertAlmostEqual(r1["base"]["nll"], r2["base"]["nll"], places=6)
        self.assertAlmostEqual(r1["full"]["nll"], r2["full"]["nll"], places=6)

    def test_batched_sft_step_matches_sequential(self):
        torch.manual_seed(202)
        args = load_config(Path("."), 1, "cpu")
        args.lora.update(r=2, lora_alpha=4)
        base1 = tiny_base()
        model1, _, _ = load_or_init_model(base1, args, names=["parakeet"], decoder_only=False, device="cpu")
        with torch.no_grad():
            model1.audio_fusion.gates["parakeet"].fill_(0.2)
        model2 = deepcopy(model1)

        with torch.no_grad():
            enc1 = base1.get_encoder()(input_features=torch.ones(1, 4, 16), return_dict=True)
            enc2 = base1.get_encoder()(input_features=torch.full((1, 4, 16), 0.5), return_dict=True)
        examples = [
            (torch.tensor([[1, 3, 5, 6, 7, 8]]), torch.tensor([[-100, -100, 5, 6, 7, 4]]),
             {"encoder_outputs": enc1, "aux_features": {"parakeet": torch.randn(1, 3, 1024)}}),
            (torch.tensor([[1, 3, 4]]), torch.tensor([[-100, 4, -100]]),
             {"encoder_outputs": enc2, "aux_features": {"parakeet": torch.randn(1, 4, 1024)}}),
            (torch.tensor([[1, 3, 5, 6]]), torch.tensor([[-100, -100, 5, 8]]),
             {"encoder_outputs": enc1, "aux_features": {"parakeet": torch.randn(1, 3, 1024)}}),
        ]
        opts1, _ = build_sft_optimizers(model1, target="all", optim="adamw", lr=1e-3, proj_lr=1e-3, gate_lr=1e-3)
        opts2, _ = build_sft_optimizers(model2, target="all", optim="adamw", lr=1e-3, proj_lr=1e-3, gate_lr=1e-3)
        m_seq = sft_step(model1, opts1, examples, 0, microbatch_size=1)
        m_bat = sft_step(model2, opts2, examples, 0, microbatch_size=4)
        self.assertAlmostEqual(m_seq.loss, m_bat.loss, places=5)
        self.assertEqual(m_seq.tokens, m_bat.tokens)
        for (_, p1), (_, p2) in zip(model1.named_parameters(), model2.named_parameters()):
            if p1.requires_grad:
                torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
