"""Small offline CPU tests with random weights and synthetic audio."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import ParakeetEncoderConfig, ParakeetEncoder, ParakeetFeatureExtractor
from muscriptor.transcription_model import TranscriptionModel, _build_model, _ModelConfig
from muscriptor.tokenizer.mt3 import MT3Tokenizer
from mapperatorinator.conditioning.auxiliary import Features, Fusion, SOURCES, load_fusion, music_states, parakeet, read_fusion_sources
from mapperatorinator.model.configuration_mapperatorinator import MapperatorinatorConfig, VarWhisperConfig
from mapperatorinator.model.modeling_mapperatorinator import Mapperatorinator


class AuxiliaryTests(unittest.TestCase):
    @torch.no_grad()
    def test_inference(self):
        backbone = VarWhisperConfig(d_model=16, encoder_layers=1, decoder_layers=1,
                                    encoder_attention_heads=2, decoder_attention_heads=2,
                                    encoder_ffn_dim=32, decoder_ffn_dim=32)
        with patch.object(VarWhisperConfig, "from_pretrained", return_value=backbone):
            config = MapperatorinatorConfig(
                backbone_model_name="OliBomby/varwhisper-small", vocab_size_in=16, vocab_size_out=16,
                src_seq_len=16, tgt_seq_len=16, n_mels=4, n_fft=256, hop_length=128,
                project_encoder_input=False, spectrogram_implementation="torchaudio",
                attn_implementation="sdpa")
        model = Mapperatorinator(config).eval()
        audio = torch.randn(1, 15 * 128)
        ids = torch.tensor([[1, 3]])
        before = model(frames=audio, decoder_input_ids=ids).logits
        model.audio_fusion = Fusion(["muscriptor"], 16)
        model.audio_features = lambda frames: {"muscriptor": torch.ones(1, 3, 768).tril()}
        torch.testing.assert_close(before, model(frames=audio, decoder_input_ids=ids).logits)
        model.audio_fusion.gates["muscriptor"].fill_(.5)
        encoded = model.get_encoder()(audio, return_dict=True)
        direct = model(frames=audio, decoder_input_ids=ids).logits
        self.assertFalse(torch.equal(before, direct))
        torch.testing.assert_close(direct, model(encoder_outputs=encoded, decoder_input_ids=ids).logits)

    def test_music_prefix(self):
        device = torch.device("cpu")
        model = _build_model(device, _ModelConfig(dim=16, num_heads=2, num_layers=1, card=16))
        tokenizer = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
        transcriber = TranscriptionModel(model.eval(), tokenizer, device)
        with torch.no_grad():
            features = music_states(transcriber, torch.randn(80001))
        self.assertEqual(features.shape, (501, 16))
        self.assertTrue(features.isfinite().all())

    def test_speech(self):
        cfg = ParakeetEncoderConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                    intermediate_size=32, subsampling_conv_channels=4, num_mel_bins=80)
        encoder = ParakeetEncoder(cfg)
        with patch("transformers.ParakeetForCTC.from_pretrained", return_value=SimpleNamespace(encoder=encoder)), \
             patch.object(ParakeetFeatureExtractor, "from_pretrained", return_value=ParakeetFeatureExtractor(feature_size=80)):
            extract = parakeet(torch.device("cpu"))
            features = extract(torch.randn(16000))
        self.assertEqual(features.size(1), 16)
        self.assertFalse(features.requires_grad)

    def test_cache_and_fusion(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frames = torch.randn(2, 100)
            store = Features(SOURCES, directory)
            store.providers = {n: lambda x, d=d: torch.randn(4, d) for n, (_, _, d) in SOURCES.items()}
            inputs = store(frames)
            cold = Features(SOURCES, directory, require_cached=True)
            torch.testing.assert_close(cold(frames), inputs)
            self.assertFalse(cold.providers)
            with self.assertRaises(FileNotFoundError):
                cold(frames + 1)
            hidden = torch.randn(2, 11, 16)
            fusion = Fusion(SOURCES, 16)
            self.assertTrue(torch.equal(hidden, fusion(hidden, inputs)))
            fusion(hidden, inputs).square().mean().backward()
            for gate in fusion.gates.values():
                self.assertNotEqual(gate.grad.item(), 0)
                with torch.no_grad():
                    gate.fill_(.5)
            fusion.save(directory)
            self.assertEqual(read_fusion_sources(directory), list(SOURCES))
            with TemporaryDirectory() as empty:
                self.assertIsNone(read_fusion_sources(empty))

            # Active-subset ablation and branch RMS diagnostics.
            torch.testing.assert_close(fusion(hidden, inputs, active=()), hidden)
            singles = [fusion(hidden, inputs, active=(name,)) for name in SOURCES]
            both = fusion(hidden, inputs)
            for single in singles:
                self.assertFalse(torch.equal(single, hidden))
            expected = hidden + sum(single - hidden for single in singles)
            torch.testing.assert_close(both, expected)
            with self.assertRaises(KeyError):
                fusion(hidden, inputs, active=("unknown",))
            stats = fusion.stats(hidden, inputs)
            self.assertEqual(set(stats), set(SOURCES))
            for name in SOURCES:
                self.assertAlmostEqual(stats[name]["gate"], torch.tensor(.5).tanh().item(), places=6)
                self.assertGreater(stats[name]["proj_norm"], 0)
                self.assertGreater(stats[name]["relative_rms"], 0)

            target = SimpleNamespace(config=SimpleNamespace(hidden_size=16), device="cpu")
            load_fusion(target, directory)
            actual = target.audio_fusion(hidden, inputs)
            self.assertFalse(torch.equal(hidden, actual))
            torch.testing.assert_close(actual, fusion(hidden, inputs))
            self.assertTrue(all(not p.requires_grad for p in target.audio_fusion.parameters()))

            trainable_target = SimpleNamespace(config=SimpleNamespace(hidden_size=16), device="cpu")
            load_fusion(trainable_target, directory, trainable=True)
            self.assertTrue(all(p.requires_grad for p in trainable_target.audio_fusion.parameters()))
            torch.testing.assert_close(trainable_target.audio_fusion(hidden, inputs), both)

    def test_temporal_fusion_and_mlp_upgrade(self):
        torch.manual_seed(7)
        hidden = torch.randn(2, 12, 16)
        inputs = {
            "muscriptor": torch.randn(2, 6, 768),
            "topline": torch.randn(2, 6, 768),
        }
        # Fresh temporal fusion is an exact identity at step 0.
        temporal = Fusion(["muscriptor", "topline"], 16, proj_type="temporal")
        torch.testing.assert_close(temporal(hidden, inputs), hidden)
        # Empty active subset returns hidden unchanged even when temporal_gate != 0.
        with torch.no_grad():
            temporal.gates["muscriptor"].fill_(0.4)
            temporal.temporal_gate.fill_(0.5)
        torch.testing.assert_close(temporal(hidden, inputs, active=()), hidden)
        out = temporal(hidden, inputs)
        self.assertFalse(torch.equal(out, hidden))
        out.square().mean().backward()
        self.assertIsNotNone(temporal.temporal_gate.grad)
        self.assertNotEqual(temporal.temporal_gate.grad.item(), 0.0)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in temporal.frame_gates.parameters()))

        stats = temporal.stats(hidden, inputs)
        self.assertIn("temporal", stats)
        self.assertGreater(stats["temporal"]["relative_rms"], 0.0)

        # Save / load roundtrip preserves temporal fusion outputs.
        with TemporaryDirectory() as tmp:
            temporal.save(tmp)
            target = SimpleNamespace(config=SimpleNamespace(hidden_size=16), device="cpu")
            load_fusion(target, tmp, trainable=False)
            self.assertEqual(target.audio_fusion.proj_type, "temporal")
            torch.testing.assert_close(target.audio_fusion(hidden, inputs), out.detach())

        # Upgrading an existing trained MLP fusion via enable_temporal() is bit-exact at step 0.
        mlp = Fusion(["muscriptor", "topline"], 16, proj_type="mlp")
        with torch.no_grad():
            mlp.gates["muscriptor"].fill_(0.3)
            mlp.gates["topline"].fill_(-0.2)
        before = mlp(hidden, inputs).detach()
        mlp.enable_temporal()
        self.assertEqual(mlp.proj_type, "temporal")
        torch.testing.assert_close(mlp(hidden, inputs).detach(), before)

        # parameter_groups routes frame_gates & temporal_block to proj_params and temporal_gate to gate_params.
        from mapperatorinator.rl.grpo import build_sft_optimizers, parameter_groups
        wrapper = torch.nn.Module()
        wrapper.audio_fusion = mlp
        lora_p, proj_p, gate_p = parameter_groups(wrapper)
        self.assertEqual(lora_p, [])
        proj_ids = {id(x) for x in proj_p}
        gate_ids = {id(x) for x in gate_p}
        self.assertIn(id(mlp.temporal_gate), gate_ids)
        for p in mlp.temporal_block.parameters():
            self.assertIn(id(p), proj_ids)
        for p in mlp.frame_gates.parameters():
            self.assertIn(id(p), proj_ids)
        opts, _ = build_sft_optimizers(wrapper, target="fusion", optim="muon", proj_lr=1e-3, gate_lr=1e-2)
        self.assertEqual(len(opts), 2)


if __name__ == "__main__":
    unittest.main()
