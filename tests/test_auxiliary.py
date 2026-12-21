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


if __name__ == "__main__":
    unittest.main()
