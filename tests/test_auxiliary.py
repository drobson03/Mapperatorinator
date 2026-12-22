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
from mapperatorinator.conditioning.auxiliary import Features, Fusion, SOURCES, load_fusion, music_states, parakeet, read_fusion_sources, slice_song_track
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

    def test_song_windows_and_cache_layout(self):
        module = "mapperatorinator.conditioning.auxiliary"
        names = ["parakeet", "song_stems", "song_topline", "song_vocal", "muscriptor"]
        tracks = {}

        def extract(name, device, shared, path, speed):
            key = (name, path)
            if key in tracks:
                raise AssertionError(f"extracted twice: {key}")
            tracks[key] = torch.randn(600, SOURCES[name][2]).to(torch.bfloat16).float()
            return tracks[key], 6000.0

        with TemporaryDirectory() as tmp, patch(f"{module}._extract_song_feature_track", side_effect=extract):
            songs = [str(Path(tmp).resolve() / f"{i}.mp3") for i in range(3)]
            for i, song in enumerate(songs):
                Path(song).write_bytes(bytes([i]) * 100)
            frames = torch.zeros(1, 32000)
            starts = [-500.0, 0.0, 2500.0, 5000.0, 9000.0]

            def check(store):
                for start in starts:
                    for song in songs:
                        out = store(frames, audio_paths=[song], window_starts_ms=[start])
                        for name in names:
                            expected = slice_song_track(tracks[name, song], 6000.0, start, 32000)
                            self.assertTrue(torch.equal(out[name][0], expected))

            # Without a directory, more encoders and interleaved songs than the old 4-entry limit still extract once.
            check(Features(names))
            tracks.clear()
            # With one, windows are read from the file and nothing is kept in memory.
            store = Features(names, Path(tmp) / "cache")
            check(store)
            cold = Features(names, Path(tmp) / "cache", require_cached=True)
            check(cold)
            self.assertFalse(store._song_lru or cold._song_lru)

            # A tight memory budget still keeps every encoder of the current song.
            tracks.clear()
            tight = Features(names, song_cache_bytes=1)
            for song in songs[:2]:
                for start in starts:
                    tight(frames, audio_paths=[song], window_starts_ms=[start])
            self.assertEqual({key[1] for key in tight._song_lru}, {songs[1]})

        # Per-window caches keep the folder used before full-song tracks existed; misplaced ones are still found.
        with TemporaryDirectory() as tmp:
            store = Features(["muscriptor"], tmp)
            store.providers = {"muscriptor": lambda x: torch.randn(4, 768)}
            value = store(frames)["muscriptor"]
            revision = SOURCES["muscriptor"][1]
            folder = Path(tmp) / f"v1-muscriptor-{revision}"
            self.assertEqual(len(list(folder.glob("*.safetensors"))), 1)
            folder.rename(Path(tmp) / f"v1-song-muscriptor-{revision}")
            cold = Features(["muscriptor"], tmp, require_cached=True)
            self.assertTrue(torch.equal(cold(frames)["muscriptor"], value))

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
