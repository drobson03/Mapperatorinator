from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio.transforms


class MelSpectrogram(nn.Module):
    """Log-mel spectrogram (torchaudio + log1p), computed on the fly in fp32 on whatever device the model is on.

    n_frames = n_samples // hop_length + 1 (center padding by n_fft // 2 on both ends).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        n_mels: int = 128,
        hop_length: int = 128,
        f_min: int = 20,
        f_max: int = 8000,
        pad_mode: str = "reflect",
    ):
        super().__init__()
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            hop_length=hop_length,
            center=True,
            f_min=f_min,
            f_max=f_max,
            pad_mode=pad_mode,
        )

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        """(batch, n_samples) audio -> (batch, n_frames, n_mels) log-mel spectrogram."""
        return torch.log1p(self.transform(samples)).permute(0, 2, 1)

    def _apply(self, *args, **kwargs):
        super()._apply(*args, **kwargs)
        self.transform.to(torch.float32)  # Always run the STFT in fp32
        return self
