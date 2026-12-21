"""Audio loading shared by datasets, inference and conditioning."""
from pathlib import Path
from typing import Any

import numpy as np
from pydub import AudioSegment
from scipy.signal import resample_poly

import numpy.typing as npt
from mapperatorinator.event import MILISECONDS_PER_SECOND


def load_audio_file(file: str, sample_rate: int, speed: float = 1.0, normalize: bool = True) -> npt.NDArray:
    """Load an audio file as a numpy time-series array

    The signals are resampled, converted to mono channel, and normalized.

    Args:
        file: Path to audio file.
        sample_rate: Sample rate to resample the audio.
        speed: Speed multiplier for the audio.
        normalize: If True, normalize the audio samples to the range [-1, 1].

    Returns:
        samples: Audio time series.
    """
    file = Path(file)
    audio = AudioSegment.from_file(file)
    audio.frame_rate = int(audio.frame_rate * speed)
    audio = audio.set_frame_rate(sample_rate)
    audio = audio.set_channels(1)
    samples = np.array(audio.get_array_of_samples()).astype(np.float32)
    return normalize_audio_samples(samples) if normalize else samples


def load_stereo_audio_file(file: str, sample_rate: int = 44100, speed: float = 1.0, normalize: bool = True) -> npt.NDArray:
    """Load an audio file as a stereo (2, L) float32 array at ``sample_rate``.

    Preserves stereo panning and high-frequency content for full-song source separation
    (e.g. 44.1 kHz stereo BS-RoFormer-SW).
    """
    file = Path(file)
    audio = AudioSegment.from_file(file)
    audio.frame_rate = int(audio.frame_rate * speed)
    audio = audio.set_frame_rate(sample_rate)
    audio = audio.set_channels(2)
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    if samples.size % 2 != 0:
        samples = samples[:-1]
    stereo = samples.reshape(-1, 2).T.copy()
    return normalize_audio_samples(stereo) if normalize else stereo


def load_web_audio(audio_decoder: Any, sample_rate: int, speed: float = 1.0, normalize: bool = True) -> npt.NDArray:
    """Load audio from a HuggingFace Audio decoder as a numpy time-series array.

    The signals are converted to float32, optionally speed-augmented, and normalized.

    Args:
        audio_decoder: HuggingFace Audio-decoded dict with 'array' and 'sampling_rate'.
        sample_rate: Target sample rate (should match the decoder's sampling_rate).
        speed: Speed multiplier for the audio. >1 is faster/shorter, <1 is slower/longer.
        normalize: If True, normalize the audio samples to the range [-1, 1].

    Returns:
        samples: Audio time series.
    """
    samples = audio_decoder.get_all_samples().data
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples[0]

    if speed != 1.0:
        # Resample as if the original rate were sample_rate * speed,
        samples = resample_poly(samples, sample_rate, int(sample_rate * speed)).astype(np.float32)

    return normalize_audio_samples(samples) if normalize else samples


def normalize_audio_samples(samples: npt.ArrayLike) -> npt.NDArray:
    samples = np.asarray(samples, dtype=np.float32)
    peak = np.max(np.abs(samples)) if samples.size > 0 else 0
    if peak > 0:
        samples = samples / peak
    return samples


def get_song_length(samples: npt.ArrayLike, sample_rate: int) -> float:
    # Length of the audio in milliseconds
    return len(samples) / sample_rate * MILISECONDS_PER_SECOND
