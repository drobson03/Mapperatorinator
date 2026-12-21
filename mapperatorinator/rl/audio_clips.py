"""Write synced WAV clips for the RLHF rater."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np


def write_wav_segment(path, wave_tensor, *, sample_rate=16000, start_ms=0, end_ms=None):
    """Write a mono 16-bit PCM WAV slice for browser playback."""
    audio = wave_tensor.detach().cpu().float().reshape(-1).numpy()
    start_idx = max(0, int(round(start_ms * sample_rate / 1000.0)))
    end_idx = len(audio) if end_ms is None else min(len(audio), int(round(end_ms * sample_rate / 1000.0)))
    segment = audio[start_idx:max(start_idx + 1, end_idx)]
    peak = float(np.max(np.abs(segment))) if len(segment) else 0.0
    if peak > 1.0:
        segment = segment / peak
    pcm = np.clip(segment * 32767.0, -32768.0, 32767.0).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return start_idx * 1000.0 / sample_rate, len(segment) * 1000.0 / sample_rate


def _atempo_chain(speed):
    """Build valid ffmpeg atempo filter chain (each stage in [0.5, 2.0])."""
    filters = []
    remaining = float(speed)
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-4:
        filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def extract_hq_audio_segment(
    path,
    source_audio_path,
    *,
    start_ms,
    end_ms,
    speed=1.0,
    fallback_wave=None,
    fallback_sample_rate=16000,
    fallback_start_ms=0,
    fallback_end_ms=None,
):
    """Extract a lossless full-quality stereo WAV slice from the original song via ffmpeg.

    Uses post-input `-ss` for sample-accurate seeking and PCM WAV output so browser
    playback has zero codec padding delay. Falls back to `write_wav_segment` if the
    source file or ffmpeg is unavailable.
    """
    path = Path(path)
    src = Path(source_audio_path) if source_audio_path else None
    duration_ms = max(100.0, float(end_ms) - float(start_ms))
    if src and src.is_file() and shutil.which("ffmpeg"):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Convert output timeline (possibly speed-augmented) back to original file seconds.
        src_start_s = max(0.0, float(start_ms) * float(speed) / 1000.0)
        src_dur_s = max(0.1, duration_ms * float(speed) / 1000.0)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ss",
            f"{src_start_s:.6f}",
            "-t",
            f"{src_dur_s:.6f}",
            "-vn",
        ]
        atempo = _atempo_chain(speed)
        if atempo:
            cmd.extend(["-filter:a", atempo])
        cmd.extend(["-c:a", "pcm_s16le"])
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / path.name
            res = subprocess.run(cmd + [str(temp)], capture_output=True, text=True)
            if res.returncode == 0 and temp.is_file() and temp.stat().st_size > 44:
                with wave.open(str(temp), "rb") as handle:
                    actual_dur_ms = handle.getnframes() * 1000.0 / max(1, handle.getframerate())
                os.replace(temp, path)
                return float(fallback_start_ms), actual_dur_ms
    if fallback_wave is None:
        raise RuntimeError(f"Failed to extract HQ audio from {source_audio_path} and no fallback wave provided")
    return write_wav_segment(
        path,
        fallback_wave,
        sample_rate=fallback_sample_rate,
        start_ms=fallback_start_ms,
        end_ms=fallback_end_ms,
    )
