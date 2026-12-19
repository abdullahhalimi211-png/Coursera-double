from __future__ import annotations

import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 24000


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg not found. Run the setup script again.")
        return exe


def run_ffmpeg(args: list[str], input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args],
                          input=input_bytes, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + proc.stderr.decode("utf-8", "replace")[-1500:])
    return proc.stdout


def media_duration(path: Path) -> float:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr.decode("utf-8", "replace"))
    if not m:
        raise RuntimeError(f"Cannot read duration of {path}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def has_audio(path: Path) -> bool:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True)
    return "Audio:" in proc.stderr.decode("utf-8", "replace")


def decode_audio(path: Path, sr: int = SR, *, audio_stream: int | None = None) -> np.ndarray:
    args = ["-i", str(path)]
    if audio_stream is not None:
        args += ["-map", f"0:a:{audio_stream}"]
    raw = run_ffmpeg([*args, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype=np.float32).copy()


def change_tempo(samples: np.ndarray, factor: float, sr: int = SR) -> np.ndarray:
    if abs(factor - 1.0) < 0.01 or samples.size == 0:
        return samples
    filters = []
    f = factor
    while f > 2.0:
        filters.append("atempo=2.0")
        f /= 2.0
    filters.append(f"atempo={f:.4f}")
    raw = run_ffmpeg(["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-",
                      "-filter:a", ",".join(filters), "-f", "f32le", "-"],
                     input_bytes=samples.astype(np.float32).tobytes())
    return np.frombuffer(raw, dtype=np.float32).copy()


def trim_silence(samples: np.ndarray, sr: int = SR, threshold_db: float = -45, pad: float = 0.03) -> np.ndarray:
    if samples.size == 0:
        return samples
    win = max(1, int(sr * 0.01))
    n = samples.size // win
    if n == 0:
        return samples
    rms = np.sqrt(np.mean(samples[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    loud = np.where(20 * np.log10(rms) > threshold_db)[0]
    if loud.size == 0:
        return samples[:0]
    p = int(pad * sr)
    return samples[max(0, loud[0] * win - p): min(samples.size, (loud[-1] + 1) * win + p)]


def normalize(samples: np.ndarray, target_rms: float = 0.1, peak: float = 0.95) -> np.ndarray:
    if samples.size == 0:
        return samples
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms > 1e-6:
        samples = samples * (target_rms / rms)
    m = float(np.max(np.abs(samples)))
    if m > peak:
        samples = samples * (peak / m)
    return samples.astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
