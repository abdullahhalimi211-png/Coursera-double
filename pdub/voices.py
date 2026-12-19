from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from . import media

VoiceKind = Literal["male", "female"]
VOICES: dict[VoiceKind, str] = {
    "male": "fa-IR-FaridNeural",
    "female": "fa-IR-DilaraNeural",
}

ANALYSIS_SR = 8000
_HOP = ANALYSIS_SR // 50
_WINDOW = ANALYSIS_SR * 40 // 1000
_MAX_LAG = ANALYSIS_SR // 60
_MIN_LAG = ANALYSIS_SR // 500
_FRAME = _WINDOW + _MAX_LAG
_FFT = 1 << (2 * _FRAME - 1).bit_length()


def _pitch_track(samples: np.ndarray) -> np.ndarray:
    if samples.size < _FRAME:
        return np.empty(0)
    frames = np.lib.stride_tricks.sliding_window_view(samples, _FRAME)[::_HOP]
    pitches = np.zeros(len(frames))
    lags = np.arange(1, _MAX_LAG + 1)

    for offset in range(0, len(frames), 256):
        block = frames[offset:offset + 256]
        centered = block - block.mean(axis=1, keepdims=True)
        energy = np.pad(np.cumsum(centered ** 2, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
        ref = np.fft.rfft(centered[:, :_WINDOW], n=_FFT)
        signal = np.fft.rfft(centered, n=_FFT)
        correlation = np.fft.irfft(ref.conj() * signal, n=_FFT)[:, :_MAX_LAG + 1]

        # YIN compares equal-length windows and looks for the first strong period,
        # rather than the largest peak (which can be a multiple of the period).
        shifted = energy[:, _WINDOW:] - energy[:, :_MAX_LAG + 1]
        differences = np.maximum(0, energy[:, _WINDOW, None] + shifted - 2 * correlation)[:, 1:]
        normalized = differences * lags / np.maximum(np.cumsum(differences, axis=1), 1e-12)
        period = normalized[:, _MIN_LAG - 1:-1]
        valleys = ((period < 0.18) & (period <= normalized[:, _MIN_LAG - 2:-2])
                   & (period < normalized[:, _MIN_LAG:]))
        voiced = valleys.any(axis=1) & (energy[:, _WINDOW] > _WINDOW * 0.003 ** 2)
        if voiced.any():
            pitches[offset + np.flatnonzero(voiced)] = ANALYSIS_SR / (
                valleys[voiced].argmax(axis=1) + _MIN_LAG)

    return pitches


class VoiceAnalysis:
    def __init__(self, samples: np.ndarray):
        self.pitches = _pitch_track(samples)
        self.times = (np.arange(self.pitches.size) * _HOP + _FRAME / 2) / ANALYSIS_SR

    @classmethod
    def from_video(cls, video: Path) -> VoiceAnalysis:
        return cls(media.decode_audio(video, ANALYSIS_SR, audio_stream=0))

    def guess(self, start: float, end: float) -> VoiceKind | None:
        left, right = np.searchsorted(self.times, [start, end])
        pitches = self.pitches[left:right]
        voiced = pitches[(pitches >= 65) & (pitches <= 380)]
        if voiced.size < max(6, 0.12 * pitches.size):
            return None

        # Pitch ranges overlap. Leave borderline or mixed clips open to correction.
        if np.count_nonzero(voiced <= 155) >= 0.75 * voiced.size:
            return "male"
        if np.count_nonzero(voiced >= 175) >= 0.75 * voiced.size:
            return "female"
        return None
