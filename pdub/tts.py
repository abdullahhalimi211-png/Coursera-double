from __future__ import annotations

import asyncio
import hashlib
import tempfile
import time
from pathlib import Path
from typing import Protocol


class SpeechSynthesizer(Protocol):
    def synthesize(self, text: str, rate_percent: int = 0, *, voice: str | None = None) -> Path: ...


class EdgeTTS:
    """Microsoft neural Persian voices (fa-IR-FaridNeural / fa-IR-DilaraNeural)."""

    def __init__(self, voice: str, cache_dir: Path):
        self.voice = voice
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, rate_percent: int = 0, *, voice: str | None = None) -> Path:
        selected_voice = self.voice if voice is None else voice
        key = hashlib.sha1(f"{selected_voice}|{rate_percent}|{text}".encode("utf-8")).hexdigest()
        out = self.cache_dir / f"{key}.mp3"
        if out.exists() and out.stat().st_size > 0:
            return out
        import edge_tts
        from aiohttp import ClientError
        from edge_tts.exceptions import EdgeTTSException, NoAudioReceived

        last_err: Exception | None = None
        for attempt in range(5):
            with tempfile.NamedTemporaryFile(dir=self.cache_dir, suffix=".part", delete=False) as handle:
                tmp = Path(handle.name)
            try:
                comm = edge_tts.Communicate(text, selected_voice, rate=f"{rate_percent:+d}%")
                asyncio.run(comm.save(str(tmp)))
                if tmp.stat().st_size == 0:
                    raise NoAudioReceived("empty audio returned")
                tmp.replace(out)
                return out
            except (ClientError, EdgeTTSException, TimeoutError) as e:
                last_err = e
            finally:
                tmp.unlink(missing_ok=True)
            if attempt < 4:
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Text-to-speech failed for {selected_voice} (check internet): {last_err}") from last_err
