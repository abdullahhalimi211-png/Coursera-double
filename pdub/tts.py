from __future__ import annotations

import asyncio
import hashlib
import time
from pathlib import Path


class EdgeTTS:
    """Microsoft neural Persian voices (fa-IR-FaridNeural / fa-IR-DilaraNeural)."""

    def __init__(self, voice: str, cache_dir: Path):
        self.voice = voice
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, rate_percent: int = 0) -> Path:
        key = hashlib.sha1(f"{self.voice}|{rate_percent}|{text}".encode("utf-8")).hexdigest()
        out = self.cache_dir / f"{key}.mp3"
        if out.exists() and out.stat().st_size > 0:
            return out
        import edge_tts

        last_err: Exception | None = None
        for attempt in range(5):
            try:
                tmp = out.with_suffix(".part")
                comm = edge_tts.Communicate(text, self.voice, rate=f"{rate_percent:+d}%")
                asyncio.run(comm.save(str(tmp)))
                if tmp.stat().st_size == 0:
                    raise RuntimeError("empty audio returned")
                tmp.replace(out)
                return out
            except Exception as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"Text-to-speech failed (check internet): {last_err}")
