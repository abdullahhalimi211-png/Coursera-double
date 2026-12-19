from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = APP_DIR / "work"
TO_TRANSLATE_DIR = APP_DIR / "to_translate"
TRANSLATIONS_DIR = APP_DIR / "translations"
OUTPUT_DIR = APP_DIR / "output"
PROFILE_DIR = APP_DIR / "browser_profiles"
CACHE_DIR = APP_DIR / "cache" / "tts"
SETTINGS_FILE = APP_DIR / "settings.json"


@dataclass
class Settings:
    voice: str = "fa-IR-FaridNeural"
    video_resolution: str = "720p"
    max_voice_speedup_percent: int = 30
    max_extra_tempo: float = 1.15
    gap_between_sentences: float = 0.08
    original_audio_volume_under_persian: float = 0.0
    keep_english_audio_track: bool = True
    embed_subtitles: bool = True
    max_segment_seconds: float = 20.0
    tts_parallel_requests: int = 4
    browser_channel: str = "auto"
    auto_voice: bool = True


def load_settings(path: Path = SETTINGS_FILE) -> Settings:
    s = Settings()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Settings)}
        for k, v in data.items():
            if k in known:
                setattr(s, k, v)
    else:
        path.write_text(json.dumps(asdict(s), indent=2, ensure_ascii=False), encoding="utf-8")
    return s
