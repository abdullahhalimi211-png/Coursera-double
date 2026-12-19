from __future__ import annotations

import html
import re
from collections.abc import Callable
from dataclasses import dataclass

from .voices import VoiceKind

_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
_CUE_LINE = re.compile(_TS + r"\s*-->\s*" + _TS)
_TAG = re.compile(r"<[^>]+>")
_SPEAKER = re.compile(r"<v(?:\.[^ >]+)*\s+([^>]+)>", re.IGNORECASE)
_TURN = re.compile(r"^\s*>>+\s*")
_NON_SPEECH = re.compile(r"^\s*(\[[^\]]*\]|\([^)]*\)|♪+[^♪]*♪*)\s*$")
_SENT_END = re.compile(r"[.?!…][\"')\]]*$")


@dataclass
class Cue:
    start: float
    end: float
    text: str
    speaker: str | None = None
    new_turn: bool = False


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"id": self.id, "start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(int(d["id"]), float(d["start"]), float(d["end"]), d["text"])


def _secs(h, m, s, ms) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(text: str) -> list[Cue]:
    """Parse WebVTT or SRT text into cues."""
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    cues: list[Cue] = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip("\n").split("\n")
        for i, line in enumerate(lines):
            m = _CUE_LINE.search(line)
            if not m:
                continue
            start = _secs(*m.groups()[0:4])
            end = _secs(*m.groups()[4:8])
            raw_body = " ".join(lines[i + 1:])
            speaker = _SPEAKER.search(raw_body)
            body = re.sub(r"\s+", " ", html.unescape(_TAG.sub("", raw_body))).strip()
            turn = _TURN.match(body)
            if turn:
                body = body[turn.end():]
            if body:
                cues.append(Cue(start, end, body, speaker[1].strip() if speaker else None, bool(turn)))
            break
    cues.sort(key=lambda c: c.start)
    return cues


def build_segments(cues: list[Cue], max_seconds: float = 20.0, pause_split: float = 1.2, *,
                   voice_for: Callable[[float, float], VoiceKind | None] | None = None) -> list[Segment]:
    """Merge caption cues into sentence-level segments suitable for dubbing."""
    speech = [c for c in cues if not _NON_SPEECH.match(c.text)]
    segments: list[Segment] = []
    cur: list[Cue] = []
    speaker: str | None = None
    voice: VoiceKind | None = None

    def flush():
        nonlocal voice
        if cur:
            segments.append(Segment(len(segments) + 1, cur[0].start, cur[-1].end,
                                    " ".join(c.text for c in cur)))
            cur.clear()
            voice = None

    for cue in speech:
        next_voice = voice_for(cue.start, cue.end) if voice_for else None
        speaker_changed = speaker and cue.speaker and cue.speaker != speaker
        voice_changed = voice and next_voice and voice != next_voice
        if cur and (cue.new_turn or speaker_changed or voice_changed
                    or cue.start - cur[-1].end > pause_split or cue.end - cur[0].start > max_seconds):
            flush()
        if cue.new_turn or cue.speaker:
            speaker = cue.speaker
        voice = next_voice or voice
        cur.append(cue)
        if _SENT_END.search(cue.text):
            flush()
    flush()
    return segments


def fmt_ts(sec: float, sep: str = ".") -> str:
    ms = int(round(max(sec, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(entries: list[tuple[float, float, str]]) -> str:
    out = []
    for n, (start, end, text) in enumerate(entries, 1):
        out.append(f"{n}\n{fmt_ts(start, ',')} --> {fmt_ts(end, ',')}\n{text}\n")
    return "\n".join(out)
