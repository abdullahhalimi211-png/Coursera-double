"""Plain-text translation file exchanged with the human/AI translator.

Layout::

    #PDUB v1
    #COURSE: <slug> | <course name>
    === LESSON | <lesson key> | <title>
    [0001] 00:00:01.200 --> 00:00:04.500 | fit≈3.3s
    EN: English sentence
    FA: ترجمهٔ فارسی
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .subtitles import Segment, fmt_ts
from .voices import VoiceKind

MAGIC = "#PDUB v1"
_LESSON = re.compile(r"^\s*={3,}\s*LESSON\s*\|\s*([^|]+?)\s*(?:\|(.*))?$")
_SEG = re.compile(r"^\s*\[(\d+)\]")
_FIELD = re.compile(r"^\s*(EN|FA|VOICE)\s*[:：]\s?(.*)$", re.I)

INSTRUCTIONS = """\
# ---------------------------------------------------------------------------
# Translate every EN line into accurate, fluent, scientific Persian on its FA line.
# Do NOT change the [numbers], times, or the === LESSON lines.
# "fit≈" is the time available for speaking that sentence: keep FA about that length.
# Write numbers/terms the way they should be SPOKEN in Persian.
# ---------------------------------------------------------------------------"""


@dataclass
class LessonTranslation:
    key: str
    title: str = ""
    fa: dict[int, str] = field(default_factory=dict)
    en: dict[int, str] = field(default_factory=dict)
    voices: dict[int, VoiceKind] = field(default_factory=dict)


def export(course_slug: str, course_name: str, lessons: list[tuple[str, str, list[Segment], float]]) -> str:
    """lessons: (key, title, segments, video_duration)."""
    out = [MAGIC, f"#COURSE: {course_slug} | {course_name}", INSTRUCTIONS, ""]
    for key, title, segs, duration in lessons:
        out.append(f"=== LESSON | {key} | {title}")
        out.append("")
        for i, s in enumerate(segs):
            nxt = segs[i + 1].start if i + 1 < len(segs) else max(duration, s.end)
            fit = max(nxt - s.start, s.end - s.start)
            out.append(f"[{s.id:04d}] {fmt_ts(s.start)} --> {fmt_ts(s.end)} | fit≈{fit:.1f}s")
            out.append(f"EN: {s.text}")
            out.append("FA: ")
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def parse(text: str) -> tuple[str | None, list[LessonTranslation]]:
    course = None
    lessons: list[LessonTranslation] = []
    cur: LessonTranslation | None = None
    seg_id: int | None = None
    target: str | None = None

    for raw in text.replace("\ufeff", "").splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            continue
        if line.startswith("#COURSE:"):
            course = line.split(":", 1)[1].split("|")[0].strip()
            continue
        if line.startswith("#"):
            continue
        m = _LESSON.match(line)
        if m:
            cur = LessonTranslation(m.group(1).strip(), (m.group(2) or "").strip())
            lessons.append(cur)
            seg_id, target = None, None
            continue
        m = _SEG.match(line)
        if m:
            seg_id, target = int(m.group(1)), None
            continue
        if cur is None or seg_id is None:
            continue
        m = _FIELD.match(line)
        if m:
            target = m.group(1).upper()
            if target == "VOICE":
                kind = m.group(2).strip().lower()
                if kind == "male" or kind == "female":
                    cur.voices[seg_id] = kind
                else:
                    raise ValueError(f"{cur.key} [{seg_id:04d}]: VOICE must be male or female.")
                target = None
                continue
            store = cur.fa if target == "FA" else cur.en
            store[seg_id] = m.group(2).strip()
            continue
        if not line.strip():
            target = None
            continue
        if target:
            store = cur.fa if target == "FA" else cur.en
            store[seg_id] = (store.get(seg_id, "") + " " + line.strip()).strip()
    return course, lessons
