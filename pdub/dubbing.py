from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import media
from .config import Settings
from .subtitles import Segment, fmt_ts, to_srt
from .tts import SpeechSynthesizer
from .voices import VOICES, VoiceAnalysis, VoiceKind

SR = media.SR


@dataclass
class DubReport:
    output: Path | None = None
    placed: int = 0
    sped_up: int = 0
    late: list[tuple[int, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    uncertain_voices: list[int] = field(default_factory=list)

    def text(self) -> str:
        lines = [f"Output: {self.output}", f"Sentences dubbed: {self.placed}",
                 f"Sentences that needed faster speech: {self.sped_up}"]
        if self.late:
            lines.append("Sentences that could not fit their time (consider a shorter translation):")
            lines += [f"  [{sid:04d}] ran over by {sec:.1f}s" for sid, sec in self.late]
        if self.uncertain_voices:
            ids = ", ".join(f"[{sid:04d}]" for sid in self.uncertain_voices)
            lines.append(f"Unclear or missing original speech; used the default voice: {ids}")
            lines.append("To correct a voice, add VOICE: male or VOICE: female below its FA line.")
        lines += self.notes
        return "\n".join(lines) + "\n"


def safe_name(name: str, limit: int = 90) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(".")
    return name[:limit] or "untitled"


def load_segments(path: Path) -> list[Segment]:
    return [Segment.from_dict(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def load_lesson(lesson_dir: Path) -> tuple[dict, list[Segment]]:
    meta = json.loads((lesson_dir / "meta.json").read_text(encoding="utf-8"))
    return meta, load_segments(lesson_dir / "segments.json")


def build_voice_track(items: list[Segment], fa: dict[int, str], tts: SpeechSynthesizer, s: Settings,
                      total: float, report: DubReport, log=print, *,
                      voices: Mapping[int, str]) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    with ThreadPoolExecutor(max(1, s.tts_parallel_requests)) as ex:
        first = list(ex.map(lambda seg: tts.synthesize(fa[seg.id].strip(), voice=voices[seg.id]), items))

    track = np.zeros(int((total + 2) * SR), dtype=np.float32)
    placed: list[tuple[float, float, str]] = []
    cursor = 0.0
    gap = s.gap_between_sentences
    for i, seg in enumerate(items):
        text = fa[seg.id].strip()
        next_start = items[i + 1].start if i + 1 < len(items) else max(total, seg.end)
        slot = max(0.3, next_start - seg.start - gap)

        clip = media.trim_silence(media.decode_audio(first[i]))
        dur = clip.size / SR
        if dur > slot * 1.02:
            rate = min(s.max_voice_speedup_percent, math.ceil((dur / slot - 1) * 100) + 3)
            if rate > 0:
                clip = media.trim_silence(media.decode_audio(tts.synthesize(text, rate, voice=voices[seg.id])))
                dur = clip.size / SR
                report.sped_up += 1
        if dur > slot * 1.02 and s.max_extra_tempo > 1.0:
            clip = media.change_tempo(clip, min(s.max_extra_tempo, dur / slot))
            dur = clip.size / SR
        clip = media.normalize(clip)

        start = max(seg.start, cursor)
        a = int(start * SR)
        if a + clip.size > track.size:
            track = np.concatenate([track, np.zeros(a + clip.size - track.size + SR, dtype=np.float32)])
        track[a:a + clip.size] += clip
        end = start + dur
        cursor = end + gap
        overrun = end - next_start
        if overrun > 0.4:
            report.late.append((seg.id, overrun))
        placed.append((start, end, text))
        report.placed += 1
        log(f"    [{seg.id:04d}] {fmt_ts(start)}  {dur:4.1f}s / slot {slot:4.1f}s")

    used = max(int(total * SR), int(cursor * SR))
    return track[:used], placed


def dub_lesson(lesson_dir: Path, fa: dict[int, str], tts: SpeechSynthesizer, s: Settings,
               out_dir: Path, log=print, *,
               voice_overrides: Mapping[int, VoiceKind] | None = None) -> DubReport:
    meta, segments = load_lesson(lesson_dir)
    report = DubReport()
    video = lesson_dir / "video.mp4"
    total = media.media_duration(video)
    audio_present = media.has_audio(video)

    missing = [seg.id for seg in segments if not fa.get(seg.id, "").strip()]
    if missing:
        report.notes.append("Not translated (left silent): " + ", ".join(f"{m:04d}" for m in missing))

    items = [seg for seg in segments if fa.get(seg.id, "").strip()]
    overrides = voice_overrides or {}
    analysis = (VoiceAnalysis.from_video(video)
                if s.auto_voice and audio_present and any(seg.id not in overrides for seg in items)
                else None)
    voices: dict[int, str] = {}
    for seg in items:
        kind = overrides.get(seg.id)
        if kind is None and s.auto_voice:
            kind = analysis.guess(seg.start, seg.end) if analysis else None
            if kind is None:
                report.uncertain_voices.append(seg.id)
        voices[seg.id] = VOICES[kind] if kind else s.voice

    voice, placed = build_voice_track(items, fa, tts, s, total, report, log, voices=voices)

    if s.original_audio_volume_under_persian > 0 and audio_present:
        orig = media.decode_audio(video)
        n = min(orig.size, voice.size)
        voice[:n] += orig[:n] * float(s.original_audio_volume_under_persian)
    peak = float(np.max(np.abs(voice))) if voice.size else 0
    if peak > 0.98:
        voice *= 0.98 / peak

    tmp = lesson_dir / "_build"
    tmp.mkdir(exist_ok=True)
    wav = tmp / "fa.wav"
    media.write_wav(wav, voice)
    fa_srt = tmp / "fa.srt"
    fa_srt.write_text(to_srt(placed), encoding="utf-8")
    en_srt = tmp / "en.srt"
    en_srt.write_text(to_srt([(x.start, x.end, x.text) for x in segments]), encoding="utf-8")

    out_dir.mkdir(parents=True, exist_ok=True)
    base = safe_name(f"{meta['video_index']:02d} - {meta['title']}")
    out = out_dir / f"{base} (FA).mp4"

    extra = voice.size / SR - total
    args = ["-i", str(video), "-i", str(wav)]
    subs = [fa_srt, en_srt] if s.embed_subtitles else []
    for sub in subs:
        args += ["-i", str(sub)]
    args += ["-map", "0:v:0", "-map", "1:a:0"]
    keep_en = s.keep_english_audio_track and audio_present
    if keep_en:
        args += ["-map", "0:a:0"]
    for k in range(len(subs)):
        args += ["-map", f"{2 + k}:0"]
    if extra > 0.05:
        args += ["-vf", f"tpad=stop_mode=clone:stop_duration={extra:.3f}", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
        report.notes.append(f"Video extended by {extra:.1f}s (last frame held) so the voice can finish.")
    else:
        args += ["-c:v", "copy"]
    args += ["-c:a:0", "aac", "-b:a:0", "160k", "-ar:a:0", "48000", "-ac:a:0", "2",
             "-metadata:s:a:0", "language=per", "-metadata:s:a:0", "title=Persian",
             "-disposition:a:0", "default"]
    if keep_en:
        args += ["-c:a:1", "aac", "-b:a:1", "128k", "-metadata:s:a:1", "language=eng",
                 "-metadata:s:a:1", "title=English (original)", "-disposition:a:1", "0"]
    if subs:
        args += ["-c:s", "mov_text", "-metadata:s:s:0", "language=per", "-metadata:s:s:0", "title=Persian",
                 "-metadata:s:s:1", "language=eng", "-metadata:s:s:1", "title=English"]
    args += ["-movflags", "+faststart", str(out)]
    media.run_ffmpeg(args)

    (out_dir / f"{base} (FA).srt").write_text(fa_srt.read_text(encoding="utf-8"), encoding="utf-8")
    report.output = out
    (out_dir / f"{base} - sync report.txt").write_text(report.text(), encoding="utf-8")
    return report
