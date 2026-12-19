import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from pdub import media, transfile
from pdub.app import cmd_dub, parse_selection
from pdub.config import Settings
from pdub.coursera import course_slug, parse_materials, pick_video_and_subs
from pdub.dubbing import dub_lesson
from pdub.subtitles import build_segments, parse_subtitles

VTT = """WEBVTT

1
00:00:00.000 --> 00:00:01.500
[MUSIC]

2
00:00:01.600 --> 00:00:03.000
Welcome to this course on

3
00:00:03.000 --> 00:00:04.800
<c>machine learning</c>.

4
00:00:05.000 --> 00:00:06.500 align:start position:0%
What is a model?

5
00:00:09.000 --> 00:00:11.000
Let's see &amp; learn.
"""


def test_vtt_merges_cues_into_sentences_and_drops_non_speech():
    segs = build_segments(parse_subtitles(VTT))
    assert [(s.id, s.start, s.end, s.text) for s in segs] == [
        (1, 1.6, 4.8, "Welcome to this course on machine learning."),
        (2, 5.0, 6.5, "What is a model?"),
        (3, 9.0, 11.0, "Let's see & learn."),
    ]


def test_long_unpunctuated_run_is_split_by_max_duration():
    srt = "\n\n".join(f"{i}\n00:00:{i*4:02d},000 --> 00:00:{i*4+4:02d},000\nword {i}" for i in range(1, 10))
    segs = build_segments(parse_subtitles(srt), max_seconds=10)
    assert all(s.end - s.start <= 10 for s in segs) and len(segs) == 5


def test_translation_file_round_trip_tolerates_chat_formatting():
    segs = build_segments(parse_subtitles(VTT))
    text = transfile.export("ml", "Machine Learning", [("m01-v01-abc", "Intro", segs, 12.0)])
    assert "fit≈3.4s" in text  # sentence 1 may run until sentence 2 starts
    filled = text.replace("FA: \n", "FA: X\n", 1)
    filled = filled.replace("FA: \n", "FA: یک مدل\nچیست؟\n", 1)
    filled = "```text\n" + filled.replace("FA: \n", "FA: بیایید ببینیم.\n") + "```\n"
    slug, lessons = transfile.parse(filled)
    assert slug == "ml" and lessons[0].key == "m01-v01-abc"
    assert lessons[0].fa == {1: "X", 2: "یک مدل چیست؟", 3: "بیایید ببینیم."}


def test_parse_selection():
    assert parse_selection("", 4) == [1, 2, 3, 4]
    assert parse_selection("1,3-4", 5) == [1, 3, 4]
    with pytest.raises(ValueError):
        parse_selection("7", 5)


def test_course_materials_and_video_parsing():
    assert course_slug("https://www.coursera.org/learn/machine-learning/lecture/abc/intro") == "machine-learning"
    data = {
        "elements": [{"id": "CID", "moduleIds": ["M1", "M2"]}],
        "linked": {
            "onDemandCourseMaterialModules.v1": [{"id": "M1", "name": "Week 1", "lessonIds": ["L1"]},
                                                 {"id": "M2", "name": "Week 2", "lessonIds": ["L2"]}],
            "onDemandCourseMaterialLessons.v1": [{"id": "L1", "elementIds": ["item~V1", "item~Q1", "item~V2"]},
                                                 {"id": "L2", "itemIds": ["V3"]}],
            "onDemandCourseMaterialItems.v2": [
                {"id": "V1", "name": "Intro", "contentSummary": {"typeName": "lecture"}},
                {"id": "Q1", "name": "Quiz", "contentSummary": {"typeName": "exam"}},
                {"id": "V2", "name": "Models", "contentSummary": {"typeName": "lecture"}, "isLocked": True},
                {"id": "V3", "name": "Gradients", "contentSummary": {"typeName": "lecture"}},
            ],
        },
    }
    c = parse_materials(data, "ml", "ML")
    assert c.id == "CID"
    assert [(v.index, v.item_id, v.locked) for v in c.modules[0].videos] == [(1, "V1", False), (2, "V2", True)]
    assert [v.name for v in c.modules[1].videos] == ["Gradients"]

    video = {"sources": {"byResolution": {"360p": {"mp4VideoUrl": "https://cdn/360.mp4"},
                                          "540p": {"mp4VideoUrl": "https://cdn/540.mp4"}}},
             "subtitlesVtt": {"fr": "/api/fr", "en": "/api/subtitleAssetProxy.v1/x?fileExtension=vtt"}}
    assert pick_video_and_subs(video, "720p") == (
        "https://cdn/540.mp4", "https://www.coursera.org/api/subtitleAssetProxy.v1/x?fileExtension=vtt")


class FakeTTS:
    """0.1 s of tone per character, shortened by the rate like a real voice."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.calls = []

    def synthesize(self, text, rate_percent=0):
        self.calls.append((text, rate_percent))
        dur = 0.1 * len(text) / (1 + rate_percent / 100)
        t = np.arange(int(dur * media.SR)) / media.SR
        path = self.folder / f"tts_{abs(hash((text, rate_percent)))}.wav"
        media.write_wav(path, (0.3 * np.sin(2 * math.pi * 220 * t)).astype(np.float32))
        return path


def make_lesson(root: Path) -> Path:
    ldir = root / "work" / "ml" / "m01-v01-abc"
    ldir.mkdir(parents=True)
    media.run_ffmpeg(["-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=12",
                      "-f", "lavfi", "-i", "sine=frequency=500:duration=12",
                      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(ldir / "video.mp4")])
    segs = build_segments(parse_subtitles(VTT))
    (ldir / "segments.json").write_text(json.dumps([s.to_dict() for s in segs]), encoding="utf-8")
    (ldir / "meta.json").write_text(json.dumps({
        "key": "m01-v01-abc", "course_slug": "ml", "course_name": "Machine Learning", "module_index": 1,
        "module_name": "Week 1", "video_index": 1, "item_id": "abc", "title": "Intro: what/why?"}), encoding="utf-8")
    return ldir


def streams(path: Path) -> str:
    import subprocess
    return subprocess.run([media.ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                          capture_output=True).stderr.decode("utf-8", "replace")


def test_dub_lesson_syncs_voice_and_builds_multitrack_mp4(tmp_path):
    ldir = make_lesson(tmp_path)
    tts = FakeTTS(tmp_path)
    fa = {1: "خوش آمدید", 2: "یک مدل چیست و چرا مهم است؟ این جمله بلند است", 3: "ببینیم"}
    rep = dub_lesson(ldir, fa, tts, Settings(), tmp_path / "out")

    info = streams(rep.output)
    assert info.count("Video:") == 1 and info.count("Audio:") == 2 and info.count("Subtitle:") == 2
    assert abs(media.media_duration(rep.output) - 12) < 0.3
    # sentence 2 (4.4 s of speech, 3.9 s slot) was re-synthesized faster
    assert (fa[2], 0) in tts.calls and any(t == fa[2] and r > 0 for t, r in tts.calls)
    assert rep.sped_up == 1 and rep.late == []

    voice = media.decode_audio(rep.output)
    def loud(a, b):
        seg = voice[int(a * media.SR):int(b * media.SR)]
        return float(np.sqrt(np.mean(seg ** 2)))
    assert loud(0.2, 1.4) < 0.01      # silent before first sentence (1.6 s)
    assert loud(1.7, 2.5) > 0.05      # voice starts on time
    srt = (tmp_path / "out" / "01 - Intro what why (FA).srt").read_text(encoding="utf-8")
    assert "00:00:01,600 -->" in srt and "00:00:05,000 -->" in srt and "ببینیم" in srt


def test_voice_longer_than_video_extends_last_frame(tmp_path):
    ldir = make_lesson(tmp_path)
    fa = {1: "الف", 2: "ب", 3: "این جمله پایانی بسیار طولانی است و از انتهای ویدیو عبور می کند"}
    rep = dub_lesson(ldir, fa, FakeTTS(tmp_path), Settings(), tmp_path / "out")
    assert media.media_duration(rep.output) > 13
    assert rep.late and rep.late[0][0] == 3


def test_cmd_dub_uses_translation_file(tmp_path, monkeypatch):
    from pdub import config, tts as tts_mod
    make_lesson(tmp_path)
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tts_mod, "EdgeTTS", lambda voice, cache: FakeTTS(tmp_path))
    segs = build_segments(parse_subtitles(VTT))
    text = transfile.export("ml", "Machine Learning", [("m01-v01-abc", "Intro", segs, 12.0)])
    f = tmp_path / "t.txt"
    f.write_text(text.replace("FA: \n", "FA: سلام\n"), encoding="utf-8")
    outs = cmd_dub(Settings(), str(f), assume_yes=True)
    assert len(outs) == 1 and outs[0].exists()
    assert outs[0].parent == tmp_path / "output" / "Machine Learning" / "Module 01 - Week 1"


class _FakeChromium:
    def __init__(self, missing):
        self.missing, self.calls = missing, []

    def launch_persistent_context(self, **kw):
        self.calls.append(kw)
        if kw.get("channel") in self.missing:
            raise RuntimeError(f"Chromium distribution '{kw['channel']}' is not found")
        return object()


def _patch_playwright(monkeypatch, missing=()):
    import playwright.sync_api as api
    chromium = _FakeChromium(set(missing))

    class PW:
        def start(self):
            self.chromium = chromium
            return self

        def stop(self):
            pass

    monkeypatch.setattr(api, "sync_playwright", lambda: PW())
    return chromium


@pytest.mark.parametrize("setting", ["auto", "chrome", ""])
def test_browser_prefers_chrome_and_never_edge(tmp_path, monkeypatch, setting):
    from pdub.coursera import CourseraBrowser
    chromium = _patch_playwright(monkeypatch)
    br = CourseraBrowser(tmp_path, setting, log=lambda *_: None).__enter__()
    assert br.browser_name == "Google Chrome"
    assert [c.get("channel") for c in chromium.calls] == ["chrome"]
    assert chromium.calls[0]["user_data_dir"] == str(tmp_path / "chrome")


def test_browser_falls_back_to_builtin_when_chrome_missing(tmp_path, monkeypatch):
    from pdub.coursera import CourseraBrowser
    chromium = _patch_playwright(monkeypatch, missing={"chrome"})
    br = CourseraBrowser(tmp_path, "auto", log=lambda *_: None).__enter__()
    assert br.browser_name == "built-in Chromium browser"
    assert [c.get("channel") for c in chromium.calls] == ["chrome", None]
    assert "msedge" not in str(chromium.calls)


def test_unknown_browser_setting_is_rejected():
    from pdub.coursera import CourseraError, browser_order
    assert browser_order("Edge") == ["msedge"]
    with pytest.raises(CourseraError):
        browser_order("firefox")
