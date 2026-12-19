import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from pdub import media, transfile
from pdub.app import cmd_dub, cmd_fetch, parse_selection
from pdub.config import Settings
from pdub.coursera import course_slug, parse_materials, pick_video_and_subs
from pdub.dubbing import dub_lesson
from pdub.subtitles import build_segments, parse_subtitles
from pdub.voices import ANALYSIS_SR, VOICES, VoiceAnalysis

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


def test_segmenting_stops_at_voice_changes_without_punctuation():
    vtt = """WEBVTT

00:00:00.000 --> 00:00:01.000
the first part

00:00:01.000 --> 00:00:02.000
keeps going

00:00:02.000 --> 00:00:03.000
the next speaker

00:00:03.000 --> 00:00:04.000
<v Guest>>> another speaker
"""
    analysis = VoiceAnalysis(np.concatenate([voiced_sample(hz) for hz in (112, 124, 221, 205)]))
    segments = build_segments(parse_subtitles(vtt), voice_for=analysis.guess)
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0, 2, "the first part keeps going"),
        (2, 3, "the next speaker"),
        (3, 4, "another speaker"),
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


def test_translation_voice_override_is_not_spoken():
    text = "#COURSE: ml\n=== LESSON | m01-v01-abc\n[0001]\nFA: سلام\nVOICE: female\n"
    _, lessons = transfile.parse(text)
    assert lessons[0].fa == {1: "سلام"}
    assert lessons[0].voices == {1: "female"}
    with pytest.raises(ValueError, match="must be male or female"):
        transfile.parse(text.replace("female", "other"))


def test_tts_caches_the_same_text_separately_for_each_voice(tmp_path, monkeypatch):
    import edge_tts

    from pdub.tts import EdgeTTS

    class Communicate:
        def __init__(self, text, voice, *, rate):
            self.payload = f"{voice}:{text}:{rate}".encode("utf-8")

        async def save(self, path):
            Path(path).write_bytes(self.payload)

    monkeypatch.setattr(edge_tts, "Communicate", Communicate)
    engine = EdgeTTS(VOICES["male"], tmp_path)
    selected = [None, VOICES["female"], None]
    with ThreadPoolExecutor() as pool:
        male, female, repeat = pool.map(lambda voice: engine.synthesize("سلام", voice=voice), selected)
    assert male == repeat and male != female
    assert male.read_bytes().startswith(VOICES["male"].encode())
    assert female.read_bytes().startswith(VOICES["female"].encode())
    assert not list(tmp_path.glob("*.part"))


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

    def synthesize(self, text, rate_percent=0, *, voice=None):
        self.calls.append((text, rate_percent, voice))
        dur = 0.1 * len(text) / (1 + rate_percent / 100)
        t = np.arange(int(dur * media.SR)) / media.SR
        path = self.folder / f"tts_{abs(hash((text, rate_percent, voice)))}.wav"
        tone = 330 if voice == VOICES["female"] else 220
        media.write_wav(path, (0.3 * np.sin(2 * math.pi * tone * t)).astype(np.float32))
        return path


def voiced_sample(pitch: float, duration: float = 1.0) -> np.ndarray:
    t = np.arange(int(duration * ANALYSIS_SR)) / ANALYSIS_SR
    phase = 2 * np.pi * pitch * t + 0.2 * np.sin(8 * np.pi * t)
    return ((0.08 * np.sin(phase) + 0.1 * np.sin(2 * phase) + 0.05 * np.sin(3 * phase))
            * (0.7 + 0.3 * np.sin(6 * np.pi * t))).astype(np.float32)


def make_lesson(root: Path, samples: np.ndarray | None = None) -> Path:
    ldir = root / "work" / "ml" / "m01-v01-abc"
    ldir.mkdir(parents=True)
    audio = ["-f", "lavfi", "-i", "sine=frequency=500:duration=12"]
    if samples is not None:
        audio_file = root / "original.wav"
        media.write_wav(audio_file, samples, ANALYSIS_SR)
        audio = ["-i", str(audio_file)]
    media.run_ffmpeg(["-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=12",
                      *audio,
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
    assert any(t == fa[2] and r == 0 for t, r, _ in tts.calls)
    assert any(t == fa[2] and r > 0 for t, r, _ in tts.calls)
    assert rep.sped_up == 1 and rep.late == []

    voice = media.decode_audio(rep.output)
    def loud(a, b):
        seg = voice[int(a * media.SR):int(b * media.SR)]
        return float(np.sqrt(np.mean(seg ** 2)))
    assert loud(0.2, 1.4) < 0.01      # silent before first sentence (1.6 s)
    assert loud(1.7, 2.5) > 0.05      # voice starts on time
    srt = (tmp_path / "out" / "01 - Intro what why (FA).srt").read_text(encoding="utf-8")
    assert "00:00:01,600 -->" in srt and "00:00:05,000 -->" in srt and "ببینیم" in srt


def test_one_dub_switches_voices_and_keeps_the_voice_when_speeding_up(tmp_path):
    original = np.zeros(12 * ANALYSIS_SR, dtype=np.float32)
    original[int(1.6 * ANALYSIS_SR):int(4.8 * ANALYSIS_SR)] = voiced_sample(112, 3.2)
    original[5 * ANALYSIS_SR:int(6.5 * ANALYSIS_SR)] = voiced_sample(221, 1.5)
    ldir = make_lesson(tmp_path, original)
    tts = FakeTTS(tmp_path)
    fa = {1: "خوش آمدید", 2: "یک مدل چیست و چرا مهم است؟ این جمله بلند است", 3: "ببینیم"}
    rep = dub_lesson(ldir, fa, tts, Settings(), tmp_path / "out")

    assert set(tts.calls[:3]) == {
        (fa[1], 0, VOICES["male"]),
        (fa[2], 0, VOICES["female"]),
        (fa[3], 0, VOICES["male"]),
    }
    assert any(t == fa[2] and r > 0 and v == VOICES["female"] for t, r, v in tts.calls)
    assert rep.uncertain_voices == [3]
    assert "default voice: [0003]" in rep.text()

    track = media.decode_audio(rep.output, audio_stream=0)
    for start, expected in [(1.7, 220), (5.2, 330)]:
        section = track[int(start * media.SR):int((start + 0.4) * media.SR)]
        peak = np.abs(np.fft.rfft(section)).argmax() * media.SR / len(section)
        assert peak == pytest.approx(expected, abs=3)


def test_fetch_keeps_timing_and_ids_for_an_already_prepared_lesson(tmp_path, monkeypatch):
    from pdub import app, config
    from pdub.coursera import Course, Module, Video

    ldir = make_lesson(tmp_path)
    segments_file = ldir / "segments.json"
    saved = segments_file.read_bytes()
    (ldir / "en.vtt").write_text(VTT.replace("What is a model?", ">> A new subtitle."), encoding="utf-8")
    course = Course("cid", "ml", "Machine Learning", [Module(1, "m", "Week 1", [Video("abc", "Intro", 1)])])

    class Browser:
        def __init__(self, *_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def logged_in(self):
            return True

        def get_course(self, _slug):
            return course

    monkeypatch.setattr(app, "CourseraBrowser", Browser)
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "TO_TRANSLATE_DIR", tmp_path / "to_translate")
    exported = cmd_fetch(Settings(), "ml", "1", "1")
    assert segments_file.read_bytes() == saved
    assert transfile.parse(exported.read_text(encoding="utf-8"))[1][0].en[2] == "What is a model?"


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
    tts = FakeTTS(tmp_path)
    monkeypatch.setattr(tts_mod, "EdgeTTS", lambda voice, cache: tts)
    segs = build_segments(parse_subtitles(VTT))
    text = transfile.export("ml", "Machine Learning", [("m01-v01-abc", "Intro", segs, 12.0)])
    f = tmp_path / "t.txt"
    text = text.replace("FA: \n", "FA: سلام\nVOICE: female\n", 1)
    f.write_text(text.replace("FA: \n", "FA: سلام\n"), encoding="utf-8")
    outs = cmd_dub(Settings(auto_voice=False, tts_parallel_requests=1), str(f), assume_yes=True)
    assert len(outs) == 1 and outs[0].exists()
    assert outs[0].parent == tmp_path / "output" / "Machine Learning" / "Module 01 - Week 1"
    assert tts.calls == [
        ("سلام", 0, VOICES["female"]),
        ("سلام", 0, VOICES["male"]),
        ("سلام", 0, VOICES["male"]),
    ]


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
