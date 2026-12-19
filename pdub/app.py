from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, config, transfile
from .coursera import Course, CourseraBrowser, CourseraError, course_slug
from .dubbing import dub_lesson, load_lesson, load_segments, safe_name
from .media import has_audio, media_duration
from .subtitles import build_segments, parse_subtitles
from .voices import VoiceAnalysis


def parse_selection(text: str, count: int) -> list[int]:
    text = (text or "").strip().lower()
    if text in ("", "all", "*"):
        return list(range(1, count + 1))
    out: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            out.update(range(min(lo, hi), max(lo, hi) + 1))
        else:
            out.add(int(part))
    bad = [n for n in out if n < 1 or n > count]
    if bad:
        raise ValueError(f"Out of range: {bad} (valid 1-{count})")
    return sorted(out)


def lesson_key(module_index: int, video_index: int, item_id: str) -> str:
    return f"m{module_index:02d}-v{video_index:02d}-{item_id}"


# ----------------------------------------------------------------------------- stage 0
def cmd_login(s: config.Settings) -> None:
    with CourseraBrowser(config.PROFILE_DIR, s.browser_channel) as br:
        if not br.login():
            print("Login was not completed in time. Try again.")


# ----------------------------------------------------------------------------- stage 1
def choose(course: Course, modules_sel: str | None, videos_sel: str | None) -> list[tuple]:
    print(f"\nCourse: {course.name}")
    for m in course.modules:
        print(f"  {m.index:2d}. {m.name}  ({len(m.videos)} videos)")
    if modules_sel is None:
        modules_sel = input("\nWhich module(s)? e.g. 2  or 1-3  or all: ")
    mods = [course.modules[i - 1] for i in parse_selection(modules_sel, len(course.modules))]

    picked = []
    if len(mods) == 1:
        m = mods[0]
        for v in m.videos:
            print(f"    {v.index:2d}. {v.name}{'  [locked]' if v.locked else ''}")
        if videos_sel is None:
            videos_sel = input("Which videos? Press Enter for the WHOLE module, or e.g. 1,3-5: ")
        for i in parse_selection(videos_sel, len(m.videos)):
            picked.append((m, m.videos[i - 1]))
    else:
        picked = [(m, v) for m in mods for v in m.videos]
    return picked


def cmd_fetch(s: config.Settings, url: str | None, modules_sel: str | None, videos_sel: str | None) -> Path | None:
    if url is None:
        url = input("Paste the Coursera course link: ")
    slug = course_slug(url)
    course_dir = config.WORK_DIR / slug
    exported = []
    with CourseraBrowser(config.PROFILE_DIR, s.browser_channel) as br:
        if not br.logged_in() and not br.login():
            print("Not logged in.")
            return None
        course = br.get_course(slug)
        picked = choose(course, modules_sel, videos_sel)
        if not picked:
            print("Nothing selected.")
            return None
        course_dir.mkdir(parents=True, exist_ok=True)
        (course_dir / "course.json").write_text(json.dumps(
            {"slug": slug, "name": course.name, "id": course.id}, ensure_ascii=False, indent=2), encoding="utf-8")

        for n, (m, v) in enumerate(picked, 1):
            key = lesson_key(m.index, v.index, v.item_id)
            ldir = course_dir / key
            print(f"\n[{n}/{len(picked)}] Module {m.index} · Video {v.index}: {v.name}")
            video, subs = ldir / "video.mp4", ldir / "en.vtt"
            segment_file = ldir / "segments.json"
            try:
                if not (video.exists() and subs.exists()):
                    mp4_url, vtt_url = br.video_urls(course, v.item_id, s.video_resolution)
                    if not mp4_url:
                        print("    ! No downloadable video found for this item; skipped.")
                        continue
                    if not vtt_url:
                        print("    ! No English subtitles on Coursera for this video; skipped.")
                        continue
                    br.download(vtt_url, subs, log_progress=False)
                    if not video.exists():
                        br.download(mp4_url, video)
                else:
                    print("    already downloaded")
            except CourseraError as e:
                print(f"    ! {e}")
                continue
            if segment_file.exists():
                # Keep segment IDs stable for translations created by older versions.
                segs = load_segments(segment_file)
            else:
                analysis = VoiceAnalysis.from_video(video) if s.auto_voice and has_audio(video) else None
                segs = build_segments(parse_subtitles(subs.read_text(encoding="utf-8", errors="replace")),
                                      s.max_segment_seconds, voice_for=analysis.guess if analysis else None)
                segment_file.write_text(json.dumps([x.to_dict() for x in segs], ensure_ascii=False, indent=1),
                                        encoding="utf-8")
            meta = {"key": key, "course_slug": slug, "course_name": course.name, "module_index": m.index,
                    "module_name": m.name, "video_index": v.index, "item_id": v.item_id, "title": v.name}
            (ldir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            title = f"Module {m.index} › {v.index:02d}. {v.name}"
            exported.append((key, title, segs, media_duration(video)))
            print(f"    OK: {len(segs)} sentences")

    if not exported:
        print("\nNo lessons were prepared.")
        return None
    return write_translation_file(slug, course.name, exported, picked)


def write_translation_file(slug, course_name, exported, picked) -> Path:
    config.TO_TRANSLATE_DIR.mkdir(parents=True, exist_ok=True)
    mods = sorted({m.index for m, _ in picked})
    tag = f"m{mods[0]:02d}" if len(mods) == 1 else f"m{mods[0]:02d}-m{mods[-1]:02d}"
    if len(mods) == 1:
        vids = [v.index for _, v in picked]
        tag += f"_v{vids[0]:02d}-v{vids[-1]:02d}" if len(vids) > 1 else f"_v{vids[0]:02d}"
    path = config.TO_TRANSLATE_DIR / f"{slug}_{tag}.txt"
    path.write_text(transfile.export(slug, course_name, exported), encoding="utf-8")
    total = sum(len(x[2]) for x in exported)
    print("\n" + "=" * 70)
    print("STAGE 1 DONE.")
    print(f"Translation file ({len(exported)} videos, {total} sentences):\n  {path}")
    print("Send this file for translation. Put the translated file into the")
    print(f"'translations' folder, then choose 'Build Persian dub'.")
    print("=" * 70)
    return path


# ----------------------------------------------------------------------------- stage 2
def pick_translation_file(path: str | None) -> Path | None:
    if path:
        return Path(path.strip().strip('"').strip("'"))
    config.TRANSLATIONS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(config.TRANSLATIONS_DIR.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        p = input(f"No files in {config.TRANSLATIONS_DIR}.\nDrag the translated file here (or paste its path): ")
        return Path(p.strip().strip('"').strip("'")) if p.strip() else None
    print("\nTranslated files:")
    for i, f in enumerate(files, 1):
        print(f"  {i}. {f.name}")
    choice = input("Which file? (number, Enter = 1): ").strip() or "1"
    return files[int(choice) - 1]


def cmd_dub(s: config.Settings, path: str | None, assume_yes: bool = False) -> list[Path]:
    from .tts import EdgeTTS

    f = pick_translation_file(path)
    if not f or not f.exists():
        print("Translation file not found.")
        return []
    slug, lessons = transfile.parse(f.read_text(encoding="utf-8"))
    if not slug or not lessons:
        print("This file is not a valid translation file (missing #COURSE or LESSON lines).")
        return []

    plan = []
    for lt in lessons:
        ldir = config.WORK_DIR / slug / lt.key
        if not (ldir / "video.mp4").exists():
            print(f"! Lesson {lt.key} has not been downloaded (run stage 1 for it). Skipped.")
            continue
        meta, segs = load_lesson(ldir)
        ids = {x.id for x in segs}
        missing = [i for i in ids if not lt.fa.get(i, "").strip()]
        unknown = sorted((lt.fa.keys() | lt.voices.keys()) - ids)
        print(f"- {meta['title']}: {len(ids) - len(missing)}/{len(ids)} sentences translated")
        if unknown:
            print(f"    ! numbers not in this lesson (ignored): {unknown[:10]}")
        if missing:
            print(f"    ! untranslated: {', '.join(f'{i:04d}' for i in sorted(missing)[:15])}"
                  f"{' ...' if len(missing) > 15 else ''}")
        plan.append((ldir, meta, lt, bool(missing)))

    if not plan:
        return []
    if any(p[3] for p in plan) and not assume_yes:
        if input("Some sentences are untranslated and will be silent. Continue? (y/n): ").strip().lower() != "y":
            return []

    tts = EdgeTTS(s.voice, config.CACHE_DIR)
    outputs = []
    for n, (ldir, meta, lt, _) in enumerate(plan, 1):
        out_dir = (config.OUTPUT_DIR / safe_name(meta["course_name"]) /
                   safe_name(f"Module {meta['module_index']:02d} - {meta['module_name']}"))
        print(f"\n[{n}/{len(plan)}] Dubbing: {meta['title']}")
        rep = dub_lesson(ldir, lt.fa, tts, s, out_dir, log=lambda *_: None, voice_overrides=lt.voices)
        print(f"    -> {rep.output}")
        if rep.late:
            print(f"    note: {len(rep.late)} sentences ran long; see the sync report next to the video.")
        if rep.uncertain_voices:
            print(f"    note: Used the default voice for {len(rep.uncertain_voices)} uncertain sentences;"
                  " see the sync report.")
        outputs.append(rep.output)
    print("\nSTAGE 2 DONE. Dubbed videos are in:", config.OUTPUT_DIR)
    return outputs


# ----------------------------------------------------------------------------- entry
MENU = f"""
=============== Coursera Persian Dubber v{__version__} ===============
  1) Log in to Coursera (opens a browser; you log in yourself)
  2) STAGE 1: Download lessons + create translation file
  3) STAGE 2: Build Persian dub from translated file
  4) Exit
================================================================="""


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="dubber")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("login")
    p = sub.add_parser("fetch")
    p.add_argument("course")
    p.add_argument("--modules")
    p.add_argument("--videos")
    p = sub.add_parser("dub")
    p.add_argument("file")
    p.add_argument("-y", "--yes", action="store_true")
    args = ap.parse_args(argv)
    s = config.load_settings()

    try:
        if args.cmd == "login":
            cmd_login(s)
        elif args.cmd == "fetch":
            cmd_fetch(s, args.course, args.modules, args.videos)
        elif args.cmd == "dub":
            cmd_dub(s, args.file, args.yes)
        else:
            while True:
                print(MENU)
                c = input("Choose 1-4: ").strip()
                try:
                    if c == "1":
                        cmd_login(s)
                    elif c == "2":
                        cmd_fetch(s, None, None, None)
                    elif c == "3":
                        cmd_dub(s, None)
                    elif c == "4":
                        break
                except (CourseraError, ValueError, RuntimeError, OSError) as e:
                    print(f"\nERROR: {e}")
    except (CourseraError, ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e}")
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
