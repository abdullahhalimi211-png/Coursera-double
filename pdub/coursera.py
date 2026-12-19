"""Coursera access through a real browser window in which the user logs in personally.

The program never sees the password: it reuses the logged-in browser session
(stored in ./browser_profiles/<browser>) to call the same endpoints the Coursera web app uses.
"""
from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BASE = "https://www.coursera.org"
MATERIALS = (
    BASE + "/api/onDemandCourseMaterials.v2/?q=slug&slug={slug}"
    "&includes=modules,lessons,items"
    "&fields=moduleIds,onDemandCourseMaterialModules.v1(name,slug,lessonIds),"
    "onDemandCourseMaterialLessons.v1(name,slug,itemIds,elementIds),"
    "onDemandCourseMaterialItems.v2(name,slug,contentSummary,isLocked)"
    "&showLockedItems=true"
)
COURSE_INFO = BASE + "/api/onDemandCourses.v1?q=slug&slug={slug}&fields=name"
LECTURE_VIDEO = (
    BASE + "/api/onDemandLectureVideos.v1/{course_id}~{item_id}"
    "?includes=video&fields=onDemandVideos.v1(sources,subtitles,subtitlesVtt,subtitlesTxt)"
)
LOGIN_URL = BASE + "/?authMode=login"


class CourseraError(Exception):
    pass


@dataclass
class Video:
    item_id: str
    name: str
    index: int
    locked: bool = False


@dataclass
class Module:
    index: int
    id: str
    name: str
    videos: list[Video] = field(default_factory=list)


@dataclass
class Course:
    id: str
    slug: str
    name: str
    modules: list[Module]


def course_slug(text: str) -> str:
    text = text.strip()
    m = re.search(r"coursera\.org/learn/([^/?#\s]+)", text)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9\-_]+", text):
        return text
    raise CourseraError("Not a Coursera course link. Example: https://www.coursera.org/learn/machine-learning")


def _item_ids(lesson: dict) -> list[str]:
    ids = lesson.get("itemIds")
    if ids:
        return list(ids)
    out = []
    for e in lesson.get("elementIds") or []:
        if isinstance(e, str) and e.startswith("item~"):
            out.append(e.split("~", 1)[1])
    return out


def parse_materials(data: dict, slug: str, name: str = "", course_id: str = "") -> Course:
    elements = data.get("elements") or []
    if not elements:
        raise CourseraError(f"Course '{slug}' not found or not accessible with this account.")
    linked = data.get("linked") or {}
    mods = {m["id"]: m for m in linked.get("onDemandCourseMaterialModules.v1", [])}
    lessons = {x["id"]: x for x in linked.get("onDemandCourseMaterialLessons.v1", [])}
    items = {}
    for key, values in linked.items():
        if key.startswith("onDemandCourseMaterialItems"):
            items.update({i["id"]: i for i in values})

    modules: list[Module] = []
    for mi, mid in enumerate(elements[0].get("moduleIds", []), 1):
        mod = mods.get(mid)
        if not mod:
            continue
        module = Module(mi, mid, mod.get("name", f"Module {mi}"))
        for lid in mod.get("lessonIds", []):
            for iid in _item_ids(lessons.get(lid, {})):
                it = items.get(iid)
                if not it:
                    continue
                type_name = (it.get("contentSummary") or {}).get("typeName")
                if type_name != "lecture":
                    continue
                module.videos.append(Video(iid, it.get("name", iid), len(module.videos) + 1,
                                           bool(it.get("isLocked"))))
        modules.append(module)
    return Course(course_id or elements[0].get("id", ""), slug, name or slug, modules)


_RES_ORDER = ["1080p", "720p", "540p", "480p", "360p", "240p"]


def pick_video_and_subs(video: dict, resolution: str = "720p", lang: str = "en") -> tuple[str | None, str | None]:
    by_res = ((video or {}).get("sources") or {}).get("byResolution") or {}
    order = [resolution] + [r for r in _RES_ORDER if r != resolution]
    mp4 = None
    for r in order + sorted(by_res):
        entry = by_res.get(r) or {}
        mp4 = entry.get("mp4VideoUrl") or entry.get("url")
        if mp4:
            break
    subs = None
    for key in ("subtitlesVtt", "subtitles"):
        table = (video or {}).get(key) or {}
        cand = table.get(lang) or next((v for k, v in table.items() if k.lower().startswith(lang)), None)
        if cand:
            subs = cand
            break
    if subs and subs.startswith("/"):
        subs = BASE + subs
    return mp4, subs


BROWSERS = {
    "chrome": ("chrome", "Google Chrome"),
    "chromium": (None, "built-in Chromium browser"),
    "msedge": ("msedge", "Microsoft Edge"),
}
_BROWSER_ALIASES = {"": "auto", "auto": "auto", "chrome": "chrome", "google chrome": "chrome",
                    "chromium": "chromium", "builtin": "chromium", "built-in": "chromium",
                    "msedge": "msedge", "edge": "msedge", "microsoft edge": "msedge"}


def browser_order(setting: str | None) -> list[str]:
    """Browsers to try, in order. Edge is used only when chosen explicitly."""
    key = _BROWSER_ALIASES.get((setting or "").strip().lower())
    if key is None:
        raise CourseraError(f"Unknown browser_channel '{setting}' in settings.json. "
                            "Use \"chrome\", \"chromium\" or \"msedge\".")
    if key in ("auto", "chrome"):
        return ["chrome", "chromium"]
    return [key]


class CourseraBrowser:
    def __init__(self, profile_dir: Path, channel: str = "auto", headless: bool = False, log=print):
        self.profile_dir = profile_dir
        self.channel = channel
        self.headless = headless
        self.log = log
        self._pw = None
        self.ctx = None
        self.browser_name = ""

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        order = browser_order(self.channel)
        self._pw = sync_playwright().start()
        errors = []
        for name in order:
            channel, label = BROWSERS[name]
            profile = self.profile_dir / name
            profile.mkdir(parents=True, exist_ok=True)
            kwargs = dict(user_data_dir=str(profile), headless=self.headless, viewport=None,
                          args=["--disable-blink-features=AutomationControlled"])
            if channel:
                kwargs["channel"] = channel
            try:
                self.ctx = self._pw.chromium.launch_persistent_context(**kwargs)
            except Exception as e:
                errors.append(f"{label}: {str(e).strip().splitlines()[0] if str(e).strip() else e}")
                if name != order[-1]:
                    self.log(f"Could not open {label}; trying the next browser...")
                continue
            self.browser_name = label
            self.log(f"Browser: {label}")
            return self
        self._pw.stop()
        raise CourseraError("Could not start a browser.\n  " + "\n  ".join(errors))

    def __exit__(self, *exc):
        try:
            if self.ctx:
                self.ctx.close()
        finally:
            if self._pw:
                self._pw.stop()

    @property
    def page(self):
        return self.ctx.pages[0] if self.ctx.pages else self.ctx.new_page()

    def logged_in(self) -> bool:
        return any(c["name"] == "CAUTH" for c in self.ctx.cookies(BASE))

    def login(self, timeout_s: int = 900) -> bool:
        if self.logged_in():
            self.log("You are already logged in to Coursera.")
            return True
        self.page.goto(LOGIN_URL)
        self.log("A browser window is open. Please log in to Coursera there (email + password).")
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.logged_in():
                self.log("Login detected. Session saved.")
                time.sleep(2)
                return True
            time.sleep(2)
        return False

    def _json(self, url: str) -> dict:
        resp = self.ctx.request.get(url, timeout=60_000)
        if resp.status in (401, 403):
            raise CourseraError("Coursera refused access (not logged in, or not enrolled in this course).")
        if not resp.ok:
            raise CourseraError(f"Coursera API error {resp.status} for {url}")
        return resp.json()

    def get_course(self, slug: str) -> Course:
        if not self.logged_in():
            raise CourseraError("Not logged in. Choose 'Log in to Coursera' first.")
        self.page.goto(f"{BASE}/learn/{slug}/home/welcome", wait_until="domcontentloaded")
        name, cid = slug, ""
        try:
            info = self._json(COURSE_INFO.format(slug=slug))
            el = (info.get("elements") or [{}])[0]
            name, cid = el.get("name") or slug, el.get("id") or ""
        except CourseraError:
            pass
        return parse_materials(self._json(MATERIALS.format(slug=slug)), slug, name, cid)

    def video_urls(self, course: Course, item_id: str, resolution: str) -> tuple[str | None, str | None]:
        mp4 = subs = None
        try:
            data = self._json(LECTURE_VIDEO.format(course_id=course.id, item_id=item_id))
            vids = (data.get("linked") or {}).get("onDemandVideos.v1") or []
            if vids:
                mp4, subs = pick_video_and_subs(vids[0], resolution)
        except CourseraError as e:
            self.log(f"    API lookup failed ({e}); trying the lecture page instead.")
        if not mp4 or not subs:
            p_mp4, p_subs = self._from_page(course.slug, item_id)
            mp4, subs = mp4 or p_mp4, subs or p_subs
        return mp4, subs

    def _from_page(self, slug: str, item_id: str) -> tuple[str | None, str | None]:
        page = self.page
        page.goto(f"{BASE}/learn/{slug}/lecture/{item_id}", wait_until="domcontentloaded")
        try:
            page.wait_for_selector("video", timeout=45_000)
        except Exception:
            return None, None
        info = page.evaluate("""() => {
            const v = document.querySelector('video');
            const srcs = [...document.querySelectorAll('video source')].map(s => s.src);
            if (v && v.currentSrc) srcs.unshift(v.currentSrc);
            const tracks = [...document.querySelectorAll('video track')]
                .map(t => ({lang: t.srclang || '', src: t.src}));
            return {srcs, tracks};
        }""")
        mp4 = next((s for s in info["srcs"] if s and not s.startswith("blob:") and ".mp4" in s), None)
        subs = next((t["src"] for t in info["tracks"] if t["lang"].lower().startswith("en") and t["src"]), None)
        return mp4, subs

    def download(self, url: str, dest: Path, log_progress: bool = True) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        host = urllib.parse.urlparse(url).hostname or ""
        if host.endswith("coursera.org"):
            resp = self.ctx.request.get(url, timeout=600_000)
            if not resp.ok:
                raise CourseraError(f"Download failed ({resp.status}): {dest.name}")
            tmp.write_bytes(resp.body())
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, 0.0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if log_progress and total and time.time() - last > 1:
                        last = time.time()
                        print(f"\r    {dest.name}: {done * 100 // total}%", end="", flush=True)
            if log_progress and total:
                print(f"\r    {dest.name}: 100%")
        tmp.replace(dest)
