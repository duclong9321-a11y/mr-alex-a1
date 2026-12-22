#!/usr/bin/env python3
"""Tạo file .mp3 giọng AI Neural cho Vở A1 (mr-alex-a1) bằng edge-tts.

Bài học được đọc từ hai nơi, theo đúng cấu trúc app đang dùng:
1. DEFAULT_LESSONS trong index.html (Bài 1-3)
2. mọi file lessons/*.json (một bài, một mảng bài, hoặc file sao lưu {"lessons": [...]});
     bài trùng lesson_id trong lessons/ sẽ thay bài trong index.html

Ví dụ:
  python scripts/generate_audio.py --lessons 1-5
  python scripts/generate_audio.py --lessons all --accent en-GB
  python scripts/generate_audio.py --lessons all --dry-run      # chỉ đếm, không tải

File tạo ra:
  audio/l05-3f9a1c7b2e.mp3    l + số bài + 10 ký tự SHA-1 của "giọng + câu"
  audio/manifest.json         {"files": {"en-US": {"f|I'm fine.": "audio/l01-....mp3"}}}
                              f = giọng nữ (mặc định), m = giọng nam (vai B trong Shadowing)
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

VOICES = {
    "en-US": {"f": "en-US-AvaNeural", "m": "en-US-AndrewNeural"},
    "en-GB": {"f": "en-GB-SoniaNeural", "m": "en-GB-RyanNeural"},
}
# Từ đứng một mình dễ bị đọc nhầm âm: gửi cho máy một từ đồng âm. File vẫn gắn với từ gốc.
SAY_AS = {"read": "reed", "use": "yews"}

KINDS = ("vocab", "examples", "patterns", "shadowing", "speaking", "grammar", "exercises")
OUR_FILE = re.compile(r"^l\d{2,}-([0-9a-f]{10})\.mp3$")

# edge-tts luôn trả về MP3 24 kHz, mono, 48 kbps: mỗi khung 144 byte, 6000 byte mỗi giây
FRAME, BYTES_PER_SEC, TICKS_PER_SEC = 144, 6000, 10_000_000
TAIL_SEC = 0.35  # khoảng lặng giữ lại sau từ cuối


# ---------------------------------------------------------------- đọc bài học
def norm(text: str) -> str:
    """Khóa trong manifest. Phải giống hệt Clip.key() trong index.html."""
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub("[\u2018\u2019\u02bc`]", "'", t)
    t = re.sub("[\u201c\u201d]", '"', t).replace("\u2026", " ")
    return re.sub(r"\s+", " ", t).strip()


def load_lessons(root: Path) -> dict[int, dict]:
    lessons: dict[int, dict] = {}

    def add(data, where: str) -> None:
        items = data.get("lessons", [data]) if isinstance(data, dict) else data
        if isinstance(items, dict):
            items = list(items.values())
        n = 0
        for x in items:
            x = x.get("data", x) if isinstance(x, dict) else {}
            if isinstance(x.get("lesson_id"), int):
                lessons[x["lesson_id"]] = x
                n += 1
        print(f"Đọc {n} bài từ {where}")

    index = root / "index.html"
    if index.exists():
        html = index.read_text(encoding="utf-8")
        m = re.search(r"const DEFAULT_LESSONS\s*=\s*(?=\[)", html)
        if m:
            add(json.JSONDecoder().raw_decode(html, m.end())[0], "index.html")
    root_json = root / "lessons.json"
    if root_json.exists():
        try:
            add(json.loads(root_json.read_text(encoding="utf-8-sig")), "lessons.json")
        except json.JSONDecodeError as e:
            sys.exit(f"File lessons.json không phải JSON hợp lệ: {e}")
    for f in sorted((root / "lessons").glob("*.json")):
        try:
            add(json.loads(f.read_text(encoding="utf-8-sig")), f"lessons/{f.name}")
        except json.JSONDecodeError as e:
            sys.exit(f"File lessons/{f.name} không phải JSON hợp lệ: {e}")
    return dict(sorted(lessons.items()))


def stressed_word(v: dict) -> str | None:
    """Từ có trọng âm trong một cụm ("driver" trong "bus driver"): app đọc riêng ở câu hỏi trọng âm."""
    def bare(s: str) -> str:
        s = unicodedata.normalize("NFD", s.lower())
        return "".join(c for c in s if c.isalnum())

    syl, i, groups = v.get("syllables") or [v["word"]], 0, []
    for w in v["word"].split():
        t, acc, g = bare(w), "", []
        while t and len(acc) < len(t) and i < len(syl):
            acc += bare(syl[i])
            g.append(syl[i])
            i += 1
        if acc != t:
            groups = [syl]
            break
        if g:
            groups.append(g)
    k = 0
    for g in groups:
        k += len(g)
        if k >= v.get("stress", 1):
            return "".join(g) if len(g) > 1 else None
    return None


def is_english(s: str) -> bool:
    return bool(re.search("[A-Za-z]{2}", s)) and s.isascii() and not s.startswith(("/", "-"))


def texts_of(lesson: dict, kinds: set[str]) -> list[tuple[str, str]]:
    """Mọi câu có nút loa trong một bài: [(vai, câu)]."""
    out: list[tuple[str, str]] = []

    def add(kind: str, text, role: str = "f") -> None:
        if kind in kinds and text and re.search(r"\w", norm(text)):
            out.append((role, norm(text)))

    for v in lesson.get("vocab", []):
        add("vocab", v.get("say") or v.get("word"))
        add("vocab", stressed_word(v))
        add("examples", v.get("example_en"))
    for p in lesson.get("patterns", []):
        for x in p.get("examples", []):
            add("patterns", x.get("en"))
    for d in lesson.get("shadowing", []):
        for x in d.get("lines", []):
            add("shadowing", x.get("en"), "m" if x.get("speaker") == "B" else "f")
    for s in lesson.get("speaking", []):
        add("speaking", s.get("question_en"))
        add("speaking", s.get("answer_en"))
    for g in (lesson.get("review") or {}).get("grammar", []):
        for x in g.get("examples", []):
            add("grammar", x.get("en"))
    for e in lesson.get("exercises", []):
        answer = str(e.get("answer", ""))
        if e.get("type") == "fill":
            add("exercises", re.sub(r"_{2,}", lambda _: answer, e.get("sentence_en", "")))
        elif e.get("audio_text"):
            add("exercises", e["audio_text"])
        elif e.get("type") in ("order", "type", "dictation") or is_english(answer):
            add("exercises", answer)
    return list(dict.fromkeys(out))


def parse_lessons(spec: str, have: list[int]) -> list[int]:
    if spec.strip().lower() in ("", "all"):
        return have
    want: set[int] = set()
    for part in re.split(r"[,\s]+", spec.strip()):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            sys.exit(f"Không hiểu cụm bài {part!r}. Hãy nhập dạng 1-5, 7, 1-3,8 hoặc all.")
        a, b = int(m[1]), int(m[2] or m[1])
        want.update(range(min(a, b), max(a, b) + 1))
    missing = sorted(want - set(have))
    if missing:
        print(f"Chưa có dữ liệu của Bài {', '.join(map(str, missing))}: bỏ qua.")
    return [i for i in have if i in want]


# ---------------------------------------------------------------- tạo audio
def digest(voice: str, text: str) -> str:
    return hashlib.sha1(f"{voice}\n{text}".encode()).hexdigest()[:10]


def trim_tail(mp3: bytes, end_ticks: int) -> bytes:
    """Cắt khoảng lặng cuối theo ranh giới khung MP3: không nén lại nên không giảm chất lượng."""
    keep = (int((end_ticks / TICKS_PER_SEC + TAIL_SEC) * BYTES_PER_SEC) // FRAME + 1) * FRAME
    regular = len(mp3) % FRAME == 0 and all(
        mp3[i] == 0xFF and mp3[i + 1] & 0xE0 == 0xE0 for i in range(0, len(mp3), FRAME)
    )
    return mp3[:keep] if end_ticks and regular and keep < len(mp3) else mp3


async def synth(text: str, voice: str, trim: bool) -> bytes:
    import edge_tts

    audio, end = bytearray(), 0
    async for c in edge_tts.Communicate(text, voice, boundary="WordBoundary").stream():
        if c["type"] == "audio":
            audio += c["data"]
        elif c["type"] == "WordBoundary":
            end = max(end, c["offset"] + c["duration"])
    if len(audio) < 5 * FRAME:
        raise RuntimeError("máy chủ trả về audio rỗng")
    return trim_tail(bytes(audio), end) if trim else bytes(audio)


async def generate(jobs: list[dict], out: Path, args, on_saved) -> list[dict]:
    """Tạo các file còn thiếu. Trả về danh sách câu chưa làm được."""
    queue, failed = list(reversed(jobs)), []
    state = {"done": 0, "streak": 0, "stop": ""}
    t0 = time.monotonic()

    async def one(job: dict) -> None:
        for attempt in range(1, args.retries + 1):
            try:
                data = await synth(SAY_AS.get(job["text"], job["text"]), job["voice"], not args.no_trim)
                break
            except (ValueError, TypeError):
                raise  # sai tham số: thử lại cũng vô ích
            except Exception as e:  # mạng, 403/429, NoAudioReceived...
                if attempt == args.retries or state["stop"]:
                    raise
                wait = min(60, 2 ** attempt) + random.random()
                print(f"  thử lại {attempt}/{args.retries - 1} sau {wait:.0f}s: {job['text'][:50]!r} ({type(e).__name__})")
                await asyncio.sleep(wait)
        tmp = out / (job["file"] + ".part")
        tmp.write_bytes(data)
        tmp.replace(out / job["file"])

    async def worker() -> None:
        while queue and not state["stop"]:
            if args.max_minutes and time.monotonic() - t0 > args.max_minutes * 60:
                state["stop"] = f"hết {args.max_minutes} phút"
                return
            job = queue.pop()
            try:
                await one(job)
            except Exception as e:
                failed.append(job)
                state["streak"] += 1
                print(f"  LỖI {job['text'][:60]!r}: {type(e).__name__}: {e}")
                if state["streak"] >= 6:
                    state["stop"] = "6 câu liên tiếp bị lỗi, có thể đang bị chặn tạm thời"
                continue
            state["streak"] = 0
            state["done"] += 1
            on_saved(job)
            if state["done"] % 50 == 0 or state["done"] == len(jobs):
                print(f"  {state['done']}/{len(jobs)} file, {time.monotonic() - t0:.0f}s", flush=True)
            await asyncio.sleep(args.sleep)

    await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    if state["stop"]:
        print(f"Dừng sớm: {state['stop']}. Chạy lại lệnh cũ để làm tiếp phần còn thiếu.")
    return failed + queue


def write_manifest(path: Path, voices: dict, files: dict) -> None:
    data = {"version": 1, "voices": voices, "files": {a: dict(sorted(f.items())) for a, f in sorted(files.items())}}
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tạo audio AI Neural cho Vở A1")
    ap.add_argument("--lessons", default="all", help="cụm bài: 1-5, 7, 1-3,8 hoặc all")
    ap.add_argument("--accent", default="en-US", choices=[*VOICES, "both"], help="giọng Mỹ, giọng Anh hoặc cả hai")
    ap.add_argument("--voice-a", help="đổi giọng chính và vai A, ví dụ en-US-AriaNeural")
    ap.add_argument("--voice-b", help="đổi giọng vai B, ví dụ en-US-BrianNeural")
    ap.add_argument("--only", default=",".join(KINDS), help="chỉ làm một số phần: " + ",".join(KINDS))
    ap.add_argument("--concurrency", type=int, default=3, help="số câu tải cùng lúc")
    ap.add_argument("--sleep", type=float, default=0.3, help="số giây nghỉ sau mỗi câu")
    ap.add_argument("--retries", type=int, default=5, help="số lần thử mỗi câu")
    ap.add_argument("--max-minutes", type=float, default=0, help="tự dừng sau số phút này, 0 = không giới hạn")
    ap.add_argument("--no-trim", action="store_true", help="giữ nguyên khoảng lặng cuối file")
    ap.add_argument("--prune", action="store_true", help="xóa file .mp3 cũ không còn câu nào dùng")
    ap.add_argument("--dry-run", action="store_true", help="chỉ đếm, không tải")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent, help="thư mục gốc của repo")
    args = ap.parse_args()

    accents = list(VOICES) if args.accent == "both" else [args.accent]
    if (args.voice_a or args.voice_b) and len(accents) > 1:
        sys.exit("Đổi giọng thì chọn một accent, không dùng both.")
    for v in filter(None, (args.voice_a, args.voice_b)):
        if not v.startswith(accents[0]):
            sys.exit(f"Giọng {v} không thuộc accent {accents[0]}.")
    voices = {a: {"f": args.voice_a or VOICES[a]["f"], "m": args.voice_b or VOICES[a]["m"]} for a in accents}
    kinds = {k.strip() for k in args.only.split(",") if k.strip()}
    if kinds - set(KINDS):
        sys.exit(f"--only không có mục {', '.join(sorted(kinds - set(KINDS)))}. Các mục: {', '.join(KINDS)}")

    lessons = load_lessons(args.root)
    if not lessons:
        sys.exit("Không tìm thấy bài học nào trong index.html hoặc lessons/*.json.")
    chosen = parse_lessons(args.lessons, list(lessons))
    if not chosen:
        sys.exit("Không có bài nào để làm.")

    out = args.root / "audio"
    path = out / "manifest.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    on_disk = {m[1]: f.name for f in out.glob("*.mp3") if (m := OUR_FILE.match(f.name)) and f.stat().st_size}

    # Câu dùng ở nhiều bài chỉ có một file, mang số của bài đầu tiên
    owner: dict[tuple[str, str], int] = {}
    for i, lesson in lessons.items():
        for x in texts_of(lesson, set(KINDS)):
            owner.setdefault(x, i)
    wanted = dict.fromkeys(x for i in chosen for x in texts_of(lessons[i], kinds))

    all_voices = {**old.get("voices", {}), **voices}
    files: dict[str, dict[str, str]] = {}
    for a, entries in old.get("files", {}).items():  # giữ mục cũ nếu file còn và câu còn trong bài
        files[a] = {k: p for k, p in entries.items() if (args.root / p).exists() and tuple(k.split("|", 1)) in owner}

    jobs, skipped = [], 0
    for a in accents:
        table = files.setdefault(a, {})
        for (role, text), i in owner.items():
            h = digest(voices[a][role], text)
            if h in on_disk:
                if (role, text) in wanted or f"{role}|{text}" not in table:
                    table[f"{role}|{text}"] = f"audio/{on_disk[h]}"
                skipped += (role, text) in wanted
            elif (role, text) in wanted:
                jobs.append({"accent": a, "role": role, "text": text, "voice": voices[a][role], "file": f"l{i:02d}-{h}.mp3"})

    # Ước lượng: khoảng 14 ký tự mỗi giây, cộng đầu và cuối file
    mb = sum(len(j["text"]) / 14 + 0.6 for j in jobs) * BYTES_PER_SEC / 1e6
    print(f"Bài {', '.join(map(str, chosen))} | {', '.join(accents)} | {len(wanted)} câu, "
          f"đã có {skipped}, cần tạo {len(jobs)} (ước lượng {mb:.0f} MB)")
    if args.dry_run:
        return 0
    out.mkdir(exist_ok=True)

    todo: list[dict] = []
    if jobs:
        saved = 0

        def on_saved(job: dict) -> None:
            nonlocal saved
            files[job["accent"]][f"{job['role']}|{job['text']}"] = f"audio/{job['file']}"
            saved += 1
            if saved % 100 == 0:
                write_manifest(path, all_voices, files)

        try:
            todo = asyncio.run(generate(jobs, out, args, on_saved))
        finally:
            for f in out.glob("*.part"):
                f.unlink()
            write_manifest(path, all_voices, files)
    else:
        write_manifest(path, all_voices, files)

    if args.prune:
        used = {Path(p).name for t in files.values() for p in t.values()}
        stale = [f for f in out.iterdir() if OUR_FILE.match(f.name) and f.name not in used]
        for f in stale:
            f.unlink()
        print(f"Đã xóa {len(stale)} file cũ không còn dùng.")

    size = sum(f.stat().st_size for f in out.glob("*.mp3")) / 1e6
    print(f"Xong: tạo {len(jobs) - len(todo)} file, còn thiếu {len(todo)}. Thư mục audio/ nặng {size:.1f} MB.")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main())
