#!/usr/bin/env python3
"""Incremental multimodal evaluation through an OpenAI-compatible /v1/responses API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import sqlite3
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse
import sys

ROOT = Path(__file__).resolve().parent

from dotenv import load_dotenv
from openai import AsyncOpenAI
import yaml

try:
    import evalution as scoring
except ModuleNotFoundError:
    # This checkout retained only evalution.py's bytecode cache. Reuse the
    # matching source utility elsewhere in the workspace when available.
    fallback = ROOT.parent / "\u4e34\u65f6\u4e0b\u8f7d\u7684\u6587\u4ef6" / "7b-eval"
    if not (fallback / "evalution.py").is_file():
        raise
    sys.path.insert(0, str(fallback))
    import evalution as scoring


DATA_DIR = ROOT / "test_dataset"
MEDIA_DIR = ROOT / "multimedia"
EMOTIONS = (
    "afraid", "angry", "annoyed", "anticipating", "anxious", "apprehensive",
    "ashamed", "caring", "confident", "content", "devastated", "disappointed",
    "disgusted", "embarrassed", "excited", "faithful", "furious", "grateful",
    "guilty", "hopeful", "impressed", "jealous", "joyful", "lonely", "nostalgic",
    "prepared", "proud", "sad", "sentimental", "surprised", "terrified", "trusting",
)
STRATEGY_DEFINITIONS = (
    ("Question", "Ask a genuine question to seek elaboration, clarification, or exploration from the speaker (a rhetorical question giving advice is Providing Suggestions)."),
    ("Restatement or Paraphrasing", "Repeat or rephrase the speaker's stated events, facts, or meaning without adding a substantial emotional judgment."),
    ("Reflection of feelings", "Explicitly recognize, name, or mirror the speaker's feelings or emotional experience (e.g., 'That sounds painful'); mere factual repetition does not count."),
    ("Self-disclosure", "Share a specific personal experience, feeling, or circumstance about yourself that relates to the speaker (a generic 'I understand' does not count)."),
    ("Affirmation and Reassurance", "Validate the speaker, recognize their strengths or effort, or offer encouragement and supportive reassurance."),
    ("Providing Suggestions", "Recommend a concrete action, coping step, or way forward for the speaker to try, consider, or change, whether direct ('try...') or indirect ('maybe you could...')."),
    ("Information", "Offer factual, explanatory, or practical knowledge as the main act without urging or directing the speaker to take a specific action."),
    ("Others", "Greetings, brief acknowledgments, or conversational replies where none of the 7 support strategies above is clearly the dominant act."),
)
STRATEGIES = tuple(name for name, _ in STRATEGY_DEFINITIONS)
CONFIG_PATH = ROOT / "config.yaml"
VIDEO_MAX_PIXELS = 50_176
THINKING_DISABLED = True
TAG_RE = re.compile(r"<\s*/?\s*[A-Za-z_][\w:-]*\s*>", re.I)
TAG_NAMES = ("speaker_state", "emotion", "belief_or_interpretation", "need_or_goal", "uncertainty", "listener_plan", "communicative_goal", "primary_strategy", "response")


def build_prompt(row: dict) -> str:
    history = []
    for turn in row.get("dialogue_history") or []:
        role = str(turn.get("role", "")).lower()
        role = "user" if role in ("user", "speaker") else "assistant" if role in ("assistant", "listener") else None
        if role is None:
            raise ValueError(f"{row['id']}: invalid dialogue role {turn.get('role')!r}")
        history.append(f"{role}: {str(turn.get('content', turn.get('text', ''))).strip()}")
    guide = "\n".join(f"  - {name}: {desc}" for name, desc in STRATEGY_DEFINITIONS)
    history_text = "\n".join(history) or "(none)"
    prompt = (
        "Task: Act as an empathetic listener. Analyze the dialogue and any available "
        "audio/video of the current speaker utterance, then plan and generate an "
        "empathetic response.\n\n"
        "Strict Generation Order (follow step by step without reordering):\n"
        "1. <speaker_state> -> 2. <listener_plan> (<communicative_goal> -> "
        "<primary_strategy>) -> 3. <response>.\n"
        "Each stage must build directly on the previous stage: first infer the "
        "speaker's state from evidence, then decide your communicative goal and "
        "single primary strategy, and finally write a response that faithfully "
        "executes that goal and strategy.\n\n"
        "Field Definitions and Roles:\n"
        "- <speaker_state>: Evidence-grounded analysis of the speaker based ONLY on "
        "the dialogue, context, and supplied audio/video (do not invent facts or diagnose).\n"
        "  * <emotion>: Identify the speaker's current emotion (choose exactly one).\n"
        "  * <belief_or_interpretation>: Summarize how the speaker interprets their situation.\n"
        "  * <need_or_goal>: Infer what support, understanding, or help the speaker seeks.\n"
        "  * <uncertainty>: State explicitly what cannot be inferred confidently.\n"
        "- <listener_plan>: Plan your reply BEFORE writing it.\n"
        "  * <communicative_goal>: Specific supportive aim (do not merely repeat the strategy name).\n"
        "  * <primary_strategy>: Exactly ONE dominant support strategy your reply will execute.\n"
        "- <response>: Natural, warm, concise empathetic reply faithfully executing the plan.\n\n"
        "Allowed Emotions (choose exactly one):\n" + ", ".join(EMOTIONS) + ".\n\n"
        "Allowed Primary Strategies (choose exactly one):\n" + guide + "\n\n"
        "Formatting Rules:\n"
        "- Fill every tag with a concise value in English.\n"
        "- Output ONLY the tagged structure, with no text before <speaker_state> or after </response>.\n\n"
        f"Topic: {row.get('topic') or 'None'}\n"
        f"Context: {row.get('context') or '(not provided)'}\n"
        f"Earlier dialogue:\n{history_text}\n\n"
        f"Current speaker utterance:\n{str(row.get('current_utterance') or '').strip()}"
    )
    if row.get("audio_path"):
        prompt += "\n<audio>"
    if row.get("video_path"):
        prompt += "\n<video>"
    prompt += (
        "\n\nReturn exactly this structure, with a short value inside every tag:\n"
        "<speaker_state>\n"
        "<emotion>one allowed emotion</emotion>\n"
        "<belief_or_interpretation>evidence-grounded interpretation</belief_or_interpretation>\n"
        "<need_or_goal>possible need or goal</need_or_goal>\n"
        "<uncertainty>what cannot be inferred confidently</uncertainty>\n"
        "</speaker_state>\n"
        "<listener_plan>\n"
        "<communicative_goal>listener's goal</communicative_goal>\n"
        "<primary_strategy>one allowed strategy</primary_strategy>\n"
        "</listener_plan>\n"
        "<response>empathetic reply</response>"
    )
    return prompt


def parse_prediction(text: str) -> dict:
    values = defaultdict(list)
    for tag in TAG_NAMES:
        values[tag] = [v.strip() for v in re.findall(rf"<{tag}\s*>(.*?)</{tag}\s*>", text or "", re.I | re.S)]
    result = {}
    for key, label_set in (("emotion", EMOTIONS), ("primary_strategy", STRATEGIES)):
        raw = values[key][0] if values[key] else ""
        result[key] = next((label for label in label_set if raw.casefold() == label.casefold()), raw or None)
    result["response"] = values["response"][0] if values["response"] else None
    result["format_complete"] = bool(all(len(values[tag]) == 1 and values[tag][0] for tag in TAG_NAMES))
    return result


def load_inputs(limit: int, dataset: str | None = None) -> list[dict]:
    rows = []
    for path in sorted(DATA_DIR.glob("*.jsonl")):
        if dataset and path.stem.casefold() != dataset.casefold():
            continue
        file_rows = scoring.read_records(path)
        if limit:
            file_rows = file_rows[:limit]
        for row in file_rows:
            item = dict(row)
            item.setdefault("dataset", path.stem)
            rows.append(item)
    if not rows:
        raise ValueError(f"No JSONL test files found under {DATA_DIR}")
    return rows


def local_media(source: str | None) -> Path | None:
    if not source:
        return None
    raw = str(source).replace("\\", "/")
    name = Path(urlparse(raw).path).name
    for subdir in ("test_audio", "test_video"):
        candidate = MEDIA_DIR / subdir / name
        if candidate.is_file():
            return candidate
    path = Path(source)
    if path.is_file():
        return path
    raise FileNotFoundError(f"Media not found under {MEDIA_DIR}: {source}")


def image_frames(video: Path, max_frames: int = 4, max_pixels: int = VIDEO_MAX_PIXELS) -> list[str]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True,
    )
    duration = max(float(probe.stdout.strip()), 0.01)
    times = [(i + 0.5) * duration / max_frames for i in range(max_frames)]
    frames = []
    for sec in times:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{sec:.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale=w='trunc(iw*min(1,sqrt({max_pixels}/(iw*ih)))/2)*2':h='trunc(ih*min(1,sqrt({max_pixels}/(iw*ih)))/2)*2':flags=lanczos", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
            capture_output=True, check=True,
        )
        if result.stdout:
            frames.append("data:image/jpeg;base64," + base64.b64encode(result.stdout).decode("ascii"))
    return frames


def response_input(prompt: str, audio: Path | None, video: Path | None, video_frames: int = 4, video_max_pixels: int = VIDEO_MAX_PIXELS) -> list[dict]:
    content = [{"type": "input_text", "text": prompt}]
    if audio:
        ext = audio.suffix.lower().lstrip(".")
        if ext not in ("wav", "mp3"):
            raise ValueError(f"Unsupported audio format for Responses API: {audio}")
        data = base64.b64encode(audio.read_bytes()).decode("ascii")
        content.append({"type": "input_audio", "input_audio": {"data": data, "format": ext}})
    if video:
        content.extend({"type": "input_image", "image_url": frame} for frame in image_frames(video, video_frames, video_max_pixels))
    return content


def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA busy_timeout=30000")
    db.execute("CREATE TABLE IF NOT EXISTS runs (run_key TEXT PRIMARY KEY, model TEXT NOT NULL, config_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    db.execute("""CREATE TABLE IF NOT EXISTS responses (
        cache_key TEXT PRIMARY KEY, run_key TEXT NOT NULL, sample_id TEXT NOT NULL,
        dataset TEXT, prompt_sha256 TEXT NOT NULL, request_json TEXT NOT NULL,
        response_text TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
        input_tokens INTEGER, cached_input_tokens INTEGER, output_tokens INTEGER,
        total_tokens INTEGER, reasoning_tokens INTEGER, reasoning_items INTEGER,
        reasoning_content_exposed INTEGER, thinking_disabled_confirmed INTEGER,
        latency_seconds REAL, raw_response_json TEXT,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    db.execute("CREATE INDEX IF NOT EXISTS idx_responses_run_dataset ON responses(run_key, dataset)")
    columns = {row[1] for row in db.execute("PRAGMA table_info(responses)")}
    for name, sql_type in (("reasoning_tokens", "INTEGER"), ("reasoning_items", "INTEGER"),
                           ("reasoning_content_exposed", "INTEGER"), ("thinking_disabled_confirmed", "INTEGER")):
        if name not in columns:
            db.execute(f"ALTER TABLE responses ADD COLUMN {name} {sql_type}")
    db.commit()
    return db


class RateLimiter:
    def __init__(self, rpm: int):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.lock = asyncio.Lock()
        self.next_at = 0.0

    async def wait(self):
        async with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_at - now)
            self.next_at = max(now, self.next_at) + self.interval
        if delay:
            await asyncio.sleep(delay)


def usage_values(response) -> tuple[int | None, int | None, int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None, None
    details = getattr(usage, "input_tokens_details", None)
    return (
        getattr(usage, "input_tokens", None),
        getattr(details, "cached_tokens", None) if details else None,
        getattr(usage, "output_tokens", None),
        getattr(usage, "total_tokens", None),
    )


def reasoning_status(response) -> dict:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "output_tokens_details", None) if usage else None
    reasoning_tokens = getattr(details, "reasoning_tokens", None) if details else None
    reasoning_items = [item for item in (getattr(response, "output", []) or [])
                       if getattr(item, "type", "") == "reasoning"]
    exposed_reasoning = any(getattr(item, "summary", None) or getattr(item, "content", None)
                            for item in reasoning_items)
    confirmed = reasoning_tokens == 0 and not exposed_reasoning
    return {"reasoning_tokens": reasoning_tokens, "reasoning_items": len(reasoning_items),
            "reasoning_content_exposed": bool(exposed_reasoning), "thinking_disabled_confirmed": confirmed}


def output_text(response) -> str:
    direct = getattr(response, "output_text", None)
    if direct:
        return direct
    chunks = []
    for item in getattr(response, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            if getattr(part, "type", "") == "output_text":
                chunks.append(getattr(part, "text", ""))
    return "\n".join(chunks)


async def generate(args):
    load_dotenv(ROOT / ".env")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    base_url = args.base_url or os.getenv("BASE_URL")
    api_key = args.api_key or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    model = args.model or os.getenv("MODEL")
    if not base_url or not api_key or not model:
        raise SystemExit("Set BASE_URL, API_KEY, and MODEL in .env or pass command-line options.")
    if not base_url.rstrip("/").endswith("/v1"):
        raise SystemExit("BASE_URL should end with /v1 (the evaluator calls /responses).")
    temperature = args.temperature if args.temperature is not None else float(config.get("temperature", 0.0))
    top_p = args.top_p if args.top_p is not None else float(config.get("top_p", 1.0))
    rpm = args.rpm if args.rpm is not None else int(config.get("rpm", 20))
    concurrency = args.concurrency if args.concurrency is not None else int(config.get("concurrency", 4))
    video_frames = args.video_frames if args.video_frames is not None else int(config.get("fps_max_frames", 4))
    video_max_pixels = int(config.get("video_max_pixels", VIDEO_MAX_PIXELS))
    max_output_tokens = args.max_output_tokens if args.max_output_tokens is not None else int(config.get("max_output_tokens", 384))
    if rpm < 1 or concurrency < 1:
        raise SystemExit("RPM and concurrency must both be positive.")

    rows = load_inputs(args.limit, args.dataset)
    if args.smoke:
        rows = [next((row for row in rows if row.get("audio_path") or row.get("video_path")), rows[0])]
    if args.no_audio:
        for row in rows:
            row["audio_path"] = None
    if args.text_only:
        for row in rows:
            row["audio_path"] = None
            row["video_path"] = None
    db = open_db(args.db)
    run_config = {"base_url": base_url.rstrip("/"), "model": model, "temperature": temperature, "top_p": top_p, "max_output_tokens": max_output_tokens,
                  "prompt_style": "detailed", "video_frames": video_frames, "video_max_pixels": video_max_pixels,
                  "thinking_disabled_requested": THINKING_DISABLED, "text_only": args.text_only,
                  "audio_included": not (args.text_only or args.no_audio), "video_included": not args.text_only,
                  "dataset_filter": args.dataset}
    run_key = hashlib.sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()
    db.execute("INSERT OR IGNORE INTO runs(run_key, model, config_json) VALUES (?, ?, ?)",
               (run_key, model, json.dumps(run_config, ensure_ascii=False, sort_keys=True)))
    db.commit()
    limiter = RateLimiter(rpm)
    semaphore = asyncio.Semaphore(concurrency)
    client = AsyncOpenAI(api_key=api_key, base_url=base_url.rstrip("/"), max_retries=0, timeout=args.timeout)
    in_flight = 0
    peak_in_flight = 0

    async def one(row):
        nonlocal in_flight, peak_in_flight
        prompt = build_prompt(row)
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_key = hashlib.sha256(f"{run_key}\0{row['id']}".encode()).hexdigest()
        cached = db.execute("SELECT status, prompt_sha256 FROM responses WHERE cache_key=?", (cache_key,)).fetchone()
        if cached and cached[0] == "success" and cached[1] == prompt_hash:
            return "cached"
        audio = local_media(row.get("audio_path"))
        video = local_media(row.get("video_path"))
        async with semaphore:
            content = await asyncio.to_thread(response_input, prompt, audio, video, video_frames, video_max_pixels)
            request = {"model": model, "input": [{"role": "user", "content": content}],
                       "temperature": temperature, "top_p": top_p, "max_output_tokens": max_output_tokens,
                       "reasoning": {"effort": "none"}}
            started = time.perf_counter()
            error = None
            response = None
            for attempt in range(args.retries + 1):
                await limiter.wait()
                started = time.perf_counter()
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
                try:
                    response = await client.responses.create(**request)
                    error = None
                    break
                except Exception as exc:
                    error = repr(exc)
                    if attempt < args.retries:
                        await asyncio.sleep(min(2 ** attempt, 30))
                finally:
                    in_flight -= 1
        latency = time.perf_counter() - started
        text = output_text(response) if response else ""
        in_tok, cache_tok, out_tok, total_tok = usage_values(response) if response else (None, None, None, None)
        reasoning = reasoning_status(response) if response else {"reasoning_tokens": None, "reasoning_items": None,
                                                                 "reasoning_content_exposed": None, "thinking_disabled_confirmed": False}
        status = "success" if response else "error"
        db.execute("""INSERT INTO responses(cache_key, run_key, sample_id, dataset, prompt_sha256, request_json,
            response_text, status, error, input_tokens, cached_input_tokens, output_tokens, total_tokens,
            reasoning_tokens, reasoning_items, reasoning_content_exposed, thinking_disabled_confirmed,
            latency_seconds, raw_response_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(cache_key) DO UPDATE SET prompt_sha256=excluded.prompt_sha256, dataset=excluded.dataset,
            request_json=excluded.request_json, response_text=excluded.response_text,
            status=excluded.status, error=excluded.error, input_tokens=excluded.input_tokens,
            cached_input_tokens=excluded.cached_input_tokens, output_tokens=excluded.output_tokens,
            total_tokens=excluded.total_tokens, latency_seconds=excluded.latency_seconds,
            reasoning_tokens=excluded.reasoning_tokens, reasoning_items=excluded.reasoning_items,
            reasoning_content_exposed=excluded.reasoning_content_exposed,
            thinking_disabled_confirmed=excluded.thinking_disabled_confirmed,
            raw_response_json=excluded.raw_response_json, updated_at=CURRENT_TIMESTAMP""",
            (cache_key, run_key, str(row["id"]), row.get("dataset"), prompt_hash,
             json.dumps({k: v for k, v in request.items() if k != "input"} | {"prompt": prompt, "audio": str(audio) if audio else None, "video": str(video) if video else None}, ensure_ascii=False),
             text, status, error, in_tok, cache_tok, out_tok, total_tok,
             reasoning["reasoning_tokens"], reasoning["reasoning_items"],
             int(reasoning["reasoning_content_exposed"]) if reasoning["reasoning_content_exposed"] is not None else None,
             int(reasoning["thinking_disabled_confirmed"]), latency,
             response.model_dump_json() if response else None))
        db.commit()
        return status

    counter = Counter()
    lock = asyncio.Lock()
    async def task(row):
        status = await one(row)
        async with lock:
            counter[status] += 1
            finished = sum(counter.values())
            if finished % 10 == 0 or finished == len(rows):
                print(f"Progress {finished}/{len(rows)}: new={counter['success']}, cached={counter['cached']}, errors={counter['error']}", flush=True)

    try:
        await asyncio.gather(*(task(row) for row in rows))
    finally:
        await client.close()
        db.close()
    print(f"Run key: {run_key}; database: {args.db}; peak in-flight requests: {peak_in_flight}/{concurrency}")


def export(args):
    db = open_db(args.db)
    if args.run_key:
        run_key = args.run_key
    else:
        row = db.execute("SELECT run_key FROM runs ORDER BY created_at DESC LIMIT 1").fetchone()
        if not row:
            raise SystemExit("No runs recorded yet.")
        run_key = row[0]
    records = db.execute("SELECT sample_id,dataset,prompt_sha256,response_text,status,error,input_tokens,cached_input_tokens,output_tokens,total_tokens,latency_seconds,reasoning_tokens,reasoning_items,reasoning_content_exposed,thinking_disabled_confirmed FROM responses WHERE run_key=? ORDER BY dataset,sample_id", (run_key,)).fetchall()
    exported = []
    for rec in records:
        rid, dataset, prompt_hash, text, status, error, itok, ctok, otok, ttok, latency, rtok, ritems, rexposed, confirmed = rec
        parsed = parse_prediction(text)
        exported.append({"id": rid, "dataset": dataset, "prompt_sha256": prompt_hash,
                         "prediction": text, "status": status, "error": error,
                         "eval_format_complete": parsed["format_complete"], "eval_emotion": parsed["emotion"],
                         "eval_strategy": parsed["primary_strategy"], "eval_response": parsed["response"],
                         "input_tokens": itok, "cached_input_tokens": ctok, "output_tokens": otok,
                         "total_tokens": ttok, "reasoning_tokens": rtok, "reasoning_items": ritems,
                         "reasoning_content_exposed": bool(rexposed) if rexposed is not None else None,
                         "thinking_disabled_confirmed": bool(confirmed), "latency_seconds": latency})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in exported:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = defaultdict(list)
    for item in exported:
        stats[str(item["dataset"])].append(item)
    stats["overall"] = exported
    metrics = {}
    for name, items in sorted(stats.items()):
        success = [r for r in items if r["status"] == "success"]
        by_id = {str(r["id"]): r for r in scoring.read_records(DATA_DIR / f"{name}.jsonl")} if name != "overall" else {}
        if name == "overall":
            golds = {str(row["id"]): row for path in sorted(DATA_DIR.glob("*.jsonl")) for row in scoring.read_records(path)}
        else:
            golds = by_id
        metric_rows = []
        for r in items:
            gold = golds.get(str(r["id"]), {})
            metric_rows.append({"status": r["status"], "eval_format_complete": r["eval_format_complete"],
                                "gold_emotion": gold.get("emotion"), "eval_emotion": r["eval_emotion"],
                                "gold_strategy_teacher": gold.get("strategy"), "eval_strategy": r["eval_strategy"],
                                "eval_response": r["eval_response"], "reference_response": gold.get("reference_response")})
        def accuracy(gold_key, pred_key):
            pairs = [(r.get(gold_key), str(r.get(pred_key) or "").casefold()) for r in metric_rows if r.get(gold_key)]
            if not pairs:
                return None
            def matches(gold, pred):
                labels = gold if isinstance(gold, list) else [gold]
                return any(str(label).casefold() == pred for label in labels)
            return 100 * sum(matches(gold, pred) for gold, pred in pairs) / len(pairs)
        refs = [(r["eval_response"], r["reference_response"]) for r in metric_rows if r["eval_response"] and r["reference_response"]]
        metrics[name] = {"n_samples": len(items), "success_rate_percent": 100 * len(success) / len(items) if items else None,
                         "format_complete_rate_percent": 100 * sum(bool(r["eval_format_complete"]) for r in items) / len(items) if items else None,
                         "emotion_accuracy_percent": accuracy("gold_emotion", "eval_emotion"),
                         "strategy_accuracy_percent": accuracy("gold_strategy_teacher", "eval_strategy"),
                         "rouge_l_macro_f1_percent": 100 * statistics.mean(scoring.rouge_l(h, ref) for h, ref in refs) if refs else None,
                         "usage": {key: sum(r[key] or 0 for r in items) for key in ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")},
                         "errors": sum(r["status"] != "success" for r in items)}
    config = json.loads(db.execute("SELECT config_json FROM runs WHERE run_key=?", (run_key,)).fetchone()[0])
    result = {**metrics, "run_info": {"run_key": run_key, **config, "prompt_style": "detailed"}}
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result.get("overall", {}), ensure_ascii=False, indent=2))
    db.close()


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Generate missing responses and cache them in SQLite")
    run.add_argument("--db", type=Path, default=ROOT / "evaluation.sqlite3")
    run.add_argument("--limit", type=int, default=0, help="First N rows per dataset; use 30 for a pilot")
    run.add_argument("--dataset", default=None, help="Only evaluate one JSONL dataset by filename stem")
    run.add_argument("--smoke", action="store_true", help="Send only the first multimodal row to verify API compatibility")
    run.add_argument("--text-only", action="store_true", help="Capability test only: omit audio/video from requests")
    run.add_argument("--no-audio", action="store_true", help="Capability test: omit audio but preserve video frames")
    run.add_argument("--base-url", default=None)
    run.add_argument("--api-key", default=None)
    run.add_argument("--model", default=None)
    run.add_argument("--rpm", type=int, default=None)
    run.add_argument("--concurrency", type=int, default=None)
    run.add_argument("--temperature", type=float, default=None)
    run.add_argument("--top-p", type=float, default=None)
    run.add_argument("--max-output-tokens", type=int, default=None)
    run.add_argument("--video-frames", type=int, default=None)
    run.add_argument("--retries", type=int, default=4)
    run.add_argument("--timeout", type=float, default=300)
    run.set_defaults(func=lambda a: asyncio.run(generate(a)))
    ex = sub.add_parser("export", help="Export cached predictions and metrics")
    ex.add_argument("--db", type=Path, default=ROOT / "evaluation.sqlite3")
    ex.add_argument("--run-key", default="")
    ex.add_argument("--output", type=Path, default=ROOT / "predictions.jsonl")
    ex.add_argument("--metrics", type=Path, default=ROOT / "metric.json")
    ex.set_defaults(func=export)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
