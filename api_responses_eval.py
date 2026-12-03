#!/usr/bin/env python3
"""Generate, resume, and export predictions through an OpenAI-compatible /v1/responses API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sqlite3
import subprocess
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent

from dotenv import load_dotenv
from openai import AsyncOpenAI
import yaml
import evaluation


DATA_DIR = ROOT / "test_dataset"
MEDIA_DIR = ROOT / "multimedia"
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
CONFIG_PATH = ROOT / "config.yaml"
VIDEO_MAX_PIXELS = 50_176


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
        "Allowed Emotions (choose exactly one):\n" + ", ".join(evaluation.emotion_labels(row.get("dataset"))) + ".\n\n"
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


def load_inputs(limit: int, dataset: str | None = None) -> list[dict]:
    rows = []
    for path in sorted(DATA_DIR.glob("*.jsonl")):
        if dataset and path.stem.casefold() != dataset.casefold():
            continue
        file_rows = evaluation.read_records(path)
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
    columns = {row[1] for row in db.execute("PRAGMA table_info(responses)")}
    if columns and columns != {"dataset", "sample_id", "status", "result_json"}:
        db.close()
        raise SystemExit("Old database schema. Keep that file and use a new --db path (default: checkpoint.sqlite3).")
    db.execute("""CREATE TABLE IF NOT EXISTS responses (
        dataset TEXT NOT NULL, sample_id TEXT NOT NULL,
        status TEXT NOT NULL, result_json TEXT NOT NULL,
        PRIMARY KEY (dataset, sample_id))""")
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
    confirmed = reasoning_tokens == 0 and not reasoning_items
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
    if rpm < 1 or concurrency < 1 or args.retries < 0 or args.limit < 0:
        raise SystemExit("RPM/concurrency must be positive; retries/limit must be nonnegative.")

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
    completed = set(db.execute("SELECT dataset, sample_id FROM responses WHERE status='success'"))
    pending = [row for row in rows if (row["dataset"], str(row["id"])) not in completed]
    skipped = len(rows) - len(pending)
    print(f"Selected {len(rows)} samples: completed={skipped}, remaining={len(pending)}", flush=True)
    if not pending:
        db.close()
        return

    limiter = RateLimiter(rpm)
    semaphore = asyncio.Semaphore(concurrency)
    in_flight = 0
    peak_in_flight = 0
    counter = Counter()

    async def one(row):
        nonlocal in_flight, peak_in_flight
        async with semaphore:
            started = time.perf_counter()
            response = None
            error = None
            try:
                prompt = build_prompt(row)
                audio = local_media(row.get("audio_path"))
                video = local_media(row.get("video_path"))
                content = await asyncio.to_thread(response_input, prompt, audio, video, video_frames, video_max_pixels)
                request = {"model": model, "input": [{"role": "user", "content": content}],
                           "temperature": temperature, "top_p": top_p, "max_output_tokens": max_output_tokens,
                           "reasoning": {"effort": "none"}}
                for attempt in range(args.retries + 1):
                    await limiter.wait()
                    in_flight += 1
                    peak_in_flight = max(peak_in_flight, in_flight)
                    try:
                        response = await client.responses.create(**request)
                        if getattr(response, "status", None) in ("failed", "cancelled"):
                            raise RuntimeError(f"Response {response.status}: {getattr(response, 'error', None)}")
                        break
                    except Exception:
                        if attempt == args.retries:
                            raise
                    finally:
                        in_flight -= 1
                    await asyncio.sleep(min(2 ** attempt, 30))
            except Exception as exc:
                error = repr(exc)

            status = "success" if response is not None and error is None else "error"
            in_tok, cache_tok, out_tok, total_tok = usage_values(response)
            record = {"id": str(row["id"]), "dataset": row["dataset"],
                      "prediction": output_text(response) if status == "success" else "", "status": status, "error": error,
                      "input_tokens": in_tok, "cached_input_tokens": cache_tok,
                      "output_tokens": out_tok, "total_tokens": total_tok,
                      **reasoning_status(response), "latency_seconds": time.perf_counter() - started}
            db.execute("""INSERT INTO responses(dataset, sample_id, status, result_json) VALUES (?, ?, ?, ?)
                ON CONFLICT(dataset, sample_id) DO UPDATE SET status=excluded.status, result_json=excluded.result_json""",
                       (row["dataset"], str(row["id"]), status, json.dumps(record, ensure_ascii=False)))
            db.commit()
            counter[status] += 1
            finished = skipped + sum(counter.values())
            if finished % 10 == 0 or finished == len(rows):
                print(f"Progress {finished}/{len(rows)}: new={counter['success']}, skipped={skipped}, errors={counter['error']}", flush=True)

    try:
        async with AsyncOpenAI(api_key=api_key, base_url=base_url.rstrip("/"), max_retries=0, timeout=args.timeout) as client:
            tasks = [asyncio.create_task(one(row)) for row in pending]
            try:
                await asyncio.gather(*tasks)
            finally:
                # Finish cancellation before closing the client and database.
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        db.close()
    print(f"Database: {args.db}; success={skipped + counter['success']}/{len(rows)}; "
          f"errors={counter['error']}; peak in-flight requests: {peak_in_flight}/{concurrency}")


def export(args):
    if not args.db.is_file():
        raise SystemExit(f"Database not found: {args.db}")
    if args.output.resolve() == args.metrics.resolve() or args.db.resolve() in (args.output.resolve(), args.metrics.resolve()):
        raise SystemExit("Database, predictions, and evaluation must use different paths.")
    db = open_db(args.db)
    try:
        lines = [row[0] for row in db.execute("SELECT result_json FROM responses ORDER BY dataset, sample_id")]
    finally:
        db.close()
    if not lines:
        raise SystemExit("No predictions recorded yet.")
    predictions = [json.loads(line) for line in lines]
    results = evaluation.score_rows(predictions, evaluation.load_gold(DATA_DIR))
    evaluation.write_text_atomic(args.output, "\n".join(lines) + "\n")
    evaluation.write_text_atomic(args.metrics, json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print(evaluation.markdown_table(results))
    errors = sum(row["status"] != "success" for row in predictions)
    print(f"Exported {len(lines)} recorded samples ({errors} errors): {args.output}")
    print(f"Evaluation: {args.metrics}")


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Generate missing responses and cache them in SQLite")
    run.add_argument("--db", type=Path, default=ROOT / "checkpoint.sqlite3")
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
    ex.add_argument("--db", type=Path, default=ROOT / "checkpoint.sqlite3")
    ex.add_argument("--output", type=Path, default=ROOT / "predictions.jsonl")
    ex.add_argument("--metrics", type=Path, default=ROOT / "evaluation.json")
    ex.set_defaults(func=export)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
