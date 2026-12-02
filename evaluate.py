#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-file Qwen2.5-Omni inference and evaluation for empathetic dialogue.

- Supports multiple --input files in one run (loads model once) and aggregates
  all per-dataset and overall metrics into a single metric.json.
- Also supports merging multiple prediction files via --score --predictions ...
  for multi-GPU parallel generation workflows.
- When --adapter is omitted, defaults to base model zero-shot inference.
- Emotion, strategy, and response are recovered independently via regex/fallbacks
  even when the overall XML format is incomplete.
- BLEU-1..4, ROUGE-L, and Distinct-1/2 are computed ONLY on the extracted response body.
"""

import argparse
import hashlib
import html
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path


EMOTIONS = (
    "afraid", "angry", "annoyed", "anticipating", "anxious", "apprehensive",
    "ashamed", "caring", "confident", "content", "devastated", "disappointed",
    "disgusted", "embarrassed", "excited", "faithful", "furious", "grateful",
    "guilty", "hopeful", "impressed", "jealous", "joyful", "lonely", "nostalgic",
    "prepared", "proud", "sad", "sentimental", "surprised", "terrified", "trusting",
)

STRATEGY_DEFINITIONS = (
    (
        "Question",
        "Ask a genuine question to seek elaboration, clarification, or exploration "
        "from the speaker (a rhetorical question giving advice is Providing Suggestions).",
    ),
    (
        "Restatement or Paraphrasing",
        "Repeat or rephrase the speaker's stated events, facts, or meaning without "
        "adding a substantial emotional judgment.",
    ),
    (
        "Reflection of feelings",
        "Explicitly recognize, name, or mirror the speaker's feelings or emotional "
        "experience (e.g., 'That sounds painful'); mere factual repetition does not count.",
    ),
    (
        "Self-disclosure",
        "Share a specific personal experience, feeling, or circumstance about yourself "
        "that relates to the speaker (a generic 'I understand' does not count).",
    ),
    (
        "Affirmation and Reassurance",
        "Validate the speaker, recognize their strengths or effort, or offer "
        "encouragement and supportive reassurance.",
    ),
    (
        "Providing Suggestions",
        "Recommend a concrete action, coping step, or way forward for the speaker to "
        "try, consider, or change, whether direct ('try...') or indirect ('maybe you could...').",
    ),
    (
        "Information",
        "Offer factual, explanatory, or practical knowledge as the main act without "
        "urging or directing the speaker to take a specific action.",
    ),
    (
        "Others",
        "Greetings, brief acknowledgments, or conversational replies where none of "
        "the 7 support strategies above is clearly the dominant act.",
    ),
)

STRATEGIES = tuple(name for name, _ in STRATEGY_DEFINITIONS)

TAG_NAMES = (
    "speaker_state", "emotion", "belief_or_interpretation", "need_or_goal", "uncertainty",
    "listener_plan", "communicative_goal", "primary_strategy", "response",
)

LEAF_FIELDS = (
    "emotion", "belief_or_interpretation", "need_or_goal", "uncertainty",
    "communicative_goal", "primary_strategy", "response",
)

STRICT_TAG_SEQUENCE = (
    ("speaker_state", "open"),
    ("emotion", "open"),
    ("emotion", "close"),
    ("belief_or_interpretation", "open"),
    ("belief_or_interpretation", "close"),
    ("need_or_goal", "open"),
    ("need_or_goal", "close"),
    ("uncertainty", "open"),
    ("uncertainty", "close"),
    ("speaker_state", "close"),
    ("listener_plan", "open"),
    ("communicative_goal", "open"),
    ("communicative_goal", "close"),
    ("primary_strategy", "open"),
    ("primary_strategy", "close"),
    ("listener_plan", "close"),
    ("response", "open"),
    ("response", "close"),
)

TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
ANY_TAG_RE = re.compile(r"<\s*/?\s*[A-Za-z_][\w:-]*\s*>", re.I)


def read_records(path: Path):
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    if text.startswith("["):
        rows = json.loads(text)
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            rows = obj.get("data", [obj]) if isinstance(obj, dict) else obj
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"Expected a JSON list or JSONL of objects: {path}")
    ids = [str(row.get("id", "")) for row in rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: rows need unique, nonempty ids")
    return rows


def load_multi_inputs(paths, limit_per_file: int = 0):
    combined = []
    seen_ids = set()
    per_file_counts = {}
    for path in paths:
        rows = read_records(path)
        if limit_per_file:
            rows = rows[:limit_per_file]
        per_file_counts[str(path)] = len(rows)
        for row in rows:
            item = dict(row)
            rid = str(item["id"])
            if rid in seen_ids:
                raise ValueError(f"Duplicate id across input files: {rid} (in {path})")
            seen_ids.add(rid)
            if not item.get("dataset"):
                item["dataset"] = path.stem
            combined.append(item)
    return combined, per_file_counts


def resolve_media(value, media_root=None, path_prefixes=()):
    if not value:
        return None
    raw = str(value).replace("\\", "/")
    for old, new in path_prefixes:
        old_norm = str(old).replace("\\", "/").rstrip("/")
        new_norm = str(new).replace("\\", "/").rstrip("/")
        if raw == old_norm or raw.startswith(old_norm + "/"):
            raw = new_norm + raw[len(old_norm):]
            break

    path = Path(raw).expanduser()
    if not path.is_absolute() and media_root is not None:
        path = Path(media_root).expanduser() / path
    path = path.resolve()

    if not path.is_file() and path.suffix.lower() == ".mp3":
        wav_candidate = path.with_suffix(".wav")
        if wav_candidate.is_file():
            path = wav_candidate

    if not path.is_file():
        raise FileNotFoundError(f"Media path does not exist: {path} (raw={value})")
    return str(path)


def build_prompt(row: dict, has_audio: bool, has_video: bool, prompt_style: str = "standard") -> str:
    history = []
    for turn in row.get("dialogue_history") or []:
        role = str(turn.get("role", "")).lower()
        role = (
            "user" if role in ("user", "speaker")
            else "assistant" if role in ("assistant", "listener")
            else None
        )
        if role is None:
            raise ValueError(f"{row['id']}: invalid dialogue role {turn.get('role')!r}")
        history.append(f"{role}: {str(turn.get('content', turn.get('text', ''))).strip()}")

    topic = str(row.get("topic") or "None").strip()
    context = str(row.get("context") or "(not provided)").strip()
    history_text = "\n".join(history) or "(none)"
    utterance = str(row.get("current_utterance") or "").strip()
    if not utterance:
        raise ValueError(f"{row['id']}: current_utterance is empty")

    if prompt_style == "detailed":
        strategy_guide = "\n".join(
            f"  - {name}: {desc}" for name, desc in STRATEGY_DEFINITIONS
        )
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
            "Allowed Emotions (choose exactly one):\n"
            + ", ".join(EMOTIONS) + ".\n\n"
            "Allowed Primary Strategies (choose exactly one):\n"
            + strategy_guide + "\n\n"
            "Formatting Rules:\n"
            "- Fill every tag with a concise value in English.\n"
            "- Output ONLY the tagged structure, with no text before <speaker_state> or after </response>.\n\n"
            f"Topic: {topic}\n"
            f"Context: {context}\n"
            f"Earlier dialogue:\n{history_text}\n\n"
            f"Current speaker utterance:\n{utterance}"
        )
    else:
        prompt = (
            "Task: Analyze the dialogue and available audio/video. Produce a concise, "
            "evidence-grounded speaker analysis, listener plan, and empathetic response "
            "using the required tags. Do not invent facts or diagnose.\n"
            "Choose exactly one emotion from: " + ", ".join(EMOTIONS) + ".\n"
            "Choose exactly one primary strategy from: " + "; ".join(STRATEGIES) + ".\n"
            "Fill every tag. Put no text before or after the tagged output.\n\n"
            f"Topic: {topic}\n"
            f"Context: {context}\n"
            f"Earlier dialogue:\n{history_text}\n\n"
            f"Current speaker utterance:\n{utterance}"
        )

    if has_audio:
        prompt += "\n<audio>"
    if has_video:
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


def norm_label(value) -> str:
    return " ".join(str(value or "").casefold().split())


def normalize_markup(text) -> str:
    """Handle escaped tag openers sometimes present in model output."""
    return re.sub(r"\\(?=<\s*/?\s*[A-Za-z_])", "", str(text or ""))


def tag_open_pattern(tag: str):
    return re.compile(rf"<\s*{re.escape(tag)}\s*>", re.I)


def tag_close_pattern(tag: str):
    return re.compile(rf"<\s*/\s*{re.escape(tag)}\s*>", re.I)


def extract_tag(text: str, tag: str):
    """Extract a tag value even if its closing tag is missing."""
    text = normalize_markup(text)
    opener = tag_open_pattern(tag).search(text)
    if not opener:
        return None
    closer = tag_close_pattern(tag).search(text, opener.end())
    if closer:
        value = text[opener.end():closer.start()]
    else:
        next_tag = ANY_TAG_RE.search(text, opener.end())
        end = next_tag.start() if next_tag else len(text)
        value = text[opener.end():end]
    value = value.strip()
    return value or None


def parse_format(text: str):
    """Return extracted tag contents and a strict format-completeness flag."""
    text = normalize_markup(text)
    fields = {tag: extract_tag(text, tag) for tag in TAG_NAMES}

    marker_positions = {}
    properly_paired = True

    for tag in TAG_NAMES:
        opens = list(tag_open_pattern(tag).finditer(text))
        closes = list(tag_close_pattern(tag).finditer(text))
        if len(opens) != 1 or len(closes) != 1:
            properly_paired = False
            continue
        if opens[0].end() > closes[0].start():
            properly_paired = False
            continue
        marker_positions[(tag, "open")] = opens[0].start()
        marker_positions[(tag, "close")] = closes[0].start()

    if properly_paired and len(marker_positions) == len(STRICT_TAG_SEQUENCE):
        seq = [marker_positions[item] for item in STRICT_TAG_SEQUENCE]
        in_strict_order = all(seq[i] < seq[i + 1] for i in range(len(seq) - 1))
    else:
        in_strict_order = False

    complete = (
        properly_paired
        and in_strict_order
        and all(fields.get(field) for field in LEAF_FIELDS)
    )
    return fields, bool(complete)


def recover_class(value, classes):
    """Recover a canonical label from a field value, including values with extra text."""
    if not value:   
        return None
    cleaned = html.unescape(str(value)).strip().strip(" \t\r\n\"'`*_.:：;,-–—")
    allowed = sorted(classes, key=len, reverse=True)

    for label in allowed:
        if norm_label(cleaned) == norm_label(label):
            return label

    for label in allowed:
        pattern = rf"^{re.escape(label)}(?=$|[\s.,;:：()\-–—])"
        if re.match(pattern, cleaned, re.I):
            return label

    matches = []
    for label in allowed:
        pattern = rf"(?<!\w){re.escape(label)}(?!\w)"
        match = re.search(pattern, cleaned, re.I)
        if match:
            matches.append((match.start(), -len(label), label))
    return min(matches)[2] if matches else None


def extract_labeled_value(text: str, labels):
    """Fallback for plain-text lines such as 'Emotion: anxious'."""
    label_pattern = "|".join(re.escape(label) for label in labels)
    match = re.search(
        rf"(?im)^\s*(?:[-*]\s*)?(?:{label_pattern})\s*[:：]\s*([^\n<]+)",
        normalize_markup(text),
    )
    return match.group(1).strip() if match else None


def clean_response(value):
    if not value:
        return None
    value = html.unescape(str(value))
    value = normalize_markup(value)
    value = ANY_TAG_RE.sub(" ", value)
    value = re.sub(r"(?i)^\s*(?:response|empathetic reply)\s*[:：]\s*", "", value)
    value = " ".join(value.split()).strip()
    return value or None


def recover_response(text: str, parsed_response):
    if parsed_response:
        return clean_response(parsed_response)

    text = normalize_markup(text)

    match = re.search(
        r"(?is)(?:^|\n)\s*(?:response|empathetic reply)\s*[:：]\s*(.+)$",
        text,
    )
    if match:
        return clean_response(match.group(1))

    boundaries = list(re.finditer(
        r"</\s*(?:listener_plan|primary_strategy|strategy)\s*>",
        text,
        re.I,
    ))
    if boundaries:
        tail = text[boundaries[-1].end():]
        tail = re.sub(r"</\s*(?:speaker_state|listener_plan)\s*>", " ", tail, flags=re.I)
        return clean_response(tail)

    return None


def recover_prediction(text: str) -> dict:
    fields, format_complete = parse_format(text)

    emotion_value = fields.get("emotion")
    strategy_value = fields.get("primary_strategy") or extract_tag(text, "strategy")

    if not emotion_value:
        emotion_value = extract_labeled_value(text, ("emotion", "speaker emotion"))
    if not strategy_value:
        strategy_value = extract_labeled_value(text, ("primary strategy", "strategy"))

    return {
        "format_complete": format_complete,
        "emotion": recover_class(emotion_value, EMOTIONS),
        "strategy": recover_class(strategy_value, STRATEGIES),
        "response": recover_response(text, fields.get("response")),
    }


def tokens(text: str):
    return TOKEN_RE.findall((text or "").casefold())


def ngrams(words, n: int):
    return Counter(zip(*(words[i:] for i in range(n)))) if len(words) >= n else Counter()


def bleu_scores(pairs):
    matches, totals = [0] * 4, [0] * 4
    hyp_len = ref_len = 0
    for hyp, ref in pairs:
        h, r = tokens(hyp), tokens(ref)
        hyp_len += len(h)
        ref_len += len(r)
        for i in range(4):
            hc, rc = ngrams(h, i + 1), ngrams(r, i + 1)
            matches[i] += sum((hc & rc).values())
            totals[i] += sum(hc.values())
    bp = min(1.0, math.exp(1 - ref_len / hyp_len)) if hyp_len else 0.0
    result = {}
    for n in range(1, 5):
        if all(matches[i] and totals[i] for i in range(n)):
            score = 100 * bp * math.exp(
                sum(math.log(matches[i] / totals[i]) for i in range(n)) / n
            )
        else:
            score = 0.0
        result[f"bleu_{n}_percent"] = score
    return result


def rouge_l_f1(hyp: str, ref: str) -> float:
    a, b = tokens(hyp), tokens(ref)
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return 2 * prev[-1] / (len(a) + len(b)) if a and b else 0.0


def distinct_scores(texts):
    out = {}
    for n in (1, 2):
        all_grams = Counter()
        per_response = []
        for text in texts:
            grams = ngrams(tokens(text), n)
            all_grams.update(grams)
            denom = sum(grams.values())
            if denom:
                per_response.append(len(grams) / denom)
        denom = sum(all_grams.values())
        out[f"dist_{n}_corpus_percent"] = 100 * len(all_grams) / denom if denom else None
        out[f"dist_{n}_macro_percent"] = 100 * statistics.mean(per_response) if per_response else None
    return out


def normalize_gold_labels(raw_gold):
    if raw_gold is None:
        return []
    if isinstance(raw_gold, list):
        return [norm_label(v) for v in raw_gold if norm_label(v)]
    val = norm_label(raw_gold)
    return [val] if val else []


def class_scores(rows, gold_key: str, pred_key: str, classes):
    class_set = {norm_label(c) for c in classes}
    valid = []
    unknown_gold = set()

    for row in rows:
        golds = normalize_gold_labels(row.get(gold_key))
        if not golds:
            continue
        known_golds = [g for g in golds if g in class_set]
        for g in golds:
            if g not in class_set:
                unknown_gold.add(g)
        if not known_golds:
            continue
        pred = norm_label(row.get(pred_key))
        valid.append((known_golds, pred))

    n = len(valid)
    if n == 0:
        out = {
            "scored_samples": 0,
            "accuracy_percent": None,
            "macro_f1_percent": None,
            "prediction_extraction_coverage_percent": None,
        }
        if unknown_gold:
            out["skipped_unknown_gold_labels"] = sorted(unknown_gold)
        return out

    correct = sum(pred in golds for golds, pred in valid)
    covered = sum(bool(pred) for _, pred in valid)

    canonical_pairs = [
        (pred if pred in golds else golds[0], pred)
        for golds, pred in valid
    ]
    f1_scores = []
    for label in class_set:
        tp = sum(g == label and p == label for g, p in canonical_pairs)
        fp = sum(g != label and p == label for g, p in canonical_pairs)
        fn = sum(g == label and p != label for g, p in canonical_pairs)
        denom = 2 * tp + fp + fn
        f1_scores.append(2 * tp / denom if denom else 0.0)

    out = {
        "scored_samples": n,
        "accuracy_percent": 100 * correct / n,
        "macro_f1_percent": 100 * statistics.mean(f1_scores),
        "prediction_extraction_coverage_percent": 100 * covered / n,
    }
    if unknown_gold:
        out["skipped_unknown_gold_labels"] = sorted(unknown_gold)
    return out


def make_prediction(row, prompt, text, audio, video, seconds, status, model_id, config, error=None):
    parsed = recover_prediction(text)
    return {
        "id": str(row["id"]),
        "dataset": row.get("dataset"),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "model_id": model_id,
        "generation_config": config,
        "prompt": prompt,
        "audios": [audio] if audio else [],
        "videos": [video] if video else [],
        "prediction": text,
        "eval_format_complete": parsed["format_complete"],
        "eval_emotion": parsed["emotion"],
        "eval_strategy": parsed["strategy"],
        "eval_response": parsed["response"],
        "gold_emotion": row.get("emotion"),
        "gold_strategy_teacher": row.get("strategy"),
        "reference_response": row.get("reference_response"),
        "audio_path": audio,
        "video_path": video,
        "status": status,
        "error": error,
        "inference_seconds": seconds,
    }


def write_ordered_predictions(out_path: Path, rows, results: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            item = results.get(str(row["id"]))
            if item is not None:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)


def build_modality_batches(pending, text_batch_size: int, mm_batch_size: int):
    """Group text-only and multimodal samples separately so each uses its own batch size."""
    text_items = [item for item in pending if not item[2] and not item[3]]
    mm_items = [item for item in pending if item[2] or item[3]]
    batches = []
    for start in range(0, len(text_items), text_batch_size):
        batches.append(text_items[start:start + text_batch_size])
    for start in range(0, len(mm_items), mm_batch_size):
        batches.append(mm_items[start:start + mm_batch_size])
    return batches


def generate(rows, args, out_path: Path, model_id: str, adapter_resolved):
    from swift import InferRequest, RequestConfig, TransformersEngine

    mm_batch_size = args.mm_batch_size or args.batch_size
    prepared, preparation_errors = [], {}
    for row in rows:
        try:
            audio = resolve_media(row.get("audio_path"), args.media_root, args.path_prefix)
            video = resolve_media(row.get("video_path"), args.media_root, args.path_prefix)
            prompt = build_prompt(row, bool(audio), bool(video), prompt_style=args.prompt_style)
            prepared.append((row, prompt, audio, video))
        except Exception as exc:
            preparation_errors[str(row["id"])] = ("", repr(exc))

    generation_config = {
        "max_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "prompt_style": args.prompt_style,
    }
    hashes = {str(r["id"]): hashlib.sha256(p.encode("utf-8")).hexdigest() for r, p, _, _ in prepared}

    old = {}
    if out_path.exists():
        for item in read_records(out_path):
            old[str(item["id"])] = item

    results = {}
    pending = []
    for row, prompt, audio, video in prepared:
        rid = str(row["id"])
        cached = old.get(rid)
        reusable = (
            cached
            and cached.get("status") == "success"
            and cached.get("prompt_sha256") == hashes[rid]
            and cached.get("model_id") == model_id
            and cached.get("generation_config") == generation_config
        )
        if reusable:
            results[rid] = cached
        else:
            pending.append((row, prompt, audio, video))

    for row in rows:
        rid = str(row["id"])
        if rid in preparation_errors:
            prompt, error = preparation_errors[rid]
            results[rid] = make_prediction(
                row, prompt, "", None, None, None, "error", model_id, generation_config, error
            )

    by_dataset = Counter(str(r.get("dataset") or "unknown") for r in rows)
    print(
        f"Mode={'adapter' if adapter_resolved else 'zero_shot_base'} | "
        f"Datasets={dict(sorted(by_dataset.items()))} | "
        f"Selected={len(rows)} | Cached={len(results) - len(preparation_errors)} | "
        f"PrepErrors={len(preparation_errors)} | Pending={len(pending)}"
    )

    write_ordered_predictions(out_path, rows, results)

    if pending:
        engine = TransformersEngine(
            args.base_model,
            adapters=[adapter_resolved] if adapter_resolved else None,
            max_batch_size=max(args.batch_size, mm_batch_size),
        )
        request_config = RequestConfig(
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        batches = build_modality_batches(pending, args.batch_size, mm_batch_size)
        done = 0
        with out_path.open("a", encoding="utf-8") as append_f:
            for batch in batches:
                requests = [
                    InferRequest(
                        messages=[{"role": "user", "content": prompt}],
                        audios=[audio] if audio else [],
                        videos=[video] if video else [],
                    )
                    for _, prompt, audio, video in batch
                ]
                try:
                    started = time.perf_counter()
                    outputs = engine.infer(requests, request_config)
                    elapsed = time.perf_counter() - started
                    if len(outputs) != len(batch):
                        raise RuntimeError(
                            f"Engine returned {len(outputs)} outputs for batch of {len(batch)}"
                        )
                    for (row, prompt, audio, video), result in zip(batch, outputs):
                        text = str(result.choices[0].message.content or "")
                        saved = make_prediction(
                            row, prompt, text, audio, video, elapsed / len(batch),
                            "success", model_id, generation_config,
                        )
                        results[str(row["id"])] = saved
                        append_f.write(json.dumps(saved, ensure_ascii=False) + "\n")
                except Exception as exc:
                    if len(batch) == 1:
                        row, prompt, audio, video = batch[0]
                        saved = make_prediction(
                            row, prompt, "", audio, video, None,
                            "error", model_id, generation_config, repr(exc),
                        )
                        results[str(row["id"])] = saved
                        append_f.write(json.dumps(saved, ensure_ascii=False) + "\n")
                    else:
                        for (row, prompt, audio, video), req in zip(batch, requests):
                            try:
                                started = time.perf_counter()
                                result = engine.infer([req], request_config)[0]
                                elapsed = time.perf_counter() - started
                                text = str(result.choices[0].message.content or "")
                                saved = make_prediction(
                                    row, prompt, text, audio, video, elapsed,
                                    "success", model_id, generation_config,
                                )
                            except Exception as single_exc:
                                saved = make_prediction(
                                    row, prompt, "", audio, video, None,
                                    "error", model_id, generation_config, repr(single_exc),
                                )
                            results[str(row["id"])] = saved
                            append_f.write(json.dumps(saved, ensure_ascii=False) + "\n")
                append_f.flush()
                done += len(batch)
                print(f"Generated {done}/{len(pending)} pending")

    write_ordered_predictions(out_path, rows, results)
    print(f"Wrote predictions: {out_path}")


def evaluate(rows):
    enriched = []
    for row in rows:
        item = dict(row)
        parsed = recover_prediction(str(item.get("prediction") or ""))
        item["eval_format_complete"] = parsed["format_complete"]
        item["eval_emotion"] = parsed["emotion"]
        item["eval_strategy"] = parsed["strategy"]
        item["eval_response"] = parsed["response"]
        enriched.append(item)

    groups = defaultdict(list)
    for row in enriched:
        groups[str(row.get("dataset") or "unknown")].append(row)
    groups["overall"] = enriched

    output = {}
    for group, items in sorted(groups.items()):
        n = len(items)
        successful = [r for r in items if r.get("status") == "success"]
        response_rows = [
            r for r in successful
            if r.get("eval_response") and r.get("reference_response")
        ]
        pairs = [(r["eval_response"], r["reference_response"]) for r in response_rows]
        responses = [hyp for hyp, _ in pairs]

        timed = [
            r["inference_seconds"]
            for r in successful
            if isinstance(r.get("inference_seconds"), (int, float))
            and r["inference_seconds"] >= 0
        ]
        total_seconds = sum(timed)

        entry = {
            "n_samples": n,
            "success_rate_percent": 100 * len(successful) / n if n else None,
            "format_complete_rate_percent": (
                100 * sum(bool(r.get("eval_format_complete")) for r in items) / n
                if n else None
            ),
            "emotion": class_scores(items, "gold_emotion", "eval_emotion", EMOTIONS),
            "strategy": class_scores(items, "gold_strategy_teacher", "eval_strategy", STRATEGIES),
            "response_metric_samples": len(response_rows),
            "response_extraction_coverage_percent": (
                100 * sum(bool(r.get("eval_response")) for r in items) / n
                if n else None
            ),
            "rouge_l_macro_f1_percent": (
                100 * statistics.mean(rouge_l_f1(h, ref) for h, ref in pairs)
                if pairs else None
            ),
            "mean_inference_seconds_per_sample": (
                total_seconds / len(timed) if timed else None
            ),
            "inference_samples_per_second": (
                len(timed) / total_seconds if total_seconds else None
            ),
            "inference_timed_samples": len(timed),
        }
        entry.update(bleu_scores(pairs))
        entry.update(distinct_scores(responses))
        output[group] = entry
    return output


def normalize_model_ref(value: str) -> str:
    candidate = Path(value).expanduser()
    return str(candidate.resolve()) if candidate.exists() else value


def main():
    parser = argparse.ArgumentParser(
        description="Single-file Qwen2.5-Omni multi-dataset inference and unified metric.json evaluation."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        action="extend",
        type=Path,
        required=True,
        help="One or more input JSON/JSONL dataset files (space-separated or repeatable)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for predictions.jsonl and unified metric.json",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=None,
        help="Optional explicit path for the unified metric JSON (default: <output-dir>/metric.json)",
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        action="extend",
        type=Path,
        default=None,
        help="Optional prediction JSONL file(s) to score/merge in --score mode (default: <output-dir>/predictions.jsonl)",
    )
    parser.add_argument("--base-model", type=str, required=True, help="Base model path or repo ID")
    parser.add_argument(
        "--adapter",
        type=str,
        default="",
        help="Optional LoRA/GRPO adapter directory; omit to run base model zero-shot",
    )
    parser.add_argument(
        "--media-root",
        type=Path,
        default=None,
        help="Optional root directory for relative audio_path / video_path",
    )
    parser.add_argument(
        "--path-prefix",
        nargs=2,
        action="append",
        default=[],
        metavar=("OLD", "NEW"),
        help="Optional path prefix remapping for audio/video paths (repeatable)",
    )
    parser.add_argument(
        "--prompt-style",
        choices=("standard", "detailed"),
        default="standard",
        help="standard: compact SFT/GRPO prompt; detailed: explicit strategy definitions and generation order",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for text-only samples")
    parser.add_argument(
        "--mm-batch-size",
        type=int,
        default=0,
        help="Batch size for audio/video samples; 0 means reuse --batch-size",
    )
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--limit", "--pilot",
        dest="limit",
        type=int,
        default=0,
        help="Only evaluate the first N rows PER input file; 0 means all rows",
    )
    parser.add_argument("--generate", action="store_true", help="Run generation only (or combine with --score)")
    parser.add_argument("--score", action="store_true", help="Run scoring only (or combine with --generate)")
    args = parser.parse_args()

    if args.batch_size < 1 or args.mm_batch_size < 0 or args.max_new_tokens < 1 or args.limit < 0:
        parser.error("--batch-size and --max-new-tokens must be positive; --mm-batch-size and --limit must be nonnegative")
    if args.temperature < 0 or not (0 < args.top_p <= 1.0):
        parser.error("--temperature must be >= 0 and --top-p must be in (0, 1]")
    if not args.generate and not args.score:
        args.generate = args.score = True

    selected, per_file_counts = load_multi_inputs(args.input, limit_per_file=args.limit)
    if not selected:
        raise ValueError("No input rows selected")

    base_ref = normalize_model_ref(args.base_model)
    adapter_resolved = None
    if args.adapter and args.adapter.strip():
        adapter_path = Path(args.adapter).expanduser()
        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter path does not exist: {adapter_path}")
        adapter_resolved = str(adapter_path.resolve())

    model_id = json.dumps({"base": base_ref, "adapter": adapter_resolved}, sort_keys=True)
    output_dir = args.output_dir.expanduser().resolve()
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = (
        args.metrics_file.expanduser().resolve()
        if args.metrics_file is not None
        else output_dir / "metric.json"
    )

    if args.generate:
        generate(selected, args, predictions_path, model_id, adapter_resolved)

    if args.score:
        pred_files = args.predictions if args.predictions else [predictions_path]
        pred_rows = []
        seen_pred_ids = set()
        for pfile in pred_files:
            if not pfile.is_file():
                raise FileNotFoundError(f"Predictions not found: {pfile}; run with --generate first")
            for row in read_records(pfile):
                rid = str(row.get("id"))
                if rid in seen_pred_ids:
                    raise ValueError(f"Duplicate id across prediction files: {rid}")
                seen_pred_ids.add(rid)
                pred_rows.append(row)

        wanted = {str(row["id"]) for row in selected}
        pred_rows = [row for row in pred_rows if str(row.get("id")) in wanted]
        pred_ids = {str(row.get("id")) for row in pred_rows}
        missing = wanted - pred_ids
        if missing:
            raise ValueError(f"Predictions are missing {len(missing)} selected ids; run with --generate")
        mismatched = [row["id"] for row in pred_rows if row.get("model_id") != model_id]
        if mismatched:
            raise ValueError("Predictions were generated with a different model or adapter. Regenerate them.")

        summary = evaluate(pred_rows)
        summary["run_info"] = {
            "mode": "adapter" if adapter_resolved else "zero_shot_base",
            "inputs": [str(p) for p in args.input],
            "input_row_counts": per_file_counts,
            "base_model": base_ref,
            "adapter": adapter_resolved,
            "prediction_files": [str(p.resolve()) for p in pred_files],
            "selected_rows": len(selected),
            "limit_per_file": args.limit or None,
            "prompt_style": args.prompt_style,
            "batch_size": args.batch_size,
            "mm_batch_size": args.mm_batch_size or args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "response_scope": "Extracted response body only (intermediate CoT fields excluded from BLEU/ROUGE/Dist)",
            "field_recovery": "Independent regex and plain-text fallback recovery for emotion, strategy, and response",
        }
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"Wrote metrics: {metrics_path}")


if __name__ == "__main__":
    main()