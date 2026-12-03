"""Evaluate generated empathetic responses against dataset references.

This module owns prediction parsing and scoring for both CLI and API exports.
It scores only the generated ``<response>`` against ``reference_response``
for language metrics, while emotion and strategy accuracy use the labels in
the input datasets.

Example::

    python evaluation.py \
      --predictions results/gpt6.1terra/predictions.jsonl \
      --output results/gpt6.1terra/evaluation.json \
      --markdown results/gpt6.1terra/evaluation.md

All reported metric values are percentages in the range 0--100.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "test_dataset"

# Default emotion vocabulary; ESConv uses its native labels below.
EMOTIONS = (
    "afraid", "angry", "annoyed", "anticipating", "anxious", "apprehensive",
    "ashamed", "caring", "confident", "content", "devastated", "disappointed",
    "disgusted", "embarrassed", "excited", "faithful", "furious", "grateful",
    "guilty", "hopeful", "impressed", "jealous", "joyful", "lonely", "nostalgic",
    "prepared", "proud", "sad", "sentimental", "surprised", "terrified", "trusting",
)

ESCONV_EMOTIONS = (
    "anxiety", "depression", "sadness", "anger", "fear", "shame", "disgust", "nervousness",
)

STRATEGIES = (
    "Question",
    "Restatement or Paraphrasing",
    "Reflection of feelings",
    "Self-disclosure",
    "Affirmation and Reassurance",
    "Providing Suggestions",
    "Information",
    "Others",
)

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

# Legacy gold aliases for the default 32-class vocabulary. ESConv bypasses
# these aliases so its native categories remain distinct.
GOLD_EMOTION_ALIASES = {
    "anxiety": "anxious",
    "nervousness": "anxious",
    "depression": "sad",
    "sadness": "sad",
    "anger": "angry",
    "shame": "ashamed",
    "fear": "afraid",
    "disgust": "disgusted",
}

TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
ANY_TAG_RE = re.compile(r"<\s*/?\s*[A-Za-z_][\w:-]*\s*>", re.I)


def emotion_labels(dataset: str | None = None) -> tuple[str, ...]:
    return ESCONV_EMOTIONS if norm_label(dataset) == "esconv" else EMOTIONS


def read_records(path: Path) -> list[dict]:
    """Read JSONL, JSON-list, or ``{"data": [...]}`` input."""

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
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a JSON list or JSONL of objects: {path}")
    ids = [str(row.get("id", "")) for row in rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: rows need unique, nonempty ids")
    return rows


def load_gold(data_dir: Path) -> dict[str, dict]:
    gold: dict[str, dict] = {}
    for path in sorted(Path(data_dir).glob("*.jsonl")):
        for row in read_records(path):
            item = dict(row)
            item.setdefault("dataset", path.stem)
            rid = str(item["id"])
            if rid in gold:
                raise ValueError(f"Duplicate gold id across datasets: {rid}")
            gold[rid] = item
    if not gold:
        raise ValueError(f"No JSONL datasets found under {data_dir}")
    return gold


def normalize_markup(text: object) -> str:
    # Some providers escape a tag opener as ``\\<tag>``.  Removing the slash
    # does not alter the response body and lets the structural parser inspect it.
    return re.sub(r"\\(?=<\s*/?\s*[A-Za-z_])", "", str(text or ""))


def tag_open_pattern(tag: str) -> re.Pattern[str]:
    return re.compile(rf"<\s*{re.escape(tag)}\s*>", re.I)


def tag_close_pattern(tag: str) -> re.Pattern[str]:
    return re.compile(rf"<\s*/\s*{re.escape(tag)}\s*>", re.I)


def extract_tag(text: str, tag: str) -> str | None:
    text = normalize_markup(text)
    opener = tag_open_pattern(tag).search(text)
    if not opener:
        return None
    closer = tag_close_pattern(tag).search(text, opener.end())
    if closer:
        value = text[opener.end():closer.start()]
    else:
        next_tag = ANY_TAG_RE.search(text, opener.end())
        value = text[opener.end():next_tag.start() if next_tag else len(text)]
    value = html.unescape(value).strip()
    return value or None


def parse_prediction(text: object, dataset: str | None = None) -> dict:
    """Extract fields and apply the same strict structure used for format accuracy."""

    normalized = normalize_markup(text)
    occurrences: dict[str, list[str]] = {}
    fields: dict[str, str | None] = {}
    for tag in TAG_NAMES:
        occurrences[tag] = [
            value.strip()
            for value in re.findall(
                rf"<\s*{re.escape(tag)}\s*>(.*?)<\s*/\s*{re.escape(tag)}\s*>",
                normalized,
                re.I | re.S,
            )
        ]
        fields[tag] = extract_tag(normalized, tag)

    marker_positions: dict[tuple[str, str], int] = {}
    properly_paired = True
    for tag in TAG_NAMES:
        opens = list(tag_open_pattern(tag).finditer(normalized))
        closes = list(tag_close_pattern(tag).finditer(normalized))
        if len(opens) != 1 or len(closes) != 1:
            properly_paired = False
            continue
        if opens[0].end() > closes[0].start():
            properly_paired = False
            continue
        marker_positions[(tag, "open")] = opens[0].start()
        marker_positions[(tag, "close")] = closes[0].start()

    ordered = False
    if properly_paired and len(marker_positions) == len(STRICT_TAG_SEQUENCE):
        positions = [marker_positions[item] for item in STRICT_TAG_SEQUENCE]
        ordered = all(left < right for left, right in zip(positions, positions[1:]))

    complete = (
        properly_paired
        and ordered
        and all(fields.get(field) for field in LEAF_FIELDS)
    )
    raw_emotion = fields.get("emotion")
    raw_strategy = fields.get("primary_strategy")
    return {
        "format_complete": bool(complete),
        "emotion_raw": raw_emotion,
        "strategy_raw": raw_strategy,
        "emotion": canonical_prediction(raw_emotion, emotion_labels(dataset)),
        "strategy": canonical_prediction(raw_strategy, STRATEGIES),
        "response": clean_response(fields.get("response")),
    }


def clean_response(value: object) -> str | None:
    if not value:
        return None
    value = html.unescape(normalize_markup(value))
    value = ANY_TAG_RE.sub(" ", value)
    value = re.sub(r"(?i)^\s*(?:response|empathetic reply)\s*[:：]\s*", "", value)
    value = " ".join(value.split()).strip()
    return value or None


def norm_label(value: object) -> str:
    return " ".join(str(value or "").casefold().split())


def canonical_prediction(value: object, labels: tuple[str, ...]) -> str | None:
    normalized = norm_label(value)
    return next((label for label in labels if norm_label(label) == normalized), None)


def prediction_fields(row: dict) -> dict:
    """Parse raw output, with compatibility fallback for pre-extracted JSONL."""

    parsed = parse_prediction(row.get("prediction", ""), row.get("dataset"))
    if not row.get("prediction"):
        parsed["format_complete"] = bool(row.get("eval_format_complete"))
        parsed["emotion_raw"] = row.get("eval_emotion")
        parsed["strategy_raw"] = row.get("eval_strategy")
        parsed["emotion"] = canonical_prediction(row.get("eval_emotion"), emotion_labels(row.get("dataset")))
        parsed["strategy"] = canonical_prediction(row.get("eval_strategy"), STRATEGIES)
        parsed["response"] = clean_response(row.get("eval_response"))
    return parsed


def tokens(text: object) -> list[str]:
    return TOKEN_RE.findall(str(text or "").casefold())


def ngrams(words: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(zip(*(words[i:] for i in range(n)))) if len(words) >= n else Counter()


def bleu_scores(pairs: list[tuple[str, str]]) -> dict[str, float | None]:
    """Corpus BLEU-n with clipped precision and a corpus brevity penalty."""

    matches = [0] * 4
    totals = [0] * 4
    hyp_len = ref_len = 0
    for hypothesis, reference in pairs:
        h_words, r_words = tokens(hypothesis), tokens(reference)
        hyp_len += len(h_words)
        ref_len += len(r_words)
        for index in range(4):
            h_counts = ngrams(h_words, index + 1)
            r_counts = ngrams(r_words, index + 1)
            matches[index] += sum((h_counts & r_counts).values())
            totals[index] += sum(h_counts.values())

    brevity_penalty = min(1.0, math.exp(1 - ref_len / hyp_len)) if hyp_len else 0.0
    output: dict[str, float | None] = {}
    for n in range(1, 5):
        if all(matches[index] and totals[index] for index in range(n)):
            value = 100 * brevity_penalty * math.exp(
                sum(math.log(matches[index] / totals[index]) for index in range(n)) / n
            )
        else:
            value = 0.0
        output[f"BLEU-{n}"] = value
    return output


def rouge_l_f1(hypothesis: str, reference: str) -> float:
    a, b = tokens(hypothesis), tokens(reference)
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for index, other in enumerate(b, 1):
            current.append(
                previous[index - 1] + 1
                if token == other
                else max(previous[index], current[-1])
            )
        previous = current
    return 2 * previous[-1] / (len(a) + len(b)) if a and b else 0.0


def distinct_scores(responses: list[str]) -> dict[str, float | None]:
    """Corpus-level Distinct-1/2 over generated response bodies."""

    output: dict[str, float | None] = {}
    for n in (1, 2):
        counts = Counter()
        for response in responses:
            counts.update(ngrams(tokens(response), n))
        denominator = sum(counts.values())
        output[f"Dist-{n}"] = 100 * len(counts) / denominator if denominator else None
    return output


def as_labels(value: object) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return [norm_label(item) for item in values if norm_label(item)]


def canonical_gold_emotions(value: object, dataset: str | None = None) -> tuple[list[str], dict[str, str]]:
    """Return canonical gold labels and the raw-to-canonical mappings used."""

    mapped: list[str] = []
    aliases: dict[str, str] = {}
    allowed = {norm_label(label): label for label in emotion_labels(dataset)}
    for raw in as_labels(value):
        if raw in allowed:
            mapped.append(allowed[raw])
        elif norm_label(dataset) != "esconv" and raw in GOLD_EMOTION_ALIASES:
            target = GOLD_EMOTION_ALIASES[raw]
            mapped.append(target)
            aliases[raw] = target
    return mapped, aliases


def read_predictions(path: Path) -> list[dict]:
    rows = read_records(path)
    for row in rows:
        row["id"] = str(row["id"])
    return rows


def score_rows(predictions: list[dict], gold: dict[str, dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: set[str] = set()
    for prediction in predictions:
        rid = str(prediction["id"])
        if rid in seen:
            raise ValueError(f"Duplicate prediction id: {rid}")
        seen.add(rid)
        if rid not in gold:
            raise ValueError(f"Prediction id is missing from gold datasets: {rid}")
        merged = dict(gold[rid])
        merged.update(prediction)
        merged["id"] = rid
        merged["dataset"] = str(gold[rid].get("dataset") or prediction.get("dataset") or "unknown")
        merged["_parsed"] = prediction_fields(merged)
        grouped[merged["dataset"]].append(merged)

    grouped["overall"] = [row for rows in grouped.values() for row in rows]
    output: dict[str, dict] = {}
    for dataset, rows in sorted(grouped.items()):
        output[dataset] = score_group(rows)
    return output


def score_group(rows: list[dict]) -> dict:
    n = len(rows)
    format_ok = sum(bool(row["_parsed"]["format_complete"]) for row in rows)
    response_pairs = [
        (row["_parsed"]["response"], str(row.get("reference_response") or ""))
        for row in rows
        if row["_parsed"]["response"] and str(row.get("reference_response") or "").strip()
    ]

    emotion_total = emotion_correct = 0
    strategy_total = strategy_correct = 0
    invalid_emotions: Counter[str] = Counter()
    invalid_strategies: Counter[str] = Counter()
    gold_aliases: Counter[str] = Counter()
    unknown_gold_emotions: Counter[str] = Counter()

    allowed_strategy = {norm_label(label): label for label in STRATEGIES}
    for row in rows:
        parsed = row["_parsed"]
        gold_emotions, aliases = canonical_gold_emotions(row.get("emotion"), row.get("dataset"))
        for raw, target in aliases.items():
            gold_aliases[f"{raw}->{target}"] += 1
        for raw in as_labels(row.get("emotion")):
            if not canonical_gold_emotions(raw, row.get("dataset"))[0]:
                unknown_gold_emotions[raw] += 1
        if gold_emotions:
            emotion_total += 1
            if parsed["emotion"] and norm_label(parsed["emotion"]) in {norm_label(label) for label in gold_emotions}:
                emotion_correct += 1
        raw_emotion = norm_label(parsed.get("emotion_raw"))
        if raw_emotion and not parsed.get("emotion"):
            invalid_emotions[raw_emotion] += 1

        gold_strategies = as_labels(row.get("strategy"))
        if gold_strategies:
            strategy_total += 1
            if parsed["strategy"] and norm_label(parsed["strategy"]) in gold_strategies:
                strategy_correct += 1
        raw_strategy = norm_label(parsed.get("strategy_raw"))
        if raw_strategy and raw_strategy not in allowed_strategy:
            invalid_strategies[raw_strategy] += 1

    language_metrics = bleu_scores(response_pairs)
    language_metrics["ROUGE-L"] = (
        100 * statistics.mean(rouge_l_f1(hyp, ref) for hyp, ref in response_pairs)
        if response_pairs
        else None
    )
    language_metrics.update(distinct_scores([hyp for hyp, _ in response_pairs]))

    result: dict[str, object] = {
        "n_samples": n,
        "format_accuracy": 100 * format_ok / n if n else None,
        "emotion_acc": 100 * emotion_correct / emotion_total if emotion_total else None,
        "strategy_acc": 100 * strategy_correct / strategy_total if strategy_total else None,
        "response_metric_samples": len(response_pairs),
        **language_metrics,
        "diagnostics": {
            "format_failures": n - format_ok,
            "emotion_scored_samples": emotion_total,
            "emotion_correct_samples": emotion_correct,
            "strategy_scored_samples": strategy_total,
            "strategy_correct_samples": strategy_correct,
            "invalid_emotion_predictions": sum(invalid_emotions.values()),
            "invalid_emotion_labels": dict(sorted(invalid_emotions.items())),
            "invalid_strategy_predictions": sum(invalid_strategies.values()),
            "invalid_strategy_labels": dict(sorted(invalid_strategies.items())),
            "gold_emotion_aliases": dict(sorted(gold_aliases.items())),
            "unknown_gold_emotions": dict(sorted(unknown_gold_emotions.items())),
        },
    }
    return result


TABLE_COLUMNS = (
    ("格式准确率", "format_accuracy"),
    ("emotion_acc", "emotion_acc"),
    ("strategy_acc", "strategy_acc"),
    ("BLEU-1", "BLEU-1"),
    ("BLEU-2", "BLEU-2"),
    ("BLEU-3", "BLEU-3"),
    ("BLEU-4", "BLEU-4"),
    ("ROUGE-L", "ROUGE-L"),
    ("Dist-1", "Dist-1"),
    ("Dist-2", "Dist-2"),
)


def format_value(value: object) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def markdown_table(results: dict[str, dict]) -> str:
    headers = ["dataset"] + [header for header, _ in TABLE_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for dataset, metrics in results.items():
        lines.append(
            "| " + " | ".join(
                [dataset] + [format_value(metrics.get(key)) for _, key in TABLE_COLUMNS]
            ) + " |"
        )
    return "\n".join(lines)


def write_text_atomic(path: Path, text: str) -> None:
    """Replace an output only after its complete contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=None, help="JSON output path")
    parser.add_argument("--markdown", type=Path, default=None, help="Markdown table path")
    args = parser.parse_args()

    gold = load_gold(args.data_dir)
    predictions = read_predictions(args.predictions)
    results = score_rows(predictions, gold)

    if args.output:
        write_text_atomic(args.output, json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    table = markdown_table(results)
    if args.markdown:
        write_text_atomic(args.markdown, table + "\n")
    print(table)
    if args.output:
        print(f"Wrote JSON: {args.output}")
    if args.markdown:
        print(f"Wrote Markdown: {args.markdown}")


if __name__ == "__main__":
    main()
