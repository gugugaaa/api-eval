"""Offline checks for teacher prompt, strict parsing, checkpointing, and scoring."""

import asyncio
import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import api_esconv_eval as evaluator
import api_backend


def annotation(primary="Question", secondary=None, tertiary=None):
    return json.dumps(dict(zip(evaluator.FIELDS, (primary, secondary, tertiary))))


class PromptAndParsingTests(unittest.TestCase):
    def test_approved_prompt_and_gold_strategy_isolation(self):
        prompt = evaluator.make_system_prompt(evaluator.DEFAULT_PROMPT, 24, 384)
        self.assertIn("only when necessary", prompt)
        self.assertIn("most prominent and important", prompt)
        self.assertIn("at most 24 tokens", prompt)
        self.assertIn("at most 384 tokens", prompt)
        self.assertNotIn("{strategy_max_tokens}", prompt)
        self.assertNotIn("【", prompt)
        row = {
            "id": "test", "topic": "support", "context": "context",
            "dialogue_history": [{"role": "user", "content": "hi", "strategy": "hidden"}],
            "current_utterance": "utterance", "reference_response": "reference",
            "emotion": "unchanged emotion", "strategy": ["SECRET GOLD"],
            "primary_strategy": "SECRET ANNOTATION",
        }
        request = evaluator.build_input(row)
        self.assertNotIn("SECRET", request)
        self.assertNotIn("hidden", request)
        payload = json.loads(request.split("\n", 1)[1])
        self.assertEqual(payload["emotion_label"], {"value": "unchanged emotion", "source": "dataset_gold"})
        self.assertEqual(payload["reference_response"], "reference")
        self.assertNotIn("strategy", payload)

    def test_strict_slots_and_others_cooccurrence(self):
        parsed = evaluator.parse_annotation(annotation("Others", "Information"))
        self.assertIsNone(parsed["parse_error"])
        self.assertEqual(parsed["secondary_strategy"], "Information")
        invalid = [
            annotation(None), annotation("question"), annotation("Question", "Question"),
            annotation("Question", None, "Information"), annotation("Question", "null"),
            annotation("Question", ""), annotation("Question", ["Information"]),
            '{"primary_strategy":"Question"}',
            '{"primary_strategy":"Question","secondary_strategy":null,"tertiary_strategy":null,"emotion":"sad"}',
            '{"primary_strategy":"Question","primary_strategy":"Others","secondary_strategy":null,"tertiary_strategy":null}',
            "```json\n" + annotation() + "\n```", "not json",
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                result = evaluator.parse_annotation(raw)
                self.assertIsNotNone(result["parse_error"])
                self.assertTrue(all(result[field] is None for field in evaluator.FIELDS))
        self.assertIsNotNone(evaluator.parse_annotation(annotation(), "incomplete")["parse_error"])


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "esconv.jsonl"
        self.rows = [{"id": rid, "dataset": "esconv", "dialogue_history": [],
                      "current_utterance": "current", "reference_response": "reference",
                      "emotion": "unchanged", "strategy": ["Question"]}
                     for rid in ("z", "a", "c", "d")]
        self.write_input()
        self.config = self.root / "config.yaml"
        self.config.write_text("{}", encoding="utf-8")
        for name, value in (("CONFIG_PATH", self.config),):
            patcher = patch.object(evaluator, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(evaluator, "load_dotenv")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.args = evaluator.build_parser().parse_args([
            "run", "--input", str(self.input), "--db", str(self.root / "cache.sqlite3"),
            "--base-url", "https://example.invalid/v1", "--api-key", "fake-key", "--model", "fixed-model",
            "--api-type", "responses",
            "--rpm", "600000", "--concurrency", "2", "--retries", "0",
        ])
        self.export_args = evaluator.build_parser().parse_args([
            "export", "--input", str(self.input), "--db", str(self.args.db),
            "--output", str(self.root / "predictions.jsonl"), "--metrics", str(self.root / "metrics.json"),
        ])

    def write_input(self):
        self.input.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")

    @staticmethod
    def response(raw=None, status="completed"):
        return SimpleNamespace(
            output_text=annotation() if raw is None else raw, status=status, output=[],
            usage=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30,
                                  input_tokens_details=SimpleNamespace(cached_tokens=5),
                                  output_tokens_details=SimpleNamespace(reasoning_tokens=0)),
        )

    @staticmethod
    def sample_id(request):
        return json.loads(request["input"][1]["content"].split("\n", 1)[1])["sample_id"]

    @staticmethod
    def client(handler):
        client = SimpleNamespace(responses=SimpleNamespace(create=AsyncMock(side_effect=handler)))
        context = AsyncMock()
        context.__aenter__.return_value = client
        return context

    def run_generate(self, handler):
        with patch.object(api_backend, "AsyncOpenAI", return_value=self.client(handler)), contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(evaluator.generate(self.args))

    def records(self):
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            return {rid: json.loads(raw) for rid, raw in db.execute("SELECT sample_id, result_json FROM annotations")}

    def test_resume_retries_request_errors_but_not_invalid_or_incomplete_outputs(self):
        calls = []

        async def first(**request):
            rid = self.sample_id(request)
            calls.append(rid)
            self.assertEqual(request["input"][0]["role"], "system")
            self.assertEqual(request["reasoning"], {"effort": "none"})
            if rid == "z":
                raise RuntimeError("temporary failure")
            if rid == "a":
                return self.response("not JSON")
            if rid == "c":
                return self.response(status="incomplete")
            return self.response()

        self.run_generate(first)
        records = self.records()
        self.assertEqual(records["z"]["status"], "error")
        self.assertEqual(records["a"]["status"], "success")
        self.assertIsNotNone(records["a"]["parse_error"])
        self.assertIsNotNone(records["c"]["parse_error"])
        self.assertTrue(records["d"]["thinking_disabled_confirmed"])
        self.assertEqual(records["d"]["cached_input_tokens"], 5)
        self.assertEqual(records["d"]["gold"]["emotion"], "unchanged")
        self.assertNotIn("fake-key", json.dumps(records))
        calls.clear()

        async def resume(**request):
            calls.append(self.sample_id(request))
            return self.response()

        self.run_generate(resume)
        self.assertEqual(calls, ["z"])
        self.assertEqual(len(self.records()), 4)
        with patch.object(api_backend, "AsyncOpenAI") as factory, contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(evaluator.generate(self.args))
        factory.assert_not_called()
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(), [("annotations",)])
            self.assertEqual(len(list(db.execute("PRAGMA table_info(annotations)"))), 4)

    def test_failed_provider_response_is_retried(self):
        self.args.limit = 1
        self.args.retries = 1
        attempts = 0

        async def create(**request):
            nonlocal attempts
            attempts += 1
            return self.response(status="failed" if attempts == 1 else "completed")

        self.run_generate(create)
        self.assertEqual(attempts, 2)
        self.assertEqual(self.records()["z"]["status"], "success")

    def test_expanding_limit_keeps_concurrency_bound(self):
        calls = []
        active = peak = 0

        async def create(**request):
            nonlocal active, peak
            calls.append(self.sample_id(request))
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return self.response()

        self.args.limit = 1
        self.run_generate(create)
        self.assertEqual(calls, ["z"])
        calls.clear()
        self.args.limit = 0
        self.run_generate(create)
        self.assertCountEqual(calls, ["a", "c", "d"])
        self.assertEqual(peak, 2)

    def test_cancellation_preserves_out_of_order_commits(self):
        async def interrupt():
            reached_d, blocked = asyncio.Event(), asyncio.Event()

            async def create(**request):
                rid = self.sample_id(request)
                if rid in ("z", "d"):
                    if rid == "d":
                        reached_d.set()
                    await blocked.wait()
                return self.response()

            with patch.object(api_backend, "AsyncOpenAI", return_value=self.client(create)):
                task = asyncio.create_task(evaluator.generate(self.args))
                try:
                    await asyncio.wait_for(reached_d.wait(), 5)
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

        with contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(interrupt())
        self.assertEqual(set(self.records()), {"a", "c"})
        calls = []

        async def resume(**request):
            calls.append(self.sample_id(request))
            return self.response()

        self.run_generate(resume)
        self.assertCountEqual(calls, ["z", "d"])

    def test_export_excludes_request_errors_and_missing_samples_from_metrics(self):
        self.args.limit = 3

        async def create(**request):
            if self.sample_id(request) == "a":
                raise RuntimeError("request failed")
            return self.response()

        self.run_generate(create)
        summary = io.StringIO()
        with contextlib.redirect_stdout(summary):
            evaluator.export(self.export_args)
        self.assertIn("excluded 1 request errors", summary.getvalue())
        exported = [json.loads(line) for line in self.export_args.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["id"] for row in exported], ["z", "c"])
        self.assertTrue(all(row["status"] == "success" for row in exported))
        metrics = json.loads(self.export_args.metrics.read_text(encoding="utf-8"))
        self.assertEqual(metrics["missing_samples"], 1)
        self.assertEqual(metrics["request_errors"], 1)
        self.assertEqual(metrics["selected_samples"], 4)
        self.assertEqual(metrics["scored_samples"], 2)
        self.assertEqual(metrics["valid_samples"], 2)
        self.assertEqual(metrics["set_metric_samples"], 2)
        self.assertEqual(metrics["format_accuracy"], 100)
        self.assertEqual(metrics["primary_set_hit_rate"], 100)
        self.assertIsNone(metrics["secondary_hit_rate"])
        self.assertIsNone(metrics["tertiary_hit_rate"])
        self.assertIn("secondary_count_gap_rate:", summary.getvalue())
        self.assertIn("tertiary_hit_rate: n/a", summary.getvalue())
        self.assertEqual(metrics["completion_rate"], 50)
        self.assertEqual(metrics["strategy_micro_f1"], 100)
        self.assertFalse(metrics["complete"])
        self.assertEqual(metrics, evaluator.score_rows(self.rows, self.records()))
        self.export_args.limit = 1
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.export(self.export_args)
        pilot = json.loads(self.export_args.metrics.read_text(encoding="utf-8"))
        self.assertEqual(pilot["primary_set_hit_rate"], 100)
        self.assertTrue(pilot["complete"])

    def test_all_request_errors_have_no_prediction_metric_denominator(self):
        rows = [{"id": "a", "strategy": ["Question"]}]
        records = {"a": {"status": "error", "prediction": ""}}
        scores = evaluator.score_rows(rows, records)
        self.assertEqual(scores["request_errors"], 1)
        self.assertEqual(scores["scored_samples"], 0)
        self.assertIsNone(scores["format_accuracy"])
        self.assertIsNone(scores["primary_set_hit_rate"])
        self.assertEqual(scores["completion_rate"], 0)

    def test_export_requires_a_successful_prediction(self):
        self.args.limit = 1

        async def create(**request):
            raise RuntimeError("request failed")

        self.run_generate(create)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "No successful predictions"):
                evaluator.export(self.export_args)
        self.assertFalse(self.export_args.output.exists())
        self.assertFalse(self.export_args.metrics.exists())

    def test_incompatible_db_and_path_collisions_preserve_sources(self):
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            db.execute("CREATE TABLE responses (raw TEXT)")
            db.execute("INSERT INTO responses VALUES ('paid response')")
            db.commit()
        with self.assertRaisesRegex(ValueError, "Incompatible database"):
            evaluator.open_db(self.args.db)
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            self.assertEqual(db.execute("SELECT raw FROM responses").fetchall(), [("paid response",)])
        original = self.input.read_bytes()
        self.export_args.output = self.input
        with self.assertRaisesRegex(ValueError, "Export paths"):
            evaluator.export(self.export_args)
        self.assertEqual(self.input.read_bytes(), original)
        self.args.db = self.input
        with self.assertRaisesRegex(ValueError, "Database must not overwrite"):
            asyncio.run(evaluator.generate(self.args))

    def test_input_preflight_rejects_bad_gold_before_api_or_database(self):
        self.rows[0]["strategy"] = ["Unknown"]
        self.write_input()
        with patch.object(api_backend, "AsyncOpenAI") as factory:
            with self.assertRaisesRegex(ValueError, "gold strategy"):
                asyncio.run(evaluator.generate(self.args))
        factory.assert_not_called()
        self.assertFalse(self.args.db.exists())


class ScoringTests(unittest.TestCase):
    def test_optional_slot_gaps_and_hit_rates(self):
        rows = [
            {"id": "a", "strategy": ["Question", "Information"]},
            {"id": "b", "strategy": ["Question", "Information", "Others"]},
            {"id": "c", "strategy": ["Question"]},
            {"id": "invalid", "strategy": ["Question", "Others"]},
            {"id": "missing", "strategy": ["Question", "Information", "Others"]},
            {"id": "error", "strategy": ["Question", "Information"]},
        ]
        records = {
            "a": {"status": "success", "prediction": annotation("Question", "Information")},
            "b": {"status": "success", "prediction": annotation("Question", "Information", "Others")},
            "c": {"status": "success", "prediction": annotation("Question", "Others", "Information")},
            "invalid": {"status": "success", "prediction": "not JSON"},
            "error": {"status": "error", "prediction": ""},
        }
        scores = evaluator.score_rows(rows, records)
        self.assertEqual(scores["scored_samples"], 4)
        # Exactly-two gold sets include a and invalid, not the three-label b.
        self.assertEqual(scores["secondary_count_gap"], -1)
        self.assertEqual(scores["secondary_count_gap_rate"], -25)
        self.assertAlmostEqual(scores["secondary_hit_rate"], 200 / 3)
        self.assertEqual(scores["tertiary_count_gap"], -1)
        self.assertEqual(scores["tertiary_count_gap_rate"], -25)
        self.assertEqual(scores["tertiary_hit_rate"], 50)
        empty = evaluator.score_rows(rows, {})
        self.assertEqual(empty["secondary_count_gap"], 0)
        self.assertIsNone(empty["secondary_count_gap_rate"])
        self.assertIsNone(empty["secondary_hit_rate"])
        self.assertIsNone(empty["tertiary_hit_rate"])

    def test_unordered_sets_partial_credit_and_over_capacity(self):
        rows = [
            {"id": "a", "strategy": ["Question", "Providing Suggestions"]},
            {"id": "b", "strategy": ["Question"]},
            {"id": "c", "strategy": ["Question", "Information", "Self-disclosure", "Others"]},
            {"id": "d", "strategy": ["Information"]},
        ]
        records = {
            "a": {"status": "success", "prediction": annotation("Providing Suggestions", "Question")},
            "b": {"status": "success", "prediction": annotation("Question", "Others")},
            "c": {"status": "success", "prediction": annotation("Question", "Information", "Self-disclosure")},
        }
        scores = evaluator.score_rows(rows, records)
        self.assertEqual(scores["primary_set_hit_rate"], 100)
        self.assertEqual(scores["set_metric_samples"], 2)
        self.assertEqual(scores["excluded_over_three_gold_samples"], 1)
        self.assertEqual(scores["set_exact_match_rate"], 50)
        # Only successful predictions are scored; the missing sample contributes no labels.
        self.assertAlmostEqual(scores["strategy_micro_f1"], 600 / 7)
        self.assertEqual(scores["per_strategy"]["Others"]["fp"], 1)
        self.assertEqual(scores["per_strategy"]["Information"]["fn"], 0)
        self.assertIsNone(scores["by_gold_label_count"]["4"]["set_exact_match_rate"])
        self.assertNotIn("emotion_acc", scores)


if __name__ == "__main__":
    unittest.main()
