import argparse
import asyncio
import contextlib
import io
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import api_responses_eval as evaluator
import api_backend
import evaluation


class ResponsesEvalTests(unittest.TestCase):
    def test_load_inputs_uses_existing_evaluation_helpers(self):
        rows = evaluator.load_inputs(1, "avamerg")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "avamerg_test_00001")

    def test_prompt_is_detailed_and_contains_plan(self):
        prompt = evaluator.build_prompt({
            "id": "x", "topic": "support", "context": "context",
            "dialogue_history": [{"role": "user", "content": "hello"}],
            "current_utterance": "I feel sad.",
        })
        self.assertIn("严格按照以下顺序逐步生成", prompt)
        self.assertIn("允许的主策略", prompt)
        self.assertIn("<communicative_goal>", prompt)
        self.assertNotIn("Choose exactly one primary strategy from:", prompt)

    def test_parse_fields_and_response_body(self):
        text = """<speaker_state><emotion>sad</emotion>
<belief_or_interpretation>Things are hard</belief_or_interpretation>
<need_or_goal>Support</need_or_goal><uncertainty>Why is unclear</uncertainty></speaker_state>
<listener_plan><communicative_goal>Show understanding</communicative_goal>
<primary_strategy>Reflection of feelings</primary_strategy></listener_plan>
<response>That sounds painful.</response>"""
        parsed = evaluation.parse_prediction(text)
        self.assertTrue(parsed["format_complete"])
        self.assertEqual(parsed["emotion"], "sad")
        self.assertEqual(parsed["strategy"], "Reflection of feelings")
        self.assertEqual(parsed["response"], "That sounds painful.")

    def test_esconv_prompt_only_changes_allowed_emotions(self):
        row = {"id": "x", "current_utterance": "I feel sad."}
        default_prompt = evaluator.build_prompt(row)
        native_labels = "anxiety, depression, sadness, anger, fear, shame, disgust, nervousness"
        esconv_prompt = evaluator.build_prompt({**row, "dataset": "esconv"})
        self.assertEqual(esconv_prompt, default_prompt.replace(", ".join(evaluation.EMOTIONS), native_labels))
        for dataset in ("ed", "avamerg"):
            with self.subTest(dataset=dataset):
                self.assertEqual(evaluator.build_prompt({**row, "dataset": dataset}), default_prompt)

    def test_mixed_dataset_emotion_scoring_preserves_native_categories(self):
        native_labels = ("anxiety", "depression", "sadness", "anger", "fear", "shame", "disgust", "nervousness")
        cases = [("esconv", label, label) for label in native_labels] + [
            ("esconv", "anxiety", "nervousness"),
            ("esconv", "nervousness", "anxiety"),
            ("esconv", "depression", "sadness"),
            ("esconv", "sadness", "depression"),
            ("esconv", "sadness", "sad"),
            ("ed", "sad", "sad"),
            ("ed", "sad", "depression"),
        ]
        gold = {}
        predictions = []
        for index, (dataset, label, prediction) in enumerate(cases):
            rid = str(index)
            gold[rid] = {"id": rid, "dataset": dataset, "emotion": label}
            # Resolve the vocabulary from gold even if prediction metadata is wrong.
            predictions.append({"id": rid, "dataset": "ed",
                                "prediction": f"<emotion>{prediction}</emotion>"})
        results = evaluation.score_rows(predictions, gold)
        esconv = results["esconv"]
        self.assertEqual(esconv["diagnostics"]["emotion_scored_samples"], 13)
        self.assertEqual(esconv["diagnostics"]["emotion_correct_samples"], 8)
        self.assertAlmostEqual(esconv["emotion_acc"], 100 * 8 / 13)
        self.assertEqual(esconv["diagnostics"]["invalid_emotion_labels"], {"sad": 1})
        self.assertEqual(esconv["diagnostics"]["unknown_gold_emotions"], {})
        self.assertEqual(esconv["diagnostics"]["gold_emotion_aliases"], {})
        self.assertEqual(results["ed"]["emotion_acc"], 50)
        self.assertEqual(results["ed"]["diagnostics"]["invalid_emotion_labels"], {"depression": 1})
        self.assertEqual(results["overall"]["diagnostics"]["emotion_scored_samples"], 15)
        self.assertEqual(results["overall"]["emotion_acc"], 60)

    def test_esconv_preextracted_predictions_use_gold_dataset(self):
        gold = {"x": {"id": "x", "dataset": "esconv", "emotion": "nervousness"}}
        result = evaluation.score_rows([{"id": "x", "eval_emotion": "nervousness"}], gold)
        self.assertEqual(result["esconv"]["emotion_acc"], 100)
        self.assertEqual(result["overall"]["diagnostics"]["invalid_emotion_predictions"], 0)

    def test_rate_limiter_spaces_starts(self):
        async def run():
            limiter = evaluator.RateLimiter(120)
            started = []
            async def hit():
                await limiter.wait()
                started.append(__import__("time").monotonic())
            import asyncio
            await asyncio.gather(hit(), hit(), hit())
            return started
        import asyncio
        starts = asyncio.run(run())
        self.assertGreaterEqual(max(starts) - min(starts), 0.008)

    def test_checkpoint_has_one_table_and_four_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = evaluator.open_db(Path(tmp) / "eval.sqlite3")
            columns = {row[1] for row in db.execute("PRAGMA table_info(responses)")}
            self.assertEqual(columns, {"dataset", "sample_id", "status", "result_json"})
            self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(), [("responses",)])
            db.close()

    def test_reasoning_disabled_only_confirmed_from_response(self):
        class Obj:
            def __init__(self, **values):
                self.__dict__.update(values)
        confirmed = evaluator.reasoning_status(Obj(usage=Obj(output_tokens_details=Obj(reasoning_tokens=0)), output=[]))
        unconfirmed = evaluator.reasoning_status(Obj(usage=Obj(output_tokens_details=Obj(reasoning_tokens=2)), output=[]))
        self.assertTrue(confirmed["thinking_disabled_confirmed"])
        self.assertFalse(unconfirmed["thinking_disabled_confirmed"])
        hidden_item = evaluator.reasoning_status(Obj(usage=Obj(output_tokens_details=Obj(reasoning_tokens=0)),
                                                     output=[Obj(type="reasoning")]))
        self.assertFalse(hidden_item["thinking_disabled_confirmed"])

    def test_video_frame_scale_filter_respects_legacy_pixel_budget(self):
        video = next((evaluator.MEDIA_DIR / "test_video").glob("*.mp4"), None)
        if video is None or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("Requires a local video, ffmpeg, and ffprobe")
        frame = evaluator.image_frames(video, max_frames=1, max_pixels=50_176)[0]
        import base64
        import io
        from PIL import Image
        image = Image.open(io.BytesIO(base64.b64decode(frame.split(",", 1)[1])))
        self.assertLessEqual(image.width * image.height, 50_176)
        self.assertGreater(image.width, 0)


class CheckpointFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.rows = [{"id": name, "current_utterance": f"sample {name}",
                      "emotion": "sad", "strategy": "Question", "reference_response": "How are you feeling today?"}
                     for name in ("a", "b", "c", "d")]
        self.write_inputs()
        self.config = self.root / "config.yaml"
        self.config.write_text("{}", encoding="utf-8")
        for name, value in (("DATA_DIR", self.data), ("CONFIG_PATH", self.config)):
            patcher = patch.object(evaluator, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(evaluator, "load_dotenv")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.args = argparse.Namespace(
            api_type="responses",
            base_url="https://example.invalid/v1", api_key="test-key", model="fixed-model",
            temperature=None, top_p=None, rpm=600000, concurrency=2,
            video_frames=None, max_output_tokens=None, limit=0, dataset=None,
            smoke=False, no_audio=False, text_only=False, db=self.root / "checkpoint.sqlite3",
            retries=0, timeout=10,
        )
        self.export_args = argparse.Namespace(db=self.args.db, output=self.root / "predictions.jsonl",
                                              metrics=self.root / "evaluation.json")

    def write_inputs(self):
        (self.data / "demo.jsonl").write_text(
            "\n".join(json.dumps(row) for row in self.rows) + "\n", encoding="utf-8")

    @staticmethod
    def response(text="<response>How are you feeling today?</response>"):
        return SimpleNamespace(output_text=text, output=[], status="completed",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15,
                                                     input_tokens_details=SimpleNamespace(cached_tokens=2),
                                                     output_tokens_details=SimpleNamespace(reasoning_tokens=0)))

    @staticmethod
    def sample_id(request):
        return request["input"][0]["content"][0]["text"].split("当前说话者的话语：\nsample ")[1].split("\n", 1)[0]

    @staticmethod
    def client(handler):
        client = SimpleNamespace(responses=SimpleNamespace(create=AsyncMock(side_effect=handler)))
        context = AsyncMock()
        context.__aenter__.return_value = client
        return context

    def records(self):
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            return [json.loads(row[0]) for row in db.execute("SELECT result_json FROM responses ORDER BY sample_id")]

    def run_generate(self, handler):
        with patch.object(api_backend, "AsyncOpenAI", return_value=self.client(handler)), contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(evaluator.generate(self.args))

    def test_resume_retries_errors_and_skips_success_before_media_preparation(self):
        self.rows[2]["audio_path"] = str(self.root / "missing.wav")
        self.write_inputs()
        calls = []

        async def first(**request):
            rid = self.sample_id(request)
            calls.append(rid)
            if rid == "a":
                raise RuntimeError("temporary API failure")
            return self.response()

        self.run_generate(first)
        records = self.records()
        self.assertEqual([row["status"] for row in records], ["error", "success", "error", "success"])
        self.assertIn("FileNotFoundError", records[2]["error"])
        self.assertCountEqual(calls, ["a", "b", "d"])

        # Already completed rows must be skipped even when their media is now unavailable.
        self.rows[1]["audio_path"] = str(self.root / "also_missing.wav")
        del self.rows[2]["audio_path"]
        self.write_inputs()
        calls.clear()

        async def second(**request):
            calls.append(self.sample_id(request))
            return self.response()

        self.run_generate(second)
        self.assertCountEqual(calls, ["a", "c"])
        records = self.records()
        self.assertEqual(len(records), 4)
        self.assertTrue(all(row["status"] == "success" and row["error"] is None for row in records))
        self.assertEqual(records[0]["cached_input_tokens"], 2)
        self.assertEqual(records[0]["reasoning_tokens"], 0)
        self.assertNotIn("prompt_sha256", records[0])
        self.assertNotIn("eval_response", records[0])
        with patch.object(api_backend, "AsyncOpenAI") as factory, contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(evaluator.generate(self.args))
        factory.assert_not_called()

    def test_expanding_limit_only_requests_new_samples_and_keeps_concurrency_bound(self):
        calls = []
        active = peak = 0

        async def create(**request):
            nonlocal active, peak
            calls.append(self.sample_id(request))
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return self.response()

        self.args.limit = 1
        self.run_generate(create)
        self.assertEqual(calls, ["a"])
        calls.clear()
        self.args.limit = 0
        self.run_generate(create)
        self.assertCountEqual(calls, ["b", "c", "d"])
        self.assertEqual(peak, self.args.concurrency)

    def test_cancellation_preserves_out_of_order_commits_and_resumes_holes(self):
        async def interrupt():
            reached_d = asyncio.Event()
            blocked = asyncio.Event()

            async def create(**request):
                rid = self.sample_id(request)
                if rid in ("a", "d"):
                    if rid == "d":
                        reached_d.set()
                    await blocked.wait()
                return self.response()

            with patch.object(api_backend, "AsyncOpenAI", return_value=self.client(create)):
                task = asyncio.create_task(evaluator.generate(self.args))
                try:
                    await asyncio.wait_for(reached_d.wait(), timeout=5)
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

        with contextlib.redirect_stdout(io.StringIO()):
            asyncio.run(interrupt())
        self.assertEqual([row["id"] for row in self.records()], ["b", "c"])
        calls = []

        async def resume(**request):
            calls.append(self.sample_id(request))
            return self.response()

        self.run_generate(resume)
        self.assertCountEqual(calls, ["a", "d"])
        self.assertEqual(len(self.records()), 4)

    def test_export_and_independent_cli_use_identical_scoring(self):
        async def create(**request):
            if self.sample_id(request) == "d":
                raise RuntimeError("API failure")
            return self.response()

        self.run_generate(create)
        with contextlib.redirect_stdout(io.StringIO()):
            evaluator.export(self.export_args)
        predictions = evaluation.read_predictions(self.export_args.output)
        self.assertEqual([row["id"] for row in predictions], ["a", "b", "c"])
        self.assertTrue(all(row["status"] == "success" for row in predictions))
        output = self.root / "standalone.json"
        result = subprocess.run([sys.executable, str(Path(evaluation.__file__)),
                                 "--predictions", str(self.export_args.output), "--data-dir", str(self.data),
                                 "--output", str(output)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        exported = json.loads(self.export_args.metrics.read_text(encoding="utf-8"))
        self.assertEqual(exported, json.loads(output.read_text(encoding="utf-8")))
        self.assertEqual(exported["overall"]["n_samples"], 3)
        self.assertEqual(exported["overall"]["response_metric_samples"], 3)

    def test_export_requires_at_least_one_success(self):
        async def create(**request):
            raise RuntimeError("API failure")

        self.run_generate(create)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "No successful predictions"):
            evaluator.export(self.export_args)
        self.assertFalse(self.export_args.output.exists())
        self.assertFalse(self.export_args.metrics.exists())

    def test_old_database_is_rejected_without_losing_rows(self):
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            db.execute("CREATE TABLE responses (cache_key TEXT, response_text TEXT)")
            db.execute("INSERT INTO responses VALUES ('old-key', 'paid response')")
            db.commit()
        with self.assertRaisesRegex(SystemExit, "Old database schema"):
            evaluator.open_db(self.args.db)
        with contextlib.closing(sqlite3.connect(self.args.db)) as db:
            self.assertEqual(db.execute("SELECT response_text FROM responses").fetchall(), [("paid response",)])

    def test_failed_api_response_can_be_retried_within_one_run(self):
        self.args.limit = 1
        self.args.retries = 1
        attempts = 0

        async def create(**request):
            nonlocal attempts
            attempts += 1
            response = self.response()
            if attempts == 1:
                response.status = "failed"
                response.error = "provider failure"
            return response

        self.run_generate(create)
        self.assertEqual(attempts, 2)
        self.assertEqual(self.records()[0]["status"], "success")
        self.assertIsNone(self.records()[0]["error"])

    def test_failed_output_replacement_keeps_previous_delivery(self):
        output = self.export_args.output
        output.write_text("previous delivery", encoding="utf-8")
        with patch.object(evaluation.os, "replace", side_effect=OSError("interrupted export")):
            with self.assertRaisesRegex(OSError, "interrupted export"):
                evaluation.write_text_atomic(output, "new delivery")
        self.assertEqual(output.read_text(encoding="utf-8"), "previous delivery")
        self.assertEqual(list(self.root.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
