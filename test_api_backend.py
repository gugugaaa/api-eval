"""Offline protocol checks using real SDKs against a loopback HTTP server."""

import argparse
import asyncio
import base64
import contextlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

import api_backend as backend
import api_esconv_eval
import api_esconv_jev
import api_responses_eval


def reply(api_type, text="answer", finish=None):
    if api_type == "responses":
        return {
            "id": "resp_test", "object": "response", "status": finish or "completed",
            "output": [{"type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": text, "annotations": []}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 2},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        }
    if api_type == "completions":
        return {
            "id": "chat_test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{"index": 0, "finish_reason": finish or "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                      "prompt_tokens_details": {"cached_tokens": 2},
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        }
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish or "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "cachedContentTokenCount": 2,
                          "candidatesTokenCount": 5, "totalTokenCount": 15, "thoughtsTokenCount": 0},
    }


class BackendProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.server.requests.append((self.path, dict(self.headers), body))
                payload = json.dumps(self.server.reply).encode()
                self.send_response(self.server.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.origin = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.requests = []
        self.server.status_code = 200

    def test_jev_typed_payload_auth_and_full_endpoint(self):
        request = {"state": ["listing", {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}],
                   "questions": {"match": {"type": "noul", "instructions": "Does it match?",
                                           "criteria": {"true": "matches", "false": "differs"}}}}
        self.server.reply = {"answers": {"match": {"noul": 0.9}}}

        async def run(suffix):
            async with backend.APIBackend(api_type="jev", base_url=self.origin + suffix,
                                          api_key="fake-key", timeout=10) as client:
                return await client.decide(model="liquid/d1.3-ultra", **request)

        for suffix in ("/proxy/api/alpha", "/proxy/api/alpha/decisions/"):
            with self.subTest(suffix=suffix):
                result = asyncio.run(run(suffix))
                path, headers, body = self.server.requests[-1]
                self.assertEqual(path, "/proxy/api/alpha/decisions")
                self.assertEqual(headers["Authorization"], "Bearer fake-key")
                self.assertEqual(body, {"model": "liquid/d1.3-ultra", **request})
                self.assertEqual(result, self.server.reply)
        for invalid in ({"error": {"message": "bad request"}}, {"answers": {}}, {"answers": []}):
            self.server.reply = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                asyncio.run(run("/api/alpha"))
        self.server.status_code = 500
        self.server.requests.clear()
        with self.assertRaises(Exception):
            asyncio.run(run("/api/alpha"))
        self.assertEqual(len(self.server.requests), 1)

    def test_jev_run_resume_invalid_retry_and_export(self):
        probabilities = dict.fromkeys(api_esconv_jev.STRATEGIES, 0.0)
        probabilities["Question"] = 1.0
        answer = {"choice": "Question", "probabilities": probabilities,
                  "confidence": 0.7, "x_label_mass": 0.8}
        self.server.reply = {"answers": {"strategy": answer}, "usage": {"input_tokens": 42}}
        row = {"id": "example", "dataset": "esconv", "dialogue_history": [], "current_utterance": "current",
               "reference_response": "reference", "emotion": "sadness", "strategy": ["Question", "Information"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            source.write_text(json.dumps(row) + "\n", encoding="utf-8")
            args = api_esconv_jev.build_parser().parse_args([
                "run", "--input", str(source), "--db", str(root / "checkpoint.sqlite3"),
                "--api-type", "jev", "--base-url", self.origin + "/api/alpha", "--api-key", "fake-key",
                "--model", "test-model", "--rpm", "600000", "--retries", "0",
            ])
            config = root / "config.yaml"
            config.write_text("prompt_mode: ORIGIN\n", encoding="utf-8")
            with patch.object(api_esconv_jev, "CONFIG_PATH", config), contextlib.redirect_stdout(io.StringIO()):
                # Invalid typed answers are recorded as failures and tried again on resume.
                self.server.reply["answers"]["strategy"]["probabilities"] = {"Question": 1.0}
                asyncio.run(api_esconv_jev.generate(args))
                with contextlib.closing(sqlite3.connect(args.db)) as db:
                    self.assertEqual(db.execute("SELECT status FROM annotations").fetchone()[0], "error")
                self.server.reply["answers"]["strategy"]["probabilities"] = probabilities
                asyncio.run(api_esconv_jev.generate(args))
                asyncio.run(api_esconv_jev.generate(args))
                self.assertEqual(len(self.server.requests), 2)
                ex = api_esconv_jev.build_parser().parse_args([
                    "export", "--input", str(source), "--db", str(args.db),
                    "--output", str(root / "predictions.jsonl"), "--metrics", str(root / "metrics.json"),
                ])
                api_esconv_jev.export(ex)
                exported = json.loads(ex.output.read_text(encoding="utf-8"))
                self.assertEqual(exported["answers"]["strategy"], answer)
                self.assertEqual(exported["probabilities"], probabilities)
                self.assertEqual(exported["usage"], {"input_tokens": 42})
                self.assertEqual(exported["prompt_mode"], "ORIGIN")
                self.assertEqual(json.loads(ex.metrics.read_text(encoding="utf-8"))["primary_set_hit_rate_percent"], 100)
                config.write_text("prompt_mode: DETAILED\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "prompt_mode changed"):
                    asyncio.run(api_esconv_jev.generate(args))
                # Export follows the saved mode, even after YAML is changed.
                api_esconv_jev.export(ex)
                config.write_text("prompt_mode: ORIGIN\n", encoding="utf-8")
                args.model = "other-model"
                with self.assertRaisesRegex(ValueError, "Model or endpoint changed"):
                    asyncio.run(api_esconv_jev.generate(args))
                row["reference_response"] = "changed"
                source.write_text(json.dumps(row) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "input or payload changed"):
                    api_esconv_jev.export(ex)

    def call(self, api_type, *, model="test-model", suffix=None, messages=None):
        async def run():
            async with backend.APIBackend(
                api_type=api_type, base_url=self.origin + (suffix or "/proxy/v1beta"),
                api_key="fake-key", timeout=10,
            ) as client:
                return await client.create(
                    model=model, input=messages or [{"role": "user", "content": "hello"}],
                    temperature=0, top_p=1, max_output_tokens=99,
                )
        return asyncio.run(run())

    def test_real_sdks_send_correct_auth_paths_multimodal_and_budgets(self):
        data = base64.b64encode(b"test media bytes").decode()
        messages = [{"role": "system", "content": "system instructions"}, {"role": "user", "content": [
            {"type": "input_text", "text": "hello"},
            {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + data},
        ]}]
        for mode in backend.GENERATION_API_TYPES:
            with self.subTest(mode=mode):
                self.server.reply = reply(mode)
                result = self.call(mode, messages=messages)
                path, headers, body = self.server.requests[-1]
                headers = {key.lower(): value for key, value in headers.items()}
                self.assertEqual(result.output_text, "answer")
                self.assertEqual(result.status, "completed")
                self.assertEqual(backend.usage_values(result), (10, 2, 5, 15))
                self.assertTrue(backend.reasoning_status(result)["thinking_disabled_confirmed"])
                if mode == "responses":
                    self.assertEqual(path, "/proxy/v1beta/responses")
                    self.assertEqual(body["input"], messages)
                    self.assertEqual(body["reasoning"], {"effort": "none"})
                    self.assertEqual(body["max_output_tokens"], 99)
                elif mode == "completions":
                    self.assertEqual(path, "/proxy/v1beta/chat/completions")
                    self.assertEqual(body["messages"][0], messages[0])
                    parts = body["messages"][1]["content"]
                    self.assertEqual(parts[0], {"type": "text", "text": "hello"})
                    self.assertEqual(parts[1], messages[1]["content"][1])
                    self.assertEqual(parts[2]["image_url"]["url"], messages[1]["content"][2]["image_url"])
                    self.assertEqual(body["reasoning_effort"], "none")
                    self.assertEqual(body["max_completion_tokens"], 99)
                else:
                    self.assertEqual(path, "/proxy/v1beta/models/test-model:generateContent")
                    self.assertEqual(headers["x-goog-api-key"], "fake-key")
                    self.assertEqual(body["systemInstruction"]["parts"], [{"text": "system instructions"}])
                    parts = body["contents"][0]["parts"]
                    for part, mime in ((parts[1], "audio/wav"), (parts[2], "image/jpeg")):
                        blob = part["inlineData"]
                        # SDK versions use either proto field names or their JSON aliases.
                        self.assertEqual(blob.get("mimeType", blob.get("mime_type")), mime)
                        self.assertEqual(blob["data"], data)
                    self.assertEqual(body["generationConfig"]["maxOutputTokens"], 99)
                if mode != "gemini":
                    self.assertEqual(headers["authorization"], "Bearer fake-key")

    def test_gemini_versions_proxy_prefixes_and_millisecond_timeout(self):
        self.server.reply = reply("gemini")
        for suffix, expected in (("/proxy/v1beta/", "/proxy/v1beta"), ("/proxy/v1", "/proxy/v1"),
                                 ("/proxy", "/proxy/v1beta"), ("/v1alpha", "/v1alpha")):
            with self.subTest(suffix=suffix):
                self.call("gemini", suffix=suffix)
                self.assertEqual(self.server.requests[-1][0], expected + "/models/test-model:generateContent")
        options = backend.gemini_http_options(self.origin + "/proxy/v1beta", 2.5)
        self.assertEqual(options["timeout"], 2500)

    def test_truncated_and_blocked_results_are_incomplete(self):
        for mode, finish in (("responses", "incomplete"), ("completions", "length"),
                             ("completions", "content_filter"), ("gemini", "MAX_TOKENS"), ("gemini", "SAFETY")):
            with self.subTest(mode=mode, finish=finish):
                self.server.reply = reply(mode, finish=finish)
                result = self.call(mode)
                self.assertEqual(result.status, "incomplete")
                self.assertIsNotNone(api_esconv_eval.parse_annotation(
                    '{"primary_strategy":"Question","secondary_strategy":null,"tertiary_strategy":null}',
                    result.status,
                )["parse_error"])
        self.server.reply = {"promptFeedback": {"blockReason": "SAFETY"}}
        result = self.call("gemini")
        self.assertEqual((result.status, result.finish_reason, result.output_text), ("incomplete", "SAFETY", ""))

    def test_thoughts_never_enter_prediction_and_unknown_usage_is_not_zero(self):
        self.server.reply = reply("gemini")
        self.server.reply["candidates"][0]["content"]["parts"].insert(0, {"text": "hidden thought", "thought": True})
        self.server.reply["usageMetadata"]["thoughtsTokenCount"] = 3
        self.server.reply["usageMetadata"]["totalTokenCount"] = 18
        result = self.call("gemini")
        self.assertEqual(result.output_text, "answer")
        self.assertEqual(result.output_tokens, 8)
        self.assertTrue(result.reasoning_content_exposed)
        self.assertFalse(backend.reasoning_status(result)["thinking_disabled_confirmed"])
        for mode in backend.GENERATION_API_TYPES:
            self.server.reply = reply(mode)
            self.server.reply.pop("usageMetadata" if mode == "gemini" else "usage")
            with self.subTest(mode=mode):
                result = self.call(mode)
                self.assertEqual(backend.usage_values(result), (None, None, None, None))
                self.assertFalse(backend.reasoning_status(result)["thinking_disabled_confirmed"])
        self.server.reply = reply("completions")
        self.server.reply["choices"][0]["message"]["reasoning_content"] = "hidden thought"
        result = self.call("completions")
        self.assertEqual(result.output_text, "answer")
        self.assertFalse(backend.reasoning_status(result)["thinking_disabled_confirmed"])

    def test_sdk_retries_disabled_so_existing_runner_controls_retry_count(self):
        self.server.status_code = 500
        self.server.reply = {"error": {"code": 500, "message": "test failure", "status": "INTERNAL"}}
        for mode in backend.GENERATION_API_TYPES:
            with self.subTest(mode=mode):
                self.server.requests.clear()
                with self.assertRaises(Exception):
                    self.call(mode)
                self.assertEqual(len(self.server.requests), 1)

    def test_gemini_text_parts_preserve_raw_json_and_unspecified_block_is_not_a_block(self):
        self.server.reply = reply("gemini")
        self.server.reply["candidates"][0]["content"]["parts"] = [{"text": '{"value":"hel'}, {"text": 'lo"}'}]
        self.server.reply["promptFeedback"] = {"blockReason": "BLOCKED_REASON_UNSPECIFIED"}
        result = self.call("gemini")
        self.assertEqual(json.loads(result.output_text), {"value": "hello"})
        self.assertEqual(result.status, "completed")

    def test_gemini_model_specific_thinking_parameters(self):
        self.server.reply = reply("gemini")
        for model, expected in (("gemini-2.5-flash", {"thinkingBudget": 0, "includeThoughts": False}),
                                ("gemini-3-flash-preview", {"thinkingLevel": "MINIMAL", "includeThoughts": False}),
                                ("gemini-3-pro-preview", {"thinkingLevel": "LOW", "includeThoughts": False}),
                                ("custom-alias", None)):
            with self.subTest(model=model):
                self.call("gemini", model=model)
                body = self.server.requests[-1][2]
                actual = body["generationConfig"].get("thinkingConfig")
                names = lambda obj: {key.replace("_", "").lower(): value for key, value in obj.items()}
                self.assertEqual(names(actual) if actual else None, names(expected) if expected else None)

    def test_both_runners_use_env_selection_and_checkpoint_new_backends(self):
        text = '{"primary_strategy":"Question","secondary_strategy":null,"tertiary_strategy":null}'
        row = {"id": "example", "dataset": "esconv", "dialogue_history": [], "current_utterance": "current",
               "reference_response": "reference", "emotion": "sadness", "strategy": ["Question"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.yaml"
            config.write_text("{}", encoding="utf-8")
            for runner in (api_responses_eval, api_esconv_eval):
                for mode in ("completions", "gemini"):
                    with self.subTest(runner=runner.__name__, mode=mode):
                        self.server.reply = reply(mode, text)
                        db_path = root / f"{runner.__name__}_{mode}.sqlite3"
                        args = argparse.Namespace(
                            api_type=None, base_url=self.origin + "/proxy/v1beta", api_key="fake-key", model="test-model",
                            temperature=0, top_p=1, rpm=600000, concurrency=1, max_output_tokens=99,
                            retries=0, limit=1, timeout=10, db=db_path, dataset=None, video_frames=None,
                            smoke=False, text_only=False, no_audio=False, strategy_max_tokens=24,
                            prompt=api_esconv_eval.DEFAULT_PROMPT, input=root / "unused.jsonl",
                        )
                        with patch.dict("os.environ", {"API_TYPE": mode}), patch.object(runner, "load_dotenv"), \
                             patch.object(runner, "CONFIG_PATH", config), patch.object(runner, "load_inputs", return_value=[row]), \
                             contextlib.redirect_stdout(io.StringIO()):
                            asyncio.run(runner.generate(args))
                        table = "responses" if runner is api_responses_eval else "annotations"
                        with contextlib.closing(sqlite3.connect(db_path)) as db:
                            record = json.loads(db.execute(f"SELECT result_json FROM {table}").fetchone()[0])
                        self.assertEqual(record["status"], "success", record.get("error"))
                        self.assertEqual(record["api_type"], mode)
                        self.assertEqual(record["response_status"], "completed")
                        self.assertEqual(record["prediction"], text)
                        if runner is api_esconv_eval:
                            self.assertIsNone(record["parse_error"])


class ConfigurationTests(unittest.TestCase):
    def test_default_alias_validation_and_required_custom_base_url(self):
        self.assertEqual(backend.api_type_value(None), "responses")
        self.assertEqual(backend.api_type_value("response"), "responses")
        with self.assertRaises(ValueError):
            backend.api_type_value("typo")
        for url in (None, "not-a-url", "https://example.invalid/v1?key=secret"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                backend.validate_connection(url, "fake-key", "test-model")
        backend.validate_connection("https://example.invalid/custom/path", "fake-key", "test-model")


if __name__ == "__main__":
    unittest.main()
