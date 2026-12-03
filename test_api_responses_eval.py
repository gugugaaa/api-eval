import tempfile
import unittest
from pathlib import Path

import api_responses_eval as evaluator


class ResponsesEvalTests(unittest.TestCase):
    def test_load_inputs_uses_existing_evaluation_helpers(self):
        rows = evaluator.load_inputs(1, "avamerg")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "avamerg_test_00001")
        self.assertEqual(evaluator.scoring.rouge_l_f1("same words", "same words"), 1.0)

    def test_prompt_is_detailed_and_contains_plan(self):
        prompt = evaluator.build_prompt({
            "id": "x", "topic": "support", "context": "context",
            "dialogue_history": [{"role": "user", "content": "hello"}],
            "current_utterance": "I feel sad.",
        })
        self.assertIn("Strict Generation Order", prompt)
        self.assertIn("Allowed Primary Strategies", prompt)
        self.assertIn("<communicative_goal>", prompt)
        self.assertNotIn("Choose exactly one primary strategy from:", prompt)

    def test_parse_fields_and_response_body(self):
        text = """<speaker_state><emotion>sad</emotion>
<belief_or_interpretation>Things are hard</belief_or_interpretation>
<need_or_goal>Support</need_or_goal><uncertainty>Why is unclear</uncertainty></speaker_state>
<listener_plan><communicative_goal>Show understanding</communicative_goal>
<primary_strategy>Reflection of feelings</primary_strategy></listener_plan>
<response>That sounds painful.</response>"""
        parsed = evaluator.parse_prediction(text)
        self.assertTrue(parsed["format_complete"])
        self.assertEqual(parsed["emotion"], "sad")
        self.assertEqual(parsed["primary_strategy"], "Reflection of feelings")
        self.assertEqual(parsed["response"], "That sounds painful.")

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

    def test_sqlite_schema_keeps_token_usage_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = evaluator.open_db(Path(tmp) / "eval.sqlite3")
            columns = {row[1] for row in db.execute("PRAGMA table_info(responses)")}
            self.assertTrue({"status", "response_text", "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "thinking_disabled_confirmed", "raw_response_json"}.issubset(columns))
            db.close()

    def test_reasoning_disabled_only_confirmed_from_response(self):
        class Obj:
            def __init__(self, **values):
                self.__dict__.update(values)
        confirmed = evaluator.reasoning_status(Obj(usage=Obj(output_tokens_details=Obj(reasoning_tokens=0)), output=[]))
        unconfirmed = evaluator.reasoning_status(Obj(usage=Obj(output_tokens_details=Obj(reasoning_tokens=2)), output=[]))
        self.assertTrue(confirmed["thinking_disabled_confirmed"])
        self.assertFalse(unconfirmed["thinking_disabled_confirmed"])

    def test_video_frame_scale_filter_respects_legacy_pixel_budget(self):
        import subprocess
        video = next((evaluator.MEDIA_DIR / "test_video").glob("*.mp4"))
        frame = evaluator.image_frames(video, max_frames=1, max_pixels=50_176)[0]
        import base64
        import io
        from PIL import Image
        image = Image.open(io.BytesIO(base64.b64decode(frame.split(",", 1)[1])))
        self.assertLessEqual(image.width * image.height, 50_176)
        self.assertGreater(image.width, 0)


if __name__ == "__main__":
    unittest.main()
