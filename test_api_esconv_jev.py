"""Check notebook parity, gold isolation, and decision distribution validity."""

import ast
import json
import sqlite3
import unittest

import api_esconv_jev as evaluator


class DecisionPayloadTests(unittest.TestCase):
    def test_payload_matches_notebook_with_only_state_transport_changed(self):
        notebook = json.loads((evaluator.ROOT / "vllm-jev.ipynb").read_text(encoding="utf-8"))
        source = next("".join(cell["source"]) for cell in notebook["cells"]
                      if "STRATEGY_INSTRUCTIONS =" in "".join(cell["source"]))
        # Execute only the two constant assignments and the pure payload builder.
        nodes = [node for node in ast.parse(source).body if
                 (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                  and target.id in ("STRATEGY_INSTRUCTIONS", "CRITERIA") for target in node.targets))
                 or (isinstance(node, ast.FunctionDef) and node.name == "make_request")]
        namespace = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "notebook-payload", "exec"), namespace)
        row = {"id": "not sent", "topic": "topic", "context": "中文",
               "dialogue_history": [{"role": "user", "content": "hi", "strategy": "HIDDEN"}],
               "current_utterance": "hello", "reference_response": "How are you?",
               "emotion": "sadness", "strategy": ["SECRET GOLD"]}
        actual, expected = evaluator.make_request(row, "DETAILED"), namespace["make_request"](row)
        self.assertEqual(actual["questions"], expected["questions"])
        self.assertEqual(list(actual["questions"]["strategy"]["criteria"]), list(namespace["CRITERIA"]))
        self.assertEqual(json.loads(actual["state"][0]), expected["state"])
        self.assertNotIn("SECRET GOLD", json.dumps(actual))
        self.assertNotIn("HIDDEN", json.dumps(actual))
        self.assertNotIn("not sent", json.dumps(actual))

        origin = evaluator.make_request(row)
        self.assertEqual(origin["state"], actual["state"])
        self.assertEqual(list(origin["questions"]["strategy"]["criteria"]), list(namespace["CRITERIA"]))
        self.assertEqual(origin["questions"]["strategy"]["instructions"],
                         "Select the primary support strategy used in reference_response.")
        self.assertEqual(origin["questions"]["strategy"]["criteria"]["Information"],
                         "Provide useful information to the help-seeker, for example with data, facts, opinions, resources, or by answering questions.")
        self.assertNotEqual(evaluator.request_hash(row, "model", "https://example.com", "ORIGIN"),
                            evaluator.request_hash(row, "model", "https://example.com", "DETAILED"))
        for mode in ("OTHER", None, 1):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                evaluator.make_request(row, mode)

    def test_distribution_validation_rejects_bad_probabilities_and_wrong_winner(self):
        probabilities = dict.fromkeys(evaluator.STRATEGIES, 0.0)
        probabilities["Question"] = 1.0
        answer = {"choice": "Question", "probabilities": probabilities}
        self.assertEqual(evaluator.validate_answer({"answers": {"strategy": answer}}), answer)
        invalid = [
            {"choice": "Question", "probabilities": {"Question": 1.0}},
            {"choice": "Others", "probabilities": probabilities},
            {"choice": "Question", "probabilities": {**probabilities, "Others": float("nan")}},
            {"choice": "Question", "probabilities": {**probabilities, "Others": 0.5}},
            {"choice": "Question", "probabilities": {**probabilities, "Question": True}},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluator.validate_answer({"answers": {"strategy": value}})

    def test_legacy_checkpoint_without_mode_still_uses_detailed_payload(self):
        row = {"id": "legacy", "dialogue_history": [], "current_utterance": "Hi",
               "reference_response": "How are you?", "emotion": "sadness", "strategy": ["Question"]}
        probabilities = dict.fromkeys(evaluator.STRATEGIES, 0.0)
        probabilities["Question"] = 1.0
        record = {
            "id": "legacy", "dataset": "esconv", "api_type": "jev", "status": "success",
            "model": "model", "base_url": "https://example.com",
            "gold": {"emotion": "sadness", "strategy": ["Question"]},
            "answers": {"strategy": {"choice": "Question", "probabilities": probabilities}},
            "request_sha256": evaluator.request_hash(row, "model", "https://example.com", "DETAILED"),
        }
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE annotations(dataset, sample_id, status, result_json)")
            db.execute("INSERT INTO annotations VALUES (?, ?, ?, ?)",
                       ("esconv", "legacy", "success", json.dumps(record)))
            self.assertEqual(evaluator.read_records(db, [row], prompt_mode="DETAILED")["legacy"], record)
            with self.assertRaisesRegex(ValueError, "prompt_mode changed"):
                evaluator.read_records(db, [row], prompt_mode="ORIGIN")


if __name__ == "__main__":
    unittest.main()
