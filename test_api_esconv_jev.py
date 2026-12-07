"""Check notebook parity, gold isolation, and decision distribution validity."""

import ast
import json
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
        actual, expected = evaluator.make_request(row), namespace["make_request"](row)
        self.assertEqual(actual["questions"], expected["questions"])
        self.assertEqual(list(actual["questions"]["strategy"]["criteria"]), list(namespace["CRITERIA"]))
        self.assertEqual(json.loads(actual["state"][0]), expected["state"])
        self.assertNotIn("SECRET GOLD", json.dumps(actual))
        self.assertNotIn("HIDDEN", json.dumps(actual))
        self.assertNotIn("not sent", json.dumps(actual))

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


if __name__ == "__main__":
    unittest.main()
