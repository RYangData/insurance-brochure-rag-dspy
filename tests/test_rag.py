"""Offline tests: no model, embedding or Qdrant calls."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag import SimplifiedBaleen, deduplicate, load_bootstrapped_demos  # noqa: E402

DEMOS = os.path.join(os.path.dirname(__file__), "..", "dspy_program", "bootstrapped_demos.json")


def test_deduplicate_keeps_order():
    assert deduplicate(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_bootstrapped_demos_attach_to_every_predictor():
    program = SimplifiedBaleen(retrieve=lambda q: [])
    attached = load_bootstrapped_demos(program, DEMOS)
    saved = json.load(open(DEMOS))
    assert attached == sum(len(v["demos"]) for v in saved.values() if "demos" in v)
    for hop in program.generate_query:
        assert hop.predict.demos, "each query generator should get demos"
        # BootstrapFewShot saves bootstrapped traces (with reasoning) plus plain labelled question/answer pairs.
        traced = [d for d in hop.predict.demos if "query" in d]
        assert traced and all("reasoning" in d and "rationale" not in d for d in traced)
    assert len(program.generate_answer.demos) == len(saved["generate_answer"]["demos"])
