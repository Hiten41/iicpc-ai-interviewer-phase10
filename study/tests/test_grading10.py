"""Policy tests use exposed observations only. No network, GPU or uploaded repository."""

import os

import shutil

import sys

import tempfile

import unittest

from pathlib import Path

from unittest.mock import patch

STUDY = Path(__file__).resolve().parents[1]

sys.path[:0] = [str(STUDY.parent), str(STUDY), str(STUDY / "fixtures")]

from benchmarks.fixtures import fixture

from engine.assessment import LABEL

from engine.contracts10 import check_contract

from engine.phase10 import replay

from interviewer import InterviewSystem

SRC = "def bracket(x):\n    if x < 3:\n        return 0\n    return 1\n"

Q = "What does bracket return for 2 and 3?"

UID = "limits.py:bracket@1"

def audit(answer, question=Q, source=SRC):
    item = {"uid": UID, "kind": "root", "ref": {"quote": source, "start_line": 1}}
    return {
        "answer": answer,
        "question": question,
        "selection": {"ranges": [item], "ambiguous": False, "skipped": []},
        "decision": {"label": "unsupported"},
    }

class ScalarContract(unittest.TestCase):
    def test_boundary_cases_and_order(self):
        for answer, expected in [
            ("2 gives 0 and 3 gives 1.", "correct"),
            ("one for three and zero for two.", "correct"),
            ("0, 1 respectively.", "correct"),
            ("2 gives 0 and 3 gives 0.", "incorrect"),
            ("2 gives 0.", "partially_correct"),
            ("1 for 2.", "incorrect"),
        ]:
            with self.subTest(answer=answer):
                result = replay(audit(answer))
                self.assertEqual(result["label"], expected)
                self.assertEqual(result["contract"]["expected"], [0, 1])
                self.assertEqual(result["policies"]["phase9c"], "unsupported")

    def test_condition_truth_and_strict_types(self):
        src = "def bracket(x):\n    return 0 <= x < 3\n"
        row = audit("True, False respectively.", source=src)
        self.assertEqual(replay(row)["label"], "correct")
        row["answer"] = "1, 0 respectively."
        self.assertEqual(replay(row)["label"], "incorrect")

    def test_no_inferred_order_duplicates_or_invented_tail(self):
        for answer in (
            "0 and 1",
            "0 for 2 and 0 for 2.",
            "2 gives 0 and 3 gives 1 and stores them.",
            "0 for 4",
            "I would return 0 for 2.",
        ):
            with self.subTest(answer=answer):
                self.assertIsNone(check_contract(audit(answer)))

    def test_skip_incomplete_excerpt_even_if_valid_python(self):
        short = "def bracket(x):\n    if x < 3:\n        return 0"
        row = audit("None.", "What does bracket(3) return?", short)
        row["selection"]["skipped"] = [[UID, "partial source window"]]
        self.assertIsNone(check_contract(row))
        self.assertEqual(replay(row)["label"], "unsupported")

    def test_ambiguity_and_non_root_ranges_do_not_authorize_proof(self):
        for attribute in ("ambiguous", "alternative", "mismatch"):
            row = audit("0, 1 respectively.")
            if attribute == "ambiguous":
                row["selection"]["ambiguous"] = True
            else:
                ref = row["selection"]["ranges"][0]
                ref.update(
                    {"kind": "alternative"}
                    if attribute == "alternative"
                    else {"uid": "limits.py:other@1"}
                )
            self.assertIsNone(check_contract(row))

    def test_refuse_dynamic_or_unsupported_source(self):
        for source in (
            "@wrap\n" + SRC,
            "def bracket(x): return helper(x)",
            "def bracket(x): return x // 2",
            "def bracket(x, y): return x",
            "def bracket(x): yield x",
            "def bracket(x): return (x := 3)",
            "def bracket(x): return x < None",
            "def bracket(x): return (",
        ):
            with self.subTest(source=source):
                self.assertIsNone(
                    check_contract(audit("0, 1 respectively.", source=source))
                )

    def test_conflicts_and_nontechnical_decisions_survive(self):
        for attr in ("conflict", "effect", "errors", "risks"):
            row = audit("0, 1 respectively.")
            row[attr] = True
            self.assertEqual(replay(row)["label"], "unsupported")
        for label in ("irrelevant", "hypothetical", "unverifiable_contribution"):
            row = audit("0, 1 respectively.")
            row["decision"]["label"] = label
            self.assertEqual(replay(row)["label"], label)

@unittest.skipUnless(
    shutil.which("git"), "git required to construct a temporary fixture"
)
class PublicCpu(unittest.TestCase):
    def test_cpu_endpoint_evidence_and_labels(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("INTERVIEW_")}
        env.update(
            INTERVIEW_GRADER="phase10",
            INTERVIEW_SYSTEM_PHASE="10",
            INTERVIEW_DEVICE="cpu",
            INTERVIEW_EVIDENCE_ARM="F",
            INTERVIEW_STUDY_MODE="trace",
            INTERVIEW_LIVE_POLICY="0.99",
            INTERVIEW_PHASE9_ARM="P5",
            INTERVIEW_9B_POLICY="strict",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        with (
            patch.dict(os.environ, env, clear=True),
            tempfile.TemporaryDirectory() as tmp,
        ):
            init = fixture(
                Path(tmp), {"id": "brackets", "files": {"limits.py": SRC}, "claims": []}
            )
            init.update(mode="copilot", build_results=[])
            system = InterviewSystem()
            system.start(**init)
            self.assertFalse(system.study.reader)
            for answer, expected in [
                ("2 gives 0 and 3 gives 1.", "correct"),
                ("one for three and zero for two.", "correct"),
                ("2 gives 0 and 3 gives 0.", "incorrect"),
                ("2 gives 0.", "partially_correct"),
            ]:
                system.asked(Q)
                reply = system.record(answer)
                self.assertEqual(LABEL[system.turns[-1]["status"]], expected)
                self.assertEqual(
                    system.study.last_hybrid["grade10"]["reason"],
                    "closed source contract",
                )
                self.assertTrue(
                    {"answer", "code"} <= {e["type"] for e in reply["evidence"]}
                )
                self.assertTrue(
                    all(system.ledger.permits(e) for e in reply["evidence"])
                )

if __name__ == "__main__":
    unittest.main()
