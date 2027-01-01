"""Integration, model output, resource and offline regression checks."""

import json
import os
from pathlib import Path

import pytest

from benchmarks.fixtures import ROOT, cases, fixture
from engine.evidence import chunks_for
from engine.judge import assess
from engine.prepare import extract_projects
from interviewer import InterviewSystem


def test_repeat_links_and_titles():
    repo = dict(name="a", url="https://example.invalid/a")
    items = extract_projects(
        "PROJECTS\nAlpha\nhttps://example.invalid/a\n- One thing.\n\nAlpha\nhttps://example.invalid/a\n- Another.\n\nAlpha\n- Missing repository.",
        [repo],
    )
    assert len(items) == 2 and len(items[0]["claims"]) == 2
    assert items[1]["repo"] is None and items[0]["name"] != items[1]["name"]


def test_no_false_negative_on_third_party_quote(tmp_path):
    s = InterviewSystem()
    s.start(**fixture(tmp_path, cases()["repos"][0]))
    for topic in ("journal", "limits"):
        s.asked(f"What part did you personally implement in {topic}?")
        s.record("A colleague said I did not write any part of this project.")
    assert s.report()["verdict"] == "Inconclusive"


def test_actual_question_keeps_source_scope(tmp_path):
    s = InterviewSystem()
    s.start(**fixture(tmp_path, cases()["repos"][0]))
    s.asked("What does dequeue in queue_ops.py remove?")
    s.record("BATCH_SIZE is 16.")
    assert s.turns[0]["level"] is None


@pytest.mark.parametrize(
    "bad",
    [
        {"label": "supported", "source": 9, "valid_output": True},
        {"label": "supported", "source": 1, "valid_output": False},
        {"label": "contradicted", "source": 1, "valid_output": True},
    ],
)
def test_model_cannot_mint_references(tmp_path, monkeypatch, bad):
    monkeypatch.delenv("INTERVIEW_MODELS", raising=False)
    repo = fixture(tmp_path, cases()["repos"][0])
    s = InterviewSystem()
    s.start(**repo)
    monkeypatch.setenv("INTERVIEW_LLAMA", "local")
    monkeypatch.setenv("INTERVIEW_GGUF", "local")
    monkeypatch.setattr("interviewer.classify", lambda *a, **kw: bad)

    class Fake:
        def infer(self, inputs):
            return [{"entailment": 0.01} for _ in inputs]

    s.model = Fake()
    s.asked("How is BATCH_SIZE used in limits.py?")
    s.record("It calls a remote service.")
    assert s.turns[0]["level"] is None and s.report()["verdict"] == "Inconclusive"
    assert any(r["name"] == "Local model evidence nomination" for r in s.signals)


def test_failure_question_and_reset(tmp_path):
    params = fixture(tmp_path, cases()["repos"][0])
    params["build_results"][0].update(status="failure", run_exit_code=None)
    Path(params["build_results"][0]["build_log_path"]).write_text(
        "fatal error: dependency unavailable\n"
    )
    s = InterviewSystem()
    s.start(**params)
    card = next(c for c in s.cards if c["kind"] == "build")
    assert any(e["type"] == "build" for e in card["evidence"])
    assert s.report()["verdict"] == "Inconclusive"


def test_proposals_are_distinct_from_existing_implementation():
    source = chunks_for("journal", "save.py", "def save(path):\n    return open(path, 'w')\n")
    assert (
        assess("I would append to the file because it avoids overwriting changes.", source).label
        == "proposal"
    )


def test_official_api_if_available(tmp_path, monkeypatch):
    kit = Path(os.getenv("STARTER_KIT_DIR", str(ROOT.parent / "official/starter-kit"))).resolve()
    if not (kit / "harness/runner.py").is_file():
        pytest.skip("Official starter kit unavailable")
    monkeypatch.syspath_prepend(str(kit))
    from harness import run

    for mode in ("copilot", "ai_only"):
        result = run(
            InterviewSystem(),
            candidate=str(kit / "candidates/candidate_06"),
            script=str(kit / "examples/scripts/demo_script.json"),
            out_dir=str(tmp_path / mode),
            mode=mode,
        )
        assert result.exit_code == 0
        brief = json.loads((tmp_path / mode / "brief.json").read_text(encoding="utf8"))
        assert {p["build_status"] for p in brief["projects"]} == {"success", "failure"}
        latency = json.loads((tmp_path / mode / "latency.json").read_text(encoding="utf8"))
        assert not latency["violations"]
