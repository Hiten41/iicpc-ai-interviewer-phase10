"""Check the embedded release against the checkout, optionally execute in a fresh process."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from . import build_submission as release
else:
    import build_submission as release


def check(path=release.NOTEBOOK):
    doc = json.loads(path.read_bytes())
    payload = release.embedded(doc)
    if doc != release.notebook(payload):
        raise ValueError("Notebook cells differ from the submission builder")
    expected = release.sources()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if sorted(archive.namelist()) != sorted([*expected, "starter.zip"]):
            raise ValueError("Missing, duplicate or unexpected embedded files")
        if hashlib.sha256(archive.read("starter.zip")).hexdigest() != release.KIT_SHA:
            raise ValueError("Modified starter kit")
        for name, data in expected.items():
            if archive.read(name) != data:
                raise ValueError(f"Stale embedded source file {name}")
            if name.endswith(".py"):
                compile(data, name, "exec")
    print("Verified", len(expected), "runtime files, starter kit and exact final cell", flush=True)
    return doc


def execute(doc, args):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("INTERVIEW_", "HARNESS_", "IICPC_"))}
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    env.update(IICPC_PREPARED="1", IICPC_BACKEND=args.device, HARNESS_OUT=str(out),
               INTERVIEW_MODELS=str(args.models.resolve()))
    if args.encoders_only:
        env["IICPC_ENCODERS_ONLY"] = "1"
    else:
        env["INTERVIEW_SERVER"] = str(args.server.resolve())
    if args.rank_runs:
        env["HARNESS_RANK_RUNS"] = os.pathsep.join(str(p.resolve()) for p in args.rank_runs)
    else:
        env["HARNESS_MODE"] = args.mode
        for key, path in (("HARNESS_CANDIDATE", args.candidate), ("HARNESS_SCRIPT", args.script),
                          ("HARNESS_JOB_DESCRIPTION", args.job_description)):
            if path is not None:
                env[key] = str(path.resolve())
    with tempfile.TemporaryDirectory(prefix="check-") as tmp:
        env.update(TMPDIR=tmp, TEMP=tmp, TMP=tmp)
        runner = Path(tmp) / "replay.py"
        # Replay the already verified cells in order, with no checkout on sys.path.
        cells = ["".join(cell["source"]) for cell in doc["cells"] if cell["cell_type"] == "code"]
        if not args.rank_runs and not args.script:
            demo = Path(tmp) / "demo.json"
            with zipfile.ZipFile(io.BytesIO(release.embedded(doc))) as archive:
                with zipfile.ZipFile(io.BytesIO(archive.read("starter.zip"))) as kit:
                    demo.write_bytes(kit.read("starter-kit/examples/scripts/demo_script.json"))
            env["HARNESS_SCRIPT"] = str(demo)
        runner.write_text("\n\n".join(cells), encoding="utf8")
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(runner)],
                       env=env, cwd=tmp, check=True)
    validation = json.loads((out / "validation.json").read_bytes())
    if validation["exit_code"] != 0 or validation["problems"]:
        raise RuntimeError(validation)
    if args.rank_runs:
        json.loads((out / "ranking.json").read_bytes())
    elif json.loads((out / "latency.json").read_bytes())["violations"]:
        raise RuntimeError("Interview exceeded harness deadline")
    print("Passed", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook", type=Path, default=release.NOTEBOOK)
    p.add_argument("--run", action="store_true")
    p.add_argument("--models", type=Path, default=os.getenv("INTERVIEW_MODELS"))
    p.add_argument("--server", type=Path, default=os.getenv("INTERVIEW_SERVER"))
    p.add_argument("--device", choices=["cpu", "t4"], default="cpu")
    p.add_argument("--encoders-only", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--mode", choices=["copilot", "ai_only"], default="copilot")
    p.add_argument("--script", type=Path)
    p.add_argument("--job-description", type=Path)
    p.add_argument("--rank-runs", type=Path, nargs="+")
    a = p.parse_args()
    doc = check(a.notebook)
    if a.run:
        if not (a.models and (a.server or a.encoders_only) and a.out):
            p.error("--run requires --models, --out and either --server or --encoders-only")
        if a.encoders_only and a.device != "cpu":
            p.error("--encoders-only requires --device cpu")
        execute(doc, a)
