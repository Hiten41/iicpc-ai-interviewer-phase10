"""Generate a clean Kaggle submission from a fixed allowlist of runtime files."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/submission.ipynb"
KIT = ROOT.parents[1] / "AI-interviewer-starter-kit.zip"
KIT_SHA = "cf4e20bbc3a808cb73950d107860712b80f5c8405b8f40cf3e350f4415142337"
FINAL = "from harness import run\nrun(InterviewSystem())"

INTRO = """# AI Interviewer
Use a fresh Kaggle Python kernel with one Tesla T4. Setup requires internet access for the
locked Python wheels, model files and CUDA server build. The interview uses local files and
a loopback inference server. The official starter kit and Python implementation are embedded.

Set the official HARNESS_CANDIDATE, HARNESS_MODE, HARNESS_SCRIPT, HARNESS_JOB_DESCRIPTION
and HARNESS_OUT variables as needed before running. For ranking, set HARNESS_RANK_RUNS
to the prior run directories separated by the platform path separator. With no judge inputs,
the notebook runs the starter kit demo script. Use a fresh output directory each time.

A preconfigured host can set IICPC_PREPARED=1, INTERVIEW_MODELS and INTERVIEW_SERVER
to local paths and IICPC_BACKEND to t4 or cpu. This skips all installs and downloads.
CPU mode is for portability checks only. For a CPU check with only the two encoders,
set IICPC_ENCODERS_ONLY=1 alongside IICPC_PREPARED=1 and IICPC_BACKEND=cpu."""
EXTRACT = '''import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path

work = Path(tempfile.mkdtemp(prefix="iicpc-"))
runtime, kit, deps = work / "runtime", work / "starter-kit", work / "deps"
payload = base64.b64decode("__PAYLOAD__", validate=True)
if hashlib.sha256(payload).hexdigest() != "__SHA__":
    raise ValueError("Submission payload failed verification")
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(work)
if hashlib.sha256((work / "starter.zip").read_bytes()).hexdigest() != "__KIT__":
    raise ValueError("Unexpected starter kit")
with zipfile.ZipFile(work / "starter.zip") as archive:
    archive.extractall(work)
del payload
sys.dont_write_bytecode = True
sys.path[:0] = [str(runtime), str(kit), str(deps)]
print("Verified runtime and official starter kit")'''
SETUP = '''def checked(*args):
    subprocess.run([str(arg) for arg in args], check=True)

device = os.getenv("IICPC_BACKEND", "t4")
encoders_only = os.getenv("IICPC_ENCODERS_ONLY") == "1"
if encoders_only and (device != "cpu" or os.getenv("IICPC_PREPARED") != "1"):
    raise ValueError("Encoder-only checks require a prepared CPU environment")
if device == "t4":
    checked("nvidia-smi", "-i", "0", "--query-gpu=name,memory.total", "--format=csv")
if os.getenv("IICPC_PREPARED") == "1":
    models = Path(os.environ["INTERVIEW_MODELS"]).resolve()
    server = None if encoders_only else Path(os.environ["INTERVIEW_SERVER"]).resolve()
else:
    if device != "t4":
        raise ValueError("CPU tests require prepared local models and a server executable")
    models, src, build = work / "models", work / "llama.cpp", work / "build"
    server = build / "bin/llama-server"
    checked(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--only-binary=:all:",
            "--target", deps, "-r", runtime / "requirements.lock")
    import concurrent.futures
    revision = "74e05131e98661d56b30a1a9a1165165a0c70230"
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        download = pool.submit(checked, sys.executable, runtime / "scripts/setup_models.py",
                               "--root", models, "nli", "dense", "unplanned-4b")
        checked("git", "init", src)
        checked("git", "-C", src, "fetch", "--depth", "1",
                "https://github.com/ggml-org/llama.cpp.git", revision)
        checked("git", "-C", src, "checkout", "FETCH_HEAD")
        if subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"],
                                   text=True).strip() != revision:
            raise ValueError("Unpinned llama.cpp checkout")
        checked("cmake", "-S", src, "-B", build, "-DGGML_CUDA=ON",
                "-DGGML_CUDA_FA_ALL_QUANTS=OFF", "-DGGML_CUDA_NO_VMM=ON",
                "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF",
                "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DCMAKE_BUILD_TYPE=Release")
        checked("cmake", "--build", build, "--config", "Release", "--target", "llama-server",
                "-j", "3")
        download.result()

from scripts.release_config import runtime_env, verify_models
hashes = verify_models(models, encoders_only)
os.environ.update(runtime_env(models, server, device, kit, encoders_only))
if encoders_only:
    print("CPU fallback check without a GGUF server")
print("Verified", len(hashes), "model files for", device)'''
READY = '''from interviewer import InterviewSystem

if not any(os.getenv(k) for k in ("HARNESS_CANDIDATE", "HARNESS_SCRIPT", "HARNESS_RANK_RUNS",
                                  "HARNESS_MODE", "HARNESS_JOB_DESCRIPTION")):
    os.environ["HARNESS_SCRIPT"] = str(kit / "examples/scripts/demo_script.json")
    print("Running the official example script")'''


def sources(root=ROOT):
    files = [root / name for name in (
        "interviewer.py", "requirements.lock", "scripts/__init__.py",
        "scripts/setup_models.py", "scripts/release_config.py",
    )]
    files.extend((root / "engine").rglob("*.py"))
    return {"runtime/" + p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(files)}


def package(kit_bytes, root=ROOT):
    if hashlib.sha256(kit_bytes).hexdigest() != KIT_SHA:
        raise ValueError("Expected the unmodified official starter kit ZIP")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name, data in sorted(dict(sources(root), **{"starter.zip": kit_bytes}).items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return payload.getvalue()


def notebook(payload):
    extract = EXTRACT.replace("__PAYLOAD__", base64.b64encode(payload).decode("ascii"))
    extract = extract.replace("__SHA__", hashlib.sha256(payload).hexdigest())
    extract = extract.replace("__KIT__", KIT_SHA)
    cells = []
    for key, text in (("intro", INTRO), ("unpack", extract), ("setup", SETUP),
                      ("prepare", READY), ("run", FINAL)):
        cell = dict(id=key, metadata={}, source=text.splitlines(keepends=True))
        if key == "intro":
            cell.update(cell_type="markdown")
        else:
            compile(text, key, "exec")
            cell.update(cell_type="code", execution_count=None, outputs=[])
        cells.append(cell)
    return dict(
        nbformat=4, nbformat_minor=5, cells=cells,
        metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                      accelerator="GPU"),
    )


def embedded(doc):
    prefix = 'payload = base64.b64decode("'
    line, = (s for s in doc["cells"][1]["source"] if s.startswith(prefix))
    return base64.b64decode(line[len(prefix):].split('"', 1)[0], validate=True)


def build(kit=KIT, out=NOTEBOOK):
    if kit == KIT and not kit.exists() and out.exists():
        # Allows rebuilding from a source bundle with the self-contained notebook.
        with zipfile.ZipFile(io.BytesIO(embedded(json.loads(out.read_bytes())))) as archive:
            kit_bytes = archive.read("starter.zip")
    else:
        kit_bytes = kit.read_bytes()
    payload = package(kit_bytes)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(notebook(payload), indent=1) + "\n").encode())
    print(out.name, out.stat().st_size, "bytes, SHA-256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=KIT)
    parser.add_argument("--out", type=Path, default=NOTEBOOK)
    args = parser.parse_args()
    build(args.kit, args.out)
