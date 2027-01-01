"""Run the unchanged harness and retain its raw results outside the submission."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from scripts.release_config import POLICY, runtime_env, verify_models


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def digest(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stats(xs):
    xs = sorted(xs)
    return dict(
        n=len(xs), p50=statistics.median(xs), p95=xs[math.ceil(0.95 * len(xs)) - 1], maximum=max(xs)
    )


def monitor_gpu(done, samples):
    """Sample whole-device memory on the same GPU that resident.server selects."""
    while not done.is_set():
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,memory.used",
                 "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            )
            name, total, used = output.strip().split(",")
            samples.append((name.strip(), int(total), int(used)))
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        done.wait(0.25)


def stop_tree(root, proc):
    """Outer watchdog for a hung subprocess. The harness enforces each method limit."""
    try:
        children = root.children(recursive=True)
    except psutil.Error:
        children = []
    proc.kill()
    for child in reversed(children):
        try:
            child.kill()
        except psutil.Error:
            pass
    proc.wait(timeout=15)
    psutil.wait_procs(children, timeout=10)


def execute(kit, args, folder, settings):
    log = folder.parent / (folder.name + ".log")
    model = folder.with_suffix(".model.json")
    encoders = folder.with_suffix(".encoders.jsonl")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("HARNESS_", "INTERVIEW_"))}
    env.update(settings, PYTHONUTF8="1", PYTHONHASHSEED="0",
               INTERVIEW_PROFILE_FILE=str(model), INTERVIEW_ENCODER_PROFILE_FILE=str(encoders))
    start = time.perf_counter()
    timeout = 720 if args[0] == "rank" else 3600
    samples = []
    done = threading.Event()
    gpu = threading.Thread(target=monitor_gpu, args=(done, samples), daemon=True)
    with log.open("w", encoding="utf8") as f:
        proc = subprocess.Popen(
            [sys.executable, "-m", "harness", *args, "--out", str(folder)],
            cwd=kit,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        ps = psutil.Process(proc.pid)
        peak = 0
        if settings["INTERVIEW_DEVICE"] == "t4":
            gpu.start()
        while proc.poll() is None:
            if time.perf_counter() - start > timeout:
                done.set()
                stop_tree(ps, proc)
                write(folder.with_suffix(".failure.json"), dict(error="watchdog", seconds=timeout))
                raise TimeoutError(f"Harness process exceeded {timeout}s in {folder}")
            try:
                peak = max(
                    peak,
                    sum(
                        p.memory_info().rss
                        for p in [ps] + ps.children(recursive=True)
                        if p.is_running()
                    ),
                )
            except psutil.Error:
                pass
            time.sleep(0.04)
    elapsed = time.perf_counter() - start
    done.set()
    if gpu.ident is not None:
        gpu.join()
    if proc.returncode:
        failure = folder / "validation.json"
        write(folder.with_suffix(".failure.json"), dict(
            exit_code=proc.returncode, process_seconds=elapsed,
            validation=read(failure) if failure.exists() else None,
            resident=read(model) if model.exists() else None,
            gpu_peak_used_mib=max((s[2] for s in samples), default=None),
        ))
        print(log.read_text(encoding="utf8", errors="replace")[-1800:], flush=True)
        raise RuntimeError(f"Harness exited {proc.returncode} in {folder}")
    return dict(
        process_seconds=elapsed,
        peak_process_tree_rss_bytes=peak,
        resident=read(model) if model.is_file() else None,
        encoders=[json.loads(line) for line in encoders.read_text(encoding="utf8").splitlines()]
        if encoders.exists() else [],
        gpu_name=samples[0][0] if samples else None,
        gpu_total_mib=samples[0][1] if samples else None,
        gpu_samples=len(samples),
        gpu_peak_used_mib=max((s[2] for s in samples), default=None),
    )


def main(kit, raw, repeat, summary=None, *, models=None, server=None, device=None,
         encoders_only=False):
    if repeat < 1:
        raise ValueError("Expected at least one repetition")
    if raw.is_dir() and any(raw.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    models = models or Path(os.environ["INTERVIEW_MODELS"])
    server = None if encoders_only else server or Path(os.environ["INTERVIEW_SERVER"])
    device = device or os.getenv("INTERVIEW_DEVICE", "cpu")
    settings = runtime_env(models, server, device, kit, encoders_only)
    model_files = verify_models(models, encoders_only)
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    metrics = {}
    rankdirs = []
    cls = str(ROOT / "interviewer.py") + ":InterviewSystem"
    for run in range(repeat):
        for cand in sorted((kit / "candidates").iterdir()):
            if not cand.is_dir():
                continue
            for mode in ("copilot", "ai_only"):
                dest = raw / f"{cand.name}-{mode}-{run}"
                script = raw / (cand.name + "-" + mode + "-script.json")
                manifest = read(cand / "candidate.json")
                repo = manifest["repos"][0]["name"]
                replies = [
                    "I need to see the relevant implementation.",
                    "I do not recall that detail.",
                    "I would inspect a boundary case and compare the observed output.",
                    "I cannot tell from the information provided.",
                ] * 2
                turns = [dict(question=None, answer=a) for a in replies]
                if mode == "copilot":
                    turns = turns[:5]
                    turns[1]["question"] = f"Which failure can a test expose in {repo}?"
                    turns[1]["answer"] = (
                        "I would test malformed input and check that the original state is preserved."
                    )
                write(script, {"turns": turns, "notes_after_each_turn": True})
                args = [
                    "run",
                    "--class",
                    cls,
                    "--candidate",
                    str(cand),
                    "--mode",
                    mode,
                    "--script",
                    str(script),
                ]
                if mode == "copilot":
                    args += ["--job-description", str(kit / "ranking/job_description.md")]
                profile = execute(kit, args, dest, settings)
                tx = read(dest / "transcript.json")
                valid = read(dest / "validation.json")
                lat = read(dest / "latency.json")
                calls = tx["calls"]
                replies = [(x["method"], x["result"]) for x in calls]
                row = dict(
                    candidate=cand.name,
                    mode=mode,
                    repetition=run,
                    **profile,
                    output_sha256=digest(replies),
                    validation=valid,
                    latency=lat,
                    call_seconds=[dict(method=x["method"], seconds=x["seconds"]) for x in calls],
                    project_count=len(read(dest / "brief.json")["projects"]),
                    turn_count=sum(x["method"] == "asked" for x in calls),
                )
                rows.append(row)
                for x in calls:
                    metrics.setdefault(x["method"], []).append(x["seconds"])
                if mode == "copilot" and run == 0:
                    rankdirs.append(str(dest))
                print(cand.name, mode, run, row["turn_count"], len(valid["problems"]), flush=True)
    ranks = []
    rank_profiles = []
    for i in range(2):
        dest = raw / f"ranking-{i}"
        profile = execute(
            kit,
            ["rank", "--class", cls, "--runs", *(rankdirs if i == 0 else reversed(rankdirs))],
            dest, settings,
        )
        ranks.append(read(dest / "ranking.json"))
        rank_call = read(dest / "transcript.json")["calls"][0]
        metrics.setdefault("rank", []).append(rank_call["seconds"])
        rank_profiles.append(dict(**profile, seconds=rank_call["seconds"],
                                  validation=read(dest / "validation.json"),
                                  output_sha256=digest(ranks[-1])))
    same = all(
        len({r["output_sha256"] for r in rows if (r["candidate"], r["mode"]) == k}) == 1
        for k in {(r["candidate"], r["mode"]) for r in rows}
    )
    memory = [r["gpu_peak_used_mib"] for r in rows + rank_profiles if r["gpu_samples"]]
    offloaded = all(
        row["gpu_samples"] > 0 and row["resident"] and row["resident"]["device"] == "t4"
        and "T4" in (row["gpu_name"] or "")
        and any(int(n) > 0 for n, total in row["resident"]["offload"])
        for row in rows
    )
    valid = all(r["validation"]["exit_code"] == 0 and not r["validation"]["problems"]
                for r in rows + rank_profiles)
    on_time = all(not r["latency"]["violations"] for r in rows)
    result = dict(
        platform=platform.platform(),
        python=sys.version,
        git=subprocess.check_output(["git", "--version"], text=True).strip(),
        processor=platform.processor(),
        ram_bytes=psutil.virtual_memory().total,
        models=model_files,
        encoders_only=encoders_only,
        policy=POLICY,
        device_requested=device,
        gpu_vram_bytes=max(memory) * 1024**2 if memory else None,
        gpu_measurement="sampled device-wide memory.used on GPU 0 in MiB, 250 ms between polls",
        target_t4="executed" if offloaded else "unverified" if device == "t4" else "pending",
        peak_memory_sampling_ms=40,
        validation_passed=valid,
        deadlines_passed=on_time,
        rows=rows,
        method_seconds={k: stats(v) for k, v in metrics.items()},
        all_repeated_identical=same if repeat > 1 else None,
        ranking_stable=ranks[0] == ranks[1],
        rank_profiles=rank_profiles,
        ranking=ranks[0],
    )
    write(summary or raw / "summary.json", result)
    if not (valid and on_time and same and result["ranking_stable"]):
        raise RuntimeError("Validation, latency or repeatability check failed. See summary.")
    if device == "t4" and not offloaded:
        raise RuntimeError("T4 offload and memory sampling could not be verified for every run")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--models", type=Path, default=os.getenv("INTERVIEW_MODELS"))
    p.add_argument("--server", type=Path, default=os.getenv("INTERVIEW_SERVER"))
    p.add_argument("--encoders-only", action="store_true",
                   help="CPU fallback without a GGUF server. Does not verify T4 inference.")
    p.add_argument("--device", choices=("cpu", "t4"), default=os.getenv("INTERVIEW_DEVICE", "cpu"))
    a = p.parse_args()
    if not (a.models and (a.server or a.encoders_only)):
        p.error("Supply --models and either --server or --encoders-only")
    if a.encoders_only and a.device != "cpu":
        p.error("--encoders-only requires --device cpu")
    main(a.kit.resolve(), a.raw.resolve(), a.repeat, models=a.models, server=a.server,
         device=a.device, encoders_only=a.encoders_only)
