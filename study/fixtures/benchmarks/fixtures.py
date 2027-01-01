import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cases():
    return json.loads((ROOT / "benchmarks/cases.json").read_text(encoding="utf8"))


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf8")


def fixture(root, spec, identity="Example A", extra=None):
    """Only constructed sources are committed; none are run."""
    name = spec["id"]
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_AUTHOR_DATE="2020-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2020-01-01T00:00:00Z",
    )

    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.hooksPath=" + os.devnull,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-C",
                str(path),
                *args,
            ],
            env=env,
            check=True,
            capture_output=True,
        )

    git("init", "-b", "main", "--template=")
    for f, body in {**spec["files"], **(extra or {})}.items():
        write(path / f, body)
    git("add", "--all")
    git("commit", "-m", "Add storage and processing components")
    url = "https://example.invalid/project/" + name
    text = root / "resume.txt"
    job = root / "job.md"
    log = root / "build.log"
    write(
        text,
        identity
        + "\n\nPROJECTS\n"
        + name
        + "\n"
        + url
        + "\n"
        + "\n".join("- " + s for s, _ in spec["claims"][:3])
        + "\n\nEDUCATION\nUniversity "
        + identity,
    )
    write(
        job,
        "## Requirements\nMust have:\n- Implement and test the storage and processing operations.\n- Explain how invalid input is handled.\n",
    )
    write(log, "Compilation completed\n")
    return dict(
        resume={"text_path": str(text), "pdf_path": str(root / "unused.pdf")},
        repos=[dict(name=name, path=str(path), url=url)],
        job_description={"path": str(job)},
        build_results=[
            dict(
                repo=name,
                status="success",
                build_log_path=str(log),
                run_output_path=None,
                run_exit_code=None,
            )
        ],
        mode="ai_only",
    )
