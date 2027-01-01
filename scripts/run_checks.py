"""Check the notebook, verify encoders and run the offline release suite."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.extract_kit import extract
from scripts.release_config import verify_models


def run(models):
    models = models.resolve()
    verify_models(models, encoders_only=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("INTERVIEW_", "HARNESS_", "IICPC_"))}
    with TemporaryDirectory(prefix="interviewer-tests-") as tmp:
        directory = Path(tmp) / "official"
        extract(directory)
        env.update(STARTER_KIT_DIR=str(directory / "starter-kit"),
                   INTERVIEW_MODELS=str(models), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "--tb=short"],
                       env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    run(parser.parse_args().models)
