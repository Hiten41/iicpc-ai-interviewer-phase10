"""Shared Phase 10 launch configuration. Importing this module changes no settings."""

from pathlib import Path

from .setup_models import ENCODERS, GGUF, METADATA_HASHES, checksum

WEIGHT = "unplanned-4b"
POLICY = dict(
    INTERVIEW_SYSTEM_PHASE="10",
    INTERVIEW_GRADER="phase10",
    INTERVIEW_EVIDENCE_ARM="F",
    INTERVIEW_LIVE_POLICY="0.99",
    INTERVIEW_JUDGE_MODE="fast",
    INTERVIEW_WEIGHT=WEIGHT,
    INTERVIEW_STUDY_MODE="trace",
    INTERVIEW_CONTEXT="2048",
    INTERVIEW_PHASE9_ARM="P5",
    INTERVIEW_9B_POLICY="strict",
    CUDA_VISIBLE_DEVICES="0",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_OFFLINE="1",
    OPENBLAS_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)


def model_manifest():
    for name in ("dense", "nli"):
        for filename in ("config.json", "tokenizer.json"):
            yield name + "/" + filename, METADATA_HASHES[name, filename]
        yield name + "/model_quantized.onnx", ENCODERS[name][2]
    yield WEIGHT + "/" + GGUF[WEIGHT][2], GGUF[WEIGHT][3]


def verify_models(models, encoders_only=False):
    hashes = {name: sha for name, sha in model_manifest()
              if not encoders_only or not name.startswith(WEIGHT + "/")}
    for relative, expected in hashes.items():
        path = Path(models) / relative
        if not path.is_file() or checksum(path) != expected:
            raise ValueError(f"Missing model or checksum mismatch for {path}")
    return hashes


def runtime_env(models, server, device, kit, encoders_only=False):
    if device not in ("cpu", "t4"):
        raise ValueError("Expected cpu or t4")
    if encoders_only and device != "cpu":
        raise ValueError("The encoder-only fallback requires CPU mode")
    if not encoders_only and not Path(server).is_file():
        raise FileNotFoundError(server)
    return dict(
        POLICY,
        INTERVIEW_DEVICE=device,
        INTERVIEW_MODELS=str(Path(models).resolve()),
        INTERVIEW_SERVER="" if encoders_only else str(Path(server).resolve()),
        STARTER_KIT_DIR=str(Path(kit).resolve()),
    )
