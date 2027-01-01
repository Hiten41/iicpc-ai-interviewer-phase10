"""Fetch immutable local inference artifacts during setup only."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import time
from pathlib import Path

ENCODERS = {
    "nli": (
        "Xenova/nli-deberta-v3-xsmall",
        "2a4f614a701367a02d51389039afc998faeda637",
        "3fac2500c45c75af42c7711de0d1b93d59577456100208be0dc1f9e8811946b6",
    ),
    "dense": (
        "Xenova/all-MiniLM-L6-v2",
        "751bff37182d3f1213fa05d7196b954e230abad9",
        "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    ),
}
GGUF = {
    "1.5b-q4": (
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "91cad51170dc346986eccefdc2dd33a9da36ead9",
        "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    ),
    "1.5b-q5": (
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "91cad51170dc346986eccefdc2dd33a9da36ead9",
        "qwen2.5-1.5b-instruct-q5_k_m.gguf",
        "b46661073c18e5b56a41fa320975f866a00def1ff08feef4718e013258896f8c",
    ),
    "3b-q4": (
        "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "7dabda4d13d513e3e842b20f0d435c732f172cbe",
        "qwen2.5-3b-instruct-q4_k_m.gguf",
        "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
    ),
    "7b-q4": (
        "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "13fb94bfda8c8cf22497dc57b78f391a9acb426a",
        "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c",
    ),
}


METADATA_HASHES = {
    ("nli", "tokenizer.json"): "a86f883318afa11c8c10466f1bf4efaeb6ded28a52cbe57217a8fa0d0a2a87df",
    ("nli", "config.json"): "ec0bd14cc28640326474399cd61d38ccd52b64900228799d0f81debda8c4bc53",
    ("dense", "tokenizer.json"): "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    ("dense", "config.json"): "7135149f7cffa1a573466c6e4d8423ed73b62fd2332c575bf738a0d033f70df7",
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, dest, digest=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (not digest or checksum(dest) == digest):
        return
    partial = dest.with_suffix(dest.suffix + ".part")
    # A fresh redirect avoids expired signed CDN responses from intermediary caches.
    subprocess.run(
        [
            "curl",
            "-fLsS",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "1500",
            "-o",
            str(partial),
            url + "?download=true&t=" + str(int(time.time())),
        ],
        check=True,
    )
    if digest and checksum(partial) != digest:
        raise ValueError("Checksum mismatch for " + dest.name)
    os.replace(partial, dest)
    print("Ready", dest.name, dest.stat().st_size, flush=True)


def setup(root, names):
    files = []
    for name in names:
        if name in ENCODERS:
            repo, rev, digest = ENCODERS[name]
            for file in ("config.json", "tokenizer.json", "onnx/model_quantized.onnx"):
                files.append(
                    (
                        f"https://huggingface.co/{repo}/resolve/{rev}/{file}",
                        root / name / Path(file).name,
                        digest if file.endswith(".onnx") else METADATA_HASHES[name, file],
                    )
                )
        else:
            repo, rev, file, digest = GGUF[name]
            files.append(
                (f"https://huggingface.co/{repo}/resolve/{rev}/{file}", root / name / file, digest)
            )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda args: download(*args), files))


GGUF['unplanned-4b'] = ('unsloth/Qwen3-4B-Instruct-2507-GGUF', 'a06e946bb6b655725eafa393f4a9745d460374c9', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("models", nargs="+", choices=sorted(ENCODERS | GGUF))
    args = parser.parse_args()
    setup(args.root, args.models)
