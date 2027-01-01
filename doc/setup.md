# Run the interviewer

## Kaggle

Import `notebooks/submission.ipynb` in a fresh Kaggle Python session. Select a Tesla T4 and enable Internet for setup. Run all cells in order. The notebook includes the official starter kit. It installs pinned wheels, fetches seven checksum-verified model files and builds the CUDA server. No API keys or external model endpoints are needed. After setup, inference uses local files and a loopback server. Only GPU 0 is selected.

With no judge inputs the final cell runs a three-turn starter demo. Check the harness exit code and `validation.json` in the printed run folder. Expect exit code 0 and no problems or warnings. Check `latency.json` for violations. Keep the two-line final cell unchanged.

For scripted interviews the harness accepts `HARNESS_CANDIDATE`, `HARNESS_MODE` (`copilot` or `ai_only`), `HARNESS_SCRIPT`, `HARNESS_JOB_DESCRIPTION` and `HARNESS_OUT`. Set the input paths before execution. Use a new output directory each time. Supply a script for unattended interviews with custom inputs. For a separate ranking run, set `HARNESS_RANK_RUNS` to completed interview folders for distinct candidates with a common job description. Separate paths with `:` on Linux or `;` on Windows.

## Build from source

Use Git and a clean Python 3.13 environment. Run the commands from the directory containing `interviewer.py`. The generated notebook embeds the organizers’ kit and is excluded from Git by default. If the notebook was included in your local copy, skip the build command.

```sh
python -B scripts/build_submission.py --kit /path/to/AI-interviewer-starter-kit.zip
python -B scripts/check_notebook.py
```

The builder requires the original ZIP with SHA-256 `cf4e20bbc3a808cb73950d107860712b80f5c8405b8f40cf3e350f4415142337`. The checker compares every embedded file with the checkout, verifies the kit, compiles the Python sources and checks the final cell. The required method names and request formats are defined in the kit’s `docs/REFERENCE.md`.

## Offline checks

Install dependencies and fetch the two encoders during setup. The download script needs curl. The release test runner verifies both encoders before using a temporary copy of the official kit. Use a fresh environment without pre-existing interview settings.

```sh
python -m pip install --only-binary=:all: --no-deps -r requirements-test.lock
python -m pip check
python scripts/setup_models.py --root local-models nli dense
python -B scripts/run_checks.py --models local-models
```

The contributor scenarios depend on the encoders. Running plain pytest without a model path changes the grade on those fixtures. The suite uses synthetic examples and the embedded starter kit. No research archives are needed.

Use the next commands for the prepared CPU notebook demo and the two-repeat matrix. The extraction directory must be new. These CPU checks omit the generative model. They test compatibility and reproducibility.

```sh
python -B scripts/extract_kit.py local-kit
python -B scripts/check_notebook.py --run --device cpu --encoders-only --models local-models --out runs/demo
python -B scripts/verify_harness.py --kit local-kit/starter-kit --raw runs/matrix --models local-models --device cpu --encoders-only --repeat 2
```

To reproduce the full T4 matrix, include `unplanned-4b` in the setup command and build the server with the notebook's pinned CUDA flags. Replace `--device cpu --encoders-only` with `--device t4 --server /path/to/llama-server`. Use a new output path. The summary includes validation, deadline checks, per-call timings, two ranking orders and output hashes. The prepared notebook can reuse local resources via `IICPC_PREPARED=1`, `INTERVIEW_MODELS`, `INTERVIEW_SERVER` and `IICPC_BACKEND=t4`.

## Dependencies and provenance

The starter kit and harness are supplied by IICPC. The setup script pins the artifacts for [MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9), [DeBERTa NLI](https://huggingface.co/Xenova/nli-deberta-v3-xsmall/tree/2a4f614a701367a02d51389039afc998faeda637) and [Unsloth's Qwen3 4B Instruct 2507 Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9). The server uses [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/74e05131e98661d56b30a1a9a1165165a0c70230). Python dependencies including Tree-sitter grammars and ONNX Runtime are pinned in [requirements.lock](../requirements.lock).
