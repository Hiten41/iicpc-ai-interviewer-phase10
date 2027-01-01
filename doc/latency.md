# Latency and memory on Kaggle T4

Six starter candidates each completed two co-pilot and two autonomous interviews. Both ranking orders passed. All 562 calls finished within the official budgets. No validation warnings were reported. The 12 repeated interviews matched after excluding timings. The ranking did not change with reversed inputs.

## Time by method

The harness measured elapsed time in seconds. The table excludes installing dependencies, fetching models and building the CUDA server. The [call log](calls.csv) lists each individual duration, including the 134 suggestions.

| Method | Calls | Median (s) | p95 (s) | Slowest (s) | Limit (s) |
|---|---:|---:|---:|---:|---:|
| start | 24 | 18.067344 | 21.940802 | 21.963972 | 600 |
| suggest | 134 | 0.000195 | 0.000358 | 0.001157 | 20 |
| asked | 126 | 0.000159 | 0.004992 | 0.006744 | 20 |
| record | 126 | 0.038386 | 6.704899 | 7.791062 | 20 |
| notes | 126 | 0.000166 | 0.000308 | 0.000376 | 20 |
| report | 24 | 0.000617 | 0.000775 | 0.000792 | 20 |
| rank | 2 | 0.148752 | 0.149708 | 0.149708 | 600 |

## Candidate timings

Preparation is the entire start call for each repetition. The suggestion columns combine both repetitions. Memory columns give the larger sampled peak of the two runs.

| Candidate | Mode | Start 1 (s) | Start 2 (s) | Suggestions | Mean (ms) | Max (ms) | RSS (MiB) | VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| candidate_01 | ai_only | 21.964 | 21.757 | 12 | 0.195 | 0.350 | 3290.59 | 3159 |
| candidate_01 | copilot | 21.712 | 21.928 | 10 | 0.307 | 1.122 | 3290.62 | 3159 |
| candidate_02 | ai_only | 19.479 | 19.581 | 10 | 0.174 | 0.323 | 3265.74 | 3083 |
| candidate_02 | copilot | 19.513 | 19.458 | 10 | 0.197 | 0.297 | 3267.52 | 3083 |
| candidate_03 | ai_only | 21.813 | 21.821 | 16 | 0.222 | 0.354 | 3285.60 | 3221 |
| candidate_03 | copilot | 21.834 | 21.941 | 10 | 0.237 | 0.407 | 3286.94 | 3223 |
| candidate_04 | ai_only | 15.581 | 15.727 | 16 | 0.257 | 0.540 | 3266.17 | 3161 |
| candidate_04 | copilot | 15.717 | 15.725 | 10 | 0.236 | 0.482 | 3265.41 | 3161 |
| candidate_05 | ai_only | 15.870 | 15.893 | 10 | 0.191 | 0.277 | 3256.35 | 3083 |
| candidate_05 | copilot | 16.117 | 16.002 | 10 | 0.315 | 1.157 | 3263.93 | 3083 |
| candidate_06 | ai_only | 16.677 | 16.461 | 10 | 0.184 | 0.292 | 3284.59 | 3083 |
| candidate_06 | copilot | 16.419 | 16.237 | 10 | 0.221 | 0.289 | 3284.97 | 3083 |

## Measurement conditions

The private validation job prepared the dependencies before running the notebook demo and the CLI matrix. It used Python 3.13.16 and two CPU ONNX encoders. Kaggle exposed two Tesla T4 devices. The launch configuration selected GPU 0 and the server reported 37 of 37 layers offloaded in each interview. The peak sampled device usage was 3,223 of 15,360 MiB. Process-tree RSS reached 3,290.62 MiB.

The monitoring intervals were about 40 ms for process memory and 250 ms for device memory. Summed RSS may include shared pages more than once. GPU measurements include other processes on the selected device. Either sampler can miss short peaks. The scripted answers exercise the interface and may cost less to evaluate than long technical answers.

The validation job also ran a separate three-turn demo with prepared resources. Reproduce the interview matrix with the [setup instructions](setup.md).

## Standalone notebook run

On 1 January 2027, [Kaggle version 1](https://www.kaggle.com/code/hitenarora/iicpc-ai-interviewer-phase-10-final?scriptVersionId=391393379) ran from a fresh T4 session with no external input dataset. The elapsed time was 1,456.0 seconds including package installation, model downloads, CUDA compilation and the official three-turn co-pilot demo. The harness exited with code 0. It reported no problems, warnings or latency violations. The 14 public method results matched the prepared T4 demo after excluding timings.

| Demo method | Calls | Slowest call (s) |
|---|---:|---:|
| start | 1 | 23.278435 |
| suggest | 3 | 0.000870 |
| asked | 3 | 0.000783 |
| record | 3 | 4.592676 |
| notes | 3 | 0.000276 |
| report | 1 | 0.001082 |

The [run receipt](cold-start.json) records the validation, method timings and checksums. The separate 24-interview matrix above measures the prepared system across all starter candidates. The default notebook demo does not measure grading accuracy.

| Artifact | SHA-256 |
|---|---|
| Tested notebook | `41a7b16cb1f27c8b38d677c18359faf206bb395a14b9a1d88cfc9be99106b30f` |
| Validation output archive | `810117df2b3aa77398be6dc3f03eb123728bdbf95530c791258f188c74031b29` |
