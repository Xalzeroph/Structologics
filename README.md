# Structologics

Autonomous mathematical structure learning with formal feedback and GPU-native recursive computation. See [DESIGN.md](DESIGN.md) for the formal objective, environment semantics, architecture, search, training and evaluation contract.

## Research status

The implementation is a research prototype: Lean whole-proof-state search, a recursive candidate-conditioned neural policy, rule-generated constructive logic and arithmetic tasks, expert iteration, incremental verified lemma environments, SQLite FTS5 premise retrieval, concurrent Lean workers, and independent evaluation. A proof is accepted only after a clean Lean replay and an axiom audit for admissions. Generated witnesses are permitted only in the bootstrap training phase. The model is randomly initialized.

The model currently observes **ordered printed proof-state declarations and goals**, not lossless typed Lean Expr graphs. Reusable closed lemmas are implemented; autonomous synthesis of generalized definitions and theory interpretations, certified countermodels, open-ended theory induction and independent-subgoal AND decomposition remain research milestones. Public benchmarks are evaluation-only; full benchmark execution requires the matching Mathlib project and a richer tactic/premise space. No general mathematical intelligence or benchmark superiority is claimed.

## Installation (Windows)

Use a Python 3.12 virtual environment and install Lean's elan launcher from upstream. Keep downloads off the system disk when space is limited. Install the appropriate official CUDA PyTorch wheel for the driver, then install the project. Example from PowerShell, with the current directory at the repository root:

```powershell
py -3.12 -m venv .venv
New-Item -ItemType Directory -Force .cache/tmp | Out-Null
$env:TEMP = (Resolve-Path .cache/tmp).Path
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$PWD/.cache/pip"
$env:ELAN_HOME = "$PWD/.cache/elan"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\structologics.exe --help
```

The CLI selects its project-local cache and Lean toolchain, and LeanInteract manages the REPL. CUDA is explicit; use --device cpu only for CPU diagnostics. On Linux use the corresponding virtual-environment executable and install the supported CUDA wheel. Do not use Docker.

## Official CLI

```powershell
.\.venv\Scripts\structologics.exe smoke --component network --device cuda
.\.venv\Scripts\structologics.exe smoke --component lean
.\.venv\Scripts\structologics.exe smoke --device cuda
.\.venv\Scripts\structologics.exe train --device cuda --family mixed --output runs/train
.\.venv\Scripts\structologics.exe eval --checkpoint runs/train/model.pt --library runs/train/library.jsonl --family mixed --depth 3 --output runs/eval-library
.\.venv\Scripts\structologics.exe eval --checkpoint runs/train/model.pt --library runs/train/library.jsonl --no-library --family mixed --depth 3 --output runs/eval-no-library
.\.venv\Scripts\structologics.exe eval --policy uniform --library runs/train/library.jsonl --no-library --family mixed --depth 3 --output runs/eval-uniform
```

The uniform baseline uses a deterministic equal-priority best-first ordering, not random action sampling. Match seed, count, depth, family, horizon, seconds and worker count between comparisons. Use a fresh run directory. Checkpoints restore network architecture and, for resumed training, optimizer and seen-task IDs; pass the matching library explicitly. Bootstrap epochs are configurable and reported separately from unassisted search.

## Data and metrics

Procedural tasks use no human proof corpus. Generated constructive witnesses are checked by Lean before use. External data ingestion uses Hugging Face Datasets with a pinned immutable revision and explicit split, and records unsupported declarations and manifest digest. See the [design](DESIGN.md) for selection and evaluation protocol. The importer expects admitted Lean declarations and explicit field names; unsupported formats are reported, not silently transformed.

```powershell
.\.venv\Scripts\structologics-benchmark.exe --help
.\.venv\Scripts\structologics-benchmark.exe --dataset brando/minif2f-lean4 --revision COMMIT_SHA --split test --output runs/minif2f.jsonl
.\.venv\Scripts\structologics.exe eval --tasks runs/minif2f.jsonl --lean-project PATH_TO_BUILT_PROJECT --checkpoint runs/train/model.pt --output runs/minif2f
```

Candidate benchmarks:

| Benchmark | Purpose |
|---|---|
| [MINIMO](https://github.com/gpoesia/minimo) | Axioms-only learning comparison |
| [miniF2F Lean4](https://huggingface.co/datasets/brando/minif2f-lean4) | Competition mathematics |
| [ProofNetSharp](https://huggingface.co/datasets/PAug/ProofNetSharp) | Undergraduate formal mathematics |
| [LeanDojo](https://leandojo.org/) | Novel-premise generalization |
| [ProverBench](https://huggingface.co/datasets/deepseek-ai/DeepSeek-ProverBench) | Challenging mathematical proofs |

Each run records config, individual attempts, actual Lean proof trace, success rate including failures, Wilson interval, coverage, invalid action rate, proof length, wall time, throughput, teacher-assisted expansions, library reuse and peak CUDA memory. The Wilson interval treats tasks as independent Bernoulli observations; generated structurally related tasks are not guaranteed independent. Do not present this as a formal cross-family significance test. Keep external dataset coverage and original benchmark denominator explicit.

## Dependencies

LeanInteract, Lean 4, PyTorch, SQLite FTS5 (standard library), Hugging Face Datasets. No custom theorem kernel, CUDA kernels or bespoke dataset framework.

## Verified local observations

Windows RTX 4060 Laptop, PyTorch 2.14.1+cu126: network smoke completed forward, backward and AdamW step on CUDA (313,729 parameters for width 128, four heads, two shared iterations). This is a component smoke test, not mathematical training. Lean toolchain download and end-to-end proof experiments are separate acceptance gates.
