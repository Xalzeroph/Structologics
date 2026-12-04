# Structologics

Structure-native mathematical research intelligence: autonomous structural cognition, open object logics, mathematical discovery, reusable constructions and formal communication with humans. The design begins with the thought experiment of intelligence evolved to perceive mathematical structures rather than imitate human notation.

[DESIGN.md](DESIGN.md) is the single architecture and experimental contract. Capability, generalization and research quality precede resource minimization.

## Current implementation

- Lean-native expression/context projection and a generic object-theory judgment calculus in formal_core.py; immutable graph structures and syntactic abstraction in structural_core.py.
- One randomly initialized recurrent RSLN with relation attention, full active-state attention, structural edge completion, dynamic action pointers and bounded-search value prediction.
- Whole-proof-state construction search, stable cumulative path probabilities, shared search traces, generated constructive tasks, expert iteration, structure self-supervision and reusable verified closed lemmas.
- The official research command accepts formal human problems through the same executor as training/evaluation, with Lean proof-source export on success.

These are implemented interfaces and prototype algorithms, not a claim of completed general mathematical intelligence. Native Lean exporter and end-to-end proof/learning have not yet passed the installed-toolchain acceptance gate. Full Mathlib import, certified generalized abstraction, countermodel and theory discovery, long-horizon research learning and natural-language exchange are specified in DESIGN.md and remain incomplete. The current candidate space is not universal program synthesis.

## Installation (Windows)

Use a Python 3.12 virtual environment, official CUDA PyTorch and Lean's elan launcher. Keep project dependencies, downloads and temporary files off the system disk. From the repository root:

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

Use the existing project-local virtual environment on Windows. The CLI delegates Lean toolchain and REPL management to upstream LeanInteract; use a matching built Lean project for Mathlib tasks. No Docker. Model architecture changed in v0.3; initialize a fresh checkpoint and library rather than loading obsolete v0.2 representations.

## Official CLI

```powershell
.\.venv\Scripts\structologics.exe smoke --component network --device cuda
.\.venv\Scripts\structologics.exe smoke --component lean
.\.venv\Scripts\structologics.exe train --device cuda --family mixed --output runs/train-v03
.\.venv\Scripts\structologics.exe eval --checkpoint runs/train-v03/model.pt --library runs/train-v03/library.jsonl --family mixed --depth 3 --output runs/eval-v03
.\.venv\Scripts\structologics.exe research --statement "forall P : Prop, P -> P" --policy uniform --output runs/research-identity
.\.venv\Scripts\structologics.exe research --tasks problems.jsonl --checkpoint runs/train-v03/model.pt --library runs/train-v03/library.jsonl --lean-project PATH_TO_BUILT_PROJECT --output runs/research
```

Research accepts a Lean statement or a JSONL task list, not unrestricted natural-language problem descriptions. A trusted header may be supplied with --header for a single statement. A successful research result writes a Lean source file to discoveries/ under the run directory; unknown results retain the original task and search evidence. The uniform baseline shares the executor and uses equal conditional action probabilities; it is not random sampling. Match resources, architecture and dataset conditions when measuring transfer.

## Evaluation and evidence

External benchmark import uses Hugging Face Datasets with pinned revision and split. See the design for the full protocol.

```powershell
.\.venv\Scripts\structologics-benchmark.exe --help
.\.venv\Scripts\structologics-benchmark.exe --dataset brando/minif2f-lean4 --revision COMMIT_SHA --split test --output runs/minif2f.jsonl
.\.venv\Scripts\structologics.exe eval --tasks runs/minif2f.jsonl --lean-project PATH_TO_BUILT_PROJECT --checkpoint runs/train-v03/model.pt --output runs/minif2f
```

Candidate benchmarks: MINIMO, miniF2F Lean4, ProofNetSharp, LeanDojo novel premises, ProverBench. Preserve full upstream denominators, compatible toolchains and coverage. Public benchmarks are evaluation only in the autonomous track.

Windows RTX 4060 Laptop, CUDA PyTorch 2.14.1+cu126: v0.3 RSLN smoke completed policy forward, structural edge completion, backward and AdamW step, with 2,491,521 parameters at width 128, four heads, two shared iterations. This is graph-network component evidence only. Lean v4.19.0 toolchain installation was still in progress, so real Lean graph export, mathematical training and proof score are not yet verified.
