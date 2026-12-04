# Structologics

Structure-native mathematical research intelligence: autonomous structural cognition, open object logics, mathematical discovery, reusable constructions and formal communication with humans.

[DESIGN.md](DESIGN.md) is the authoritative architecture and experimental contract. Capability, generalization and research quality precede resource minimization.

## Implementation

- Native Lean expression/context projection and an object-theory judgment calculus; shared expression DAG and syntactic abstraction.
- A randomly initialized v0.5 RSLN with jointly recurrent object and relation states, explicit incidence counts, anchored gated updates, global active-state interaction, typed telescopes and dynamic construction pointers.
- Autonomous multi-edge structural completion and typed construction learning, using a finite generated hypergraph with exact minimum-height teacher targets and multi-answer supervision. These are not Lean proofs.
- Whole-proof-state search, cumulative path probabilities, expert iteration, verified closed lemmas and structure-aware premise retrieval. The native catalog exporter reuses the Lean expression serializer, imports declaration types and definitional content, and indexes a shared DAG on disk.
- A formal research interface and certificate-source export; SafeTensors packaging, loading, independent evaluation and explicit Hugging Face publication.

Native Lean 4.19.0 observation, kernel-verified search, closed-expression abstraction, declaration indexing and certificate export have passed real execution. General dependent and higher-order abstraction, full Mathlib import, semantic countermodel generation, open-ended theory discovery, long-horizon research and natural-language exchange remain incomplete.

## Storage and runtime ownership

Both official CLI entry points configure a single project-local cache root before
importing CUDA, Lean or dataset libraries. The default is the repository's
`.cache`; use `--cache` to select a different drive. Temporary files, elan
toolchains, Hugging Face dataset/hub caches, PyTorch, Inductor, Triton, CUDA
kernel cache, pip and uv caches are routed below this root for the process and
its children. This does not change machine-wide settings or relocate other
applications. For installation, set TEMP, TMP and PIP_CACHE_DIR as below before
invoking pip. The native catalog schema now indexes the codomain head and
shared structural shape fingerprint; rebuild catalogs from their native
source, rather than maintaining legacy schemas.

## Windows installation

Use Python 3.12, native CUDA PyTorch and Lean's official elan launcher. Keep all caches and temporary files on the project drive. From the repository root:

```powershell
py -3.12 -m venv .venv
New-Item -ItemType Directory -Force .cache/tmp | Out-Null
$env:TEMP = (Resolve-Path .cache/tmp).Path
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$PWD/.cache/pip"
$env:ELAN_HOME = "$PWD/.cache/elan"
$env:HF_HOME = "$PWD/.cache/hf"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\structologics.exe --help
```

## Official CLI

```powershell
.\.venv\Scripts\structologics.exe smoke --component network --device cuda
.\.venv\Scripts\structologics.exe pretrain --device cuda --count 2048 --epochs 4 --depth 12 --max-arity 3 --recurrence 6 --train-batch 48 --output runs/pretrain
.\.venv\Scripts\structologics.exe export --checkpoint runs/pretrain/model.pt --output runs/export
.\.venv\Scripts\structologics.exe structure-eval --model-dir runs/export --seed 29 --depth 32 --max-arity 5 --validation-count 512 --train-batch 32 --output runs/structure-eval
```

Synthetic pretraining is a curriculum in finite typed structures, not a substitute for native Lean proof learning.

```powershell
.\.venv\Scripts\structologics.exe smoke --component lean
.\.venv\Scripts\structologics.exe catalog --header mathlib-imports.lean --lean-project PATH_TO_BUILT_PROJECT --lean-timeout 3600 --output runs/mathlib-catalog
.\.venv\Scripts\structologics.exe train --device cuda --checkpoint runs/pretrain/model.pt --family mixed --output runs/formal-train
.\.venv\Scripts\structologics.exe eval --checkpoint runs/formal-train/model.pt --library runs/formal-train/library.jsonl --family mixed --depth 3 --output runs/formal-eval
.\.venv\Scripts\structologics.exe research --statement "forall P : Prop, P -> P" --policy uniform --output runs/research-identity
```

For external problems, use --tasks with a JSONL file or --statement and --header for one Lean proposition. Pass --catalog and the matching --lean-project for imported premises; catalog retrieval requires the same toolchain and theory header. A certified research result writes Lean source to discoveries/. A timeout is unknown, not false.

## Model Hub

The export contains model.safetensors, config.json and README.md. Optimizer state stays in the local checkpoint. Exported weights can be loaded by --model-dir.

```powershell
$env:HF_HOME = "$PWD/.cache/hf"
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\structologics.exe publish --checkpoint runs/pretrain/model.pt --output runs/export --repo NAMESPACE/MODEL
```

Publication uses standard Hugging Face credentials, defaults to a private model repository, and uploads only the three model artifacts. Never commit or share a token. Public release requires explicit --public. The current Windows account had no active HF login, so the initial publication attempt did not create a repository.

## Verified v0.4.0 evidence

Windows RTX 4060 Laptop, PyTorch 2.14.1+cu126. RSLN 2,491,521 parameters, width 128, four heads, six shared recursive iterations. Across the staged curriculum: 26,112 structural examples, 24,576 synthetic construction examples, 476 optimizer updates. The final stage used 8,192 examples of each objective in four epochs.

| Evaluation | Edge completion | Optimal construction choice | Uniform choice |
|---|---:|---:|---:|
| Validation, depth 12, arity 3 (256 each) | 60.94% | 93.75% | 27.96% |
| Deeper validation, depth 24, arity 4 (256 each) | 49.61% | 86.33% | 22.00% |
| Independent exported-weight evaluation, seed 29, depth 32, arity 5 (512 each) | 52.54% | 81.25% | 17.83% |

The preceding shallow-recurrence joint model remained near uniform construction choice. Typed domain/codomain incidence, name-independent symbol representation and deeper shared recurrence resolved that observed bottleneck on the generated tasks. This is a joint intervention, not an isolated ablation. The final training stage took 46.37 s of training-loop time, excluding initialization, evaluation and checkpoint I/O; maximum reported peak GPU allocation was 910,689,792 bytes.

Local checkpoint: runs/pretrain-v04-typed/model.pt. Export: runs/export-v04-typed/. Weight SHA-256: bd7bbbab3a5d8f895ed8038255239b0591513dad1359415edf8b97e147b7d6a8. These are synthetic curriculum metrics, not formal theorem-proving success or research-mathematics performance.

## Verified formal execution (2026-12-04)

- Independent synthetic derivations (seed 43, depth 32, arity 5): 476/512 solved (92.97%), uniform 33/512 (6.45%); nontrivial 393/429 (91.61%). Full selected-rule closure is checked, not merely the next rule.
- Lean 4.19.0 bootstrap: 12/12 kernel-verified tasks, four each in logic, arithmetic and construction. Subsequent unassisted abstraction: 4/12 certified, six unknown, two rejected; no environment errors. Library grew to 16 certified entries.
- Independent generated Lean evaluation (depth 4): 10/12 proved, no teacher steps or environment errors. Arithmetic 4/4, construction 4/4, logic 2/4. This small generated test is not a public benchmark or evidence of model-only causality.
- Research intents prove/refute/construct share one executor. Refutation of `2 = 3` and construction of `Nat × Nat` passed with uniform policy and exported Lean certificates.
- Native Lean core catalog: 317,524 declarations, 6,239,469 DAG nodes; `runs/catalog-core-v04/catalog.sqlite`. Full Mathlib is not yet imported.
- Formal checkpoint: `runs/formal-v04-verified/model.pt`; SafeTensors export: `runs/export-formal-v04`. Training includes 494 structure updates, 10 policy updates and 16 formal proofs. Use `PYTHONUTF8=1` in the Windows shell before running Lean commands.

## External benchmarks

Use the official structologics-benchmark CLI with pinned immutable dataset revision and split; evaluate using the matching Lean/Mathlib environment. Candidate benchmarks include MINIMO, miniF2F, ProofNetSharp, LeanDojo novel premises and ProverBench. Preserve original denominators and coverage. Public benchmarks are evaluation only in the autonomous track. No formal benchmark proof scores have been verified in the current Windows environment.

## v0.5 object–relationship cognition (2026-12-04)

Fresh 2,492,417-parameter model, 8192 structural and 8192 construction samples, 50258 masked relations, 172 updates. CUDA smoke and real synthetic/Lean training completed. Independent seed-43 derivations 497/512 (97.07%) vs previous 476/512; nontrivial 414/429. Generated Lean evaluation 12/12, zero teacher steps/errors; abstraction 4/12, invalid action rate 82.77% (regression). Full public benchmark, open structure generation and adaptive halting remain incomplete. See DESIGN.md for the handbook source scope, mechanism equations, complexity and limitations. The available handbook snapshot was indexed in full, not semantically reviewed line by line in its entirety.

New checkpoints: runs/pretrain-v05-relations/model.pt and runs/formal-v05/model.pt. The prior v0.4 weights are historical, not architecture-compatible.
