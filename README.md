# Structologics

Research prototype for autonomous mathematical structure learning. The long-term objective is discovery of reusable abstractions and theory interpretations through formal feedback, not next-token prediction.

## Current implementation (v0.1)

- LeanInteract / Lean 4: persistent interactive proof states, primitive tactics, clean-context replay of successful proofs. Admitted goals are only search scaffolding.
- PyTorch: shared-depth attention over goal, hypothesis and action nodes; dynamic candidate scoring, actor and critic. The current encoder uses printed proof states, not a lossless expression graph.
- Procedural constructive propositional tasks, randomly initialized model, parallel CPU Lean workers and batched GPU inference.
- Actor-critic updates from verified terminal reward, entropy exploration, uniform-policy baseline, checkpoint, JSONL metrics and proof traces.

This is a first executable vertical slice, not a claim of general mathematical discovery. Current generation uses seeded tautology schemas. No autonomous theory induction, library learning, AND-OR expert iteration, cross-theory interpretation, certified counterexample generation, or fully asynchronous scheduler is implemented yet.

## Windows / Linux

Use Python 3.12 and a CUDA PyTorch wheel appropriate to the installed driver. Install Lean through elan (LeanInteract provides install-lean). Use a virtual environment; no Docker required.

    python -m venv .venv
    python -m pip install -e .
    structologics smoke --device cuda
    structologics train --device cuda --workers 4 --output runs/train
    structologics eval --device cuda --checkpoint runs/train/model.pt --depth 2 --output runs/neural
    structologics eval --device cuda --policy uniform --depth 2 --output runs/uniform

Activate the virtual environment before installing or running the CLI. First Lean use may build the REPL. Select the same width, heads and recurrence when loading a checkpoint. All run outputs are ignored by Git. Use --help for options.

## Research specification

Let X be finite descriptions, delta a partial computable transition, Check_T a decidable proof certificate relation for an effective theory T. The reachable research state space is the finite-transition closure of the initial state. Proof acceptance is relative to T. Reusable abstractions must preserve semantics. Optimize independently measured solution probability at matched computation, rather than raw theorem count.

The long-term design is a typed expression / theory graph compiled to dense or block-sparse tensor batches, a shared recursive policy, dynamically generated actions, search-based policy improvement, and persistent reusable verified constructions. Model parameters and proof-library growth are separate. Use established libraries for theorem proving, tensor operations, data loading and search where possible.

## Evaluation protocol

Use separate train/eval seed namespaces, structural deduplication, held-out formula depths and held-out theory families. Seed disjointness alone does not guarantee statement disjointness. Run matched budgets, fixed benchmark revisions and multiple seeds. Record solver version, GPU, elapsed time, proof checks, generated experience, and all unsuccessful tasks. Never conflate timeout with falsehood.

Implemented metrics: per-attempt kernel-replayed proof success rate, action throughput, invalid action rate, elapsed rollout time and proof traces. Planned: solve@wall-clock / solve@FLOP curves, pass@k with independent attempts, proof size, peak VRAM, GPU utilization, sample efficiency, confidence intervals and cross-theory abstraction gain.

External tasks are accepted via --tasks JSONL, each row having name, statement (Lean proposition without theorem declaration), imports (optional trusted Lean imports). Do not supply untrusted commands. The benchmark importer exports supported admitted declarations and a manifest with excluded IDs. The evaluation CLI accepts --lean-project pointing at an already built compatible Lake project. Actual end-to-end public benchmark runs remain pending. Public benchmarks are evaluation-only in the no-human-data track.

| Benchmark | Purpose | Source |
|---|---|---|
| MINIMO | Axioms-only discovery baseline | https://github.com/gpoesia/minimo |
| miniF2F Lean4 | Formal competition mathematics | https://github.com/harmonic-ai/datasets/tree/main/minif2f |
| ProofNetSharp | Undergraduate formal mathematics | https://huggingface.co/datasets/PAug/ProofNetSharp |
| LeanDojo novel premises | Premise generalization | https://leandojo.org/leandojo.html |
| DeepSeek-ProverBench | Harder proof tasks | https://huggingface.co/datasets/deepseek-ai/DeepSeek-ProverBench |

Do not claim public benchmark results until actual evaluation completes. Run the supplied upstream versions with their compatible Lean and Mathlib environments.

## Libraries and prior work

- LeanInteract: https://github.com/augustepoiroux/LeanInteract
- PyTorch: https://pytorch.org/
- MINIMO: https://arxiv.org/abs/2407.00695
- LeanDojo: https://leandojo.org/
- DreamCoder: https://arxiv.org/abs/2006.08381


## Public benchmark ingestion

Use the pinned revision of the chosen dataset and a compatible, built Lake project. The importer records unsupported declarations rather than silently calling them solved. Report excluded problems and total coverage.

    structologics-benchmark --dataset brando/minif2f-lean4 --revision COMMIT_SHA --split test --output runs/minif2f.jsonl
    structologics eval --tasks runs/minif2f.jsonl --lean-project PATH_TO_BUILT_PROJECT --checkpoint runs/train/model.pt --output runs/minif2f
