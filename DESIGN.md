# Structologics — formal design and experimental contract

## 1. Objective and scope

Learn reusable mathematical constructions from executable formal environments, not from a corpus of human explanations. First target: an autonomous, randomly initialized proof-and-abstraction learner on Lean 4. General mathematics, arbitrary logics, and unrestricted theory induction are research targets, not claims of this implementation. A finite machine cannot decide all mathematical truth. A timeout is UNKNOWN, never FALSE. Lean is the proof authority; a neural value is a prediction of bounded search success, not truth.

## 2. Mathematical foundation

Let D = {0,1}* be finite descriptions. Let T be an effective presentation (signature, axioms, derivation rules), and C_T(p,φ) a decidable certificate relation. A state is (T,K,W,b), where K is a finite verified library, W an active research state, and b a remaining resource allowance. The partial computable transition δ_T(s,a) gives a new state, a cost and an observation. The reachable universe is the least fixed point Ω = μX.({s0} ∪ δ(X,D)). Infinite objects may have finite descriptions. No claim that Ω contains every mathematical structure.

Design constraints:
1. Effectivity: finite encodings and effective transitions.
2. Derivability: every accepted theorem has a certificate relative to its explicit T.
3. Compositionality: compatible constructions may be reused as finite descriptions. This is derived for a programming formalism supporting abstraction and application, not an independent assumption about mathematics.
4. Objective: optimize bounded independently measured mathematical task success, with resource budgets as experimental parameters, not hard-coded capacity restrictions.

For a certified lemma l, Thm(T∪{l}) = Thm(T). Thus knowledge growth changes the cost of inference rather than logical consequences. A theory translation f is admissible only when it preserves axioms and derivations; it then transports theorems. General semantic equivalence and consistency are undecidable; exact syntax deduplication is not semantic canonicalization.

## 3. Authority and representations

Lean elaboration and kernel own formal syntax, binding, typing and proof semantics. Python keeps immutable proof-state handles and exact action paths. No independent symbolic theorem checker. A pretty-printed state is an observation, not the semantic state. The first encoder constructs an ordered token incidence representation of local declarations and goals, retaining operator order, repeated tokens, delimiters, binder names, and action candidates. It must not be called a lossless typed expression graph. A later Lean Expr export will provide application, binder, variable, constant and universe nodes, sharing via interning; names may be normalized only with capture avoidance. Keep original proof state for execution. Do not infer semantic equivalence from printed state equality.

A task has a stable identity, trusted environment header, declaration signature, and optional generated witness path. The original task remains immutable during search. A proof state can branch from a saved Lean handle; a tactic is applied to the entire remaining goal state. This avoids unsound independence assumptions between subgoals sharing metavariables. The search graph is an OR tree of whole proof states; conjunction is handled by Lean's goal list. An independent-subgoal AND decomposition is admissible only with explicit independence semantics, not implemented by multiplying probabilities.

## 4. Search and learning

At each node, enumerate primitive actions and candidate local references, verified library references, and bounded compositions from a typed action grammar. Use the shared recurrent policy to score the candidates. A dynamic pointer output supports new library entries without a fixed theorem vocabulary. Search expands promising nodes in a priority frontier and retains alternatives; no fixed depth is implicit. Experimental action and wall-clock budgets bound each attempt. Failed tactics leave the parent intact. A successful state is replayed from the original clean environment and checked by Lean. Never run generated arbitrary commands, admit new axioms or count sorry as proof. A trusted benchmark header is a user-selected environment.

Policy improvement: for a solved search, the successful path supplies expert action targets, while completed search outcomes supply bounded value targets. Unsolved searches supply value supervision only for the attempt root; do not label all unexplored descendants false. Use cross entropy for policy, binary cross entropy for value and AdamW. This is search-based reinforcement learning / expert iteration, not a claim of unbiased policy-gradient optimization. Use independent random seed streams and an explicit exploration mixture. No pretrained weights. The learner stores finite replay trajectories; parameters are updated in batches. Model checkpoints include architecture and training state.

Autonomous curriculum: sample statements using procedural constructors, including constructive logic and equality/induction in arithmetic; also generate valid statements by compositions of known rules. Separate candidate generation from independent evaluation. Certified successful discoveries may enter the library as closed lemmas, with complete Lean source and dependencies. Use shared applicability ranking and exact task IDs for deduplication. Avoid adding every trivial syntactic variant; measure reuse on independent tasks. A discovered closed lemma is a reusable mathematical construction, not evidence of learned abstract theory induction. Library admission does not introduce axioms. Future abstraction must generalize binder contexts, synthesize a new declaration, replay a proof, and measure causal transfer. Maintain a frozen evaluation library snapshot and compare with and without library access.

## 5. GPU computation

Use PyTorch native embedding, SDPA / TransformerEncoderLayer, AdamW and mixed precision when supported. Tokens and relations are batched into contiguous tensors; padding is masked. Token order must not be discarded by a bag of bytes. Use ordered token sequence encoding per node and contextual attention across nodes. Recurrence shares parameters; dynamic depth is an experimental configuration. Do not implement custom CUDA kernels unless profiling establishes a bottleneck. Use candidate scores as slices of one batched matrix. For N tokens, width d, r recurrent steps, dense attention costs O(r(N²d+Nd²)); activation memory depends on SDPA backend and training. Block-sparse is a future optimization selected by measured crossover, not an automatic improvement. CPU parsing and transfer are included in throughput. No claim of globally optimal proof search or runtime.

## 6. Execution

Persistent Lean sessions per worker; no process per tactic. A central search scheduler uses futures for independent proof-state expansions, allowing ready states to form GPU microbatches. Search states and Lean handles are session-local; never share a handle across workers. No concurrent calls to one session. CPU execution and GPU learning are distinct resources. Use an event-driven ready queue, not timer polling. Drain owned workers and close sessions at exit. Keep all dependency caches, temporary files and run output on E: on Windows; no containers. First implement batched wavefront execution; a fully overlapping actor/learner pipeline with parameter versioning is a separate milestone. Measure actual GPU utilization rather than claiming asynchronous overlap.

## 7. Reproducibility and evaluation

Official CLI commands smoke, train, eval, benchmark import. Use explicit run directory and configuration; JSONL per-attempt results, proof, wall time, expanded nodes, valid actions, final status, training seed, checkpoint. Report mean and Wilson interval for independent task outcomes, proof length conditional on success, proof throughput, time to first proof, budget-success curves, peak GPU allocation, total time, and unique generated task count. Compare against uniform and non-learning symbolic search under the same action/wall budget. Evaluate repeated attempts with pass@k = 1 - C(n-c,k)/C(n,k), stratified by theorem; do not pool unrelated tasks. Use disjoint generated families and exact statement deduplication; independent seeds alone do not ensure disjoint statements. Evaluate on a fixed held-out set never used for optimization. For abstraction, compare frozen library enabled/disabled and count actual certified reuse. For GPU, record hardware, PyTorch/CUDA versions and peak allocation, and use profiler for MFU/utilization if available.

Data: procedural constructive logic and arithmetic for bootstrap; MINIMO for axioms-only comparison; miniF2F, ProofNetSharp, LeanDojo novel premises, ProverBench for independent evaluation. Record immutable upstream revision, split, task count, excluded items, compatible Lean/Mathlib revision and manifest digest. Use upstream dataset library and native Lean project; do not silently substitute benchmark examples. Unsupported declarations and initialization failures must be visible in coverage; never report subset success as full-benchmark success. Public datasets are evaluation only in the autonomous track.

## 8. Acceptance stages

A. Build and CLI smoke: Lean kernel accepts identity proof, rejects invalid tactic, replay rejects admitted proof; actual CUDA forward if device is cuda.
B. Run generated logic and arithmetic training and held-out evaluation; persist checkpoint and metrics; compare uniform and guided search.
C. Reuse certified library across independent tasks and measure transfer; report failures and library size.
D. Import and run pinned public benchmark in matched Mathlib environment.
E. Extend to lossless Lean Expr graphs, theory mappings, certified countermodels and autonomous generalized definitions; compare against presentation encoder and library baseline.
F. Profile GPU, implement asynchronous overlap and sparse kernels only where measured benefit exists; scale multiple GPUs after single-GPU correctness.

A–D define the first empirical research system. E–F are broader research milestones. Neither code existence nor compilation constitutes passing a stage. No theoretical promise of general mathematical intelligence or optimal discovery is made.
