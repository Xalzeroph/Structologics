# Structologics — structure-native mathematical research intelligence

Authoritative research design, 2026-12-04, theory V2 under refinement. Implementation is frozen until theoretical acceptance and user approval. The proposed architecture and historical achieved capabilities are distinct.

## 1. Origin and objective

The motivating thought experiment is an intelligent organism evolved to perceive mathematics directly: objects, relationships, operations, invariants, equivalences and transformations rather than the contingent notation, curricular organization and proof habits of humans. Human mathematics is a valuable collection of discoveries, not the mandatory architecture of mathematical cognition. Structologics shall acquire mathematical knowledge and construct independent representations and tools, while making its discoveries accessible to humans.

The target is mathematical research intelligence: perception, deduction, induction, abduction, analogy, abstraction, representation change, invention of methods and theories, and research on externally posed problems. The Millennium Prize Problems illustrate the long-term level of ambition, not an achieved capability or a finite guaranteed deliverable. An artificial system may discover a useful new language and translate it into human mathematics instead of forcing every insight into existing human categories.

Correctness is a semantic requirement. Capability, generalization and usefulness precede cost reduction. Optimize computation under real resources, not an arbitrary model-size ceiling or fixed cognitive-depth limit. Do not replace productive thought with a cheaper but weaker algorithm. Eliminate duplicated representations, repeated computation, invalid choices and unnecessary language processing.

## 2. Unified mathematical universe and research state — theory V2

**Theory candidate under refinement; implementation frozen.** Sections 2–12 specify one proposed successor, not deployed functionality. Existing results are retained as historical evidence. Resolve the theoretical gates in section 12 before requesting authorization to modify code.

### 2.1 Semantic authority

Distinguish mathematical semantics, exact finite descriptions, and learned representations. A graph is a projection of a description, not a mathematical object or semantic equality oracle. Lean dependent type theory is the fixed computational metatheory; an object calculus, signature, model, theory or interpretation is a first-class object within it. Use a hierarchy of universes, not a type of all types. A calculus has a judgment family, rule witnesses and a derivation relation. Effective construction requires finite rule witnesses, not the assumption that an arbitrary rule predicate is decidable. Contexts, resource multiplicities and state transitions belong to judgments when appropriate. Satisfaction preservation under signature change is distinct from proof-preserving interpretation. New axioms define a distinct theory, never unconditional truths in the original one.

### 2.2 State and identity

X=(E,K,W,H,F,D,theta,b): native exact environment; persistent certified knowledge/methods; active workspace; branch-local recurrent cognition; resumable research frontier; experience stream; shared parameters; remaining resource vector. A formal state includes environment revision, local declarations, scoped expressions, metavariable declarations/contexts/assignments, universe parameters and unresolved constraints. Native Lean owns these; the neural graph is a projection, not a replacement checker. An expression and its scoped occurrence have different roles; immutable descriptions can be shared while occurrence-specific cognition is retained. Graph hashes are indexing hints, not semantic equivalence. Certified equivalences are explicit mathematical objects.

The reachable universe is the least closure under effectively executable finite constructions. Programs and theories themselves are reachable objects. Infinite structures may have finite descriptions. This gives unbounded finite representability, not access to all truths or efficient universal solving.

## 3. One research object and construction contract

A query Q=(E,Gamma,A,R) asks for a dependent pair x:A, c:R(x) in context Gamma. Proof, refutation, countermodel, map, algorithm, definition, theory and representation synthesis are instances. For refutation construct P -> False; a countermodel must include failure of satisfaction and relevant soundness if claiming nonderivability. Search failure is UNKNOWN. Open-ended goals first construct precise subqueries.

A reusable method m=(D,R,O,p,c) has input space D, applicability R, output O, construction program p and correctness witness c. Total methods inhabit Pi x:D, R(x) -> Sigma y:O(x), S(x,y); partial methods return only certified results and may not terminate. A change of representation generates Q' and a transport r:Sol(Q')->Sol(Q). Compositions of such transports give lawful research reductions. No equivalence or inverse is required for one-way reduction. Without a finished transport, a solved internal question is not a solution to the original external problem.

## 4. Open recursive construction

### 4.1 Grammar

Use the native expression constructors: scoped bound/local reference, constant with universe instance, sort, application, lambda, dependent product, let, projection and literal. Universe levels have effective recursive codes (zero, successor, max, imax, parameter). Native declaration mechanisms generate definitions and inductives; recursive definitions use native recursors and termination machinery or explicitly partial external programs. All declaration references and literal ranges have finite encodings. Metavariables are incomplete terms, not accepted mathematical facts. Higher-order method synthesis uses the same grammar and method types; existing tactics and exact solvers are macros rather than the limits of the language.

A partial program has typed holes, dependencies and native assignments. Refine, abstract, share, retrieve, execute, submit and continue operate on one state. Do not implement a second type checker. The native executor determines elaboration and acceptance. Cheap exact elimination of impossible choices is allowed; incomplete heuristic filters rank or postpone rather than permanently remove potential programs.

### 4.2 Probability and dependency

Factor each event a=(location,constructor,operands) as p(i|X)p(k|X,i)p(xi|X,i,k). An operand can point to a visible description or recursively construct a new one. Unbounded references have finite prefix encodings with completion. A possibly nonterminating decoder has subprobability mass over finite completed programs; do not silently renormalize nontermination. Explicit stop and retrieval continuation events make partial programs resumable. Joint generation follows actual dependency: read/write sets R_i,W_i include transitive metavariable, universe and declaration dependencies. Independent execution requires W_i disjoint from R_j union W_j and vice versa, and isolated mutable environments. Otherwise execute joint dependent holes in the same native context. No independent prediction of dependent terms as if their product guaranteed type correctness.

## 5. Single recurrent structural cognitive operator

### 5.1 State update

Use role-labeled directed incidence graphs with scoped occurrences and objectified relations, methods and higher-order structures. Do not enumerate all possible tuples; construct relevant higher-order objects on demand. Let h_i,z_e have width d. For e=(i,r,j), define endpoint projections once per node:
u_e=SiLU(W_s h_i+W_t h_j+w_z*z_e+embed(r)).
g_e=sigmoid(U_s h_i+U_t h_j+u_z*z_e+gate(r)).
z'_e=(1-g_e)*z_e+g_e*u_e, where * is elementwise multiplication.
Normalize z' and use head-wise attention score q_j dot (k_i+r_k*z'_e)/sqrt(d_head). Aggregate v_i+r_v*z'_e by destination. Add unnormalized role-count features to avoid erasing total multiplicity by normalized aggregation; exact ordered incidences retain the full information. Global active-node attention plus residual SwiGLU proposes h_hat. Input-dependent channel gates interpolate previous state, immutable structural anchor and proposal. One shared parameterized transition serves both internal thought and external events. No claim of injectivity, global contraction, or arbitrary graph distinguishability follows.

Permutation equivariance follows from shared maps, incidence-respecting scatter and attention without arbitrary node-index features; symmetry-breaking stochastic decisions transform in distribution. Alpha-renaming can be exact via scoped identity. General isomorphism requires witnessed transport. Objectification gives the decoder access to distinguishing constructions, not automatic universal graph isomorphism solving.

### 5.2 Persistent cognition and differentiation

Thought events update H without changing W; formal events map old history to corresponding scoped occurrences, initialize new ones from anchors and parents, and recompute contextual interaction. History is recurrent memory, not a valid cached global attention output. Forks share immutable descriptions, not mutable constraints or latent states. A finite actor trajectory uses a consistent parameter version; new versions re-encode or replay its context rather than assume old activations are current.

Think, retrieve, generate, execute and stop are actions under the same policy. The resource envelope governs interruption; no fixed mathematical thought depth. Backpropagate through contiguous recurrent segments and differentiable readouts, not through Lean. Store exact event records and occasional recurrent checkpoints; replay burn-in under current parameters. Detaching a boundary is a truncated-gradient approximation; longer unrolls and activation checkpointing trade compute for delayed-credit fidelity. Preserve stochastic state on replay. For sampled choices lacking a witness use likelihood-ratio gradients with action-independent baselines. Long-horizon research credit uses actual research outcomes, not differentiation through all formal execution.

## 6. Knowledge and compositional learning

### 6.1 Methods as reusable structure

Knowledge contains certified results and construction/process data; proof irrelevance does not identify different discovery procedures. Extract typed subprogram patterns via scoped anti-unification, infer dependent parameter telescopes and applicability, and attempt a native lift; unsuccessful lifts become separate conjectures. The same open decoder proposes wholly new methods and representations. Certification establishes the method contract; subsequent usefulness is independent. Use existing exact indexing and immutable graphs as the single store, not a parallel symbolic memory.

### 6.2 Conditional sample-efficiency theorem

For independently sampled tasks, bounded loss in [0,1], and countable hypotheses h with prefix lengths L(h), Hoeffding plus Kraft and a union bound give, simultaneously with probability >=1-delta,
|R(h)-R_n(h)| <= sqrt((L(h) ln 2 + ln(2/delta))/(2n)).
Allocate failure probability delta*2^(-L(h)); this accounts for adaptive selection within the coded hypothesis class. Task samples, not correlated proof steps, are the units. A library M is charged its own code length plus residual construction lengths conditioned on M. Shorter effective descriptions can reduce statistical demand only where compositional transfer holds. For adaptively selected libraries not covered by the fixed code, use fresh independent tasks. No bound on unrestricted mathematical learnability or optimizer convergence follows.

For a correct prefix of L decisions, suppose each conditional error along that prefix is <=e_i on the target distribution. The greedy first-error probability is <=sum_i e_i by a union bound, without independence. A reusable method reducing decision length can improve this bound but may introduce harder method selection or execution. Evaluate on withheld compositions, rule families and equivalent presentations. An adversarial task family can remove all reuse; a universal low-sample guarantee is impossible.

### 6.3 Amortized method economics

With acquisition cost A_m, actual solve costs C_i before and C_i^m after (including invocation and retrieval), the net resource benefit on a matched solved workload is sum_i(C_i-C_i^m)-A_m. Compare newly solved tasks by success first, then cost at matched competence. If baseline program lengths L0,L1 and execution costs T0,T1 change, the ratio of baseline upper bounds is 2^(L0-L1)*T0/T1, not a measured speedup. Charge library search, new declaration and compilation. Too many macros increase reference entropy; compression and method-use counts are proposal heuristics, not actual marginal utility.

## 7. Unified search and resources

All prefixes, suspended executions and research subqueries inhabit one frontier. Exact completeness-preserving reductions (including finite Horn closure) are native callable methods; learn only real choices. A representation-change branch includes both Q' and its proposed transport to Q. Compare learned candidates using charged cost/probability and expected utility; do not apply unit-cost Levin guarantees to arbitrary heuristic schedules.

Baseline complete support: assign prefix code mass 2^(-l) to every finite program. Stage n allots 2^(n-l) elementary execution steps to each program of length l<=n. By Kraft total stage work <=2^n. A terminating accepted program of length L and T elementary steps is covered by stage L+ceil(log2 T), cumulative allotted work <4*2^L*T. Enumeration, initialization, scheduling and restart overhead are additional. Assumptions: effective enumeration, interruptible/resumable computation or bounded restart simulation, finite accepted result, unbounded cumulative baseline allocation per continuing task. Fairness cannot be achieved by an indefinitely blocking native call. Learned exploration may increasingly dominate, but never starve this route. The result establishes conditional eventual coverage, not practical universal efficiency.

Resources are vectors: CPU/GPU work and IO accumulate, memory is a concurrent capacity, wall time is makespan. A scalar charged-work clock is an explicitly specified search model, not all physical resources. Admissions, dependency readiness, leases and completion events belong to one scheduler. Under constrained optimization resource prices are dual variables, not permanent arbitrary penalties. Rank expected marginal benefit against actual incremental resource demands subject to capacity and dependencies. Exact state merging requires compatible context and future execution semantics; recurrent histories may still alter learned ranking.

## 8. Learning from one event stream

Each event stores source context, operation/prefix, model version, outcome, cost and resulting exact state/continuation. All learning is derived from these records and shares the recurrent model and optimizer.

- Generation: mask dependency-respecting subprograms and predict constructor/operand sequences. For a finite set of distinct certified completions, maximize total probability mass, deduplicating identical encoded events.
- Latent anticipation: predict a conditional distribution of future representation given action/context, not an average of incompatible outputs. EMA target encoder, anti-collapse objectives and exact generation anchor semantics. Do not approximate known cheap exact transitions with a redundant learned checker.
- Transport: restrict source distribution to the certified transportable domain, normalize, push forward by summing preimages, compare to the target distribution conditioned on the image. Train remaining target support separately. Do not enforce full invariance for partial noninvertible maps.
- Search distillation: over disjoint successful trajectories, q(p) proportional to pi_old(p)*exp(-c(p)/temperature) minimizes expected observed cost plus temperature times KL to the old policy on that set. This is a conditional improvement objective, not global optimality. Distinguish successful execution cost from discovery/search cost; assign measured run cost only to the actual policy/run that generated it.
- Rejected-action feedback: logsumexp(all logits)-logsumexp(nonrejected logits), grouped by actual state/candidate set. Skip entirely rejected sets and unknown/timeout outcomes. It teaches proposal quality, not mathematical truth.
- Certified hindsight: form queries from achieved witnessed subjudgments or completed subprograms, retaining assumptions and dependencies. A visited expression is not a proven statement.
- Cost value: model solve-cost survival under a specified policy and scheduler, conditional on continuation and resources. An actual success gives an event time; budget exhaustion gives right censoring.

For a discrete cost clock, use predicted hazards h_j and optional non-resolved mass rho: S_j=rho+(1-rho)*product_{i<=j}(1-h_i); event probability in j=(1-rho)*h_j*product_{i<j}(1-h_i). Success loss is negative log event mass; censoring at boundary j is -log S_j. For partial intervals use piecewise constant continuous hazard with actual exposure. Tail mass is not identifiable from finite censored observations without assumptions. Calibrate within observed ranges. A suffix of a successful search is not an independent restart-cost measurement.

One learning cycle: generate independent and autonomous tasks; execute with frozen actors and persistent state; derive joint targets from the event stream; batch structurally compatible examples and optimize common parameters with AdamW; generate/certify new methods using the same grammar; measure independent ability gain and update research policy; revisit earlier unknown tasks under the new knowledge state. Normalize losses by supervised event count. Reanalysis and hindsight are views over shared evidence, not duplicate datasets. Fast weights (TTT/Titans/MIRAS) are not mandatory: persistent H, exact K and shared theta are the chosen adaptation channels until a distinct limitation motivates a change.

## 9. Research-level objective and credit

A_X(q,b)=Pr(certified solve within specified resource envelope b). For a fixed independent reference distribution mu, J_mu(X)=E_mu[A_X(q,b)]. Human priority goals retain explicit status. Maximize expected final ability and externally requested results under research resources; quality and generalization precede cost reduction. No canonical uniform distribution over all mathematics exists.

For fixed mu, reward r_t=J_mu(X_{t+1})-J_mu(X_t) telescopes over finite research episodes. Measure actual gain at checkpoints with paired independent tasks and matched resource/policy snapshots. Method removal with other conditions fixed estimates marginal method effect; changed weights or other mechanisms give joint-version evidence. Usage, code compression and dependency counts are cheap predictors, not causal proof. For a frozen on-policy episode with measured terminal gain G, sum_t grad log pi(a_t|X_t)*(G-baseline(X_t)) is a likelihood-ratio estimator of expected terminal utility when the baseline is action-independent and evaluation randomness is included. Resource durations change X and the remaining budget. Learned bootstraps can lower variance at the cost of bias; distinguish them from observed returns. Use fresh reward-evaluation batches and reserve untouched final benchmarks.

Allocate generation/search/replay/discovery/evaluation jointly. At a differentiable interior optimum of J under one additive budget, (partial J/partial n_i)/c_i=lambda; with several constraints use their dual gradients. Nonconvex learning and unknown derivatives preclude a global optimality guarantee. Pilot increments estimate marginal gain per cost and update with independent results; retain exploration of uncertain high-value activity types. Independent generator strata maintain positive coverage. Autonomous tasks do not choose their own final evaluation distribution.

## 10. Human exchange

Human notation and natural language map to possibly multiple formal queries with explicit assumptions. Type correctness of a formalization does not establish intended meaning. Existing language models can serve as exchange tools, not the core reasoning mechanism or proof authority. Import exact declarations/types/dependencies/definition bodies with versioned environment identity. Human names are a display/index view; human discoveries are useful mathematical objects, not mandatory thought trajectories. Independent-learning track separates proof imitation from formal structure import and prevents benchmark leakage. Return formal result, assumptions, necessary transport, and human-readable explanation; unknown remains unknown.

## 11. Engineering realization and complexity

One exact store, one construction interpreter, one recurrent model, one frontier/scheduler, one experience stream, one optimizer. Use E:/Structologics, local virtual environment, LeanInteract and PyTorch CUDA; official CLI, project-owned caches, no containers or backward checkpoint compatibility. CPU native sessions and GPU ready batches progress on completion events. Native handles are session-owned; use native replay/serialization rather than cross-worker handles. Admission governs concurrent training and inference with frozen actor snapshots.

For N active occurrences, E incidences, width d, R iterations and m reference queries: factored endpoint projections and elementwise relation gates cost O(N*d^2+E*d) per iteration; full active attention adds O(N^2*d), still quadratic arithmetic with fused kernels. Edge activation memory O(E*d), recurrence/backprop cost depends on unroll/checkpointing. Shared-key reference readout costs O(m*N*d), O(m*N) logits or blockwise normalization rather than broadcast m*N*d. Exact full arbitrary candidate normalization requires all relevant logits or a justified exact alternative. Lazy hierarchical retrieval expands scope without a permanent top-K cap. Exact-state forks share immutable prefixes and actual increments; latent branches have independent memory costs. Native normalization, unification, retrieval, scheduler and formal search overhead are distinct and can dominate. No unrestricted global polynomial complexity theorem. Batch by real graph work, fuse matrix/reduction kernels, cache only immutable/version-valid data; optimize redundant cost before limiting cognitive quality.

## 12. Theory acceptance — hold implementation

Required next complete derivations: (1) native grammar-to-executor contract for dependent holes/declarations and resumable continuation ownership; (2) explicit normalized lazy reference decoder, finite-code coverage and retrieval probability accounting; (3) long recurrent training with explicit gradient/credit estimator and activation/replay complexity; (4) implementable resource allocation update including exploration and uncertainty; (5) concrete compositional transfer families beyond Horn and their assumptions; (6) coupled method discovery, retrieval entropy and learning dynamics. The conditional bounds in section 6 clarify assumptions, not unrestricted sample efficiency or sustained self-improvement. This is not yet a frozen implementation specification. No finite test can certify universal mathematical intelligence or guarantee Millennium problem solutions.

After theory acceptance and user authorization, run real CLI acceptance: certified solve/construct/refute/unknown, original benchmark coverage and pass@k, measured resource costs, paired exact/uniform/learned comparisons, withheld compositions and theories, transported queries, method marginal utility, long-term retention and independent human-problem progress. Distinguish integration, executor-only performance, learned policy contribution and autonomous discovery. Preserve prior evidence rather than presenting it as proof of the candidate theory.

Research basis consulted this revision: Lean elaboration and compilation (https://lean-lang.org/doc/reference/latest/Elaboration-and-Compilation/), native metavariable context (https://lean-lang.org/doc/api/Lean/MetavarContext.html), DreamCoder (https://dspace.mit.edu/entities/publication/86d768ab-558f-4fb1-b92e-9288de643ccb), Peano (https://arxiv.org/abs/2211.15864), Learning Formal Mathematics From Intrinsic Motivation (https://proceedings.neurips.cc/paper_files/paper/2024/hash/4b8001fc75f0532827472ea5a16af9ca-Abstract-Conference.html), Levin Tree Search with Context Models (https://www.ijcai.org/proceedings/2023/624). These sources establish related mechanisms, not measured performance for Structologics; the conditional mathematical derivations here are our own. Earlier handbook provenance remains below.

## Historical implementation and evidence (non-normative)

These records describe the existing prototype. The candidate theory above supersedes older theoretical proposals for discussion only; no deployed behavior is changed.

Current acceptance evidence:
- v0.2 historical network smoke: 313729 parameters, CUDA PyTorch 2.14.1+cu126, RTX 4060 Laptop, actual forward/backward/AdamW; no proof training.
- v0.3 native-graph RSLN relation/global attention smoke on the same GPU: 2491521 parameters at width 128, heads 4, recurrence 2, 16384 feature buckets. Actual policy, structure completion, backward, optimizer step, finite outputs; no actual Lean graph supplied in this smoke.
- Prior pinned miniF2F brando/minif2f-lean4 revision f4fc25ce830b0ecadc9e626827e8730bf74610c2 test split: 244 upstream entries, 225 exported, 19 commented out upstream. The original denominator remains 244. Export SHA256 50d566bf683737a6c87e397f5c7094605dd2fb9dc3d54659fc8fe82df6e4bb3e. No benchmark proof score.
- v0.4 synthetic structure and construction training: 26,112 structure examples, 24,576 construction examples, 476 optimizer updates, 2,491,521 parameters. Shallow joint training initially remained close to uniform construction accuracy. The joint change to typed relation shortcuts, symbol-name independence and six shared recurrence iterations produced 93.75% validation optimal-choice accuracy vs 27.96% uniform; at doubled depth and higher arity, 86.33% vs 22.00%. Edge completion was 60.94% and 49.61%, respectively. Each validation set had 256 examples. Independent exported SafeTensors evaluation (seed 29, 512 examples per objective, depth 32, arity 5): 52.54% edge completion and 81.25% optimal construction choice vs 17.83% uniform. These metrics are not Lean proof success. Final training-loop time 46.37 s, peak allocated CUDA memory 910,689,792 bytes; evaluation/checkpoint I/O excluded. Weight digest bd7bbbab3a5d8f895ed8038255239b0591513dad1359415edf8b97e147b7d6a8.
- Lean v4.19.0 installed and native Expr exporter, certificate replay and formal research output verified. Independent synthetic multistep evaluation (512, seed 43, depth 32, arity 5): 476 solved versus uniform 33; nontrivial 393/429. Formal bootstrap: 12/12 certified. Subsequent abstraction: 4/12 certified, six unknown, two rejected, zero environment errors; library size 16. Independent generated formal evaluation: 10/12, zero teacher steps, zero environment errors. Uniform executor refutation and object construction passed with exported Lean files. Native core catalog: 317,524 declarations and 6,239,469 DAG nodes. Full Mathlib and public benchmark evaluation remain outstanding. HF publication deferred.

Remaining acceptance gates are full Mathlib and public benchmark evaluation; richer dependent/higher-order abstraction; generalization across distinct logic families; semantic countermodels beyond proof of negation; open-ended construction synthesis; natural-language round-trip translation; and long-horizon knowledge/method transfer. These gates assess the one chosen architecture, not alternatives from which to choose the design.

## Runtime storage and catalog refinement (2026-12-04)

All official commands configure one project-owned cache location before loading
external numerical or formal libraries. This includes the separate benchmark
import CLI. No system-wide cache settings are mutated. Heavy data and build
artifacts are located on the project drive.

For each native expression node, compute the same structural fingerprint used
by live Graph retrieval once in topological order. A declaration indexes the
head and fingerprint of its final codomain. Exact structural shape matches
within the same head are queried first, followed by other declarations sharing
that head. Fingerprints are retrieval hints, not identity or mathematical
equivalence. The SQLite native index avoids a global pairwise comparison and
the declaration graph is materialized only on demand. The connection is
explicitly closed after the import transaction; Windows database handles must
not leak beyond their owner.

## Exact execution refinement and observed evidence

The native Lean action wrapper now performs the requested tactic and projects
the remaining active Expr graph in one REPL call. The proof certificate still
records the original tactic; it is replayed in the clean formal context.
The exact local assumption, forall introduction, conjunction introduction and
syntactic reflexivity reductions apply to the focused goal of a whole proof
state, including states with multiple outstanding goals. A direct local
reference is selected only when its displayed name is unambiguous. This
removes the previous unnecessary fallback to broad action generation after
subgoal decomposition.

The official CLI smoke passed using Lean 4.19.0. A uniform-policy diagnostic
with depth 4, arity 2, seed 0, four workers, 128 resource steps and no learned
library solved 12/12 generated tasks in 4.32 seconds, with 0 environment
errors and 33.15% invalid actions. It is not a matched v0.4 neural comparison.
Mathlib's own download cache is placed under the project cache root as well.

## Handbook-based architectural review, 2026-12-04

Source snapshot: Neural_Network_Research_Handbook(6).md, 2,957,408 bytes, 22,422 lines, SHA-256 626eb34c924f1c50c1819962f373177f2beabd9ac9f0bdbace5e483d0f2fac74. The available library version is dated November 27. The later scheduled-task artifact could not be retrieved. All lines were programmatically indexed; the top-level architecture-family introductions, component-axis index and selected relevant records were read semantically. This is not a claim of full line-by-line semantic review of every paper record.

The handbook is organized into chapter 1 (lines 26–744), overall model families (745–14391), component research (14392–21209), evaluation (21210–22215), and system design (22216–22422). The family-level mapping below records the design implications, not a completed paper-by-paper review or independent reproduction.

| Family (source opening line) | Transfer to Structologics |
|---|---|
| G1 (777) feedforward/vision | Residual and channelwise transformations, not spatial convolution assumptions. |
| G2 (1516) structured readout | Variable-size structure generation; exact identities instead of arbitrary assignment. |
| G3 (2201) sequence | Shared recurrent computation and autoregressive constructor factorization; no human text token backbone. |
| G4 (3417) generation/SSL | Masked structure completion and auxiliary latent prediction; discrete type semantics stay exact. |
| G5 (3880) graph/set | Object/edge states, ordered typed incidence, multiplicity, graph-local and global interaction. |
| G6 (4262) multimodal/time series | Human exchange as separate projections, not a replacement for formal structure. |
| G7 (4879) RL | Search improvement, replay, goal relabeling, resource-conditioned value and long-horizon credit. |
| G8 (8217) special architectures | Equivariant set computation, relation composition, adaptation and retention. |
| A1 (8434) explicit dynamics | Use known Lean transition instead of learning a duplicate checker. |
| A2 (9093) latent dynamics | Persistent latent research state, with formal observations as anchors. |
| A3 (9958) value sufficient | Search targets and reanalysis; evaluate real solver success, not latent fit alone. |
| A4 (10800) JEPA | Auxiliary prediction of unknown mathematical representations, with anti-collapse and exact discrete targets. |
| A5 (11226) AR interaction | Constructor dependency order and exact prefix context, not lossy visual codec. |
| A6 (11699) diffusion/flow | Iterative completion inspiration; no continuous diffusion as formal expression authority. |
| A7 (12017) action-conditioned | Separate proposed construction, execution and actual resulting structure. |
| A8 (12502) geometry | Representation changes with justified equivariance; no arbitrary spatial coordinate assumptions. |
| A9 (13016) graph/physics | Typed relation dynamics and known-rule/learned-choice separation. |
| A10 (14086) symbolic/program | Typed executable program generation, counterexample-guided revision. |
| A11 (14249) persistence/adaptation | Distinct internal/research/knowledge update clocks and branch-local state. |

Key source records: G147/PNA lines 4109–4116; Graphormer/GraphGPS 4221–4230; GraphMAE 4232–4240; Set Transformer 8226–8231; AlphaFold2 8261–8270; graph-network edge update C14.message and 17319–17336; recurrent adjoint C04.recurrent 15180–15199; C07.residual 16654–16670; attention execution 16278–16308; I-JEPA 10846–10874; MaskGIT 3727–3735; TTT/Titans/MIRAS 3341–3369; HER 7045–7053; AlphaZero/MuZero 10619–10631; WorldCoder 14182–14215; C20 persistence/time-scale 15687–15720; C10.value-statistic 19482–19501; C22 activation memory 21163–21177; design/combination boundaries 22219–22230 and 22379–22421. The handbook itself distinguishes original evidence from mathematical derivations and unverified fields. External results are not transferred as performance claims.

Selected next mechanisms, in one architecture:
1. Open typed construction decoder and shared structural generation objectives (C01/C02/C14/C17). Replace finite tactic restriction with an extensible formal grammar; retain exact executor.
2. Structural transport and equivalence supervision (C03/C14): transport only under certified maps; keep multiplicity and binder scope.
3. Persistent gated cognition and adaptive computation (C04/C08/C20): separate internal thought, formal action and knowledge update times; current recursion gates are not halting.
4. Hierarchical active structure and nonlocal access (C06/C12): dynamic abstractions with exact expansion and global read; no universal fixed-size summary.
5. Replay and certified hindsight (C18/C10): relabel actual achieved judgments under their contexts, store shared proof DAGs, reanalyse when knowledge grows; no fabricated positive labels.
6. Cost-conditioned value (C09/C10/C16): define F(b)=Pr(C_solve<=b); use solved observations and right-censored search failures, conditioned on policy and budget. Scalar BCE currently remains.
7. Exact execution optimization (C06/C22): batch by graph/work, blockwise matrix products, cache only unchanged exact expressions; profile compute and memory independently from task success.
8. Optional later online fast weights (C20/C21): only branch-local learned strategy adaptation, never mathematical truth storage. Introduce when useful; avoid redundant second model.

The full project goals also retain cross-logic construction, Mathlib import, human-language exchange and long-horizon autonomous mathematical discovery. None are established by the relation-state experiment.

### v0.5 measured evidence

Fresh random initialization (no old weight compatibility), RTX 4060 Laptop CUDA, 128 width / 4 heads / 6 recurrent iterations / 16384 feature buckets. 8192 synthetic structures, 8192 construction tasks, 50258 masked edges, 172 optimizer steps, four epochs. Final validation 248/256 (96.875%) optimal choice; deeper 233/256 (91.015625%); multi-edge completion 47.42% and 35.51%, respectively. The multi-edge metric is not directly comparable with v0.4 single-edge completion. Training-loop total 67.37 s excluding validation and IO. Maximum measured peak allocation 1,605,565,440 bytes. More edge-state memory and more supervised holes are real costs.

Independent seed 43, depth 32, arity 5: 497/512 complete derivations (97.07%), 414/429 nontrivial (96.50%), optimal height 434/512 (84.77%), uniform 33/512. Previous v0.4 same task stream: 476/512, 393/429, 395/512 respectively. The training budgets and architecture interventions differ; this is not an isolated causal ablation. Synthetic evaluation cost 8.52 s for neural derivations. Multi-edge completion on separate heldout graphs 29.01% across 5812 masked incidences.

Formal Lean bootstrap 12/12; abstraction 4/12 proved, six unknown, two rejected, zero environment errors. Abstraction invalid action rate 82.77%, worse than previous recorded 73.16%; candidate generator/search remains a major bottleneck. Independent generated Lean evaluation 12/12, zero teacher steps and environment errors, 108 exact steps and 10 neural states, wall 4.40 s. Previous small test 10/12. These are not public benchmark scores or model-only reasoning results. Proof generation, abstraction and search semantics remain those of the existing Lean executor.

Run directories: runs/pretrain-v05-relations, runs/structure-eval-v05, runs/formal-v05, runs/formal-eval-v05. A later grouped matrix-product pointer implementation passed CUDA smoke; full formal train/evaluation was performed before that execution-only change. Architecture v0.5 requires fresh training/checkpoint; previous checkpoints remain historical experiment artifacts, not compatibility targets.

Matched formal v0.5 uniform-policy ablation: runs/formal-eval-v05-uniform-matched versus runs/formal-eval-v05. All 12 task keys are identical; same checkpoint, library, seed, depth, arity, worker count, deadline and expansion budget. Both solve 12/12 with zero teacher steps and environment errors. Neural: 118 resource steps, zero invalid actions, 4.40 s. Uniform: 184 resource steps, 61 invalid actions (33.15%), 5.33 s. Search-step reduction 35.87%. Wall times are single runs, not statistically established speedup; neither result establishes public benchmark performance. The exact-execution change is shared by both policies.

Mathlib v4.19.0 upstream clone installed under .cache/mathlib4 at commit c44e0c8ee63ca166450922a373c7409c5d26b00b; its toolchain matches Lean 4.19.0. The tagged source confirms MATHLIB_CACHE_DIR. Official Lake cache acquisition started with the project-local cache configuration; full dependency/cache installation and miniF2F evaluation are not yet verified.

### Native type-directed construction

The handbook review (2026-11-27 snapshot, 22,422 lines) selects native structural carriers and message passing (C01, C14; GGNN, GIN, PNA, Graphormer/GPS), dependency-aware discrete generation (C09, C17; MaskGIT, WorldCoder), exact environment interaction and search (C16; AlphaZero/MuZero), and self-supervised structural learning (C03; GraphMAE, I-JEPA). C04 and C20 (TTT/Titans/MIRAS) inform branch-local recurrent state; C10, C18 and HER inform verified feedback and replay. This is relevance-filtered reading, not a claim that every paper or the latest scheduled version has been read. Vision and game benchmark numbers do not establish mathematical performance.

Use the Lean environment as the single authority for the constructors of the focused target's weak-head-normalized inductive family. Export each constructor declaration type through the existing shared expression DAG. Expose each as a dynamic reference in the same candidate interface as local and retrieved declarations. Application opens dependent residual goals; binding introduction is lambda construction. Local eliminations are generated only for visible inductive references. Keep general solvers, rather than defining the mathematical vocabulary by tactic names. Do not treat a constructor proposal as a proof of an indexed target: Lean resolves its constraints during execution. Exact identity and reflexivity retain deterministic shortcuts. One application proposal per reference avoids duplicated exact/application actions. The grammar can now use constructors of previously unenumerated user-defined inductive families; it is not yet unrestricted expression/program synthesis.

The incremental export uses O(D + L) work and storage apart from native type normalization and expression hashing, where D is the unique exported constructor-type DAG size and L the visible local context size. Learned graph attention costs remain separate. A single constructor is not generally sufficient for indexed types. Failed actions may supervise search preference but unsolved goals do not establish falsity. Future goal relabeling requires certified achieved judgments in context; cost-distribution learning requires censored resource observations. Persistent hidden state must be branch-local, not a second formal knowledge store.

#### Rejected-action learning

Collect only executed rejected actions, grouped by the identity of the candidate set in the observed state. For logits z and rejected indices I, use L_reject = logsumexp(z) - logsumexp(z[j] for j outside I). This penalizes total rejected probability mass without claiming the remaining actions are solutions. O(A) per observed candidate set, no pairwise comparison or extra network. Omit the rejection term when every active candidate was rejected: retrieval widening may expose further actions. Merge rejection feedback with a successful-path example when both refer to the same observation/candidate set. Do not assign a value target to rejection-only examples. Positive policy and bounded-search value supervision remain separate. No timeouts or unexplored actions become rejection labels.

## Exact structural research executor and abstraction transport

The finite atomic Horn fragment uses the existing incidence-based closure as its sole exact reachability authority. A native Expr DAG telescope is decoded into universally quantified atoms, facts and nondependent inference premises; binder indices preserve scope. Reachable goals produce a shared let-bound derivation, and unreachable propositional goals admit a Boolean valuation assigning True to the closure and False to its complement. Each rule is satisfied under this valuation, which gives a Lean proof of negation. The certificate is independently elaborated and replayed. Neither the task generator nor its witness is used at evaluation. Unsupported dependent or non-Horn structures continue through the general executor. The closure and certificate construction take linear work in the input incidence and emitted certificate sizes. Object-valued Type tasks reuse the same derivation generator; they produce definitions rather than theorem declarations. New CLI families object/refutation/research supplement the existing three-family mixed stream without changing the neural architecture or its training interface.

Generalization now supports multiple closed holes using native dependent substitution and Meta.check. The same transformation is applied to the source proof or definition body as a first exact attempt (sl_lift); unsuccessful transports leave ordinary search available. The candidate generator considers both source sides, joint and single holes, excludes raw sort holes, prioritizes value holes, and canonicalizes pattern binder labels. Object-derived abstractions retain construct intent. These are conjecture constructors and proof-producing transport attempts, not an assertion that every syntactic abstraction is mathematically true. The catalog memoizes immutable declaration projections only during the active search batch; it clears references at batch completion and does not introduce a persistent second knowledge store.

Evidence: runs/research-families-v05 versus runs/research-families-closure-v05, identical 10 task keys, uniform policy, no teacher, 387 versus 52 actual tactic attempts, 8/10 versus 10/10 solved, two refutations and two object constructions certified. The executor underwent concurrent changes, so this is not an isolated causal ablation. Six Horn certificates (two each of derivation, object and refutation) were one-step certificates without extra axioms. A separate depth-3 catalog-enabled run (runs/research-catalog-v05) solved 10/10, 19 premise retrieval pages, 13 widening steps, zero environment errors; the broad search still generated invalid actions. Abstraction diagnostic runs/abstraction-lift-v05: the original twelve proposals plus a joint literal generalization produced five proofs, two rejected candidates and six unknowns. Two source proof transports succeeded in one step; the extra joint abstraction was certified with omega. The prior twelve alone remained four solved; no claim of higher success on the same abstraction set. All formal outputs are relative to the Lean kernel and imported axioms.

Public evaluation importer supports explicit --import-module overrides, preserving non-import header commands, original theorem binders, source denominator and original/effective header records. The pinned miniF2F test was re-exported with import Mathlib (one old import module is absent in v4.19.0), 225/244 exported, SHA256 9ff3d2ce9625e25eb1b6df3768ee01cc7ad0de8e3e289328a6183105f1768fcc. This is a header adaptation, not an unmodified upstream environment; 19 upstream commented-out problems remain excluded. All eight pinned Mathlib dependency repositories and official ProofWidgets v0.0.57 release were acquired. Official Mathlib cache acquisition was restarted in the E-drive project cache; full import, catalog export and public proof evaluation remain separate unfinished acceptance gates.

#### Measured execution, 2026-12-04

The joint implementation (including concurrent multi-hole abstraction and proof lifting changes) passed Lean smoke and constructed forall (A B : Type), A -> Sum B A through the native Sum.inr reference: 18 attempted actions, 12 rejected, five proof steps, zero teacher steps, no axioms, 4.20 s search. CUDA training initialized from pretrain-v05-relations: mixed 12/12 with witness bootstrap (7.94% invalid actions); unassisted abstraction 8/12 (65.71% invalid actions, one ill-formed conjecture, three expansion limits). Independent mixed evaluation without retrieval library: 11/12 (logic 3/4, arithmetic 4/4, construction 4/4), 69.09% invalid actions, one expansion limit, no environment errors. This is a small joint-version experiment, not an isolated rejected-action loss ablation; the earlier 12/12 independent result was higher. These runs do not establish generalization across mathematics.

Run directories: runs/native-ctor-v06-sum, runs/formal-v06-native-feedback, runs/eval-v06-native-feedback. The relation network remains the existing v0.5 architecture. General recursive program generation, branch-persistent neural state, certified hindsight relabeling and resource-conditioned value distributions are not implemented by this change.

Mathlib installation acceptance: all 6641 official cache files were acquired, and Mathlib.olean was unpacked on E. The actual official CLI ran a one-worker CPU uniform-policy diagnostic on the first five exported miniF2F test items (runs/minif2f-v419-smoke, horizon 64, 120 s request/deadline settings, adapted import Mathlib header). All five elaborated, zero environment errors; one certified proof (mathd_numbertheory_3, apply Eq.refl), four unknown (three expansion limits and one exhausted frontier). 215 attempted actions, 78.14% invalid, 34.12 s wall. This is a five-item integration diagnostic, not a full miniF2F score. Mathlib's hint tactic can admit a goal when no registered tactic fully solves it; do not treat hint completion as proof. Any future registry adapter must replay actual proof-producing actions through the same kernel authority. Full Mathlib declaration projection and full benchmark evaluation remain outstanding.
