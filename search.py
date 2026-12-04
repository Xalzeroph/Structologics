"""One frontier for native construction, open terms, thought and acquisition."""
from collections import deque
from dataclasses import dataclass
from itertools import count, islice
from queue import Empty, SimpleQueue
import heapq
import math
import random
import time

import torch

from math_environment import actions, premise_actions, RejectedConjecture
from structural_core import Graph, Program, carry_circuits


@dataclass(eq=False, slots=True)
class Decision:
    id: int
    observation: Graph
    candidates: tuple
    prefix: "Trace | None"
    frame: object
    logp: tuple
    value: float
    cost: float

    @property
    def depth(self):
        return self.prefix.decision.depth + 1 if self.prefix else 1


@dataclass(eq=False, slots=True)
class Trace:
    decision: Decision
    index: int
    log_probability: float
    work: float

    def path(self):
        trace, result = self, []
        while trace is not None:
            result.append(trace)
            trace = trace.decision.prefix
        return result[::-1]


@dataclass(frozen=True, slots=True)
class Example:
    decision: Decision
    target: int | None = None
    solved: float | None = None
    rejected: tuple = ()


class Page:
    """A persistent, lazily expanded evidence view, shared by identical branches."""
    def __init__(self, graph, stream, head, size, active=(), source=None):
        self.graph, self.stream, self.head = graph, stream, head
        self.size, self.active = size, active
        self.following = None
        self.source = source

    @property
    def more(self):
        return self.head is not None

    def advance(self):
        if self.following is None and self.source is not None:
            base = self.source.advance()
            records = base.active[len(self.active):]
            graph = self.graph.with_premises(tuple((r.name, r.graph) for r in records))
            self.following = Page(graph, base.stream, base.head, base.size,
                                  base.active, source=base)
        if self.following is None:
            records = (self.head, *islice(self.stream, self.size - 1))
            graph = self.graph.with_premises(tuple((r.name, r.graph) for r in records))
            self.following = Page(graph, self.stream, next(self.stream, None),
                                  self.size, self.active + records)
        return self.following

    def install(self, program):
        return Page(program.observe(self.graph, install=True), self.stream, self.head,
                    self.size, self.active, source=self.source or self)


@dataclass(frozen=True, slots=True)
class Event:
    node: object
    program: Program | None
    page: Page
    decision: Decision
    index: int


def interleave(*streams):
    """One fair lazy knowledge stream; do not materialize the catalog."""
    active = deque(map(iter, streams))
    seen = set()
    while active:
        stream = active.popleft()
        try:
            item = next(stream)
        except StopIteration:
            continue
        active.append(stream)
        if item.name not in seen:
            seen.add(item.name)
            yield item


class Search:
    def __init__(self, env, task, args):
        self.env, self.task, self.args = env, task, args
        self.root = self.root_decision = None
        self.frontier = []
        self.serial = count()
        self.attempts = self.invalid = self.teacher_steps = 0
        self.exact_steps = self.neural_states = self.thought_steps = 0
        self.construction_steps = self.widen_steps = self.retrieval_pages = self.operator_installs = 0
        self.probes = self.refutation_probes = self.discoveries = 0
        self.proof = self.finished = self.error = self.stop_reason = self.rejection = None
        self.examples, self.decisions, self.events, self.sampled = [], [], [], []
        self.rejected_actions = {}
        self.native_rejections = set()
        self.winner = None
        self.started = time.perf_counter()
        self.work = {}

    def teacher_edge(self, node, action):
        depth = len(node.path)
        return (self.args.teacher and depth < len(self.task.witness)
                and node.path == tuple(self.task.witness[:depth])
                and action == self.task.witness[depth])

    @staticmethod
    def kind(action):
        return action.split(" ", 1)[0] if action in ("think", "more", "open", "open_operator", "open_probe", "open_refutation", "open_discovery", "install", "submit") or action.startswith("emit ") else "native"

    def observe_cost(self, kind, elapsed):
        n, total = self.work.get(kind, (0, 0.))
        self.work[kind] = n + 1, total + elapsed

    def estimate(self, kind, fallback):
        n, total = self.work.get(kind, (0, 0.))
        return total / n if n else fallback

    def insert(self, node, program, page, decision):
        prefix = decision.prefix
        cumulative = prefix.log_probability if prefix else 0.
        previous_work = prefix.work if prefix else 0.
        if self.args.strategy == "sample":
            indices = (random.choices(range(len(decision.logp)),
                       weights=[math.exp(x) for x in decision.logp])[0],)
        else:
            indices = range(len(decision.logp))
        for i in indices:
            action = decision.candidates[i]
            cost = previous_work + decision.cost + self.estimate(self.kind(action), decision.cost)
            priority = cumulative + decision.logp[i] + math.log(max(decision.value, 1e-12)) - math.log(max(cost, 1e-12))
            if self.args.strategy == "frontier" and self.teacher_edge(node, action):
                priority = math.inf
            heapq.heappush(self.frontier, (-priority, next(self.serial),
                           Event(node, program, page, decision, i)))

    def trace(self, event, elapsed):
        d, p = event.decision, event.decision.prefix
        return Trace(d, event.index, (p.log_probability if p else 0.) + d.logp[event.index],
                     (p.work if p else 0.) + d.cost + elapsed)

    def record(self, event, outcome, elapsed, submitted=None):
        action = event.decision.candidates[event.index]
        self.observe_cost(self.kind(action), elapsed)
        self.events.append(dict(type="outcome", decision=event.decision.id, index=event.index,
                                outcome=outcome, seconds=elapsed, submitted=submitted))
        trace = self.trace(event, elapsed)
        if self.args.strategy == "sample":
            self.sampled.append(trace)
        return trace

    def pop(self):
        while self.frontier:
            event = heapq.heappop(self.frontier)[-1]
            action = event.decision.candidates[event.index]
            if self.args.strategy!="frontier" or (event.node.handle,action) not in self.native_rejections:
                break
        else:
            return None
        kind = self.kind(action)
        if kind == "think":
            self.thought_steps += 1
        elif kind == "more":
            self.widen_steps += 1
        elif kind in ("open", "open_operator", "open_probe", "open_refutation", "open_discovery", "install", "emit"):
            self.construction_steps += 1
        else:
            self.attempts += 1
            self.exact_steps += int(len(event.decision.candidates) == 1)
            self.teacher_steps += int(self.teacher_edge(event.node, action))
        return event

    @property
    def resource_steps(self):
        return self.attempts + self.widen_steps + self.thought_steps + self.construction_steps

    def done(self):
        return (self.proof is not None or self.error is not None or self.stop_reason is not None
                or self.resource_steps >= self.args.horizon
                or time.perf_counter() - self.started >= self.args.seconds)

    def reject(self, event):
        if self.args.command == "train":
            self.rejected_actions.setdefault(event.decision, set()).add(event.index)

    def finish(self):
        self.finished = time.perf_counter()
        if self.stop_reason is None:
            self.stop_reason = ("solved" if self.proof is not None else
                                "environment_error" if self.error else
                                "expansion_limit" if self.resource_steps >= self.args.horizon else
                                "deadline" if self.finished-self.started >= self.args.seconds else
                                "frontier_exhausted")
        if self.args.command == "train":
            positives = {t.decision: t.index for t in self.winner.path()} if self.winner else {}
            actual_return = float(self.proof is not None)
            keys = dict.fromkeys((*positives, *self.rejected_actions,
                                  *([self.root_decision] if self.root_decision is not None and not self.error else ())))
            for decision in keys:
                bad = self.rejected_actions.get(decision, ())
                rejected = tuple(sorted(bad)) if len(bad) < len(decision.candidates) else ()
                target = positives.get(decision)
                solved = actual_return if decision is self.root_decision and not self.error else None
                if target is not None or rejected or solved is not None:
                    self.examples.append(Example(decision, target, solved, rejected))
        self.frontier.clear()
        for decision in self.decisions:
            decision.frame = None

    def event_rows(self):
        ids = {}
        context = dict(task=self.task.key, actor_version=self.args.actor_version,
                       model_generation=self.args.model_generation,
                       library_size=len(getattr(self.env,"lemmas",{})), strategy=self.args.strategy)
        for d in self.decisions:
            g = d.observation
            if g not in ids:
                ids[g] = len(ids)
                yield {**context, "type": "observation", "id": ids[g], "graph": g.wire()}
            yield {**context, "type": "decision", "id": d.id, "observation": ids[g],
                   "parent": [d.prefix.decision.id, d.prefix.index] if d.prefix else None,
                   "candidates": d.candidates, "proposal_logp": d.logp,
                   "value": d.value, "score_seconds": d.cost}
        for event in self.events:
            yield {**context, **event}
        for task in getattr(self.env,"questions",()):
            from dataclasses import asdict
            yield {**context,"type":"generated_question","problem":asdict(task)}
        yield {**context, "type": "terminal", "solved": self.proof is not None,
               "error": self.error, "rejection": self.rejection, "seconds": self.finished-self.started,
               "winner": [self.winner.decision.id,self.winner.index] if self.winner else None}

    def result(self):
        end = self.finished or time.perf_counter()
        return dict(name=self.task.name, key=self.task.key,
                    statement=self.task.statement, family=self.task.family,
                    intent=self.task.intent, target=self.task.target,
                    solved=self.proof is not None,
                    proved=self.proof is not None and self.task.intent == "prove",
                    status=({"prove": "proved", "refute": "refuted", "construct": "constructed"}[self.task.intent]
                            if self.proof is not None else ("rejected" if self.rejection else
                                                          "environment_error" if self.error else "unknown")),
                    rejection=self.rejection, axioms=list(self.env.axioms) if self.proof is not None else None,
                    steps=self.attempts, invalid=self.invalid, widen_steps=self.widen_steps,
                    thought_steps=self.thought_steps, construction_steps=self.construction_steps,
                    operator_installs=self.operator_installs, probes=self.probes,
                    refutation_probes=self.refutation_probes, discoveries=self.discoveries,
                    retrieval_pages=self.retrieval_pages, resource_steps=self.resource_steps,
                    seconds=max(0., end-self.started), error=self.error, stop_reason=self.stop_reason,
                    teacher_steps=self.teacher_steps, exact_steps=self.exact_steps, neural_states=self.neural_states,
                    proof=list(self.proof) if self.proof is not None else None,
                    proof_length=len(self.proof) if self.proof is not None else None,
                    library_reuse=bool(self.proof and any(
                        a.startswith(("apply sl_", "exact sl_")) and
                        a.split(" ", 1)[1][3:] in self.env.lemmas for a in self.proof)))


def initial_page(s, node, library, previous=None):
    graph = carry_circuits(node.graph, previous) if previous is not None else node.graph
    if s.args.no_library or not s.args.premises:
        return Page(graph, iter(()), None, 0)
    streams = [library.iter_retrieve(node.graph, s.env.lemmas)]
    if library.catalog:
        streams.append(library.catalog.iter_retrieve(node.graph, s.task.imports))
    stream = interleave(*streams)
    return Page(graph, stream, next(stream, None), s.args.premises)


def prepare(s, node, program, page):
    graph = page.graph
    if program is None:
        candidates = (*actions(node, page.active), "open", "open_operator", "open_probe", "open_refutation", "open_discovery", "think")
        if not node.path and s.task.statement.startswith("sl_abstract "):
            candidates += ("exact sl_lift " + s.task.statement.removeprefix("sl_abstract "),)
        if s.args.teacher:
            i = len(node.path)
            if i < len(s.task.witness) and node.path == tuple(s.task.witness[:i]):
                candidates += (s.task.witness[i],)
    else:
        candidates = (*program.choices(graph), "think") if program.pending else ("install" if program.kind == "operator" else "submit", "think")
        graph = program.observe(graph)
    if page.more:
        candidates += ("more",)
    if s.args.strategy == "frontier" and program is None:
        candidates = tuple(a for a in candidates if (node.handle,a) not in s.native_rejections)
    return graph, tuple(dict.fromkeys(candidates))


def mixed_log_probs(logits, epsilon):
    """Normalize each actual candidate domain, including exploration.

    Padding is never a candidate. In particular, logaddexp(-inf, -inf)
    at padded positions has undefined derivatives even when its result
    is discarded later.
    """
    result = []
    for scores in logits:
        scores = scores.float()
        logp = scores.log_softmax(0)
        if epsilon == 1.:
            logp = torch.full_like(logp, -math.log(scores.numel()))
        elif epsilon:
            uniform = -math.log(scores.numel()) + math.log(epsilon)
            logp = torch.logaddexp(logp + math.log1p(-epsilon),
                                  logp.new_full((), uniform))
        result.append(logp)
    return result

def score(model, ready, args):
    if not ready:
        return
    started = time.perf_counter()
    prepared = [prepare(s, node, program, page) for s, node, program, page, trace in ready]
    obs = [p[0] for p in prepared]
    aa = [p[1] for p in prepared]
    frames = [r[4].decision.frame if r[4] else None for r in ready]
    if args.policy == "neural":
        with torch.inference_mode():
            logits, values, frames = model(obs, aa, recurrence=1, frames=frames, return_frames=True)
            scores = mixed_log_probs(logits, args.exploration)
            logp = torch.cat(scores).cpu().split([len(a) for a in aa])
            logp = [tuple(row.tolist()) for row in logp]
            vals = values.float().sigmoid().cpu().tolist()
    else:
        logp = [(-math.log(len(a)),) * len(a) for a in aa]
        vals = [1.] * len(aa)
    charge = (time.perf_counter()-started) / len(ready)
    for (s, node, program, page, prefix), (graph, a), p, v, frame in zip(
            ready, prepared, logp, vals, frames):
        d = Decision(len(s.decisions), graph, a, prefix, frame, tuple(p[:len(a)]), v, charge)
        s.decisions.append(d)
        s.neural_states += int(args.policy == "neural")
        if s.root_decision is None:
            s.root_decision = d
        s.insert(node, program, page, d)


def run_batch(envs, tasks, model, args, pool, library):
    """Completion-driven native execution and batched independent ready reads."""
    if library.catalog:
        library.catalog.clear_active_graphs()
    searches = [Search(e, t, args) for e, t in zip(envs, tasks)]
    lemmas = () if args.no_library else library.ordered
    completed = SimpleQueue()
    pending = {}
    ready, idle = [], []

    def dispatch(s, event, fn, *operands):
        started = time.perf_counter()
        future = pool.submit(fn, *operands)
        pending[future] = (s, event, started)
        future.add_done_callback(completed.put)

    for s in searches:
        if s.task.key in library.entries and not args.no_library:
            s.error = "evaluation target overlaps the proof library"
            s.stop_reason = "library_overlap"
            s.finish()
        else:
            dispatch(s, None, s.env.start, s.task, lemmas)

    while pending or ready or idle:
        # Block only when there is no immediately ready CPU/GPU work.
        if pending and not ready and not idle:
            arrivals = [completed.get()]
        else:
            arrivals = []
        while True:
            try:
                arrivals.append(completed.get_nowait())
            except Empty:
                break
        for future in arrivals:
            s, event, started = pending.pop(future)
            elapsed = time.perf_counter()-started
            try:
                result = future.result()
                if event is None:
                    s.root = result
                    ready.append((s, result, None, initial_page(s, result, library), None))
                else:
                    child, won = result
                    action = event.decision.candidates[event.index]
                    submitted = event.program.submission(event.node.graph, len(event.node.path)) if action == "submit" else action
                    trace = s.record(event, "certified" if won else "accepted" if child is not None else "rejected",
                                     elapsed, submitted)
                    if child is None:
                        s.invalid += 1
                        s.reject(event)
                        if args.strategy == "frontier":
                            s.native_rejections.add((event.node.handle,submitted))
                        if args.strategy == "sample":
                            s.stop_reason = "sample_rejected"
                    elif won:
                        s.proof = child.path
                        s.winner = trace
                    else:
                        ready.append((s, child, None, initial_page(s, child, library, event.page.graph), trace))
            except RejectedConjecture as exc:
                s.rejection = str(exc)
                s.stop_reason = "invalid_conjecture"
            except TimeoutError as exc:
                if event is not None:
                    s.record(event, "timeout", elapsed)
                s.stop_reason = "lean_timeout"
                if event is None:
                    s.error = str(exc)
            except Exception as exc:
                if event is not None:
                    s.record(event, "environment_error", elapsed)
                s.error = f"{type(exc).__name__}: {exc}"
            idle.append(s)
        score(model, [r for r in ready if not r[0].done()], args)
        ready.clear()
        current, idle = idle, []
        for s in current:
            if s.done() or not s.frontier:
                s.finish()
                continue
            event = s.pop()
            if event is None:
                s.finish()
                continue
            action = event.decision.candidates[event.index]
            kind = s.kind(action)
            if kind in ("think", "more", "open", "open_operator", "open_probe", "open_refutation", "open_discovery", "install", "emit"):
                started = time.perf_counter()
                node, program, page = event.node, event.program, event.page
                if kind == "more":
                    page = page.advance()
                    s.retrieval_pages += 1
                elif kind == "open":
                    program = Program()
                elif kind == "open_operator":
                    program = Program.operator()
                elif kind in ("open_probe", "open_refutation", "open_discovery"):
                    program = Program(kind=kind.removeprefix("open_"))
                elif kind == "install":
                    page = page.install(program)
                    program = None
                    s.operator_installs += 1
                elif kind == "emit":
                    program = program.emit(action)
                trace = s.record(event, "advanced", time.perf_counter()-started)
                ready.append((s, node, program, page, trace))
                idle.append(s)
            else:
                submitted = event.program.submission(event.node.graph, len(event.node.path)) if kind == "submit" else action
                if kind == "submit":
                    s.probes += int(event.program.kind == "probe")
                    s.refutation_probes += int(event.program.kind == "refutation")
                    s.discoveries += int(event.program.kind == "discovery")
                dispatch(s, event, s.env.expand, event.node, submitted,
                         int(s.task.key[:16],16) if s.args.auto_curriculum else None)
    if library.catalog:
        library.catalog.clear_active_graphs()
    return searches
