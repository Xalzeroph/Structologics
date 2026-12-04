"""Whole-state Levin-style search and verified expert targets."""
from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import count
import heapq
import math
import time
import torch
from math_environment import actions
from structural_core import Graph


@dataclass(frozen=True, slots=True)
class Example:
    observation: Graph
    candidates: tuple
    target: int | None
    solved: float


@dataclass(frozen=True, slots=True)
class Trace:
    parent: "Trace | None"
    example: Example
    log_probability: float
    depth: int

    def examples(self):
        result, trace = [], self
        while trace is not None:
            result.append(trace.example)
            trace = trace.parent
        result.reverse()
        return result


class Search:
    def __init__(self, env, task, args):
        self.env, self.task, self.args = env, task, args
        self.root = self.root_candidates = self.root_observation = None
        self.frontier = []
        self.serial = count()
        self.attempts = self.invalid = self.teacher_steps = 0
        self.exact_steps = self.neural_states = 0
        self.proof = self.finished = self.error = None
        self.examples = []
        self.observations = []
        self.started = time.perf_counter()

    def teacher_edge(self, node, action):
        witness = self.task.witness
        depth = len(node.path)
        return (self.args.teacher and depth < len(witness)
                and node.path == tuple(witness[:depth]) and action == witness[depth])

    def insert(self, node, observation, candidates, log_probabilities, value, trace):
        base = trace.log_probability if trace else 0.
        depth = trace.depth + 1 if trace else 1
        for i, logp in enumerate(log_probabilities):
            cumulative = base + logp
            # Levin ordering on the enumerated action tree; predicted success is
            # secondary, never a correctness condition or pruning threshold.
            priority = cumulative - math.log(depth)
            if self.teacher_edge(node, candidates[i]):
                priority = math.inf
            heapq.heappush(self.frontier, (-priority, -value, next(self.serial),
                                           node, observation, candidates, i, trace, cumulative, depth))

    def pop(self):
        _, _, _, node, observation, candidates, i, trace, cumulative, depth = heapq.heappop(self.frontier)
        self.attempts += 1
        self.exact_steps += int(len(candidates) == 1)
        if self.teacher_edge(node, candidates[i]):
            self.teacher_steps += 1
        return node, observation, candidates, i, trace, cumulative, depth

    def done(self):
        return (self.proof is not None or self.error is not None
                or self.attempts >= self.args.horizon
                or time.perf_counter() - self.started >= self.args.seconds)

    def result(self):
        end = self.finished or time.perf_counter()
        return dict(name=self.task.name, key=self.task.key,
                    statement=self.task.statement, family=self.task.family,
                    proved=self.proof is not None,
                    status="proved" if self.proof is not None else
                    ("environment_error" if self.error else "unknown"),
                    steps=self.attempts, invalid=self.invalid,
                    seconds=end-self.started, error=self.error,
                    teacher_steps=self.teacher_steps, exact_steps=self.exact_steps, neural_states=self.neural_states,
                    proof=list(self.proof) if self.proof is not None else None,
                    proof_length=len(self.proof) if self.proof is not None else None,
                    library_reuse=bool(self.proof and any("sl_" in a for a in self.proof)))


def score(model, ready, args, library):
    if not ready:
        return
    retrieved = [library.retrieve(node.graph,s.env.lemmas,args.premises)
                 + (library.catalog.retrieve(node.graph,s.task.imports,args.premises)
                    if library.catalog and not args.no_library else ())
                 for s,node,_ in ready]
    aa = [actions(node,lemmas) for (_,node,_),lemmas in zip(ready,retrieved)]
    obs = [node.graph.with_premises(tuple((l.name,l.graph) for l in lemmas))
           if len(a)>1 else node.graph
           for (_,node,_),lemmas,a in zip(ready,retrieved,aa)]
    log_probs = [[-math.log(len(a))]*len(a) if a else [] for a in aa]
    vals = [1.]*len(aa)
    uncertain = [i for i,a in enumerate(aa) if len(a)>1]
    if args.policy == "neural" and uncertain:
        with torch.inference_mode():
            logits,v = model([obs[i] for i in uncertain], [aa[i] for i in uncertain])
            eps=args.exploration
            values=v.float().sigmoid().cpu().tolist()
            for j,i in enumerate(uncertain):
                x=logits[j]
                logp=x.float().log_softmax(-1)
                if eps==1.:
                    logp=torch.full_like(logp,-math.log(x.numel()))
                elif eps>0.:
                    logp=torch.logaddexp(logp+math.log1p(-eps),logp.new_full((),math.log(eps)-math.log(x.numel())))
                log_probs[i]=logp.cpu().tolist()
                vals[i]=values[j]
                ready[i][0].neural_states+=1
    for (s, node, trace), graph, a, p, v in zip(ready, obs, aa, log_probs, vals):
        if args.command == "train":
            s.observations.append((graph, a))
        if not node.path:
            s.root_candidates = a
            s.root_observation = graph
        s.insert(node, graph, a, p, v, trace)


def run_batch(envs, tasks, model, args, pool, library):
    """Event-driven CPU branches, ready-state GPU batches, one call per session."""
    searches = [Search(e, t, args) for e, t in zip(envs, tasks)]
    lemmas = () if args.no_library else tuple(library.entries.values())
    pending = {pool.submit(s.env.start, s.task, lemmas): (s, None) for s in searches}
    for s in searches:
        s.started = time.perf_counter()
    while pending:
        completed, _ = wait(pending, return_when=FIRST_COMPLETED)
        ready, idle = [], []
        for future in completed:
            s, edge = pending.pop(future)
            try:
                result = future.result()
                if edge is None:
                    s.root = result
                    ready.append((s, result, None))
                else:
                    node, observation, candidates, i, trace, cumulative, depth = edge
                    child, won = result
                    if child is None:
                        s.invalid += 1
                    else:
                        step = Example(observation, candidates, i if len(candidates)>1 else None, 1.)
                        next_trace = Trace(trace, step, cumulative, depth)
                        if won:
                            s.proof = child.path
                            s.examples = next_trace.examples()
                        else:
                            ready.append((s, child, next_trace))
            except Exception as exc:
                s.error = f"{type(exc).__name__}: {exc}"
            idle.append(s)
        score(model, [r for r in ready if not r[0].done()], args, library)
        for s in idle:
            if s.done() or not s.frontier:
                s.finished = time.perf_counter()
                if s.proof is None and s.root_candidates and not s.error:
                    s.examples = [Example(s.root_observation, s.root_candidates, None, 0.)]
                continue
            edge = s.pop()
            node, _, candidates, i, _, _, _ = edge
            pending[pool.submit(s.env.expand, node, candidates[i])] = (s, edge)
    return searches
