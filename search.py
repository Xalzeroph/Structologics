"""Whole-state construction search with lazy, fair knowledge activation."""
from collections import deque
from dataclasses import dataclass, replace
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import count, islice
import heapq
import math
import time
import torch
from torch.nn.utils.rnn import pad_sequence

from math_environment import actions,premise_actions,RejectedConjecture
from structural_core import Graph


@dataclass(frozen=True, slots=True)
class Example:
    observation: Graph
    candidates: tuple
    target: int | None
    solved: float | None
    rejected: tuple[int,...] = ()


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


@dataclass(frozen=True, slots=True)
class Action:
    node: object
    observation: Graph
    candidates: tuple
    index: int
    trace: Trace | None
    log_probability: float
    depth: int


@dataclass(frozen=True, slots=True)
class Widen:
    node: object
    trace: Trace | None
    stream: object
    log_mass: float
    depth: int


def interleave(*streams):
    """Fairly merge lazy knowledge sources; no full materialization."""
    active = deque(map(iter,streams))
    while active:
        stream = active.popleft()
        try:
            yield next(stream)
        except StopIteration:
            continue
        active.append(stream)


class Search:
    def __init__(self, env, task, args):
        self.env, self.task, self.args = env, task, args
        self.root = self.root_candidates = self.root_observation = None
        self.frontier = []
        self.serial = count()
        self.attempts = self.invalid = self.teacher_steps = 0
        self.exact_steps = self.neural_states = 0
        self.widen_steps = self.retrieval_pages = 0
        self.proof = self.finished = self.error = None
        self.stop_reason = None
        self.rejection = None
        self.examples = []
        self.rejected_actions = {}
        self.observations = []
        self.started = time.perf_counter()

    def teacher_edge(self, node, action):
        witness = self.task.witness
        depth = len(node.path)
        return (self.args.teacher and depth < len(witness)
                and node.path == tuple(witness[:depth]) and action == witness[depth])

    @staticmethod
    def base(trace):
        return trace.log_probability if trace else 0.

    def push(self,event,priority,value):
        heapq.heappush(self.frontier,(-priority,-value,next(self.serial),event))

    def insert(self,node,observation,candidates,log_probabilities,value,trace,log_mass,depth):
        base=self.base(trace)+log_mass
        for i,logp in enumerate(log_probabilities):
            cumulative=base+logp
            priority=cumulative-math.log(depth)
            if self.teacher_edge(node,candidates[i]) or (not node.path and candidates[i].startswith("exact sl_lift ")):
                priority=math.inf
            self.push(Action(node,observation,candidates,i,trace,cumulative,depth),priority,value)

    def widen(self,node,trace,stream,log_mass,depth,value):
        event=Widen(node,trace,stream,log_mass,depth)
        self.push(event,self.base(trace)+log_mass-math.log(depth),value)

    def pop(self):
        event=heapq.heappop(self.frontier)[-1]
        if isinstance(event,Widen):
            self.widen_steps+=1
        else:
            self.attempts+=1
            self.exact_steps+=int(len(event.candidates)==1)
            if self.teacher_edge(event.node,event.candidates[event.index]):
                self.teacher_steps+=1
        return event

    @property
    def resource_steps(self):
        return self.attempts+self.widen_steps

    def done(self):
        return (self.proof is not None or self.error is not None or self.stop_reason is not None
                or self.resource_steps>=self.args.horizon
                or time.perf_counter()-self.started>=self.args.seconds)

    def reject(self,event):
        if self.args.command=="train":
            key=id(event.candidates)
            _,_,indices=self.rejected_actions.setdefault(
                key,(event.observation,event.candidates,set()))
            indices.add(event.index)

    def finish(self):
        self.finished=time.perf_counter()
        if self.stop_reason is None:
            self.stop_reason=("solved" if self.proof is not None else
                              "environment_error" if self.error else
                              "expansion_limit" if self.resource_steps>=self.args.horizon else
                              "deadline" if self.finished-self.started>=self.args.seconds else
                              "frontier_exhausted")
        if self.proof is None and self.root_candidates and not self.error:
            self.examples=[Example(self.root_observation,self.root_candidates,None,0.)]
        if self.rejected_actions:
            for i,e in enumerate(self.examples):
                group=self.rejected_actions.pop(id(e.candidates),None)
                if group is not None:
                    indices=group[2]
                    if len(indices)<len(e.candidates):
                        self.examples[i]=replace(e,rejected=tuple(sorted(indices)))
            for observation,candidates,indices in self.rejected_actions.values():
                if len(indices)<len(candidates):
                    self.examples.append(Example(observation,candidates,None,None,tuple(sorted(indices))))
            self.rejected_actions.clear()
        # Drop unconsumed retrieval generators before updating the proof library.
        self.frontier.clear()

    def result(self):
        end=self.finished or time.perf_counter()
        return dict(name=self.task.name,key=self.task.key,
                    statement=self.task.statement,family=self.task.family,
                    intent=self.task.intent,target=self.task.target,
                    solved=self.proof is not None,
                    proved=self.proof is not None and self.task.intent=="prove",
                    status=({"prove":"proved","refute":"refuted","construct":"constructed"}[self.task.intent]
                            if self.proof is not None else ("rejected" if self.rejection else
                                                          "environment_error" if self.error else "unknown")),
                    rejection=self.rejection,axioms=list(self.env.axioms) if self.proof is not None else None,
                    steps=self.attempts,invalid=self.invalid,widen_steps=self.widen_steps,
                    retrieval_pages=self.retrieval_pages,resource_steps=self.resource_steps,
                    seconds=max(0.,end-self.started),error=self.error,stop_reason=self.stop_reason,
                    teacher_steps=self.teacher_steps,exact_steps=self.exact_steps,neural_states=self.neural_states,
                    proof=list(self.proof) if self.proof is not None else None,
                    proof_length=len(self.proof) if self.proof is not None else None,
                    library_reuse=bool(self.proof and any(
                        a.startswith(("apply sl_","exact sl_")) and
                        a.split(" ",1)[1][3:] in self.env.lemmas for a in self.proof)))


def prepare(s,node,trace,continuation,args,library):
    graph=node.graph
    if continuation is None:
        candidates=actions(node)
        if not node.path and s.task.family=="abstraction" and s.task.statement.startswith("sl_abstract "):
            candidates=("exact sl_lift "+s.task.statement.removeprefix("sl_abstract "),)+candidates
        depth=(trace.depth if trace else 0)+1
        mass=0.
        stream=None
        if len(candidates)>1 and not args.no_library and args.premises:
            streams=[library.iter_retrieve(graph,s.env.lemmas)]
            if library.catalog:
                streams.append(library.catalog.iter_retrieve(graph,s.task.imports))
            stream=interleave(*streams)
    else:
        candidates=()
        depth=continuation.depth
        mass=continuation.log_mass
        stream=continuation.stream
    next_mass=None
    if stream is not None:
        retrieved=tuple(islice(stream,args.premises))
        if retrieved:
            s.retrieval_pages+=1
            candidates=tuple(dict.fromkeys(candidates+premise_actions(retrieved)))
            graph=graph.with_premises(tuple((l.name,l.graph) for l in retrieved))
        if len(retrieved)==args.premises:
            # A one-bit prefix distinguishes this page from later pages.
            # Every finite page in the ranked stream retains positive mass.
            mass-=math.log(2)
            next_mass=mass
    if continuation is None:
        index=len(node.path)
        if args.teacher and index<len(s.task.witness) and node.path==tuple(s.task.witness[:index]):
            action=s.task.witness[index]
            if action not in candidates:
                candidates=(*candidates,action)
    return graph,candidates,mass,depth,stream,next_mass


def score(model, ready, args, library):
    if not ready:
        return
    prepared=[prepare(s,node,trace,page,args,library) for s,node,trace,page in ready]
    obs=[p[0] for p in prepared]
    aa=[p[1] for p in prepared]
    log_probs=[[-math.log(len(a))]*len(a) if a else [] for a in aa]
    vals=[1.]*len(aa)
    uncertain=[i for i,a in enumerate(aa) if len(a)>1]
    if args.policy=="neural" and uncertain:
        with torch.inference_mode():
            logits,v=model([obs[i] for i in uncertain],[aa[i] for i in uncertain])
            lengths=[x.numel() for x in logits]
            scores=pad_sequence(logits,batch_first=True,padding_value=-torch.inf).float()
            logp=scores.log_softmax(-1)
            eps=args.exploration
            if eps>0.:
                counts=torch.tensor(lengths,device=scores.device,dtype=scores.dtype)
                uniform=(-counts.log()[:,None]).expand_as(logp).masked_fill(~scores.isfinite(),-torch.inf)
                logp=uniform if eps==1. else torch.logaddexp(logp+math.log1p(-eps),uniform+math.log(eps))
            output=torch.cat((v.float().sigmoid()[:,None],logp),dim=1).cpu().tolist()
            for i,row,n in zip(uncertain,output,lengths):
                vals[i]=row[0]
                log_probs[i]=row[1:1+n]
                ready[i][0].neural_states+=1
    for (s,node,trace,page),(graph,a,mass,depth,stream,next_mass),p,v in zip(ready,prepared,log_probs,vals):
        if a:
            if args.command=="train":
                s.observations.append((graph,a))
            if page is None and not node.path:
                s.root_candidates=a
                s.root_observation=graph
            s.insert(node,graph,a,p,v,trace,mass,depth)
        if next_mass is not None:
            s.widen(node,trace,stream,next_mass,depth+1,v)


def run_batch(envs,tasks,model,args,pool,library):
    """Event-driven CPU branches, ready-state GPU batches, lazy premise pages."""
    if library.catalog:library.catalog.clear_active_graphs()
    searches=[Search(e,t,args) for e,t in zip(envs,tasks)]
    lemmas=() if args.no_library else library.ordered
    pending={}
    for s in searches:
        if s.task.key in library.entries and not args.no_library:
            s.error="evaluation target overlaps the proof library"
            s.stop_reason="library_overlap"
            s.finish()
        else:
            pending[pool.submit(s.env.start,s.task,lemmas)]=(s,None)
    while pending:
        completed,_=wait(pending,return_when=FIRST_COMPLETED)
        ready,idle=[],[]
        for future in completed:
            s,event=pending.pop(future)
            try:
                result=future.result()
                if event is None:
                    s.root=result
                    ready.append((s,result,None,None))
                else:
                    child,won=result
                    if child is None:
                        s.invalid+=1
                        s.reject(event)
                    else:
                        step=Example(event.observation,event.candidates,
                                     event.index if len(event.candidates)>1 else None,1.)
                        trace=Trace(event.trace,step,event.log_probability,event.depth)
                        if won:
                            s.proof=child.path
                            s.examples=trace.examples()
                        else:
                            ready.append((s,child,trace,None))
            except RejectedConjecture as exc:
                s.rejection=str(exc)
                s.stop_reason="invalid_conjecture"
            except TimeoutError as exc:
                if event is None:
                    s.error=f"{type(exc).__name__}: {exc}"
                else:
                    s.stop_reason="lean_timeout"
            except Exception as exc:
                s.error=f"{type(exc).__name__}: {exc}"
            idle.append(s)
        score(model,[r for r in ready if not r[0].done()],args,library)
        while idle:
            continuations=[]
            for s in idle:
                if s.done() or not s.frontier:
                    s.finish()
                    continue
                event=s.pop()
                if isinstance(event,Widen):
                    continuations.append((s,event.node,event.trace,event))
                else:
                    pending[pool.submit(s.env.expand,event.node,event.candidates[event.index])]=(s,event)
            score(model,[r for r in continuations if not r[0].done()],args,library)
            idle=[r[0] for r in continuations]
    if library.catalog:library.catalog.clear_active_graphs()
    return searches
