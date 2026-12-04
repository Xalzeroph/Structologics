"""Whole-proof-state best-first search and batched expert targets."""
from dataclasses import dataclass
from concurrent.futures import FIRST_COMPLETED,wait
from itertools import count
import heapq
import math
import time
import torch
from math_environment import actions

@dataclass
class Example:
    observation:str
    candidates:tuple
    target:int|None
    solved:float

class Search:
    def __init__(self,env,task,args):
        self.env,self.task,self.args=env,task,args
        self.root=None
        self.root_candidates=None
        self.frontier=[]
        self.serial=count()
        self.attempts=self.invalid=0
        self.proof=None
        self.examples=[]
        self.started=time.perf_counter()
        self.finished=None
        self.error=None
        self.teacher_steps=0
    def insert(self,node,candidates,prob,value,trace):
        order=sorted(range(len(candidates)),key=lambda i:prob[i],reverse=True)
        for i in order:
            score=math.log(max(prob[i],1e-12))+math.log(max(value,1e-6))-math.log1p(len(node.path))
            if self.args.teacher and len(node.path)<len(self.task.witness) and node.path==tuple(self.task.witness[:len(node.path)]) and candidates[i]==self.task.witness[len(node.path)]:score=math.inf
            heapq.heappush(self.frontier,(-score,next(self.serial),node,candidates,i,trace))
    def pop(self):
        _,_,node,candidates,i,trace=heapq.heappop(self.frontier)
        self.attempts+=1
        if self.args.teacher and len(node.path)<len(self.task.witness) and node.path==tuple(self.task.witness[:len(node.path)]) and candidates[i]==self.task.witness[len(node.path)]:self.teacher_steps+=1
        return node,candidates,i,trace
    def done(self):
        return self.proof is not None or self.error is not None or self.attempts>=self.args.horizon or time.perf_counter()-self.started>=self.args.seconds
    def result(self):
        end=self.finished or time.perf_counter()
        return dict(name=self.task.name,key=self.task.key,statement=self.task.statement,family=self.task.family,
                    proved=self.proof is not None,status="proved" if self.proof is not None else ("environment_error" if self.error else "unknown"),
                    steps=self.attempts,invalid=self.invalid,seconds=end-self.started,error=self.error,teacher_steps=self.teacher_steps,
                    proof=list(self.proof) if self.proof is not None else None,proof_length=len(self.proof) if self.proof is not None else None,
                    library_reuse=bool(self.proof and any("sl_" in a for a in self.proof)))

def score(model,ready,args,library):
    if not ready:return
    obs=[node.observation for s,node,trace in ready]
    aa=[actions(node,library.retrieve(node.observation,s.env.lemmas,args.premises)) for s,node,trace in ready]
    if args.policy=="uniform":
        probs=[[1/len(a)]*len(a) for a in aa]
        vals=[1.]*len(aa)
    else:
        with torch.inference_mode():
            logits,v=model(obs,aa)
            probs=[x.float().softmax(-1).cpu().tolist() for x in logits]
            vals=v.float().sigmoid().cpu().tolist()
    for (s,node,trace),a,p,v in zip(ready,aa,probs,vals):
        eps=args.exploration if args.policy=="neural" else 0.
        p=[(1-eps)*x+eps/len(a) for x in p]
        if not node.path:s.root_candidates=a
        s.insert(node,a,p,v,trace)

def run_batch(envs,tasks,model,args,pool,library):
    """Event-driven CPU branches, ready-state GPU batches, one call per Lean session."""
    searches=[Search(e,t,args) for e,t in zip(envs,tasks)]
    lemmas=() if args.no_library else tuple(library.entries.values())
    pending={pool.submit(s.env.start,s.task,lemmas):(s,None) for s in searches}
    for s in searches:s.started=time.perf_counter()
    while pending:
        completed,_=wait(pending,return_when=FIRST_COMPLETED)
        ready=[]
        idle=[]
        for future in completed:
            s,edge=pending.pop(future)
            try:
                result=future.result()
                if edge is None:
                    s.root=result
                    ready.append((s,result,()))
                else:
                    node,candidates,i,trace=edge
                    child,won=result
                    step=Example(node.observation,candidates,i,1.)
                    if won:
                        s.proof=child.path
                        s.examples=list(trace)+( [step] )
                    elif child is None:
                        s.invalid+=1
                    else:
                        ready.append((s,child,trace+(step,)))
            except Exception as exc:
                s.error=f"{type(exc).__name__}: {exc}"
            idle.append(s)
        score(model,[r for r in ready if not r[0].done()],args,library)
        for s in idle:
            if s.done() or not s.frontier:
                s.finished=time.perf_counter()
                if s.proof is None and s.root_candidates and not s.error:
                    s.examples=[Example(s.root.observation,s.root_candidates,None,0.)]
                continue
            edge=s.pop()
            node,candidates,i,_=edge
            pending[pool.submit(s.env.expand,node,candidates[i])]=(s,edge)
    return searches
