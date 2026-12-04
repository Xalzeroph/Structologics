"""Effective Lean environment. All search branches are whole proof states."""
from dataclasses import dataclass
from hashlib import sha256
import json
import random
import re
import sqlite3
from pathlib import Path
from lean_interact import Command, LeanServer, ProofStep

@dataclass(frozen=True)
class Task:
    statement: str
    imports: str = ""
    name: str = ""
    declaration: bool = False
    family: str = "external"
    witness: tuple[str,...] = ()

    @property
    def key(self):
        return sha256(json.dumps([self.imports,self.statement,self.declaration],ensure_ascii=False).encode()).hexdigest()

    def prefix(self, name):
        return f"theorem {name} {self.statement}" if self.declaration else f"theorem {name} : {self.statement}"

def generate(seed, depth, family="logic"):
    """Procedural tasks only, no human theorem corpus or pretrained weights."""
    r = random.Random(seed)
    if family == "arithmetic":
        n,m,k = (r.randrange(2**(depth+1)) for _ in range(3))
        patterns = [
            f"∀ x : Nat, x + {n} + {m} = x + ({n} + {m})",
            f"∀ x : Nat, x + {n} = {n} + x",
            f"∀ x y : Nat, x = y → x + {k} = y + {k}",
            f"({n} + {m}) + {k} = {n} + ({m} + {k})",
            f"∀ x : Nat, x * 0 + {n} = {n}",
        ]
        return Task(r.choice(patterns),name=str(seed),family=family)
    # Derive a proposition and a proof program together using a small grammar of
    # natural-deduction introductions. No library of human theorem examples.
    trace=[f"h{i}" for i in range(4)]
    atoms=tuple(trace)
    trace=[f"intro {v}" for v in atoms]
    def sample(n):
        if n<=0:return r.choice(atoms)
        return f"({sample(n-1)} {r.choice(('→','∧','∨'))} {sample(n-1)})"
    def derive(context,n):
        rule=r.choice(("hyp","intro","and","or")) if n>0 and context else ("hyp" if context else "intro")
        if rule=="hyp":
            name,typ=r.choice(context)
            trace.append(f"exact {name}")
            return typ
        if rule=="intro":
            typ=sample(r.randrange(depth+1))
            name=f"h{len(trace)}"
            trace.append(f"intro {name}")
            body=derive(context+[(name,typ)],max(0,n-1))
            return f"({typ} → {body})"
        if rule=="and":
            trace.append("constructor")
            left=derive(context,n-1)
            right=derive(context,n-1)
            return f"({left} ∧ {right})"
        trace.append(side:=r.choice(("left","right")))
        target=derive(context,n-1)
        alternative=sample(r.randrange(depth+1))
        return f"({target} ∨ {alternative})" if side=="left" else f"({alternative} ∨ {target})"
    result=derive([],depth)
    # The bound proposition variables in the statement match the generated intro names.
    return Task(f"∀ ({' '.join(atoms)} : Prop), {result}",name=str(seed),family=family,witness=tuple(trace))

@dataclass(frozen=True)
class State:
    handle: int
    goals: tuple[str,...]
    path: tuple[str,...] = ()

    @property
    def observation(self):
        return "\n\n".join(self.goals)

@dataclass(frozen=True)
class Lemma:
    task: Task
    proof: tuple[str,...]

    @property
    def name(self):
        return "sl_" + self.task.key

    @property
    def source(self):
        return self.task.prefix(self.name) + " := by\n  " + "\n  ".join(self.proof)

class Library:
    """Persistent proof library with native SQLite FTS5 premise ranking."""
    def __init__(self,path=None):
        self.entries={}
        self.index=sqlite3.connect(":memory:")
        self.index.execute("CREATE VIRTUAL TABLE premises USING fts5(key UNINDEXED, body)")
        if path:
            for line in Path(path).read_text(encoding="utf8").splitlines():
                x=json.loads(line)
                self.insert(Lemma(Task(**x["task"]),tuple(x["proof"])))
    def insert(self,lemma):
        key=lemma.task.key
        if key not in self.entries:
            self.entries[key]=lemma
            self.index.execute("INSERT INTO premises(key,body) VALUES (?,?)",(key,lemma.task.statement))
    def add(self,task,proof):
        if not task.imports and not task.declaration and task.family!="external":
            self.insert(Lemma(task,tuple(proof)))
    def retrieve(self,observation,available,limit):
        if not available or limit==0:return ()
        terms=tuple(dict.fromkeys(re.findall(r"[^\W_]+",observation,re.UNICODE)))
        if not terms:return ()
        query=" OR ".join('"'+t+'"' for t in terms)
        result=[]
        for key, in self.index.execute("SELECT key FROM premises WHERE premises MATCH ? ORDER BY rank",(query,)):
            if key in available:
                result.append(available[key])
                if len(result)>=limit:break
        return tuple(result)
    def save(self,path):
        from dataclasses import asdict
        with Path(path).open("w",encoding="utf8") as f:
            for x in self.entries.values():
                f.write(json.dumps(asdict(x),ensure_ascii=False)+"\n")

def actions(state,lemmas):
    goal=state.goals[0] if state.goals else ""
    declarations=re.findall(r"(?m)^([^\n:⊢]+?)\s*:",goal)
    names=list(dict.fromkeys(n for line in declarations for n in line.split() if n.isidentifier()))
    fresh="h"+str(len(state.path))
    while fresh in names: fresh+="_"
    result=[f"intro {fresh}","constructor","left","right","assumption","rfl"]
    for n in names:
        result.extend(f"{op} {n}" for op in ("exact","apply","cases"))
    if "Nat" in goal or "ℕ" in goal:
        result.extend(["simp","omega"])
        result.extend(f"induction {n}" for n in names)
    for l in lemmas:
        result.extend((f"apply {l.name}",f"exact {l.name}"))
    return tuple(dict.fromkeys(result))

def errors(response):
    return (response.__class__.__name__=="LeanError" or
            any(m.severity=="error" for m in (getattr(response,"messages",None) or [])))

class Environment:
    def __init__(self,config,timeout=None):
        self.server=LeanServer(config)
        self.timeout=timeout
        self.bases={}
    def run(self,query):
        response=self.server.run(query,timeout=self.timeout)
        if response.__class__.__name__=="LeanError":raise RuntimeError(response.message)
        return response
    def close(self):
        self.server.kill()
    def start(self,task,lemmas=()):
        self.task=task
        # Incremental per-header certified environments; reuse only session-local handles.
        if not self.server.is_alive():
            self.server.restart()
            self.bases.clear()
        if task.imports not in self.bases:
            base=None
            if task.imports:
                response=self.run(Command(cmd=task.imports))
                if errors(response):raise RuntimeError(str(response))
                base=response.env
            self.bases[task.imports]=(base,{},set())
        base,accepted,processed=self.bases[task.imports]
        for lemma in lemmas:
            key=lemma.task.key
            if key==task.key:raise RuntimeError("evaluation target overlaps the proof library")
            if key in processed:continue
            response=self.run(Command(cmd=lemma.source,env=base))
            processed.add(key)
            if errors(response) or getattr(response,"sorries",[]):continue
            base=response.env
            accepted[key]=lemma
            self.bases[task.imports]=(base,accepted,processed)
        self.base=base
        self.lemmas=accepted
        response=self.run(Command(cmd=task.prefix("research_goal")+" := by sorry",env=base))
        if errors(response) or len(getattr(response,"sorries",[]))!=1:
            raise RuntimeError(str(response))
        s=response.sorries[0]
        return State(s.proof_state,(s.goal,))
    def expand(self,state,action):
        response=self.run(ProofStep(tactic=action,proof_state=state.handle))
        if errors(response) or getattr(response,"proof_state",None) is None or response.proof_status.startswith("Error"):
            return None,False
        child=State(response.proof_state,tuple(response.goals),state.path+(action,))
        if child.goals:
            return child,False
        proof="\n  ".join(child.path)
        verified=self.run(Command(cmd=self.task.prefix("research_verified")+" := by\n  "+proof,env=self.base))
        success=not errors(verified) and not getattr(verified,"sorries",[]) and not any("sorry" in m.data.lower() for m in getattr(verified,"messages",[]))
        if not success:
            return None,False
        # Check the actual theorem's transitive axioms, including library dependencies.
        audit=self.run(Command(cmd="#print axioms research_verified",env=verified.env))
        if errors(audit) or any("sorryAx" in m.data for m in getattr(audit,"messages",[])):
            return None,False
        return child,True
