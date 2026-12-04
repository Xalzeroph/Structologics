"""Effective Lean environment. All search branches are whole proof states."""
from collections import Counter, deque
from dataclasses import dataclass,asdict
from hashlib import sha256
from itertools import islice
import json
import random
import sqlite3
from pathlib import Path
from lean_interact import Command, LeanServer, ProofStep
from structural_core import Graph,anti_unify,pattern_signature
from formal_core import LEAN_CORE

@dataclass(frozen=True)
class Task:
    statement: str
    imports: str = ""
    name: str = ""
    declaration: bool = False
    family: str = "external"
    witness: tuple[str,...] = ()
    intent: str = "prove"

    @property
    def target(self):
        return {"prove":self.statement,"refute":f"¬ ({self.statement})",
                "construct":self.statement}[self.intent]

    @property
    def key(self):
        return sha256(json.dumps([self.imports,self.target,self.declaration,self.intent],
                                 ensure_ascii=False).encode()).hexdigest()

    def prefix(self, name):
        declaration_kind="noncomputable def" if self.intent=="construct" else "theorem"
        if self.declaration:
            if self.intent=="refute":
                raise ValueError("refutation requires an explicit proposition")
            return f"{declaration_kind} {name} {self.statement}"
        return f"{declaration_kind} {name} : {self.target}"

def generate(seed, depth, family="logic",max_arity=2):
    """Procedural tasks only, no human theorem corpus or pretrained weights."""
    if family in ("construction","object","refutation"):
        from construction import generate as generate_problem
        problem=generate_problem(seed,depth,max_arity)
        if family=="refutation":
            r=random.Random(seed)
            while True:
                unreachable=[i for i in range(len(problem.types)) if i not in problem.distance]
                if unreachable:break
                problem=generate_problem(r.getrandbits(64),depth,max_arity)
            goal=r.choice([i for i in unreachable if problem.producers[i]] or unreachable)
            statement,witness=problem.lean_countermodel(goal)
            return Task(statement,name=str(seed),family=family,witness=witness,intent="refute")
        statement,witness=problem.lean_problem("Type" if family=="object" else "Prop")
        return Task(statement,name=str(seed),family=family,witness=witness,
                    intent="construct" if family=="object" else "prove")
    r = random.Random(seed)
    if family == "arithmetic":
        # Generate a commutative expression from its actual operands; an
        # independently ordered/reassociated expression is the new target.
        # No table of prewritten algebra questions.
        variables = [f"x{i}" for i in range(max_arity)]
        terms = [r.choice(variables) if r.getrandbits(1) else
                 str(r.getrandbits(depth)) for _ in range(depth+1)]
        def associate(items):
            pending = list(items)
            r.shuffle(pending)
            # An explicit binary expression tree with linear output traversal.
            while len(pending)>1:
                a,b = pending.pop(),pending.pop()
                pending.append((a,b))
                # Random insertion is unnecessary: a distinct shuffled order
                # and independently chosen left/right order are sufficient.
                if r.getrandbits(1):
                    pending[-1]=(b,a)
            stack, output = [pending[0]], []
            while stack:
                node = stack.pop()
                if isinstance(node,tuple):
                    stack.extend((")",node[1]," + ",node[0],"("))
                else:
                    output.append(node)
            return "".join(output)
        left,right=associate(terms),associate(terms)
        # Structural equality itself remains valid; fresh generated tasks are
        # deduplicated by the curriculum, not manually filtered by difficulty.
        statement="∀ ("+" ".join(variables)+" : Nat), "+left+" = "+right
        return Task(statement,name=str(seed),family=family,witness=("omega",))
    # Derive a proposition and a proof program together using a small grammar of
    # natural-deduction introductions. No library of human theorem examples.
    trace=[f"h{i}" for i in range(4)]
    atoms=tuple(trace)
    trace=[f"intro {v}" for v in atoms]
    def sample(n):
        # The budget counts actual connective occurrences, not tree height.
        # Generate and emit in linear work with an explicit stack.
        stack, output = [n], []
        while stack:
            item=stack.pop()
            if isinstance(item,str):
                output.append(item)
            elif item<=0:
                output.append(r.choice(atoms))
            else:
                left=r.randrange(item)
                op=r.choice(("∧","∨","→"))
                stack.extend((")",item-1-left,f" {op} ",left,"("))
        return "".join(output)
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
            trace.append("apply And.intro")
            left_budget=r.randrange(n)
            left=derive(context,left_budget)
            right=derive(context,n-1-left_budget)
            return f"({left} ∧ {right})"
        side=r.choice(("left","right"))
        trace.append("apply Or.inl" if side=="left" else "apply Or.inr")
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
    graph: Graph
    path: tuple[str,...] = ()
    eliminable: tuple[str,...] = ()

    @property
    def observation(self):
        return self.graph

@dataclass(frozen=True)
class Lemma:
    task: Task
    proof: tuple[str,...]
    graph: Graph

    @property
    def name(self):
        return "sl_" + self.task.key

    @property
    def source(self):
        return self.task.prefix(self.name) + " := by\n  " + "\n  ".join(self.proof)

class Library:
    """Persistent proof library with native SQLite FTS5 premise ranking."""
    def __init__(self,path=None,catalog=None):
        self.catalog=catalog
        self.entries={}
        self.by_header={}
        self.ordered=[]
        self.patterns={}
        self.abstractions=deque()
        self.index=sqlite3.connect(":memory:")
        self.index.execute("CREATE VIRTUAL TABLE premises USING fts5(key UNINDEXED, body)")
        if path:
            for line in Path(path).read_text(encoding="utf8").splitlines():
                x=json.loads(line)
                self.insert(Lemma(Task(**x["task"]),tuple(x["proof"]),Graph.from_wire(x["graph"])),discover=False)
            patterns=Path(path).with_name("abstraction_candidates.jsonl")
            if patterns.exists():
                for line in patterns.read_text(encoding="utf8").splitlines():
                    row=json.loads(line)
                    self.patterns[(self.entries[row["sources"][0]].task.imports,pattern_signature(Graph.from_wire(row["graph"])))]=row
                    self.abstractions.extend(Task(**task) for task in row.get("proposals",()))
    def close(self):
        self.index.close()
        if self.catalog:self.catalog.close()
    def insert(self,lemma,discover=True):
        key=lemma.task.key
        if key not in self.entries:
            if discover:
                for other in self.retrieve(lemma.graph,self.by_header.get(lemma.task.imports,{}),1):
                    a,b=lemma.graph,other.graph
                    if a.roots and b.roots:
                        # Anti-unify the target expression, not the goal handle or local names.
                        ai=a.nodes[a.roots[0]].children[0]
                        bi=b.nodes[b.roots[0]].children[0]
                        pattern,holes=anti_unify(a,ai,b,bi)
                        if holes and len(pattern.nodes)>1:
                            sig=(lemma.task.imports,pattern_signature(pattern))
                            if sig not in self.patterns:
                                # Generate the joint abstraction first, then its
                                # single-hole specializations. Both source sides
                                # are considered; shared holes are deduplicated.
                                proposals=[]
                                for source,side,side_index in ((lemma,a,0),(other,b,1)):
                                    closed=side.closed_nodes()
                                    indices=sorted({pair[side_index] for pair in holes.values()
                                                    if closed[pair[side_index]] and
                                                    side.nodes[pair[side_index]].kind!="sort"})
                                    groups=([indices] if len(indices)>1 else [])+[[i] for i in indices]
                                    # Prefer value holes over higher-order operator
                                    # holes, but retain the latter in the queue.
                                    groups.sort(key=lambda g:(not all(side.nodes[i].kind=="lit" for i in g),len(g)))
                                    for group in groups:
                                        suffix=" ".join(map(str,group))
                                        proposals.append(Task(f"sl_abstract {source.name} {suffix}",
                                                              name=f"{source.name}:{suffix}",family="abstraction",imports=source.task.imports,
                                                              intent="construct" if source.task.intent=="construct" else "prove"))
                                self.patterns[sig]=dict(graph=pattern.wire(),sources=[key,other.task.key],
                                                        status="syntactic_candidate",
                                                        proposals=[asdict(task) for task in proposals])
                                self.abstractions.extend(proposals)
            self.entries[key]=lemma
            self.by_header.setdefault(lemma.task.imports,{})[key]=lemma
            self.ordered.append(lemma)
            self.index.execute("INSERT INTO premises(key,body) VALUES (?,?)",(key," ".join(lemma.graph.features())))
    def take_abstractions(self,seen,limit):
        tasks=[]
        local=set()
        while self.abstractions and len(tasks)<limit:
            task=self.abstractions.popleft()
            if task.key not in seen and task.key not in local:
                tasks.append(task)
                local.add(task.key)
        return tasks
    def add(self,task,proof,graph):
        if not task.declaration and task.family!="external":
            self.insert(Lemma(task,tuple(proof),graph))
    def iter_retrieve(self,observation,available):
        if not available:return
        terms=observation.features()
        if not terms:return
        query=" OR ".join('"'+t+'"' for t in terms)
        for key, in self.index.execute("SELECT key FROM premises WHERE premises MATCH ? ORDER BY rank",(query,)):
            if key in available:
                yield available[key]
    def retrieve(self,observation,available,limit):
        return tuple(islice(self.iter_retrieve(observation,available),limit))
    def save(self,path):
        from dataclasses import asdict
        path=Path(path)
        pending=path.with_suffix(".tmp")
        with pending.open("w",encoding="utf8") as f:
            for x in self.ordered:
                f.write(json.dumps(dict(task=asdict(x.task),proof=x.proof,graph=x.graph.wire()),ensure_ascii=False)+"\n")
        pending.replace(path)
        patterns=path.with_name("abstraction_candidates.jsonl")
        pending=patterns.with_suffix(".tmp")
        with pending.open("w",encoding="utf8") as f:
            for x in self.patterns.values():
                f.write(json.dumps(x,ensure_ascii=False)+"\n")
        pending.replace(patterns)

def actions(state, lemmas=()):
    """Finite native method references, not a closed construction language.

    The open Program grammar is entered by search independently of these
    optional native methods. A recognized exact certificate is a candidate,
    not an oracle route or compulsory action.
    """
    graph = state.graph
    goal = graph.nodes[graph.roots[0]]
    target_id = goal.children[0]
    target = graph.nodes[target_id]
    counts = Counter(graph.locals)
    fresh = "h" + str(len(state.path))
    while fresh in counts:
        fresh += "_"
    result = ["assumption", "rfl", "decide", "contradiction", "simp",
              "exact default", "infer_instance", "solve_by_elim", "omega"]
    if target.kind == "forall":
        result.append("intro " + fresh)
    for i in range(len(graph.locals)):
        result.extend((f"exact (sl_local {i})", f"apply (sl_local {i})"))
    for name in state.eliminable:
        if counts[name] == 1 and name.isidentifier():
            result.extend((f"cases {name}", f"induction {name}"))
    result.extend("apply " + graph.nodes[i].label for i in graph.roots
                  if graph.nodes[i].kind == "premise")
    # The existing exact algorithm is reusable through this native contract.
    if len(graph.roots) == 1 and not state.path:
        from construction import horn_certificate
        if target.kind == "forall":
            cert = horn_certificate(graph, target_id)
        else:
            head, operands = target_id, []
            while graph.nodes[head].kind == "app":
                head, arg = graph.nodes[head].children
                operands.append(arg)
            node = graph.nodes[head]
            cert = (horn_certificate(graph, operands[0], refute=True)
                    if node.kind == "const" and node.label.split(":", 1)[0] == "Not"
                    and len(operands) == 1 else None)
        if cert:
            result.append(cert)
    result.extend(premise_actions(lemmas))
    return tuple(dict.fromkeys(result))


def premise_actions(lemmas):
    return tuple(dict.fromkeys("apply " + l.name for l in lemmas))


def errors(response):
    return (response.__class__.__name__=="LeanError" or
            any(m.severity=="error" for m in (getattr(response,"messages",None) or [])))

class RejectedConjecture(RuntimeError):
    """A generated candidate is not a well-formed proposition."""


class Environment:
    def __init__(self,config,timeout=None):
        self.server=LeanServer(config)
        self.timeout=timeout
        self.bases={}
    def run(self,query,allow_tactic_failure=False):
        response=self.server.run(query,timeout=self.timeout)
        if response.__class__.__name__=="LeanError":
            if not (allow_tactic_failure and response.message.startswith("Lean error:")):
                raise RuntimeError(response.message)
        return response
    def close(self):
        self.server.kill()
    def start(self,task,lemmas=()):
        self.task=task
        self.questions=[]
        self.axioms=()
        self.verified_env=None
        self.load_context(task.imports,lemmas)
        response=self.run(Command(cmd=task.prefix("research_goal")+" := by sorry",env=self.base))
        if errors(response) and task.family in ("abstraction","conjecture","discovery","proof_curriculum","native_curriculum"):
            raise RejectedConjecture(str(response))
        if errors(response) or len(getattr(response,"sorries",[]))!=1:
            raise RuntimeError(str(response))
        s=response.sorries[0]
        return self.observe(s.proof_state,(s.goal,),())
    def load_context(self,header,lemmas=()):
        lemmas=tuple(lemma for lemma in lemmas if lemma.task.imports==header)
        # Incremental per-header certified environments; reuse only session-local handles.
        if not self.server.is_alive():
            self.server.restart()
            self.bases.clear()
        if header not in self.bases:
            response=self.run(Command(cmd="import Lean\n"+header+"\n"+LEAN_CORE))
            if errors(response):raise RuntimeError(str(response))
            self.bases[header]=(response.env,response.env,{},())
        pure,base,accepted,installed=self.bases[header]
        keys=tuple(lemma.task.key for lemma in lemmas)
        # A shorter/different library intervention must start from the native
        # pure header; never inherit hidden declarations from another protocol.
        if not keys:
            base,accepted,installed=pure,{},()
        else:
            if keys[:len(installed)]!=installed:
                base,accepted,installed=pure,{},()
            accepted=accepted.copy()
            for lemma in lemmas[len(installed):]:
                response=self.run(Command(cmd=lemma.source,env=base))
                if not errors(response) and not getattr(response,"sorries",[]):
                    base=response.env
                    accepted[lemma.task.key]=lemma
            self.bases[header]=(pure,base,accepted,keys)
        self.base=base
        self.lemmas=accepted

    def seed_question(self,name,header,seed):
        """Reuse the native proof-derived generator on an actual library body."""
        self.task=Task("",imports=header)
        self.questions=[]
        self.load_context(header)
        response=self.server.run(Command(cmd=f"#sl_curriculum {name} {seed}",env=self.base),
                                 timeout=self.timeout)
        if not errors(response):
            self.collect_questions(response,"native_curriculum")
        return tuple(self.questions)

    def export_declaration(self,name):
        # The caller supplies a trusted, fully qualified Lean declaration name.
        # Keep projection separate from proof-state transitions; no new theorem
        # or premise is created by this operation.
        response=self.run(Command(cmd="#sl_export "+name,env=self.base))
        if errors(response):
            raise RuntimeError(str(response))
        return self.graph_from_response(response)

    @staticmethod
    def payload_from_response(response):
        for msg in response.messages:
            if "SLGRAPH:" in msg.data:
                payload=msg.data.split("SLGRAPH:",1)[1]
                return json.loads(payload)
        raise RuntimeError("Lean did not return a native expression graph")

    @staticmethod
    def graph_from_response(response):
        return Graph.from_wire(Environment.payload_from_response(response))

    @staticmethod
    def state_from_response(response,handle,goals,path):
        payload=Environment.payload_from_response(response)
        return State(handle,tuple(goals),Graph.from_wire(payload),path,tuple(payload["eliminable"]))

    def observe(self,handle,goals,path):
        response=self.run(ProofStep(tactic="sl_observe",proof_state=handle))
        if errors(response):raise RuntimeError(str(response))
        return self.state_from_response(response,handle,goals,path)
    def collect_questions(self,response,source="discovery"):
        for message in getattr(response,"messages",()) or ():
            if "SLQUESTION:" in message.data:
                data=json.loads(message.data.split("SLQUESTION:",1)[1])
                witness=(data["witness"],) if "witness" in data else ()
                self.questions.append(Task(data["statement"],imports=self.task.imports,
                                           family=source if witness else "conjecture",
                                           witness=witness,intent=data.get("intent","prove")))
    def expand(self,state,action,derive_seed=None):
        response=self.run(ProofStep(tactic="sl_step "+action,proof_state=state.handle),allow_tactic_failure=True)
        if errors(response) or getattr(response,"proof_state",None) is None or response.proof_status.startswith("Error"):
            return None,False
        self.collect_questions(response)
        path=state.path+(action,)
        if response.goals:
            return self.state_from_response(response,response.proof_state,response.goals,path),False
        child=State(response.proof_state,(),Graph((),()),path)
        proof="\n  ".join(child.path)
        verified=self.run(Command(cmd=self.task.prefix("research_verified")+" := by\n  "+proof,env=self.base))
        success=not errors(verified) and not getattr(verified,"sorries",[]) and not any("sorry" in m.data.lower() for m in getattr(verified,"messages",[]))
        if not success:
            return None,False
        # Check the actual theorem's transitive axioms, including library dependencies.
        audit=self.run(Command(cmd="#print axioms research_verified",env=verified.env))
        if errors(audit) or any("sorryAx" in m.data for m in getattr(audit,"messages",[])):
            return None,False
        self.axioms=tuple(m.data for m in audit.messages)
        self.verified_env=verified.env
        if derive_seed is not None:
            try:
                question=self.server.run(Command(cmd=f"#sl_curriculum research_verified {derive_seed}",env=verified.env),timeout=self.timeout)
                if not errors(question):self.collect_questions(question,"proof_curriculum")
            except TimeoutError:
                # Optional question generation cannot revoke a certified result.
                pass
        return child,True


def export_discovery(task, proof, lemmas, output):
    """Materialize the same formal context and accepted proof used for replay.

    Called only after successful kernel replay and axiom audit. The explicit
    environment is preserved, rather than guessing dependencies from tactic text.
    """
    directory = Path(output) / "discoveries"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (task.key + ".lean")
    sections = ["import Lean", task.imports, LEAN_CORE]
    sections.extend(lemma.source for lemma in lemmas.values())
    sections.extend((task.prefix("research_verified") + " := by\n  " +
                     "\n  ".join(proof), "#print axioms research_verified"))
    path.write_text("\n\n".join(sections) + "\n", encoding="utf8")
    return path
