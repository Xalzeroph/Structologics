"""Lean is the sole authority for proof acceptance; no learned truth labels."""
import random
import re
from dataclasses import dataclass
from lean_interact import Command, LeanServer, ProofStep

@dataclass(frozen=True)
class Task:
    statement: str
    imports: str = ""
    name: str = ""
    declaration: bool = False

    def prefix(self, name):
        return f"theorem {name} {self.statement}" if self.declaration else f"theorem {name} : {self.statement}"

def generate(seed, depth):
    """Generate constructive propositional conjectures without human proof data."""
    r = random.Random(seed)
    atoms = ("P", "Q", "R", "S")
    def formula(n):
        if n <= 0:
            return r.choice(atoms)
        return f"({formula(n-1)} {r.choice(('→','∧','∨'))} {formula(n-1)})"
    a,b,c = (formula(r.randrange(depth+1)) for _ in range(3))
    forms = [
        f"{a} → {a}",
        f"({a} ∧ {b}) → {a}",
        f"({a} ∧ {b}) → ({b} ∧ {a})",
        f"{a} → ({a} ∨ {b})",
        f"{b} → ({a} ∨ {b})",
        f"({a} → {b}) → ({b} → {c}) → {a} → {c}",
        f"({a} → {b}) → ({a} → {c}) → {a} → ({b} ∧ {c})",
        f"({a} → {c}) → ({b} → {c}) → ({a} ∨ {b}) → {c}",
    ]
    return Task("∀ (P Q R S : Prop), " + r.choice(forms), name=str(seed))

def actions(goals):
    """Primitive tactic vocabulary plus dynamic pointers to local hypotheses."""
    result = ["intro", "constructor", "left", "right", "assumption", "rfl"]
    names = dict.fromkeys(re.findall(r"(?m)^\s*([A-Za-z_][\w']*)\s*:", goals))
    for name in names:
        result.extend(f"{op} {name}" for op in ("exact", "apply", "cases"))
    return result

def errors(response):
    return any(m.severity == "error" for m in (getattr(response, "messages", None) or []))

class Environment:
    def __init__(self, config):
        self.server = LeanServer(config)

    def start(self, task):
        self.task = task
        self.history = []
        self.base = None
        if task.imports:
            response = self.server.run(Command(cmd=task.imports))
            if errors(response): raise RuntimeError(str(response))
            self.base = response.env
        response = self.server.run(Command(cmd=task.prefix("research_goal") + " := by sorry", env=self.base))
        if errors(response) or len(response.sorries or []) != 1:
            raise RuntimeError(str(response))
        self.state = response.sorries[0].proof_state
        self.goals = response.sorries[0].goal
        return self.goals

    def step(self, action):
        response = self.server.run(ProofStep(tactic=action, proof_state=self.state))
        if errors(response) or getattr(response, "proof_state", None) is None:
            return self.goals, False, False
        self.state = response.proof_state
        self.history.append(action)
        self.goals = "\n\n".join(response.goals or [])
        if self.goals:
            return self.goals, False, True
        # Replay from the clean environment, never from the admitted placeholder.
        proof = "\n  ".join(self.history)
        result = self.server.run(Command(cmd=self.task.prefix("research_verified") + f" := by\n  {proof}", env=self.base))
        verified = not errors(result) and not (getattr(result,"sorries",None) or []) and not any("sorry" in m.data.lower() for m in (getattr(result,"messages",None) or []))
        return self.goals, verified, True
