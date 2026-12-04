"""Finite typed construction curriculum shared by neural and formal learning.

A rule (A1,...,Ak)->B is a supplied assumption. This fragment has unrestricted
reuse of witnesses; it is not the semantics of all object logics.
"""
from collections import deque
from dataclasses import dataclass
import random

from structural_core import Builder, Graph, Node


def closure(initial, rules, n):
    """Minimum derivation height and a witness rule, O(n + total incidence)."""
    waiting = [[] for _ in range(n)]
    remaining = []
    for i, (domains, _) in enumerate(rules):
        distinct = set(domains)
        remaining.append(len(distinct))
        for x in distinct:
            waiting[x].append(i)
    distance = dict.fromkeys(initial, 0)
    witness = {}
    queue = deque(initial)
    while queue:
        x = queue.popleft()
        for i in waiting[x]:
            remaining[i] -= 1
            if remaining[i] == 0:
                _, output = rules[i]
                if output not in distance:
                    distance[output] = distance[x]+1
                    witness[output] = i
                    queue.append(output)
    return distance, witness


@dataclass(frozen=True, slots=True)
class Construction:
    initial: tuple
    rules: tuple
    goal: int
    types: tuple
    nodes: tuple
    locals: tuple
    names: tuple
    producers: tuple
    distance: dict
    witness: dict

    def observation(self, goal):
        root = Node("goal", "", (self.types[goal], *self.locals))
        graph = Graph(self.nodes+(root,), (len(self.nodes),), self.names)
        ids = self.producers[goal]
        actions = tuple("apply "+self.names[len(self.initial)+i] for i in ids)
        return graph, actions, ids

    def task(self, goal=None):
        goal = self.goal if goal is None else goal
        graph, actions, ids = self.observation(goal)
        costs = [1+max(self.distance.get(x, float("inf"))
                       for x in self.rules[i][0]) for i in ids]
        best = min(costs)
        return graph, actions, tuple(i for i,c in enumerate(costs) if c == best)

    def lean_problem(self):
        """Compile the same object into a theorem and a shared proof DAG.

        The emitted witness is only bootstrap data; Lean must check it.
        """
        n = len(self.types)
        symbols = [f"T{i}" for i in range(n)]
        premises = [symbols[i] for i in self.initial]
        premises.extend("("+" → ".join([*(symbols[i] for i in domains),
                                         symbols[output]])+")"
                        for domains, output in self.rules)
        statement = ("∀ ("+" ".join(symbols)+" : Prop), "+
                     " → ".join([*premises, symbols[self.goal]]))
        trace = [f"intro h{i}" for i in range(n+len(premises))]
        available = {x:f"h{n+i}" for i,x in enumerate(self.initial)}
        needed = set()
        pending = [self.goal]
        while pending:
            x = pending.pop()
            if x in available or x in needed:
                continue
            needed.add(x)
            pending.extend(self.rules[self.witness[x]][0])
        # BFS insertion order of distance is nondecreasing proof height.
        for x in self.distance:
            if x not in needed:
                continue
            rule = self.witness[x]
            domains, _ = self.rules[rule]
            name = f"sl_v{x}"
            source = " ".join([f"h{n+len(self.initial)+rule}",
                               *(available[i] for i in domains)])
            trace.append(f"have {name} : h{x} := {source}")
            available[x] = name
        trace.append("exact "+available[self.goal])
        return statement, tuple(trace)


def generate(seed, compositions, max_arity):
    rng = random.Random(seed)
    b = Builder()
    n = compositions+max_arity+2
    types = tuple(b.add("const", f"T{rng.getrandbits(96):024x}") for _ in range(n))
    order = list(range(n))
    rng.shuffle(order)
    base_count = rng.randint(1, max_arity)
    reachable_count = rng.randint(base_count+1, n-1)
    initial = tuple(order[:base_count])
    goal = order[reachable_count-1]
    rules = []
    for i in range(base_count, reachable_count):
        domains = tuple(order[rng.randrange(i)] for _ in range(rng.randint(1,max_arity)))
        rules.append((domains,order[i]))
    for _ in range(compositions):
        domains = tuple(rng.randrange(n) for _ in range(rng.randint(1,max_arity)))
        rules.append((domains,rng.randrange(n)))
    for _ in range(max_arity):
        domains = tuple(rng.randrange(n) for _ in range(rng.randint(1,max_arity)))
        rules.append((domains,goal))
    rng.shuffle(rules)
    distance,witness = closure(initial,rules,n)

    locals_,names = [],[]
    producers = [[] for _ in types]
    for i in initial:
        name = f"x{len(names)}"
        names.append(name)
        locals_.append(b.add("local",name+":"+name,(types[i],)))
    for i,(domains,output) in enumerate(rules):
        name = f"f{len(names)}"
        names.append(name)
        typ = types[output]
        for index in reversed(domains):
            typ = b.add("forall","anonymous:default",(types[index],typ))
        locals_.append(b.add("local",name+":"+name,(typ,)))
        producers[output].append(i)
    rng.shuffle(locals_)
    return Construction(initial,tuple(rules),goal,types,tuple(b.nodes),tuple(locals_),
                        tuple(names),tuple(map(tuple,producers)),distance,witness)


class Derivation:
    """A complete greedy neural construction, with shared subgoals.

    Each unknown type is expanded at most once. Success is checked by closure
    of the chosen rules only, not by availability of an unchosen oracle rule.
    """
    def __init__(self,problem):
        self.problem=problem
        self.known=set(problem.initial)
        self.pending=[problem.goal]
        self.selected={}
        self.failed=False

    def next(self):
        while self.pending:
            goal=self.pending.pop()
            if goal in self.known or goal in self.selected:
                continue
            graph, actions, ids=self.problem.observation(goal)
            if not ids:
                self.failed=True
                self.pending.clear()
                return None
            if len(ids)==1:
                self.choose(goal,ids[0])
                continue
            return goal,graph,actions,ids
        return None

    def choose(self,goal,rule):
        self.selected[goal]=rule
        self.pending.extend(self.problem.rules[rule][0])

    def result(self):
        selected=[self.problem.rules[i] for i in self.selected.values()]
        reached,_=closure(self.problem.initial,selected,len(self.problem.types))
        depth=reached.get(self.problem.goal)
        return dict(solved=depth is not None, height=depth,
                    optimal=depth==self.problem.distance[self.problem.goal],
                    selected=len(selected),
                    reference_height=self.problem.distance[self.problem.goal])
