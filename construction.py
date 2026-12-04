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
    queue = deque(distance)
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


def derivation_bindings(available,rules,distance,witness,goal,rule_names):
    """Yield the required shared proof DAG in topological derivation order."""
    available=dict(available)
    needed=set()
    pending=[goal]
    while pending:
        x=pending.pop()
        if x in available or x in needed:continue
        needed.add(x)
        pending.extend(rules[witness[x]][0])
    bindings=[]
    for x in distance:
        if x not in needed:continue
        rule=witness[x]
        domains,_=rules[rule]
        name=f"sl_v{x}"
        source=" ".join([rule_names[rule],*(available[i] for i in domains)])
        bindings.append((x,name,source))
        available[x]=name
    return bindings,available[goal]


def countermodel_term(premises,distance,n,hypothesis):
    """Build a certificate from the same exact closure, in premise order."""
    model=["True" if i in distance else "False" for i in range(n)]
    witnesses=[]
    for domains,output in premises:
        names=[f"p{i}" for i in range(len(domains))]
        body=("True.intro" if output in distance else
              names[next(i for i,d in enumerate(domains) if d not in distance)])
        witnesses.append("(fun "+" ".join(names)+" => "+body+")" if names else body)
    return " ".join([hypothesis,*model,*witnesses])


def horn_certificate(graph,root,refute=False):
    """Exact solution of a closed, universally quantified atomic Horn formula.

    Decode native binder incidences, not printed terms or curriculum metadata.
    The existing closure algorithm is the sole reachability authority. The
    returned term must still be elaborated and certified by Lean.
    """
    domains,output=graph.telescope(root)
    n=0
    for domain in domains:
        node=graph.nodes[domain]
        if node.kind!="sort":break
        if refute and node.label!="Lean.Level.zero":return None
        n+=1
    if not n:return None
    def atom(index,depth):
        node=graph.nodes[index]
        if node.kind!="bvar":return None
        i=depth-1-int(node.label)
        return i if 0<=i<n else None
    goal=atom(output,len(domains))
    if goal is None:return None
    premises=[]
    for d,domain in enumerate(domains[n:],n):
        inner,result=graph.telescope(domain)
        args=tuple(atom(index,d+j) for j,index in enumerate(inner))
        out=atom(result,d+len(inner))
        if out is None or None in args:return None
        premises.append((args,out))
    initial=[out for args,out in premises if not args]
    rules=[(args,out) for args,out in premises if args]
    distance,witness=closure(initial,rules,n)
    if refute:
        if goal in distance:return None
        return "exact (fun h => "+countermodel_term(premises,distance,n,"h")+")"
    if goal not in distance:return None
    names=[f"sl_h{i}" for i in range(len(domains))]
    available={out:names[n+i] for i,(args,out) in enumerate(premises) if not args}
    rule_names=[names[n+i] for i,(args,out) in enumerate(premises) if args]
    bindings,result=derivation_bindings(available,rules,distance,witness,goal,rule_names)
    body="".join(f"let {name} := {source}; " for _,name,source in bindings)+result
    return "exact (fun "+" ".join(names)+" => "+body+")"


@dataclass(frozen=True, slots=True)
class Construction:
    initial: tuple
    rules: tuple
    goal: int
    types: tuple
    nodes: tuple
    locals: tuple
    names: tuple
    references: tuple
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

    def lean_statement(self, goal, sort="Prop"):
        symbols = [f"T{i}" for i in range(len(self.types))]
        premises = [symbols[i] for i in self.initial]
        premises.extend("("+" → ".join([*(symbols[i] for i in domains),
                                         symbols[output]])+")"
                        for domains, output in self.rules)
        statement = ("∀ ("+" ".join(symbols)+" : "+sort+"), "+
                     " → ".join([*premises, symbols[goal]]))
        return statement, len(premises)

    def lean_problem(self, sort="Prop"):
        """Compile the same construction into a proposition or object type."""
        n = len(self.types)
        statement, premise_count = self.lean_statement(self.goal, sort)
        trace = [f"intro h{i}" for i in range(n+premise_count)]
        available={x:f"h{n+i}" for i,x in enumerate(self.initial)}
        names=[f"h{n+len(self.initial)+i}" for i in range(len(self.rules))]
        bindings,result=derivation_bindings(available,self.rules,self.distance,self.witness,self.goal,names)
        trace.extend(f"have {name} : h{x} := {source}" for x,name,source in bindings)
        trace.append("exact "+result)
        return statement,tuple(trace)

    def lean_countermodel(self,goal):
        statement,_=self.lean_statement(goal)
        premises=[((),x) for x in self.initial]+list(self.rules)
        return statement,("intro h0","exact "+countermodel_term(premises,self.distance,len(self.types),"h0"))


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
    return materialize(rng, b, types, initial, rules, goal)


def materialize(rng, b, types, initial, rules, goal):
    """One finite construction-to-graph realization, also used for substitutions."""
    n = len(types)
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
    references = tuple(locals_)
    rng.shuffle(locals_)
    return Construction(initial,tuple(rules),goal,types,tuple(b.nodes),tuple(locals_),
                        tuple(names),references,tuple(map(tuple,producers)),distance,witness)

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


def instantiate(problem, seed):
    """Fresh lawful renaming and reordering of one typed construction family."""
    rng = random.Random(seed)
    n = len(problem.types)
    symbols, order = list(range(n)), list(range(len(problem.rules)))
    rng.shuffle(symbols)
    rng.shuffle(order)
    rule_map = {old: new for new, old in enumerate(order)}
    rules = [(
        tuple(symbols[x] for x in problem.rules[i][0]),
        symbols[problem.rules[i][1]]) for i in order]
    b = Builder()
    types = tuple(b.add("const", f"T{rng.getrandbits(96):024x}") for _ in range(n))
    return materialize(rng, b, types, tuple(symbols[x] for x in problem.initial),
                       rules, symbols[problem.goal]), rule_map


def rule_reference(problem, rule):
    return problem.references[len(problem.initial)+rule]


def method_view(problem, rule):
    """The actual rule contract, not an independently learned method embedding."""
    return Graph(problem.nodes, ()).restrict((rule_reference(problem, rule),))


def witnessed_view(problem):
    graph, _, _ = problem.observation(problem.goal)
    b = Builder()
    b.nodes = list(graph.nodes)
    b.index = {node: i for i, node in enumerate(graph.nodes)}
    pending, needed, records = [problem.goal], set(), []
    initial = set(problem.initial)
    while pending:
        goal = pending.pop()
        if goal in needed or goal in initial:
            continue
        needed.add(goal)
        rule = problem.witness[goal]
        records.append(b.add("witness", children=(
            problem.types[goal], rule_reference(problem, rule))))
        pending.extend(problem.rules[rule][0])
    evidence = b.add("instance_evidence", children=tuple(records))
    return b.graph((*graph.roots, evidence), graph.locals)


@dataclass(frozen=True, slots=True)
class InductionGroup:
    observation: Graph
    candidates: tuple
    valid: tuple
    applications: tuple


def induction_group(problem, seed, support_count, query_count):
    """A shared finite law candidate across independently substituted queries.

    Witnesses and valid choices are exact for this finite construction algebra.
    This curriculum is not a claim of arbitrary Lean theorem induction.
    """
    rng = random.Random(seed)
    graph, _, valid = problem.task()
    rules = problem.producers[problem.goal]
    # Each law candidate is the actual contextual rule reference.
    names = tuple(problem.names[len(problem.initial)+rule] for rule in rules)
    support = [instantiate(problem, rng.getrandbits(64))
               for _ in range(support_count)]
    sources = [(f"support_{i}", witnessed_view(instance))
               for i, (instance, _) in enumerate(support)]
    observed = graph.with_premises(sources)
    b = Builder()
    b.nodes = list(observed.nodes)
    b.index = {node:i for i,node in enumerate(b.nodes)}
    by_name = {node.label.partition(":")[0]:i
               for i,node in enumerate(b.nodes) if node.kind=="local"}
    # Known substitution correspondences, not the held-out law label.
    mappings = []
    for i,(instance,mapping) in enumerate(support):
        for rule, renamed in mapping.items():
            name = instance.names[len(instance.initial)+renamed]
            mappings.append(b.add("substitution", children=(
                rule_reference(problem,rule), by_name[f"support_{i}/{name}"])))
    witness_map = b.add("support_correspondence",children=tuple(mappings))
    observed = b.graph((*observed.roots,witness_map),observed.locals)
    queries = [instantiate(problem, rng.getrandbits(64)) for _ in range(query_count)]
    apps = []
    for index in valid:
        application = []
        for instance, mapping in queries:
            g, candidates, targets = instance.task()
            # Actual lawful substituted rule descriptor. The original support
            # and the general law generator are not visible in this view.
            b = Builder()
            b.nodes = list(g.nodes)
            b.index = {node:i for i,node in enumerate(b.nodes)}
            method = b.add("method",children=(rule_reference(instance,mapping[rules[index]]),))
            application.append((b.graph((*g.roots,method),g.locals),candidates,targets))
        apps.append(tuple(application))
    return InductionGroup(observed, tuple("law "+name for name in names),
                          valid, tuple(apps))
