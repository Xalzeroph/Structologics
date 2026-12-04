"""Adaptive curriculum over the existing native mathematical task authority.

The scheduler never treats proof failure as falsity. Only unassisted task
outcomes move the frontier. Integer coordinates describe generator parameters,
not a universal scale of mathematical difficulty.
"""
from collections import deque
from dataclasses import asdict, replace
import random

from math_environment import Task, generate


FAMILIES = ("logic", "arithmetic", "construction", "object", "refutation")


class Curriculum:
    """Open competence frontier and a queue of actual generated conjectures.

    Each generator coordinate is admitted once by a successful predecessor.
    Thompson allocation balances frontier uncertainty and observed challenge.
    Existing certified facts, search and replay remain their sole authorities.
    """
    def __init__(self, seed, state=None, header=""):
        state = state or {}
        self.seed = seed
        self.header = header
        self.catalog_cursor = state.get("catalog_cursor",0) if state.get("header","")==header else 0
        self.cursor = state.get("cursor", 0)
        self.round = state.get("round", 0)
        self.synthetic_cursor = state.get("synthetic_cursor",0)
        self.cells = {tuple(row["coordinate"]): [row["solved"], row["attempted"]]
                      for row in state.get("cells", ()) if state.get("header","")==header}
        if not self.cells:
            self.cells = {(family, 1, 1): [0, 0] for family in FAMILIES}
        self.pending = {}
        self.pending_keys = set()
        for row in state.get("pending", ()):
            task=Task(**row)
            self.pending.setdefault(task.family,deque()).append(task)
            self.pending_keys.add(task.key)
        self.source_counts = dict(state.get("source_counts", {}))
        self.offered_counts = dict(state.get("offered_counts",{}))

    def snapshot(self):
        return dict(header=self.header,catalog_cursor=self.catalog_cursor,cursor=self.cursor, round=self.round, synthetic_cursor=self.synthetic_cursor,
                    cells=[dict(coordinate=list(k), solved=v[0], attempted=v[1])
                           for k,v in self.cells.items()],
                    pending=[asdict(t) for queue in self.pending.values() for t in queue],
                    source_counts=self.source_counts,offered_counts=self.offered_counts)

    def offer(self, tasks, seen, blocked=()):
        for task in tasks:
            if task.key not in seen and task.key not in blocked and task.key not in self.pending_keys:
                self.pending.setdefault(task.family,deque()).append(task)
                self.pending_keys.add(task.key)
                self.offered_counts[task.family]=self.offered_counts.get(task.family,0)+1

    def take(self, limit, library, seen, no_library=False):
        """Use exact task keys, reserve a generated view of each actual source.

        A finite round can include new discoveries without allowing a prolific
        source to starve the generative frontier. No difficulty cap is imposed.
        """
        rng = random.Random((self.seed << 64) ^ self.cursor)
        output, local, coordinates = [], set(), {}
        abstractions = deque()
        if not no_library:
            abstractions.extend(library.take_abstractions(seen, limit))
        # A task-source stream is an actual available curriculum, not a fixed
        # stage. Choose the least serviced source relative to its availability.
        reserved = {}
        def accept(task, source, coordinate=None):
            output.append(task)
            local.add(task.key)
            coordinates[task.key] = coordinate
            reserved[source] = reserved.get(source, 0) + 1

        # One heap-free selection over the finite discovered frontier per round.
        # Posterior draws are scores for challenge, not measures of truth.
        priorities = {}
        for key,(wins, attempts) in self.cells.items():
            p = rng.betavariate(wins+1, attempts-wins+1)
            priorities[key] = p*(1-p) + 1/(attempts+1)
        # Untried coordinates are selected before repeatedly sampling old ones.
        order = sorted(self.cells, key=lambda k: priorities[k], reverse=True)
        index = 0
        while len(output) < limit:
            sources = ["procedural"]
            sources.extend(self.pending)
            if abstractions: sources.append("abstraction")
            source = min(sources, key=lambda k: (
                reserved.get(k,0), self.source_counts.get(k,0), k))
            if source in self.pending:
                queue=self.pending[source]
                task=queue.popleft()
                if not queue:del self.pending[source]
                self.pending_keys.discard(task.key)
                if task.key not in seen and task.key not in local:
                    accept(task, source)
            elif source == "abstraction":
                task = abstractions.popleft()
                if task.key not in seen and task.key not in local:
                    accept(task, source)
            else:
                family, depth, arity = key = order[index % len(order)]
                index += 1
                # Each exhausted finite stratum can still grow by its actual
                # coordinate. A fresh seed alone need not yield a new statement.
                # The structural generator produces arbitrarily many signatures.
                duplicate = set()
                while True:
                    seed = (self.seed << 64) + self.cursor
                    self.cursor += 1
                    task = replace(generate(seed, depth, family, arity),imports=self.header)
                    if task.key not in seen and task.key not in local:
                        accept(task, source, key)
                        break
                    if task.key in duplicate:
                        # Exhaustion evidence is not a successful solve. Broaden
                        # the generation coordinate, leaving competence untouched.
                        depth += 1
                        key = (family, depth, arity)
                        self.cells.setdefault(key,[0,0])
                        duplicate.clear()
                    else:
                        duplicate.add(task.key)
        if abstractions:
            library.abstractions.extendleft(reversed(abstractions))
        self.round += 1
        for source,n in reserved.items():
            self.source_counts[source] = self.source_counts.get(source,0)+n
        return output, coordinates

    def synthetic_specs(self, tasks, coordinates):
        """A disjoint generated structure stream at actual admitted difficulty."""
        specs=[]
        for task in tasks:
            coordinate=coordinates[task.key]
            if coordinate is None:
                continue
            _,depth,arity=coordinate
            # Independent seed namespace, not the original proof's hidden answer.
            rng=random.Random(f"{self.seed}:structure:{self.synthetic_cursor}")
            self.synthetic_cursor+=1
            specs.append((rng.getrandbits(128),depth,arity))
        return specs
    def observe(self, searches, coordinates, seen, blocked=()):
        for search in searches:
            self.offer(getattr(search.env,"questions",()), seen, blocked)
            key = coordinates[search.task.key]
            if key is None:
                continue
            # Guided trajectories train the model but do not certify competence.
            if search.teacher_steps or search.error or search.rejection:
                continue
            stats = self.cells[key]
            stats[1] += 1
            if search.proof is not None:
                stats[0] += 1
                family,depth,arity = key
                self.cells.setdefault((family,depth+1,arity),[0,0])
                if family in ("construction","object","refutation"):
                    self.cells.setdefault((family,depth,arity+1),[0,0])

    def report(self):
        return dict(round=self.round, generated=self.cursor, synthetic_groups=self.synthetic_cursor,catalog_cursor=self.catalog_cursor,
                    coordinates=len(self.cells),
                    attempted_coordinates=sum(v[1]>0 for v in self.cells.values()),
                    certified_coordinates=sum(v[0]>0 for v in self.cells.values()),
                    max_attempted_depth=max((k[1] for k,v in self.cells.items() if v[1]),default=0),
                    max_certified_depth=max((k[1] for k,v in self.cells.items() if v[0]),default=0),
                    max_certified_arity=max((k[2] for k,v in self.cells.items() if v[0]),default=0),
                    pending_conjectures=len(self.pending_keys),
                    source_counts=self.source_counts.copy(),offered_counts=self.offered_counts.copy())
