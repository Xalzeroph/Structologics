"""Single recurrent contextual contraction; exact identities are not embeddings."""
from dataclasses import dataclass
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from structural_core import CellIndex


# Finite incidence grammar, not a mathematical vocabulary.
ROLES = {name: i for i, name in enumerate((
    "parent", "slot", "operand", "argument", "next", "previous",
    "binding", "bound", "root", "frame", "candidate", "query",
    "operator", "application", "domain", "parameter", "codomain", "result",
))}
ROLE_COUNT = len(ROLES)


@dataclass(slots=True)
class Frame:
    index: CellIndex
    identities: tuple
    h: torch.Tensor


class CognitiveBlock(nn.Module):
    """One score measure for global soft fusion and hard reference selection."""
    def __init__(self, width, heads, ff):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm = nn.RMSNorm(width)
        self.anchor = nn.Linear(width, width, bias=False)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.modulate = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.role_key = nn.Embedding(ROLE_COUNT, width)
        self.role_value = nn.Embedding(ROLE_COUNT, width)
        self.role_bias = nn.Embedding(ROLE_COUNT, heads)
        self.ffnorm = nn.RMSNorm(width)
        self.up = nn.Linear(width, 2 * ff, bias=False)
        self.down = nn.Linear(ff, width, bias=False)
        nn.init.normal_(self.role_key.weight)
        nn.init.normal_(self.role_value.weight)
        nn.init.zeros_(self.role_bias.weight)
        nn.init.xavier_uniform_(self.modulate.weight)

    def project(self, h, projected_anchor, include_value=True):
        x = self.norm(h + projected_anchor)
        if include_value:
            q, k, v = self.qkv(x).reshape(
                -1, 3, self.heads, self.head_dim).unbind(1)
        else:
            q, k = F.linear(x, self.qkv.weight[:2*x.shape[-1]]).reshape(
                -1, 2, self.heads, self.head_dim).unbind(1)
            v = None
        return x, q, k, v

    def role_score(self, q, role):
        rk = self.role_key(role).reshape(-1, self.heads, self.head_dim)
        return (q * rk).sum(-1).float() / math.sqrt(self.head_dim) + self.role_bias(role).float()

    def forward(self, h, anchor, src, dst, role, operator, packed_index,
                padding, circuits, row_offsets, workspace):
        _, width = h.shape
        x, q, k, v = self.project(h, anchor)
        batch, size = padding.shape

        def pack(z):
            return z.new_zeros((batch * size, self.heads, self.head_dim)).index_copy(
                0, packed_index, z).reshape(batch, size, self.heads, self.head_dim)

        pq, pk, pv = map(pack, (q, k, v))
        receiver, sender = packed_index[dst], packed_index[src]
        # Every receiver still reads its complete active source domain.
        # Partition receivers by available workspace, not by semantic locality.
        tile = size
        if workspace is not None:
            # Score, corrected score, masked score, softmax and its adjoint.
            row_bytes = batch * size * self.heads * (4 * torch.finfo(torch.float32).bits // 8 + 2 * v.element_size())
            tile = min(size, max(1, workspace // max(1, row_bytes)))
        if tile < size and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
        reads = []
        for start in range(0, size, tile):
            end = min(size, start + tile)
            lo, hi = row_offsets[start], row_offsets[end]
            rows = end - start
            recv = (receiver[lo:hi] // size) * rows + receiver[lo:hi] % size - start
            pair = recv * size + sender[lo:hi] % size
            edge_role = role[lo:hi]

            def contract(q_tile, keys, values, recv=recv, pair=pair,
                         edge_role=edge_role, rows=rows):
                score = torch.einsum("bihd,bjhd->bijh", q_tile, keys).float() / math.sqrt(self.head_dim)
                if pair.numel():
                    # The key offset depends on the receiver and incidence
                    # role, never on the sender's feature vector. Evaluate
                    # once per receiver/role, not once per edge.
                    role_keys = self.role_key.weight.reshape(ROLE_COUNT, self.heads, self.head_dim)
                    role_scores = torch.einsum("bihd,rhd->bihr", q_tile, role_keys).float()
                    role_scores = role_scores.reshape(-1, self.heads, ROLE_COUNT)
                    delta = role_scores[recv, :, edge_role] / math.sqrt(self.head_dim)
                    delta = delta + self.role_bias(edge_role).float()
                    score = score.reshape(-1, self.heads).index_add(
                        0, pair, delta
                    ).reshape(batch, rows, size, self.heads)
                score = score.masked_fill(padding[:, None, :, None], -torch.inf)
                probability = score.softmax(dim=2).to(values.dtype)
                read = torch.einsum("bijh,bjhd->bihd", probability, values).reshape(batch * rows, width)
                if pair.numel():
                    weights = probability.reshape(-1, self.heads)[pair]
                    # Exact regrouping: sum incidence probability by role
                    # before applying its shared d-dimensional value.
                    mass = weights.new_zeros((batch * rows * ROLE_COUNT, self.heads),
                                              dtype=torch.float32)
                    mass = mass.index_add(0, recv * ROLE_COUNT + edge_role, weights.float())
                    mass = mass.reshape(batch, rows, ROLE_COUNT, self.heads)
                    rv = self.role_value.weight.reshape(ROLE_COUNT, self.heads, self.head_dim)
                    correction = torch.einsum("birh,rhd->bihd", mass.to(rv.dtype), rv)
                    read = read + correction.reshape(batch * rows, width).to(read.dtype)
                return read.reshape(batch, rows, width)

            operands = (pq[:, start:end], pk, pv)
            reads.append(checkpoint(contract, *operands, use_reentrant=False)
                         if tile < size and torch.is_grad_enabled() else contract(*operands))
        m = torch.cat(reads, dim=1).reshape(batch * size, width).index_select(0, packed_index)
        code = 1 + self.modulate(x)
        u = h + self.out(code[operator] * m)
        if circuits:
            ids = torch.tensor([r for r, _, _, _ in circuits], device=h.device)
            payload = torch.stack([self.kernel(g, root, offset, x, q, k, code, workspace)
                                   for _, g, root, offset in circuits]).to(h.dtype)
            u = u.index_copy(0, ids, h[ids]+payload)
        gate, value = self.up(self.ffnorm(u)).chunk(2, dim=-1)
        return u + self.down(F.silu(gate) * value)

    def read(self, q, k, root, candidates, role=None):
        if not candidates.numel():
            return q.new_empty((0,))
        score = (q[root] * k[candidates]).sum(-1).float() / math.sqrt(self.head_dim)
        if role is not None:
            score = score + self.role_score(q[root].expand_as(k[candidates]), role.expand(candidates.numel()))
        # Softmax of this marginal log mass is the global head/candidate law.
        return score.logsumexp(-1)


    def kernel(self, graph, root, offset, x, q, k, code, workspace):
        """Apply a generated finite weighted operator kernel to its actual input.

        The two sufficient moments are log mass and normalized weighted vector.
        Linear maps preserve the latter; a retained binding is expanded before
        applying any of its occurrences. All map matrices are shared weights.
        """
        width = x.shape[-1]
        value_weight = self.qkv.weight[2 * width:]
        free = workspace
        domains = {}

        def domain(index):
            if index not in domains:
                pending, refs = [index], {}
                while pending:
                    n = graph.nodes[pending.pop()]
                    if n.kind == "cog_domain":
                        refs.setdefault(n.children[0] + offset, None)
                    else:
                        pending.extend(reversed(n.children))
                domains[index] = torch.tensor(tuple(refs), device=x.device, dtype=torch.long)
            return domains[index]

        def reduce(log_weights, means):
            z = log_weights.logsumexp(-1)
            m = (torch.exp(log_weights-z.unsqueeze(-1)).to(means.dtype)[..., None] * means).sum(-2)
            return z, m

        def evaluate(index, env, batch, cache):
            if index in cache:
                return cache[index]
            n = graph.nodes[index]
            kind, children = n.kind, n.children
            if kind in ("cog_source", "cog_source_bound"):
                v = (x[offset+children[0]].expand(batch, -1) if kind == "cog_source"
                     else x[env[int(n.label)]])
                result = (q.new_zeros(batch, dtype=torch.float32), v)
            elif kind in ("cog_map", "cog_map_bound"):
                mass, v = evaluate(children[-1], env, batch, cache)
                c = (code[offset+children[0]] if kind == "cog_map"
                     else code[env[int(n.label)]])
                result = (mass, self.out(c * F.linear(v, value_weight)))
            elif kind == "cog_merge":
                a, b = (evaluate(c, env, batch, cache) for c in children)
                refs = torch.tensor([offset+c for c in children], device=x.device)
                weights = self.read(q, k, offset+index, refs)
                result = reduce(torch.stack((a[0], b[0]), -1)+weights,
                                torch.stack((a[1], b[1]), -2))
            elif kind == "cog_bind":
                refs = domain(children[0])
                scores = self.read(q, k, offset+index, refs)
                # Admission-sized batches, exact online merge of disjoint rows.
                chunk = refs.numel()
                if free is not None:
                    per_row = max(1, batch*width*x.element_size()*len(graph.nodes))
                    chunk = min(chunk, max(1, free//per_row))
                result = None
                for start in range(0, refs.numel(), chunk):
                    selected = refs[start:start+chunk]
                    size = selected.numel()
                    scoped = tuple(e.repeat_interleave(size) for e in env) + (selected.repeat(batch),)
                    mass, v = evaluate(children[1], scoped, batch*size, {})
                    part = reduce(mass.reshape(batch, size)+scores[start:start+size],
                                  v.reshape(batch, size, width))
                    result = part if result is None else reduce(
                        torch.stack((result[0], part[0]), -1),
                        torch.stack((result[1], part[1]), -2))
            else:
                raise RuntimeError(f"unexecutable cognitive descriptor {kind}")
            cache[index] = result
            return result

        return evaluate(graph.nodes[root].children[0], (), 1, {})[1][0]


class Policy(nn.Module):
    def __init__(self, width, recurrence, heads, ff=None):
        super().__init__()
        self.width, self.recurrence = width, recurrence
        self.ff = ff if ff is not None else 4 * width
        # UTF-8 alphabet, not hashes or a learned declaration-name vocabulary.
        self.alphabet = nn.Embedding(256, width)
        self.block = CognitiveBlock(width, heads, self.ff)
        self.value = nn.Linear(width, 1)

    def anchors(self, labels):
        device = self.alphabet.weight.device
        unique = tuple(dict.fromkeys(labels))
        index = {label:i for i,label in enumerate(unique)}
        inverse = torch.tensor([index[label] for label in labels], device=device)
        labels = unique
        lengths = [len(s) for s in labels]
        data = torch.tensor([b for s in labels for b in s], device=device, dtype=torch.long)
        ids = torch.repeat_interleave(torch.arange(len(labels), device=device),
                                      torch.tensor(lengths, device=device), output_size=len(data))
        # Position-dependent sign avoids a bag-of-characters-only anchor.
        positions = torch.tensor([j for s in labels for j in range(len(s))],
                                 device=device, dtype=torch.float32)
        frequency = torch.arange(1, self.width + 1, device=device, dtype=torch.float32)
        phase = torch.cos(positions[:, None] / frequency[None, :])
        payload = self.alphabet(data) * phase.to(self.alphabet.weight.dtype)
        result = payload.new_zeros((len(labels), self.width)).index_add(0, ids, payload)
        return (result / torch.tensor(lengths, device=device, dtype=result.dtype).sqrt()[:, None])[inverse]

    def pack(self, graphs, candidates, completion, frames):
        labels, src, dst, roles, operators, roots, choices, masked, sizes = (
            [], [], [], [], [], [], [], [], [])
        identities, arenas, circuits = [], [], []

        def cell(label, identity):
            i = len(labels)
            labels.append(label.encode("utf8"))
            operators.append(i)
            identities.append(identity)
            return i

        def edge(a, b, role, reverse):
            src.extend((a, b))
            dst.extend((b, a))
            roles.extend((ROLES[role], ROLES[reverse]))

        for graph, aa, frame in zip(graphs, candidates, frames):
            arena = frame.index if frame is not None else CellIndex()
            arenas.append(arena)
            keys = arena.graph(graph)
            offset = len(labels)
            if not completion:
                circuits.extend((offset+r, graph, r, offset) for r in graph.roots
                                if graph.nodes[r].kind == "cognitive")
            local_index, fvars, constants = {}, {}, {}
            edges = [(i, j, c) for i, node in enumerate(graph.nodes)
                     for j, c in enumerate(node.children)] if completion else []
            sample = random.sample(edges, random.randint(1, math.isqrt(len(edges)))) if edges else ()
            selected = set(sample)
            for i, node in enumerate(graph.nodes):
                kind, label = node.kind, node.label
                if kind == "local":
                    name, _, identity = label.partition(":")
                    local_index.setdefault(name, []).append(i)
                    fvars.setdefault(identity, []).append(i)
                elif kind in ("premise", "declaration", "const"):
                    name = label.split(":", 1)[0] if kind == "const" else label
                    constants.setdefault(name, []).append(i)
                    if kind == "premise":
                        local_index.setdefault(label, []).append(i)
                # Arbitrary identifiers remain exact references, not semantic IDs.
                literal = (label.rsplit(":", 1)[-1] if kind in ("lam", "forall", "let")
                           else label if kind in ("bvar", "sort", "lit", "proj", "syntax", "pending_slot", "cog_source_bound", "cog_map_bound") else "")
                cell(kind + ":" + literal, keys[i])
            for i, node in enumerate(graph.nodes):
                previous = None
                for j, child in enumerate(node.children):
                    slot = cell(f"slot:{j}", arena.intern(("slot", keys[i], j)))
                    edge(offset + i, slot, "parent", "slot")
                    if previous is not None:
                        edge(previous, slot, "next", "previous")
                    previous = slot
                    if (i, j, child) in selected:
                        masked.append((slot, offset, len(graph.nodes), child))
                    else:
                        edge(offset + child, slot, "operand", "argument")
                        if node.kind == "app" and j == 0:
                            operators[offset + i] = offset + child
                if node.kind == "fvar":
                    for j in fvars.get(node.label, ()):
                        edge(offset + i, offset + j, "binding", "bound")
            # The actual native telescope is a readable relation, not a mask.
            if not completion:
                for i, node in enumerate(graph.nodes):
                    if node.kind in ("local", "declaration") and node.children:
                        domains, output = graph.telescope(node.children[0])
                        for domain in domains:
                            edge(offset+domain, offset+i, "domain", "parameter")
                        edge(offset+output, offset+i, "codomain", "result")
            root = cell("research frame", arena.intern(("frame",)))
            roots.append(root)
            for r in graph.roots:
                edge(offset + r, root, "root", "frame")
                if not completion and graph.nodes[r].kind == "goal":
                    edge(offset+graph.nodes[r].children[0], root, "codomain", "result")
            ids = []
            for action in aa:
                op, _, arg = action.partition(" ")
                operands = local_index.get(arg, ())
                if arg.startswith("(sl_local ") and arg.endswith(")"):
                    operands = (graph.nodes[graph.roots[0]].children[1+int(arg[10:-1])],)
                elif op == "emit":
                    kind, _, name = arg.partition(" ")
                    if kind == "local":
                        operands = (graph.nodes[graph.roots[0]].children[1+int(name)],)
                    elif kind in ("source", "map", "domain"):
                        operands = (int(name),)
                    elif kind == "constant":
                        operands = constants.get(name, ())
                    op = op + ":" + kind
                    arg = name
                key = arena.intern(("candidate", action, tuple(keys[i] for i in operands)))
                j = cell("action:" + op + (":" + arg if not operands and op != "intro" else ""), key)
                ids.append(j)
                edge(j, root, "candidate", "query")
                for i in operands:
                    edge(offset + i, j, "operator", "application")
                    if not completion:
                        node = graph.nodes[i]
                        if node.kind == "premise" and node.children:
                            node = graph.nodes[node.children[0]]
                        if node.kind in ("local", "declaration") and node.children:
                            domains, output = graph.telescope(node.children[0])
                            for domain in domains:
                                edge(offset+domain, j, "domain", "parameter")
                            edge(offset+output, j, "codomain", "result")
                if len(operands) == 1:
                    operators[j] = offset + operands[0]
            choices.append(ids)
            sizes.append(len(labels) - offset)
        device = self.alphabet.weight.device
        t = lambda v: torch.tensor(v, dtype=torch.long, device=device)
        size = max(sizes)
        indices = [i * size + j for i, n in enumerate(sizes) for j in range(n)]
        packed_index = t(indices)
        # Counting partition: each sparse role incidence belongs to one receiver row.
        buckets = [[] for _ in range(size)]
        for edge_index, target in enumerate(dst):
            buckets[indices[target] % size].append(edge_index)
        row_offsets, order = [0], []
        for bucket in buckets:
            order.extend(bucket)
            row_offsets.append(len(order))
        src, dst, roles = ([a[i] for i in order] for a in (src, dst, roles))
        padding = torch.arange(size, device=device)[None, :] >= t(sizes)[:, None]
        anchor = self.anchors(labels)
        h = anchor
        old, new, old_h, cursor, base = [], [], [], 0, 0
        for frame, n in zip(frames, sizes):
            if frame is not None:
                lookup = {k: i for i, k in enumerate(frame.identities)}
                old_h.append(frame.h)
                for j, k in enumerate(identities[cursor:cursor+n]):
                    if k in lookup:
                        old.append(base + lookup[k])
                        new.append(cursor + j)
                base += frame.h.shape[0]
            cursor += n
        if old:
            h = h.index_copy(0, t(new), torch.cat(old_h).index_select(0, t(old)).to(h.dtype))
        return (h, anchor, t(src), t(dst), t(roles), t(operators), packed_index,
                padding, t(roots), [t(x) for x in choices], masked,
                identities, arenas, sizes, circuits, row_offsets)

    def forward(self, states, candidates, completion=False, recurrence=None, frames=None,
                return_frames=False):
        # All actor, replay and synthetic calls use the same precision law.
        device = self.alphabet.weight.device
        mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=mixed, cache_enabled=not torch.is_grad_enabled()):
            return self._forward(states, candidates, completion, recurrence, frames, return_frames)

    def _forward(self, states, candidates, completion, recurrence, frames, return_frames):
        if frames is None:
            frames = [None] * len(states)
        (h, anchor, src, dst, roles, operators, packed_index, padding, roots,
         choices, masked, identities, arenas, sizes, circuits, row_offsets) = self.pack(states, candidates, completion, frames)
        # Rematerialize deterministic recurrent sweeps instead of retaining
        # every dense attention intermediate through the replay DAG.
        # Freeze the actual workspace partition for forward and adjoint.
        workspace = (torch.cuda.mem_get_info(h.device)[0] + torch.cuda.memory_reserved(h.device)
                     - torch.cuda.memory_allocated(h.device)) if h.is_cuda else None
        # Anchors are constant across the recurrent sweeps of this forward.
        projected_anchor = self.block.anchor(anchor)
        def sweep(state, anchors):
            return self.block(state, anchors, src, dst, roles, operators,
                              packed_index, padding, circuits, row_offsets, workspace)
        if torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
        for _ in range(self.recurrence if recurrence is None else recurrence):
            h = checkpoint(sweep,h,projected_anchor,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() else sweep(h,projected_anchor)
        x, q, k, _ = self.block.project(h, projected_anchor, include_value=False)
        candidate_role = roots.new_tensor(ROLES["candidate"])
        lengths = [a.numel() for a in choices]
        if sum(lengths):
            all_candidates = torch.cat(choices)
            receivers = torch.repeat_interleave(roots, roots.new_tensor(lengths),output_size=sum(lengths))
            scores = self.block.read(q,k,receivers,all_candidates,candidate_role)
            logits = list(scores.split(lengths))
        else:
            logits = [q.new_empty((0,)) for _ in choices]
        value = self.value(x[roots]).squeeze(-1)
        if completion:
            if not masked:
                return logits, value, None, None
            width = max(n for _, _, n, _ in masked)
            groups = []
            for slot, start, n, _ in masked:
                scores = self.block.read(q, k, slot, torch.arange(start, start+n, device=h.device))
                groups.append(F.pad(scores, (0, width-n), value=-torch.inf))
            target = roots.new_tensor([child for _, _, _, child in masked])
            return logits, value, torch.stack(groups), target
        if return_frames:
            parts = h.split(sizes)
            cursor = 0
            result = []
            for arena, part, n in zip(arenas, parts, sizes):
                result.append(Frame(arena, tuple(identities[cursor:cursor+n]), part))
                cursor += n
            return logits, value, result
        return logits, value
