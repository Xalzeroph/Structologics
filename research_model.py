"""RSLN: shared relation attention, global cognition and structural pointers."""
import hashlib
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def feature(value, buckets):
    # Opaque feature IDs are neural features, never formal identity.
    return 1 + int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(),
                              "little") % (buckets-1)


class CognitiveBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.relation = nn.Linear(width, 2*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.global_norm = nn.RMSNorm(width)
        self.global_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffnorm = nn.RMSNorm(width)
        self.up = nn.Linear(width, 8*width, bias=False)
        self.down = nn.Linear(4*width, width, bias=False)

    def forward(self, h, src, dst, relations, packed_index, padding):
        n, width = h.shape
        if src.numel():
            q, k, v = self.qkv(self.norm(h)).reshape(n, 3, self.heads,
                                                        self.head_dim).unbind(1)
            rk, rv = self.relation(relations).reshape(-1, 2, self.heads,
                                                     self.head_dim).unbind(1)
            score = ((q[dst]*(k[src]+rk)).sum(-1).float()
                     / math.sqrt(self.head_dim))
            destinations = dst[:, None].expand_as(score)
            maxima = score.new_full((n, self.heads), -torch.inf)
            maxima.scatter_reduce_(0, destinations, score.detach(),
                                   reduce="amax", include_self=True)
            weight = (score - maxima[dst]).exp()
            total = score.new_zeros((n, self.heads)).scatter_add_(0, destinations,
                                                                 weight)
            weight = (weight / total[dst]).to(v.dtype)
            messages = (v[src]+rv)*weight.unsqueeze(-1)
            agg = messages.new_zeros((n, self.heads, self.head_dim))
            agg = agg.index_add(0, dst, messages).reshape(n, width)
            h = h + self.out(agg)
        # Every active object can attend to every other active object of the
        # same research state. Graph locality is not a cognitive restriction.
        shape = (*padding.shape, width)
        x = self.global_norm(h)
        packed = x.new_zeros(padding.numel(), width).index_copy(
            0, packed_index, x).reshape(shape)
        read = self.global_attention(packed, packed, packed,
                                     key_padding_mask=padding,
                                     need_weights=False)[0]
        h = h + read.reshape(-1, width).index_select(0, packed_index)
        gate, value = self.up(self.ffnorm(h)).chunk(2, dim=-1)
        return h + self.down(F.silu(gate)*value)


class Policy(nn.Module):
    def __init__(self, width, recurrence, heads, buckets):
        super().__init__()
        self.width, self.recurrence, self.buckets = width, recurrence, buckets
        self.embedding = nn.Embedding(buckets, width, padding_idx=0)
        self.block = CognitiveBlock(width, heads)
        self.final_norm = nn.RMSNorm(width)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, 1)

    def pack(self, graphs, candidates, completion):
        kinds, labels, src, dst, roles, roots, choices, masked, sizes = (
            [], [], [], [], [], [], [], [], [])
        code = lambda value: feature(value, self.buckets)

        def edge(a, b, role):
            src.extend((a, b))
            dst.extend((b, a))
            roles.extend((code("in:"+role), code("out:"+role)))

        for graph, aa in zip(graphs, candidates):
            offset = len(kinds)
            local_index, fvars, signatures = {}, {}, {}
            edges = [(i, j, child) for i, node in enumerate(graph.nodes)
                     for j, child in enumerate(node.children)]
            selected = random.choice(edges) if completion and edges else None
            for i, node in enumerate(graph.nodes):
                kind, label = node.kind, node.label
                if kind == "local":
                    name, _, identity = label.partition(":")
                    local_index.setdefault(name, []).append(i)
                    fvars.setdefault(identity, []).append(i)
                elif kind == "premise":
                    local_index.setdefault(label, []).append(i)
                kinds.append(code("kind:"+kind))
                # Local names and ephemeral proof/metavariable IDs are
                # routing metadata, not learned features.
                if kind in ("local", "fvar", "mvar", "goal", "premise", "const"):
                    labels.append(0)
                elif kind in ("lam", "forall", "let"):
                    labels.append(code("label:"+label.rsplit(":", 1)[-1]))
                else:
                    labels.append(code("label:"+label) if label else 0)
                for j, child in enumerate(node.children):
                    if (i, j, child) != selected:
                        edge(offset+child, offset+i, "arg:"+str(j))
            for i, node in enumerate(graph.nodes):
                if node.kind == "fvar":
                    for j in fvars.get(node.label, ()):
                        edge(offset+i, offset+j, "binding")
            # Expose function telescopes as typed incidence relations. These are
            # syntactic projections of the native type, never assumed proofs.
            # Do not reconstruct a masked edge through a derived shortcut.
            if not completion:
                for i, node in enumerate(graph.nodes):
                    if node.kind == "local":
                        typ = node.children[0]
                    elif node.kind == "premise" and node.children:
                        typ = graph.nodes[node.children[0]].children[0]
                    else:
                        continue
                    domains, output = graph.telescope(typ)
                    signatures[i] = (typ, domains, output)
                    for j, domain in enumerate(domains):
                        edge(offset+domain, offset+i, "domain:"+str(j))
                    edge(offset+output, offset+i,
                         "codomain" if domains else "provided_type")
            root = len(kinds)
            roots.append(root)
            kinds.append(code("kind:research_root"))
            labels.append(0)
            for r in graph.roots:
                edge(offset+r, root, "root")
            ids = []
            for action in aa:
                j = len(kinds)
                ids.append(j)
                op, _, arg = action.partition(" ")
                kinds.append(code("action:"+op))
                operands = local_index.get(arg, ())
                labels.append(0 if operands or op == "intro" or not arg
                              else code("operand:"+arg))
                edge(root, j, "candidate")
                for i in operands:
                    edge(offset+i, j, "operand")
                    if i in signatures:
                        typ, domains, output = signatures[i]
                        if op == "apply":
                            for k, domain in enumerate(domains):
                                edge(offset+domain, j, "candidate_domain:"+str(k))
                            edge(offset+output, j, "candidate_codomain")
                        else:
                            edge(offset+typ, j, "candidate_type")
            choices.append(ids)
            sizes.append(len(kinds)-offset)
            if selected:
                i, j, child = selected
                masked.append((offset+i, code("in:arg:"+str(j)),
                               offset, len(graph.nodes), child))
        device = self.embedding.weight.device
        t = lambda v: torch.tensor(v, dtype=torch.long, device=device)
        width = max(sizes)
        indices = t([i*width+j for i, size in enumerate(sizes) for j in range(size)])
        padding = torch.arange(width, device=device)[None, :] >= t(sizes)[:, None]
        return (t(kinds), t(labels), t(src), t(dst), t(roles), t(roots),
                [t(x) for x in choices], masked, indices, padding)

    def forward(self, states, candidates, completion=False, recurrence=None):
        kinds, labels, src, dst, roles, roots, choices, masked, indices, padding = (
            self.pack(states, candidates, completion))
        h = self.embedding(kinds)+self.embedding(labels)
        relations = self.embedding(roles)
        for _ in range(self.recurrence if recurrence is None else recurrence):
            h = self.block(h, src, dst, relations, indices, padding)
        h = self.final_norm(h)
        q, k = self.query(h[roots]), self.key(h)
        logits = [(k[a]*q[i]).sum(-1)/math.sqrt(self.width)
                  for i, a in enumerate(choices)]
        value = self.value(h[roots]).squeeze(-1)
        if completion:
            if not masked:
                return logits, value, None, None
            ix = torch.tensor([x[0] for x in masked], device=h.device)
            role = torch.tensor([x[1] for x in masked], device=h.device)
            query = self.query(h[ix]+self.embedding(role))
            scores = [(k[o:o+n]*query[i]).sum(-1)/math.sqrt(self.width)
                      for i, (_, _, o, n, _) in enumerate(masked)]
            target = torch.tensor([x[4] for x in masked], device=h.device)
            return logits, value, pad_sequence(scores, batch_first=True,
                                                padding_value=-torch.inf), target
        return logits, value
