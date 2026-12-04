"""RSLN: shared relation attention, global cognition and structural pointers."""
import hashlib
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from itertools import groupby


def feature(value, buckets):
    # Opaque feature IDs are neural features, never formal identity.
    return 1 + int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(),
                              "little") % (buckets-1)


class CognitiveBlock(nn.Module):
    """One shared object/relationship transition; explicit edges stay sparse."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.endpoints = nn.Linear(width, 2*width, bias=False)
        self.edge_norm = nn.RMSNorm(width)
        self.edge_gate = nn.Parameter(torch.zeros(width))
        self.edge_key = nn.Parameter(torch.ones(width))
        self.edge_value = nn.Parameter(torch.ones(width))
        self.out = nn.Linear(width, width, bias=False)
        self.count_projection = nn.Linear(1, width, bias=False)
        self.global_norm = nn.RMSNorm(width)
        self.global_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffnorm = nn.RMSNorm(width)
        self.up = nn.Linear(width, 8*width, bias=False)
        self.down = nn.Linear(4*width, width, bias=False)
        self.anchor_gate = nn.Parameter(torch.zeros(width))
        self.object_gate = nn.Parameter(torch.zeros(width))

    def forward(self, h, z, anchor, role_anchor, src, dst, degree, packed_index, padding):
        n, width = h.shape
        # The exact graph is an immutable anchor, not an overwritten latent.
        previous = h
        hn = self.norm(h)
        if src.numel():
            left, right = self.endpoints(hn).chunk(2, dim=-1)
            # Distinct edge states are updated from their ordered endpoints
            # and previous state. No dense all-pair or triangle tensor.
            proposal = F.silu(left[src] + right[dst] + role_anchor + self.edge_norm(z))
            z = torch.lerp(z, proposal, self.edge_gate.sigmoid().to(z.dtype))
            q, k, v = self.qkv(hn).reshape(n, 3, self.heads,
                                           self.head_dim).unbind(1)
            normalized = self.edge_norm(z)
            rk = (normalized*self.edge_key).reshape(-1,self.heads,self.head_dim)
            rv = (normalized*self.edge_value).reshape_as(rk)
            score = ((q[dst]*(k[src]+rk)).sum(-1).float()
                     / math.sqrt(self.head_dim))
            destinations = dst[:, None].expand_as(score)
            maxima = score.new_full((n, self.heads), -torch.inf)
            maxima.scatter_reduce_(0, destinations, score.detach(),
                                   reduce="amax", include_self=True)
            weight = (score - maxima[dst]).exp()
            total = score.new_zeros((n, self.heads)).scatter_add_(0, destinations, weight)
            weight = (weight / total[dst]).to(v.dtype)
            messages = (v[src]+rv)*weight.unsqueeze(-1)
            agg = messages.new_zeros((n, self.heads, self.head_dim))
            agg = agg.index_add(0, dst, messages).reshape(n, width)
            # Degree is independent of softmax normalization, preserving
            # multiplicity information even for identical incoming messages.
            h = h + self.out(agg) + self.count_projection(degree.to(h.dtype))
        x = self.global_norm(h)
        packed = x.new_zeros(padding.numel(), width).index_copy(
            0, packed_index, x).reshape(*padding.shape, width)
        read = self.global_attention(packed, packed, packed,
                                     key_padding_mask=padding,
                                     need_weights=False)[0]
        h = h + read.reshape(-1, width).index_select(0, packed_index)
        gate, value = self.up(self.ffnorm(h)).chunk(2, dim=-1)
        proposal = h + self.down(F.silu(gate)*value)
        # Learned per-channel residual update and access to immutable input.
        h = torch.lerp(anchor, proposal, self.anchor_gate.sigmoid().to(h.dtype))
        return torch.lerp(previous, h, self.object_gate.sigmoid().to(h.dtype)), z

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
                     for j, child in enumerate(node.children)] if completion else []
            sample = random.sample(edges, random.randint(1, math.isqrt(len(edges)))) if edges else ()
            selected = set(sample)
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
                    if (i, j, child) not in selected:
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
            for i, j, child in sample:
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
        anchor = self.embedding(kinds)+self.embedding(labels)
        role_anchor = self.embedding(roles)
        degree = torch.bincount(dst,minlength=anchor.shape[0]).float().log1p().unsqueeze(-1)
        h,z = anchor,role_anchor
        for _ in range(self.recurrence if recurrence is None else recurrence):
            h,z = self.block(h,z,anchor,role_anchor,src,dst,degree,indices,padding)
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
            # All holes from the same graph share the candidate key matrix.
            # Use a matrix product rather than repeated per-hole broadcasts.
            cursor=0
            width=max(x[3] for x in masked)
            groups=[]
            for (o,n), group in groupby(masked,key=lambda x:(x[2],x[3])):
                count=sum(1 for _ in group)
                scores=query[cursor:cursor+count] @ k[o:o+n].T / math.sqrt(self.width)
                groups.append(F.pad(scores,(0,width-n),value=-torch.inf))
                cursor+=count
            target = torch.tensor([x[4] for x in masked], device=h.device)
            return logits, value, torch.cat(groups,dim=0), target
        return logits, value
