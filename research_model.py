"""Shared-depth, candidate-conditioned attention using native PyTorch kernels."""
import torch
from torch import nn
from torch.nn import functional as F

class Policy(nn.Module):
    def __init__(self, width, heads, recurrence):
        super().__init__()
        self.width, self.recurrence = width, recurrence
        self.embedding = nn.Embedding(257, width, padding_idx=0)
        self.kind = nn.Embedding(3, width)
        self.block = nn.TransformerEncoderLayer(width, heads, 4*width, dropout=0, batch_first=True, norm_first=True)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, 1)

    def forward(self, states, candidates):
        # Each displayed local declaration / goal and candidate is a separate node.
        # This is a presentation-level baseline, not a lossless Lean expression graph.
        device = self.embedding.weight.device
        groups = [[(0,"ROOT")] + [(1,l) for l in s.splitlines() if l.strip()] + [(2,a) for a in aa] for s,aa in zip(states,candidates)]
        n = max(map(len,groups))
        chunks = [list(v.encode("utf8")) for g in groups for _,v in g]
        m = max(map(len,chunks))
        ids = torch.zeros(len(groups),n,m,dtype=torch.long)
        kinds = torch.zeros(len(groups),n,dtype=torch.long)
        mask = torch.ones(len(groups),n,dtype=torch.bool)
        for i,g in enumerate(groups):
            for j,(kind,v) in enumerate(g):
                b = list(v.encode("utf8"))
                ids[i,j,:len(b)] = torch.tensor(b)+1
                kinds[i,j],mask[i,j] = kind,False
        ids,kinds,mask = ids.to(device),kinds.to(device),mask.to(device)
        h = self.embedding(ids).sum(-2) / (ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt())
        h = h+self.kind(kinds)
        for _ in range(self.recurrence):
            h = self.block(h,src_key_padding_mask=mask)
        scores = (self.query(h[:,0:1])*self.key(h)).sum(-1)/self.width**0.5
        logits = [scores[i,len(g)-len(a):len(g)] for i,(g,a) in enumerate(zip(groups,candidates))]
        return logits,self.value(h[:,0]).squeeze(-1)
