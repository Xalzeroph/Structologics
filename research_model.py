"""GPU-native ordered observation encoding and shared-depth candidate attention."""
import torch
from torch import nn
from torch.nn import functional as F

class Policy(nn.Module):
    def __init__(self,width,heads,recurrence):
        super().__init__()
        self.width,self.recurrence=width,recurrence
        self.embedding=nn.Embedding(257,width,padding_idx=0)
        self.token_mixer=nn.Conv1d(width,width,3,padding=1)
        self.kind=nn.Embedding(3,width)
        self.block=nn.TransformerEncoderLayer(width,heads,4*width,dropout=0,batch_first=True,norm_first=True)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.value=nn.Linear(width,1)

    def forward(self,states,candidates):
        # Ordered UTF-8 bytes preserve presentation information, not full Lean Expr semantics.
        groups=[[(0,"ROOT")]+[(1,l) for l in s.splitlines() if l.strip()]+[(2,a) for a in aa] for s,aa in zip(states,candidates)]
        n=max(map(len,groups))
        flat=[(i*n+j,k,list(v.encode("utf8"))) for i,g in enumerate(groups) for j,(k,v) in enumerate(g)]
        m=max(len(b) for _,_,b in flat)
        ids=torch.tensor([b+[0]*(m-len(b)) for _,_,b in flat],dtype=torch.long)
        valid=ids.ne(0)
        ids=(ids+valid.long()).to(self.embedding.weight.device)
        # Byte value zero is not present in well-formed Lean source observations.
        valid=valid.to(ids.device)
        pos=torch.arange(m,device=ids.device,dtype=torch.float32)
        freq=torch.exp(-torch.arange(0,self.width,2,device=ids.device,dtype=torch.float32)*9.21034/self.width)
        phase=pos[:,None]*freq
        position=torch.stack((phase.sin(),phase.cos()),dim=-1).flatten(1)[:,:self.width]
        h=self.embedding(ids)+position.to(self.embedding.weight.dtype)[None,:,:]*valid[:,:,None]
        h=h*valid[:,:,None]
        h=F.gelu(self.token_mixer(h.transpose(1,2)).transpose(1,2))
        h=(h*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1).sqrt()
        h=h+self.kind(torch.tensor([k for _,k,_ in flat],device=ids.device))
        index=torch.tensor([i for i,_,_ in flat],device=ids.device)
        packed=h.new_zeros(len(groups)*n,self.width).index_copy(0,index,h).reshape(len(groups),n,self.width)
        mask=torch.ones(len(groups)*n,dtype=torch.bool,device=ids.device)
        mask[index]=False
        mask=mask.reshape(len(groups),n)
        for _ in range(self.recurrence):
            packed=self.block(packed,src_key_padding_mask=mask)
        scores=(self.query(packed[:,0:1])*self.key(packed)).sum(-1)/self.width**0.5
        return [scores[i,len(g)-len(a):len(g)] for i,(g,a) in enumerate(zip(groups,candidates))],self.value(packed[:,0]).squeeze(-1)
