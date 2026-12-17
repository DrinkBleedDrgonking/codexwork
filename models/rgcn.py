import torch
from torch import nn

class RGCNLayer(nn.Module):
    def __init__(self,hidden,relations):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(relations,hidden,hidden)*.1)
        self.root=nn.Linear(hidden,hidden,bias=False)
        self.relation=nn.Embedding(relations,hidden)
    def forward(self,h,edges,types):
        out=self.root(h)
        for r in range(len(self.weight)):
            src,dst=edges[:,types==r]
            messages=h[src]@self.weight[r]+self.relation.weight[r]
            summed=torch.zeros_like(h).index_add(0,dst,messages)
            counts=torch.bincount(dst,minlength=len(h)).clamp(min=1).to(h.dtype)
            out=out+summed/counts[:,None]
        return torch.relu(out)

class QueryGNN(nn.Module):
    def __init__(self,hidden=16):
        super().__init__()
        self.query=nn.Embedding(2,hidden)
        self.layers=nn.ModuleList([RGCNLayer(hidden,2) for _ in range(2)])
        self.score=nn.Linear(hidden,1)
    def forward(self,n,edges,types,source,query):
        # 无实体 ID 参数；仅将查询向量注入源节点。
        h=self.query.weight.new_zeros(n,self.query.embedding_dim)
        h[source]=self.query(torch.tensor(query,device=h.device))
        for layer in self.layers: h=layer(h,edges,types)
        return self.score(h).squeeze(-1)
