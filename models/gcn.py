import torch
from torch import nn
from utils.graph import normalize

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features, self_loops=True, normalized=True, learnable=True, activation=False):
        super().__init__()
        if not learnable and in_features != out_features: raise ValueError('无参数层需保持维度')
        self.transform=nn.Linear(in_features,out_features,bias=False) if learnable else nn.Identity()
        self.self_loops,self.normalized,self.activation=self_loops,normalized,activation

    def forward(self,x,a,trace=False):
        adjusted=a.clone()
        if self.self_loops: adjusted.fill_diagonal_(1)
        operator=normalize(a,self.self_loops) if self.normalized else adjusted
        aggregated=operator @ x
        transformed=self.transform(aggregated)
        out=torch.relu(transformed) if self.activation else transformed
        if trace: return out,dict(input=list(x.shape),adjacency=list(a.shape),degree=list(adjusted.sum(1).shape),aggregated=list(aggregated.shape),transformed=list(transformed.shape),output=list(out.shape))
        return out

class GCN(nn.Module):
    def __init__(self, inputs, hidden, classes):
        super().__init__()
        self.first=GCNLayer(inputs,hidden,activation=True)
        self.second=GCNLayer(hidden,classes)
    def embed(self,x,a): return self.first(x,a)
    def forward(self,x,a): return self.second(self.embed(x,a),a)
