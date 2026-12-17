import random
import numpy as np
import torch
import networkx as nx

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)

def adjacency(edge_index, n):
    # edge_index[0] 是发送节点，edge_index[1] 是接收节点；A[接收,发送]
    a = torch.zeros(n, n)
    a[edge_index[1], edge_index[0]] = 1
    return a

def edge_index(a):
    target, source = a.nonzero(as_tuple=True)
    return torch.stack([source, target])

def normalize(a, self_loops=True):
    a = a.clone()
    if self_loops: a.fill_diagonal_(1)
    degree = a.sum(1)
    inv = degree.clamp(min=1).pow(-0.5)
    return inv[:, None] * a * inv[None, :]

def toy():
    a = torch.tensor([[0,1,0,0],[1,0,1,1],[0,1,0,1],[0,1,1,0.]], dtype=torch.float32)
    return a, torch.tensor([[1.,0],[0,1],[1,1],[0,0]])

def dataset(name):
    if name == 'karate':
        g = nx.karate_club_graph()
        y = torch.tensor([int(g.nodes[i]['club']=='Officer') for i in g])
        # 单位特征是可见的节点身份，不含标签。
        x = torch.eye(len(g))
    else:
        g = nx.stochastic_block_model([30,30], [[.32,.025],[.025,.32]], seed=42)
        y = torch.tensor([0]*30+[1]*30)
        x = torch.randn(60, 4) * .8
        x[:,0] += y.float() * .7
    a = torch.tensor(nx.to_numpy_array(g, weight=None), dtype=torch.float32)
    masks = [[],[],[]]
    for label in y.unique():
        idx = (y==label).nonzero().flatten()
        idx = idx[torch.randperm(len(idx))]
        n = len(idx); t=max(2,int(n*.4)); v=max(2,int(n*.2))
        for dest, part in zip(masks,[idx[:t],idx[t:t+v],idx[t+v:]]): dest.extend(part.tolist())
    return a,x,y,[torch.tensor(m) for m in masks]
