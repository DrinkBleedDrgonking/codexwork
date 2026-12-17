import unittest
import torch
from models.rgcn import RGCNLayer,QueryGNN
from models.graphsage import GraphSAGE
from utils.graph import toy,seed_all
from experiments.exp07_reasoning import sample
import random
class Advanced(unittest.TestCase):
    def test_relation_direction(self):
        layer=RGCNLayer(1,2)
        with torch.no_grad():
            layer.root.weight.zero_(); layer.relation.weight.zero_(); layer.weight[0].fill_(2); layer.weight[1].fill_(3)
        x=torch.tensor([[1.],[2.],[0.]])
        edges=torch.tensor([[0,1],[2,2]]); types=torch.tensor([0,1])
        torch.testing.assert_close(layer(x,edges,types),torch.tensor([[0.],[0.],[8.]]))
    def test_query_gradient(self):
        seed_all(); model=QueryGNN(); edges=torch.tensor([[0,1],[1,2]]); types=torch.zeros(2,dtype=torch.long)
        torch.nn.functional.cross_entropy(model(3,edges,types,0,1)[None],torch.tensor([2])).backward()
        self.assertGreater(float(model.query.weight.grad.norm()),0)
        self.assertGreater(float(model.layers[0].weight.grad.norm()),0)
    def test_sage_equivariance(self):
        a,x=toy(); model=GraphSAGE(2,4); perm=torch.tensor([2,3,0,1])
        torch.testing.assert_close(model(x,a)[perm],model(x[perm],a[perm][:,perm]))
    def test_reasoning_targets(self):
        rng=random.Random(10)
        for _ in range(100):
            n,edges,types,source,q,target=sample(rng)
            reached={source}
            for hop in range(q+1): reached={int(v) for (u,v),r in zip(edges.T,types) if int(u) in reached and int(r)==0}
            self.assertEqual(reached,{target})
if __name__=='__main__': unittest.main()
