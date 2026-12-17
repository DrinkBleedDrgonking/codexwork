import unittest
import torch
from utils.graph import toy,edge_index,normalize,adjacency,seed_all
from models.message_passing import aggregate
from models.gcn import GCNLayer
class Mathematics(unittest.TestCase):
    def test_manual(self):
        a,x=toy(); expected=torch.tensor([[0.,1],[2,1],[0,1],[1,2]])
        torch.testing.assert_close(a@x,expected)
        torch.testing.assert_close(aggregate(x,edge_index(a)),expected)
        torch.testing.assert_close(adjacency(edge_index(a),4),a)
    def test_aggregations(self):
        a,x=toy(); edges=edge_index(a)
        torch.testing.assert_close(aggregate(x,edges,'mean')[1],torch.tensor([2/3,1/3]))
        torch.testing.assert_close(aggregate(x,edges,'max')[1],torch.ones(2))
        self.assertTrue(torch.equal(aggregate(x,torch.empty(2,0,dtype=torch.long)),torch.zeros_like(x)))
    def test_normalization(self):
        a,_=toy(); n=normalize(a)
        self.assertAlmostEqual(float(n[0,1]),1/(8**.5),places=6)
        torch.testing.assert_close(n,n.T)
    def test_gradient(self):
        seed_all(); a,x=toy(); layer=GCNLayer(2,3); layer(x,a).square().sum().backward()
        self.assertGreater(float(layer.transform.weight.grad.norm()),0)
    def test_permutation(self):
        a,x=toy(); perm=torch.tensor([2,0,3,1]); layer=GCNLayer(2,3)
        torch.testing.assert_close(layer(x[perm],a[perm][:,perm]),layer(x,a)[perm])
if __name__=='__main__': unittest.main()
