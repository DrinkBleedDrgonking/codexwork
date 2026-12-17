import torch
import networkx as nx
from utils.graph import seed_all,edge_index
from models.message_passing import aggregate
from models.gcn import GCNLayer
from models.graphsage import GraphSAGE
from experiments.core import write

def wl_signature(g,steps=4):
    # 所有节点同色起步，签名用规范字符串表示，跨图可比较。
    colors={v:'0' for v in g}
    for _ in range(steps): colors={v:repr((colors[v],sorted(colors[u] for u in g[v]))) for v in g}
    return sorted(colors.values())
def main():
    seed_all(); g=nx.cycle_graph(6); other=nx.disjoint_union(nx.cycle_graph(3),nx.cycle_graph(3))
    a=torch.tensor(nx.to_numpy_array(g),dtype=torch.float32); b=torch.tensor(nx.to_numpy_array(other),dtype=torch.float32); x=torch.ones(6,2)
    layer=GCNLayer(2,4); sage=GraphSAGE(2,4); perm=torch.randperm(6)
    first=torch.tensor([[1.],[3.]]); second=torch.tensor([[2.],[2.]])
    result=dict(isomorphic=nx.is_isomorphic(g,other),wl_equal=wl_signature(g)==wl_signature(other),gcn_equal=torch.allclose(layer(x,a),layer(x,b)),sage_equal=torch.allclose(sage(x,a),sage(x,b)),permutation_error=float((layer(x[perm],a[perm][:,perm])-layer(x,a)[perm]).abs().max().detach()),same_mean=[first.mean().item(),second.mean().item()],gcn=layer(x,a).tolist(),sage=sage(x,a).tolist())
    assert result['wl_equal'] and result['gcn_equal'] and result['sage_equal']
    write('exp06',result)
if __name__=='__main__': main()
