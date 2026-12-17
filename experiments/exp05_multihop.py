import torch
import networkx as nx
import matplotlib.pyplot as plt
from utils.graph import normalize,seed_all
from utils.visualization import matrix,save
from experiments.core import write
from models.gcn import GCNLayer

def main():
    seed_all(); a=torch.tensor(nx.to_numpy_array(nx.path_graph(20)),dtype=torch.float32)
    h=torch.rand(20,8); layers=torch.nn.ModuleList([GCNLayer(8,8,learnable=False) for _ in range(16)])
    results=[]
    for depth,layer in enumerate(layers,1):
        h=layer(h,a)
        if depth in [1,2,4,8,16]:
            unit=torch.nn.functional.normalize(h,dim=1); cos=unit@unit.T
            results.append(dict(depth=depth,cosine=float(cos[~torch.eye(20,dtype=torch.bool)].mean()),reachable_from_0=min(depth+1,20)))
            matrix(h,'depth_'+str(depth))
    plt.figure(); plt.plot([r['depth'] for r in results],[r['cosine'] for r in results],'o-'); plt.xlabel('depth'); plt.ylabel('mean cosine'); save('depth_similarity')
    sensitivity=[]
    for depth in [2,3,4,5,6]:
        g=nx.balanced_tree(2,depth); adj=torch.tensor(nx.to_numpy_array(g),dtype=torch.float32); op=normalize(adj)
        x=torch.ones(len(g),1,requires_grad=True); propagated=x
        for _ in range(depth): propagated=op@propagated
        grad=torch.autograd.grad(propagated[0,0],x)[0]
        leaves=[v for v in g if g.degree(v)==1]
        perturbed=x.detach().clone(); perturbed[leaves[0]]+=.01
        changed=perturbed
        for _ in range(depth): changed=op@changed
        sensitivity.append(dict(depth=depth,leaves=len(leaves),leaf_gradient=float(grad[leaves].abs().mean()),finite_difference=float((changed[0]-propagated[0]).detach()/.01)))
    plt.figure(); plt.semilogy([r['leaves'] for r in sensitivity],[r['leaf_gradient'] for r in sensitivity],'o-'); plt.xlabel('number of leaves'); plt.ylabel('root sensitivity per leaf'); save('bottleneck_sensitivity')
    write('exp05',dict(smoothing=results,bottleneck=sensitivity))
if __name__=='__main__': main()
