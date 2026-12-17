import random
import torch
import networkx as nx
import matplotlib.pyplot as plt
from models.rgcn import QueryGNN
from utils.graph import seed_all
from utils.visualization import OUT,save
from experiments.core import write

def sample(rng,larger=False):
    n=rng.randint(12,18) if larger else rng.randint(7,11)
    # 有向随机家族树，另加 lives_in 干扰边；拒绝多答案查询。
    parents=[(rng.randrange(v),v,0) for v in range(1,n)]
    edges=parents+[(v,rng.randrange(n),1) for v in range(n)]
    choices=[]
    for source in range(n):
        for query in range(2):
            reached={source}
            for _ in range(query+1): reached={v for u,v,r in parents if u in reached}
            if len(reached)==1: choices.append((source,query,next(iter(reached))))
    if not choices: return sample(rng,larger)
    source,query,target=rng.choice(choices)
    perm=list(range(n)); rng.shuffle(perm)
    edges=[(perm[u],perm[v],r) for u,v,r in edges]
    return n,torch.tensor([[u,v] for u,v,r in edges]).T,torch.tensor([r for u,v,r in edges]),perm[source],query,perm[target]

def main():
    seed_all(); rng=random.Random(42)
    train=[sample(rng) for _ in range(160)]; val=[sample(rng) for _ in range(40)]; test=[sample(rng,True) for _ in range(60)]
    model=QueryGNN(); optimizer=torch.optim.Adam(model.parameters(),lr=.005); history=[]; best=-1
    def evaluate(data):
        with torch.no_grad(): return sum(int(model(*s[:5]).argmax())==s[5] for s in data)/len(data)
    for epoch in range(35):
        rng.shuffle(train); total=0
        for s in train:
            optimizer.zero_grad(); loss=torch.nn.functional.cross_entropy(model(*s[:5])[None],torch.tensor([s[5]])); loss.backward(); optimizer.step(); total+=loss.item()
        accuracy=evaluate(val); history.append([total/len(train),accuracy])
        if accuracy>best:
            best=accuracy; torch.save(model.state_dict(),OUT/'reasoning_model.pt')
    model.load_state_dict(torch.load(OUT/'reasoning_model.pt',weights_only=True))
    # Alice -> Bob -> Carol；城市节点及其他关系构成干扰。
    edges=torch.tensor([[0,1,0,1],[1,2,3,4]]); types=torch.tensor([0,0,1,1]); names=['Alice','Bob','Carol','Beijing','Shanghai']
    with torch.no_grad(): scores=model(5,edges,types,0,1).tolist()
    g=nx.DiGraph(); g.add_nodes_from(range(5)); g.add_edges_from(edges.T.tolist()); pos=nx.spring_layout(g,seed=42)
    plt.figure(); nx.draw(g,pos,labels=dict(enumerate(names)),node_color=scores,cmap='viridis',with_labels=True); nx.draw_networkx_edge_labels(g,pos,edge_labels={(int(u),int(v)):['parent_of','lives_in'][r] for (u,v),r in zip(edges.T,types)}); save('reasoning_query')
    plt.figure(); plt.plot([r[0] for r in history]); plt.xlabel('epoch'); plt.ylabel('loss'); save('reasoning_loss')
    write('exp07',dict(train_graphs=160,val_graphs=40,test_graphs=60,test_larger_graphs=True,test_accuracy=evaluate(test),validation_accuracy=best,history=history,example_scores=dict(zip(names,scores)),example_answer=names[max(range(5),key=lambda i:scores[i])]))
if __name__=='__main__': main()
