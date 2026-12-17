import json
import torch
from utils.graph import toy,edge_index,normalize,seed_all
from utils.visualization import OUT,matrix,graph
from models.message_passing import aggregate
from models.gcn import GCNLayer

def write(name,result):
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
def exp01():
    a,x=toy(); graph(a,'graph',dict(enumerate('ABCD')))
    write('exp01',dict(adjacency=a.tolist(),features=x.tolist(),edge_index=edge_index(a).tolist(),degree=torch.diag(a.sum(1)).tolist()))
def exp02():
    a,x=toy(); results={}
    for kind in ['sum','mean','max']:
        out,trace=aggregate(x,edge_index(a),kind,True); results[kind]=trace; matrix(out,'messages_'+kind)
    assert torch.equal(a@x,aggregate(x,edge_index(a)))
    write('exp02',results)
def exp03():
    seed_all(); a,x=toy(); matrix(a,'adjacency_raw'); matrix(normalize(a),'adjacency_normalized'); results={}
    for option in ['baseline','no_self_loops','no_normalization','no_parameters','no_activation']:
        seed_all(); layer=GCNLayer(2,2,self_loops=option!='no_self_loops',normalized=option!='no_normalization',learnable=option!='no_parameters',activation=option!='no_activation')
        if option != 'no_parameters':
            with torch.no_grad(): layer.transform.weight.copy_(torch.tensor([[1.,-2.],[-1.,.5]]))
        out,shapes=layer(x,a,True); results[option]=dict(output=out.tolist(),shapes=shapes)
    write('exp03',results)
def exp04():
    from train import run
    run('synthetic'); run('karate')
