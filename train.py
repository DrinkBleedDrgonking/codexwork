import argparse,json,copy
from pathlib import Path
import torch
import yaml
import matplotlib.pyplot as plt
from models.gcn import GCN
from utils.graph import seed_all,dataset
from utils.visualization import OUT,save,embedding

def run(name='synthetic',config=None):
    cfg=yaml.safe_load((Path(__file__).parent/'configs/default.yaml').read_text())
    if config: cfg.update(config)
    seed_all(cfg['seed'])
    device=torch.device(cfg['device'])
    a,x,y,split=dataset(name)
    a,x,y=a.to(device),x.to(device),y.to(device)
    train,val,test=[s.to(device) for s in split]
    model=GCN(x.shape[1],cfg['hidden'],2).to(device)
    before=model.embed(x,a).detach().clone()
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    history=[]; best=float('inf'); state=None; gradients=[]
    for epoch in range(cfg['epochs']):
        model.train(); optimizer.zero_grad(); logits=model(x,a)
        loss=torch.nn.functional.cross_entropy(logits[train],y[train]); loss.backward()
        gradients.append({n:float(p.grad.norm()) for n,p in model.named_parameters()})
        optimizer.step(); model.eval()
        with torch.no_grad():
            logits=model(x,a); vl=float(torch.nn.functional.cross_entropy(logits[val],y[val]))
            acc=[float((logits[s].argmax(1)==y[s]).float().mean()) for s in (train,val)]
        history.append([float(loss.detach()),vl,*acc])
        if vl<best: best=vl; state=copy.deepcopy(model.state_dict()); best_epoch=epoch+1
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        logits=model(x,a); after=model.embed(x,a).detach()
        test_acc=float((logits[test].argmax(1)==y[test]).float().mean())
    checkpoint=OUT/(name+'_model.pt'); torch.save(state,checkpoint)
    loaded=GCN(x.shape[1],cfg['hidden'],2).to(device); loaded.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    assert torch.allclose(loaded(x,a),logits)
    result=dict(dataset=name,config=cfg,best_epoch=best_epoch,test_accuracy=test_acc,split=[s.cpu().tolist() for s in split],history=history,gradients=gradients)
    (OUT/(name+'_training.json')).write_text(json.dumps(result,indent=2))
    torch.save(dict(before=before.cpu(),after=after.cpu(),features=x.cpu(),labels=y.cpu()),OUT/(name+'_embeddings.pt'))
    embedding(before,y.cpu(),name+'_before'); embedding(after,y.cpu(),name+'_after')
    plt.figure(); plt.plot([h[0] for h in history],label='train loss'); plt.plot([h[1] for h in history],label='val loss'); plt.legend(); save(name+'_loss')
    plt.figure(); plt.plot([h[2] for h in history],label='train accuracy'); plt.plot([h[3] for h in history],label='val accuracy'); plt.legend(); save(name+'_accuracy')
    print(name,'best epoch',best_epoch,'test accuracy',test_acc)
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--dataset',choices=['synthetic','karate'],default='synthetic'); parser.add_argument('--device',default='cpu',choices=['cpu','mps']); args=parser.parse_args(); run(args.dataset,dict(device=args.device))
