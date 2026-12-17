from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
OUT=Path(__file__).resolve().parents[1]/'outputs'
OUT.mkdir(exist_ok=True)

def save(name):
    plt.tight_layout(); plt.savefig(OUT/(name+'.png'),dpi=140); plt.close()
def matrix(values,name):
    plt.figure(); plt.imshow(np.asarray(values),cmap='viridis'); plt.colorbar(); save(name)
def graph(a,name,labels=None):
    g=nx.from_numpy_array(np.asarray(a),create_using=nx.DiGraph if not np.allclose(a,a.T) else nx.Graph)
    plt.figure(); nx.draw(g,nx.spring_layout(g,seed=42),labels=labels,with_labels=True,node_color='lightblue'); save(name)
def embedding(h,y,name):
    h=h.detach().cpu().numpy(); h=h-h.mean(0)
    u,s,_=np.linalg.svd(h,full_matrices=False); z=u[:,:2]*s[:2]
    plt.figure(); plt.scatter(z[:,0],z[:,1],c=np.asarray(y)); save(name)
