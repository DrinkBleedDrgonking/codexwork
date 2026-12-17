import torch
from torch import nn
from models.message_passing import aggregate
from utils.graph import edge_index

class GraphSAGE(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__(); self.linear=nn.Linear(inputs*2,outputs)
    def forward(self,x,a):
        neighbors=aggregate(x,edge_index(a),'mean')
        return torch.relu(self.linear(torch.cat([x,neighbors],dim=1)))
