import random
import numpy as np
import torch
import networkx as nx

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)

def adjacency(edge_index, n):
    """把边索引还原为邻接矩阵；n 是节点总数。"""
    # 本函数用于验证表示转换；实验 01 的主流程没有调用它。
    # torch.zeros(n, n) 创建一个 n 行、n 列、所有元素都是 0 的张量。
    a = torch.zeros(n, n)

    # edge_index[0] 取全部发送节点，edge_index[1] 取全部接收节点。
    # 两组索引成对使用，将每条边对应的 a[接收, 发送] 位置设为 1。
    a[edge_index[1], edge_index[0]] = 1
    return a


def edge_index(a):
    """从邻接矩阵提取边；返回形状为 [2, 边数] 的整数张量。"""
    # 本项目统一采用 a[接收节点, 发送节点] 的方向约定。
    # nonzero 找出不为 0 的位置；as_tuple=True 表示按维度分别返回索引。
    # 对二维张量，它返回一个元组：(行号张量, 列号张量)。
    # 例如 a[0, 1] 为 1：接收者是 0（A），发送者是 1（B）。
    target, source = a.nonzero(as_tuple=True)

    # stack 将两个形状为 [8] 的张量沿新维度叠放，得到 [2, 8]。
    # 方括号构成 Python 列表；这里列表中的两个元素本身都是张量。
    # 第一行 source 是发送者，第二行 target 是接收者。
    edges = torch.stack([source, target])
    return edges


def normalize(a, self_loops=True):
    a = a.clone()
    if self_loops: a.fill_diagonal_(1)
    degree = a.sum(1)
    inv = degree.clamp(min=1).pow(-0.5)
    return inv[:, None] * a * inv[None, :]

def toy():
    """创建实验 01 的四节点示例图，返回邻接矩阵和节点特征矩阵。"""
    # def 只定义函数；外部调用 toy() 时才执行这些缩进的语句。
    # 节点顺序固定：A=0、B=1、C=2、D=3。Python 的编号从 0 开始。
    # 外层列表包含 4 个内层列表；每个内层列表构成矩阵的一行。
    # a[i, j]=1 表示 j 可以向 i 发送消息；0 表示没有这条边。
    a = torch.tensor(
        [
            [0, 1, 0, 0],  # A 接收来自 B 的消息。
            [1, 0, 1, 1],  # B 接收来自 A、C、D 的消息。
            [0, 1, 0, 1],  # C 接收来自 B、D 的消息。
            [0, 1, 1, 0],  # D 接收来自 B、C 的消息。
        ],
        # dtype 指定存储元素的数值类型；float32 是 32 位浮点数。
        dtype=torch.float32,
    )

    # x 的每一行是一个节点的数据，每一列是一个特征维度。
    # 这里两个特征是教学用数值；0. 和 1. 是浮点数的写法。
    # D 特征全为 0 仍然可以有邻居；节点数据与连接结构分别存储。
    x = torch.tensor(
        [
            [1., 0.],  # A 的两个特征。
            [0., 1.],  # B 的两个特征。
            [1., 1.],  # C 的两个特征。
            [0., 0.],  # D 的两个特征。
        ]
    )

    # return 把结果交回调用处；逗号将两个对象组合为一个元组。
    # 调用处的 a, x = toy() 将这个元组拆开，分别接收两个张量。
    return a, x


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
