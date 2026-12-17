# import 将库加载到当前模块；此处 json 用于结果保存，torch 用于张量操作。
import json
import torch
from utils.graph import toy,edge_index,normalize,seed_all
from utils.visualization import OUT,matrix,graph
from models.message_passing import aggregate
from models.gcn import GCNLayer

# 下面的导入也服务于实验 02、03；实验 01 不会调用 GCNLayer。


def write(name, result):
    """把结果字典保存成 JSON 文件，同时显示在终端。"""
    # name 是文件名主体（如 "exp01"）；result 是待保存的 Python 字典。
    # OUT 是 visualization.py 定义的输出目录 Path 对象。
    # Path 对象的 / 运算符用于拼接路径，不是数值除法。
    output_path = OUT / (name + ".json")

    # json.dumps 把 Python 字典转成字符串；indent=2 让层级缩进两个空格。
    # 这里保存的是已经用 tolist() 转换过的数据，不直接序列化 Tensor。
    json_text = json.dumps(result, indent=2)
    output_path.write_text(json_text, encoding="utf-8")
    print(json_text)


def exp01():
    """实验 01 主流程：创建数据 → 绘图 → 转换表示 → 保存结果。"""
    # 第一步：调用 utils/graph.py 中的 toy()，它返回两个张量。
    # a, x = ... 是“解包赋值”：第一个返回值给 a，第二个给 x。
    # a：邻接矩阵，形状 [4, 4]；x：节点特征矩阵，形状 [4, 2]。
    a, x = toy()

    # 第二步：为图中的节点编号指定显示名称。
    # 此处用字典显式写出映射：键是编号，值是名称。
    labels = {0: "A", 1: "B", 2: "C", 3: "D"}

    # graph 是绘图函数，来自 utils/visualization.py。
    # 三个实参分别是邻接矩阵、图片名主体、节点名称字典。
    # 它通过 save() 把图片保存到 outputs/graph.png。
    graph(a, "graph", labels)

    # 第三步：调用同名函数 edge_index，将邻接矩阵转换成边索引。
    # 用 edges 接收返回值，避免把 edge_index 函数名覆盖成一个张量。
    # edges 形状 [2, 8]：每列一条边，第一行发送者，第二行接收者。
    edges = edge_index(a)

    # sum(dim=1) 沿列方向求和：把每一行的元素加起来，得到 [1, 3, 2, 2]。
    # dim=1 是指定参数名的写法；对应原来 a.sum(1) 的位置参数写法。
    degrees = a.sum(dim=1)

    # diag 将一维度向量放到二维矩阵的对角线上，其余位置填 0。
    # degrees 形状 [4]，degree_matrix 形状 [4, 4]。
    degree_matrix = torch.diag(degrees)

    # 第四步：用字典将不同数据按名称组织起来。
    # 冒号左边是字符串键，右边是对应值；之后可以用 result["features"] 取值。
    # Tensor.tolist() 将张量转换成 Python 列表，便于写入 JSON。
    result = {
        "adjacency": a.tolist(),
        "features": x.tolist(),
        "edge_index": edges.tolist(),
        "degree": degree_matrix.tolist(),
    }

    # 最后调用本文件上方的 write，保存 outputs/exp01.json 并打印。
    # 到这里实验结束；尚未执行消息聚合或模型训练。
    write("exp01", result)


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
