from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
# __file__ 是当前文件的路径；resolve() 将它转换成绝对路径。
# parents[0] 是 utils 目录，parents[1] 是项目根目录 gnn_learning。
# Path 对象支持用 / 拼接子目录，得到项目内的 outputs 路径。
OUT = Path(__file__).resolve().parents[1] / "outputs"
# 导入本模块时就执行这条顶层语句；exist_ok=True 表示目录已存在也不报错。
OUT.mkdir(exist_ok=True)


def save(name):
    """将当前 Matplotlib 图像保存为 PNG，然后关闭图像。"""
    plt.tight_layout()  # 自动调整图中元素的间距。
    image_path = OUT / (name + ".png")
    plt.savefig(image_path, dpi=140)  # dpi 控制图片分辨率。
    plt.close()  # 释放当前图像占用的资源。


def matrix(values,name):
    plt.figure(); plt.imshow(np.asarray(values),cmap='viridis'); plt.colorbar(); save(name)
def graph(a, name, labels=None):
    """用邻接矩阵绘图；labels=None 表示调用者可以不传节点名称。"""
    # np 是 NumPy 的别名，asarray 将 CPU 上的张量转换成 NumPy 数组。
    array = np.asarray(a)

    # .T 表示转置（交换行与列）；allclose 判断两个数组是否近似相等。
    # 这里无向图的矩阵对称，选择 nx.Graph；非对称时选择 nx.DiGraph。
    graph_type = nx.Graph if np.allclose(array, array.T) else nx.DiGraph

    # from_numpy_array 把数组转换成 NetworkX 用来绘图的图对象。
    # 实验 01 使用对称邻接矩阵，此处每个非零位置表示一条连接。
    g = nx.from_numpy_array(array, create_using=graph_type)

    plt.figure()  # 创建一张新的画布。
    # spring_layout 给节点安排二维坐标；seed 固定布局中的随机性。
    positions = nx.spring_layout(g, seed=42)
    nx.draw(
        g,
        positions,
        labels=labels,
        with_labels=True,  # 显示节点文字。
        node_color="lightblue",
    )
    save(name)  # 调用上面的 save，而不是在此重复保存代码。


def embedding(h,y,name):
    h=h.detach().cpu().numpy(); h=h-h.mean(0)
    u,s,_=np.linalg.svd(h,full_matrices=False); z=u[:,:2]*s[:2]
    plt.figure(); plt.scatter(z[:,0],z[:,1],c=np.asarray(y)); save(name)
