# GNN 从零实现与图推理学习

手动实现 PyTorch 消息传递、GCN、GraphSAGE、R-GCN 与查询条件化实验。核心层不依赖 PyG 或 DGL。

## 安装与运行

macOS ARM64，Python 3.9+；默认 CPU。以下命令在项目根目录执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.exp01_graph
python -m experiments.exp02_message_passing
python -m experiments.exp03_normalization
python -m experiments.exp04_training
python -m experiments.exp05_multihop
python -m experiments.exp06_limitations
python -m experiments.exp07_reasoning
```

单独训练：`python train.py --dataset karate`。可用设备支持时使用 `--device mps`。CPU 为已验证路径。
默认配置见 `configs/default.yaml`。重复运行覆盖同名结果文件。

## 阅读顺序

先阅读 [LEARNING.md](LEARNING.md)，按实验 01–07 顺序执行，然后修改参数验证解释。
`models/` 存放手写模型，`utils/` 存放图操作与绘图，`experiments/` 为独立模块入口。
增加 `experiments/core.py` 共享前三个实验的输出逻辑，避免重复代码。
`data/` 为自定义数据预留；内置图由 NetworkX 本地生成，无需下载。
`outputs/` 保存 JSON 中间值、PNG 图、日志、模型和嵌入。

## 数据与验证范围

人工分类图：固定随机块模型，60 节点，两类，带噪特征。
Karate Club：NetworkX 内置 34 节点图，使用二元 club 标签、单位矩阵节点身份特征，无边权。
每类随机划分约 40%/20%/其余为训练/验证/测试，精确节点索引写入 JSON。
全图结构和特征参与前向；只用训练节点标签计算梯度，验证标签选择 checkpoint，测试标签仅在最后评分。这是传导式节点分类。
单种子小图分数不能推断大规模图性能。CPU 固定种子运行可重复，跨设备与依赖版本应重新验证。

## GitHub 管理

仓库：https://github.com/DrinkBleedDrgonking/codexwork
后续改动使用 `codex/` 分支，按阶段提交；通过测试后发起 draft PR。
虚拟环境与可再生成的大型输出不入库，实际结果摘要保存在 `RESULTS.md`。
