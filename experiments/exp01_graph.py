"""实验 01 的入口文件：从这里开始追踪程序。"""

# 在项目根目录的终端运行：python -m experiments.exp01_graph
# -m 表示按模块名称运行；experiments 是文件夹（包），exp01_graph 是文件名。

# from ... import ...：从另一个模块中取得一个函数，供本文件调用。
# exp01 的函数体定义在 experiments/core.py；导入函数不等于调用函数。
# 导入时，Python 会执行被导入模块的顶层语句，建立其中的函数定义。
from experiments.core import exp01

# __name__ 是 Python 自动设置的变量。
# 用上面的 -m 命令启动本文件时，它的值为 "__main__"。
# 如果其他文件只是 import 本模块，这个条件不成立，不会自动运行实验。
if __name__ == "__main__":
    # 括号 () 表示调用函数：现在进入 core.py 中 exp01 的函数体。
    exp01()
