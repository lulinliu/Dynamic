# Dynamic World · 逐步运动场读出

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/source-field` · 源场、搬运与门控

从 H3 中间块读出相邻 latent 之间的位移与运动概率，只训练读出头。

## 代码入口

- 从 [`h3_tia_src.py`](srcfield/ovf/h3_tia_src.py) 开始。

```sh
git switch method/source-field
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

训练器或采样器会加载 `TIA` 接口。将所列模块放入匹配的 mt3 运行环境，使用单独获取的权重和标签。该模块本身没有独立命令行。

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
