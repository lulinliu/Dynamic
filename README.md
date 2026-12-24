# Dynamic World · 双向读写

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/bidit-bi` · 单向与双向 DiT

在第 32 个 block 后按未来时刻读取视频特征，跨物体和时间更新状态，再写回未来视频行。可用 cut 与 wrong 分别检查关闭写入和错排位置。

## 代码入口

- 从 [`bidit.py`](srcfield/handoff/bidit20/bidit.py) 开始。
- 相关实现见 [`bidit_cli_r3.py`](srcfield/handoff/bidit20/bidit_cli_r3.py)、[`bidit_run.py`](srcfield/handoff/bidit20/bidit_run.py)。
- 启动脚本见 [`bidit_formal_r3.sbatch`](srcfield/handoff/bidit20/bidit_formal_r3.sbatch)。

```sh
git switch method/bidit-bi
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

训练脚本成对训练 bi 和 uni。用 `bidit_cli_r3.py sample` 的 `--modes bi` 选取本分支对应的采样模式。可先用 PyTorch 与 NumPy 运行合成张量自检。

```sh
python3 srcfield/handoff/bidit20/bidit.py selftest
```

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
