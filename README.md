# Dynamic World · 短时间窗状态 V

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/m141-v` · M141 · Physical State Tokens

写入 256 维隐藏向量，额外读取短窗内更早的状态。默认窗口为 3，最多可读取之前两个物理时刻。

## 代码入口

- 从 [`train_short.py`](srcfield/handoff/session5_state/clean_train_short_v1/train_short.py) 开始。
- 相关实现见 [`arms_core.py`](srcfield/handoff/session5_state/clean_arms_v3/arms_core.py)、[`pst_core.py`](srcfield/handoff/session5_state/pst_core.py)、[`pst_render.py`](srcfield/handoff/session5_state/pst_render.py)。
- 启动脚本见 [`clean_train_short_run_gpu_v1.sbatch`](srcfield/handoff/session5_state/clean_train_short_v1/clean_train_short_run_gpu_v1.sbatch)。

```sh
git switch method/m141-v
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

在 `train_short.py` 的训练模式选择 `--arm V`。先看 `arms_core.py` 中的注意力掩码和写入向量，再看 `pst_render.py` 如何将状态送回渲染分支。原临时启动文件已缺失，所附 Slurm 文件为训练模板。

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
