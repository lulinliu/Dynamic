# Dynamic World · 双向状态回读

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/mix21-bi` · mix21 · 七路对照

从双向模型的父权重继续训练。按物理时刻读取视频中的状态，再写回未来视频行。

## 代码入口

- 从 [`mix21_env.py`](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_env.py) 开始。
- 相关实现见 [`mix21_ddp.py`](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_ddp.py)、[`ddp_core_r5.py`](srcfield/handoff/mix21_ddp_core/ddp_core_r5.py)、[`mix21_data.py`](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_data.py)、[`bidit.py`](srcfield/handoff/bidit20/bidit.py)。

```sh
git switch method/mix21-bi
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

在 [mix21_ddp.py](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_ddp.py) 中选择 `--arm bi`，由 [mix21_env.py](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_env.py) 分派。其余必需参数为 `--out`、`--whitelist`、`--whitelist-sha`、`--gate` 和 `--gate-sha`。只有 fm1k 需要固定子集。训练入口由多进程启动器分配 rank。

先检查 `mix21_data.cond_view` 允许模型看到哪些信息，再在 `step_loss` 中查看未来监督。分支保留所选方法及其依赖。完整注册表和跨方法对照可在 [main](https://github.com/lulinliu/Dynamic) 阅读。

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
