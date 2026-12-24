# Dynamic World · Z Carry

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/zcarry` · Z · 跨去噪步状态

下一去噪步接收上一步的隐状态和回读量，再结合新计划更新状态。

## 代码入口

- 从 [`arm_z.py`](srcfield/handoff/mix21_z13/arm_z.py) 开始。
- 相关实现见 [`z_ddp.py`](srcfield/handoff/mix21_z13/z_ddp.py)、[`mix21z_env.py`](srcfield/handoff/mix21_z13/mix21z_env.py)、[`z_eval_gen.py`](srcfield/handoff/mix21_z13/z_eval_gen.py)。

```sh
git switch method/zcarry
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

由 `z_ddp.py` 选择 `--arm zcarry`。先看 `arm_z.py` 中状态如何初始化和更新，再看 `z_eval_gen.py` 如何连接两个采样窗口。版本采用 v8，v8 调整的是评测加载顺序，保留原训练逻辑。

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
