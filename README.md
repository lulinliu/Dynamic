# Dynamic World · 交叉注意力写入

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/cross-attention` · M2 / M4

将演化后的状态编码为记忆，让冻结的 H3 通过新增的交叉注意力读取。用 `--arm gtd` 估计给定真值状态时的上限。

## 代码入口

- 从 [`render.py`](srcfield/lpd/render.py) 开始。
- 相关实现见 [`model.py`](srcfield/lpd/model.py)、[`render_report.py`](srcfield/lpd/render_report.py)、[`report.py`](srcfield/lpd/report.py)。
- 启动脚本见 [`lpd_r1_train.sbatch`](srcfield/slurm/lpd_r1_train.sbatch)。

```sh
git switch method/cross-attention
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 准备输入

- 需要 MiniMax H3、匹配的 diffusers 版本和 NVIDIA 评测或训练缓存。先检查 `gt.npz`、视频 latent、空提示嵌入及模型路径。重建缓存或解码还需配好项目外的 `h3eval_ctx/h3e_core.py`。
- 早期 LPD Python 入口默认从仓库根目录找数据，可用 `DYNAMIC_WORLD_ROOT` 指定另一个绝对路径。另请检查历史启动脚本中的账户、路径与资源参数。脚本可能一次运行多组实验，下面只给出所选方法的 Python 参数。

## 参数示例

准备好数据和 GPU 环境后，在仓库根目录使用。运行前为本次实验设置独立的输出目录。

```sh
python3 srcfield/lpd/render.py --name cross-attention --arm lpd --variant v3
```

[早期实验记录](srcfield/EXPERIMENTS.md)中的 M2 / M4 说明了比较方式。报告预测结果时应标明使用了真实未来、预测状态还是无状态对照。
