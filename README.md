# Dynamic World · H3 轨迹选择器

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/trajectory-selector` · M27-3

限制 H3 特征只能进入候选打分，检查它能否根据场景挑选未来轨迹。

## 代码入口

- 从 [`probe_h3.py`](srcfield/lpd/probe_h3.py) 开始。
- 相关实现见 [`probe_report.py`](srcfield/lpd/probe_report.py)。
- 启动脚本见 [`lpd_probe.sbatch`](srcfield/slurm/lpd_probe.sbatch)。

```sh
git switch method/trajectory-selector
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
PROBE_SEL=1 python3 srcfield/lpd/probe_h3.py sim --name trajectory-selector --xlayers 24,36,42 --lean
```

[早期实验记录](srcfield/EXPERIMENTS.md)中的 M27-3 说明了比较方式。报告预测结果时应标明使用了真实未来、预测状态还是无状态对照。
