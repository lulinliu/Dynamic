# Dynamic World · 轨迹 Flow Matching

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/flow-traj` · M5

以整条位移轨迹为随机变量，从噪声中联合恢复所有采样时刻。状态噪声独立于视频噪声。先在缓存特征上学动力学，再单独测生成画面。

## 代码入口

- 从 [`gen_dyn.py`](srcfield/lpd/gen_dyn.py) 开始。
- 相关实现见 [`model.py`](srcfield/lpd/model.py)。
- 启动脚本见 [`lpd_gen.sbatch`](srcfield/slurm/lpd_gen.sbatch)。

```sh
git switch method/flow-traj
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 准备输入

- 先准备 `gt.npz` 与 `feat_h3ctx_l19.npy`、`feat_h3ctx_l29.npy`、`feat_h3ctx_l39.npy`。同一缓存内的片段顺序必须一致。示例使用已缓存的特征，提取特征时才需要 H3。
- 早期 LPD Python 入口默认从仓库根目录找数据，可用 `DYNAMIC_WORLD_ROOT` 指定另一个绝对路径。另请检查历史启动脚本中的账户、路径与资源参数。脚本可能一次运行多组实验，下面只给出所选方法的 Python 参数。

## 参数示例

准备好数据和 GPU 环境后，在仓库根目录使用。运行前为本次实验设置独立的输出目录。

```sh
python3 srcfield/lpd/gen_dyn.py --name flow-traj --form traj
```

[早期实验记录](srcfield/EXPERIMENTS.md)中的 M5 说明了比较方式。报告预测结果时应标明使用了真实未来、预测状态还是无状态对照。
