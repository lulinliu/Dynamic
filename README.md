# Dynamic World · CoTracker 事件标注

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/cotracker-events` · M27-12

用真实视频跟踪表面点，把可见点的位移中位数与仿真质心比较。需要独立准备 CoTracker3 离线模型。此处使用未来帧，只能用于标签检验。

## 代码入口

- 从 [`cot_events.py`](srcfield/lpd/cot_events.py) 开始。
- 相关实现见 [`maskseq.py`](srcfield/lpd/maskseq.py)。
- 启动脚本见 [`lpd_cot_events.sbatch`](srcfield/slurm/lpd_cot_events.sbatch)。

```sh
git switch method/cotracker-events
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 准备输入

- 需要视频原片、CoTracker3、gt.npz 和 maskseq_test.npz。
- 早期 LPD Python 入口默认从仓库根目录找数据，可用 `DYNAMIC_WORLD_ROOT` 指定另一个绝对路径。另请检查历史启动脚本中的账户、路径与资源参数。脚本可能一次运行多组实验，下面只给出所选方法的 Python 参数。

## 参数示例

准备好数据和 GPU 环境后，在仓库根目录使用。运行前为本次实验设置独立的输出目录。

```sh
python3 srcfield/lpd/cot_events.py --name cotracker-events
```

[早期实验记录](srcfield/EXPERIMENTS.md)中的 M27-12 说明了比较方式。报告预测结果时应标明使用了真实未来、预测状态还是无状态对照。
