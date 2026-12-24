# Dynamic World · 画面搬运

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/transport` · M10 / M14

用位移场搬运第 16 帧，先得到粗略视频，再放开锚定让 H3 修补。默认示例用仿真信息，不能作为未知未来的预测分数。

## 代码入口

- 从 [`sample.py`](srcfield/lpd/sample.py) 开始。
- 相关实现见 [`transport.py`](srcfield/lpd/transport.py)、[`mask16.py`](srcfield/lpd/mask16.py)、[`sample_report.py`](srcfield/lpd/sample_report.py)。
- 启动脚本见 [`lpd_sample.sbatch`](srcfield/slurm/lpd_sample.sbatch)。

```sh
git switch method/transport
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 准备输入

- 需要 MiniMax H3、匹配的 diffusers 版本和 NVIDIA 评测或训练缓存。先检查 `gt.npz`、视频 latent、空提示嵌入及模型路径。重建缓存或解码还需配好项目外的 `h3eval_ctx/h3e_core.py`。
- 采样还会加载 `srcfield/corr` 中的 `corr_eval` 和 `label_base`。标签计算还需单独提供旧版 `piq_labels_v2`。
- 早期 LPD Python 入口默认从仓库根目录找数据，可用 `DYNAMIC_WORLD_ROOT` 指定另一个绝对路径。另请检查历史启动脚本中的账户、路径与资源参数。脚本可能一次运行多组实验，下面只给出所选方法的 Python 参数。

## 参数示例

准备好数据和 GPU 环境后，在仓库根目录使用。运行前为本次实验设置独立的输出目录。

```sh
python3 srcfield/lpd/sample.py --arm transport --transport com --tr-warp pix
```

[早期实验记录](srcfield/EXPERIMENTS.md)中的 M10 / M14 说明了比较方式。报告预测结果时应标明使用了真实未来、预测状态还是无状态对照。
