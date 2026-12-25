# Dynamic World

给 MiniMax H3 看一段台球视频，白球正向红球滚去。模型能不能预测红球何时起动？如果把这个事件从预测的状态里移除，生成的视频还会让红球动起来吗？

这个项目把问题分成三步。先从前缀读出场景状态，再沿**物理时间**预测状态变化，最后在**扩散去噪**时让视频读取预测。两条时间轴可以相互作用。探针能读出碰撞、计划能预测碰撞、成片按计划发生碰撞，需要分别检验。

## 视觉预测与 MLLM 修正

当前分支 `method/visual-correction-pilot` 从 [17 帧预测实验](srcfield/handoff/dw014_pilot/README.md) 开始。把真实后续 90 帧留作预测目标。先看物理指令能否在交互发生前改善预测，再考虑生成器能否执行这些预测。下面的总览保留原有方法，便于追溯对照。

```sh
git switch method/visual-correction-pilot
python3 methods.py visual-correction-pilot
```

[新会话速读](AGENTS.md) · [特征契约](srcfield/handoff/dw014_pilot/FEATURES.md) · [训练更新审计](srcfield/handoff/dw014_pilot/audit_run.py) · [按事件计算增益](srcfield/handoff/dw014_pilot/gain.py)

## 从这里开始

`main` 保留已整理的源码和早期实验记录。**原有的 50 个方法分支**分别收录方法和主要实验对照。每个分支都有 README、入口和相关实现。共用同一脚本的分支在 [methods.json](methods.json) 中标明各自的参数或选择值。步数、随机种子等参数变化留在同一分支。

```sh
git clone https://github.com/lulinliu/Dynamic.git
cd Dynamic
python3 methods.py
python3 methods.py mix21-joint
python3 methods.py --check
git switch method/lpd-structured
python3 methods.py
```

已有完整克隆时，先用 `git fetch origin` 更新远端引用。回到总览用 `git switch main`。上面只需要 Python 3.9+ 和 Git。[`methods.py`](methods.py) 只检查清单、解析源码和展示入口，既不下载模型，也不启动训练。已有依赖的环境可以继续做下面的 CPU 自检。

## 当前方法

2026-12-24 整理。后期实现取自 `c451efc` 所在的工作树及当时实际使用的未跟踪模块。mix21 采用 `rel_de94bdf6893be595`，Z 采用 v8。为保留原导入关系，后期模型沿用 [srcfield/handoff](srcfield/handoff) 下面的代码路径。

### mix21 · 七路对照

要比较训练数据量，先看 `fm` 和 `fm1k`。要比较视频与计划如何交换信息，先看 `bi`、`joint`、`pa0` 和 `paback`。后两者只改变回读损失的权重。`fmalign` 在训练时给隐藏状态加入额外监督。

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/mix21-fm`](https://github.com/lulinliu/Dynamic/tree/method/mix21-fm) | 纯 Flow Matching | [`arm_fm_v2.py`](srcfield/handoff/mix21_fm/arm_fm_v2.py) |
| [`method/mix21-fm1k`](https://github.com/lulinliu/Dynamic/tree/method/mix21-fm1k) | 固定千条子集的 FM | [`arm_fm_v2.py`](srcfield/handoff/mix21_fm/arm_fm_v2.py) |
| [`method/mix21-bi`](https://github.com/lulinliu/Dynamic/tree/method/mix21-bi) | 双向状态回读 | [`mix21_env.py`](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_env.py) |
| [`method/mix21-fmalign`](https://github.com/lulinliu/Dynamic/tree/method/mix21-fmalign) | 隐藏状态对齐 | [`fmalign.py`](srcfield/handoff/mix21_align/fmalign.py) |
| [`method/mix21-joint`](https://github.com/lulinliu/Dynamic/tree/method/mix21-joint) | 计划与视频联合去噪 | [`arm_joint_v2.py`](srcfield/handoff/mix21_joint/arm_joint_v2.py) |
| [`method/mix21-pa0`](https://github.com/lulinliu/Dynamic/tree/method/mix21-pa0) | Plan Ahead · 无回读损失 | [`pa_arm_r7.py`](srcfield/handoff/mix21_pa/pa_arm_r7.py) |
| [`method/mix21-paback`](https://github.com/lulinliu/Dynamic/tree/method/mix21-paback) | Plan Ahead · 有回读损失 | [`pa_arm_r7.py`](srcfield/handoff/mix21_pa/pa_arm_r7.py) |

七路由 [mix21_env.py](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_env.py) 分派。[mix21_data.py](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_data.py) 将前缀条件和未来监督分开。[mix21_ddp.py](srcfield/handoff/mix21/releases/rel_de94bdf6893be595/mix21_ddp.py) 校验清单，再进入 [DDP 训练循环](srcfield/handoff/mix21_ddp_core/ddp_core_r5.py)。计划中的六个通道描述局部画面变化，不能直接解释为物体的三维轨迹。

### Z · 跨去噪步状态

这组独立对照比较每步传递 Z 和每步重建 Z。两者共享同一实现，用 `--arm` 选择，不计入上面的七路。

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/zcarry`](https://github.com/lulinliu/Dynamic/tree/method/zcarry) | Z Carry | [`arm_z.py`](srcfield/handoff/mix21_z13/arm_z.py) |
| [`method/zrebuild`](https://github.com/lulinliu/Dynamic/tree/method/zrebuild) | Z Rebuild | [`arm_z.py`](srcfield/handoff/mix21_z13/arm_z.py) |

### M141 · Physical State Tokens

E 写入 12 维显式量，N 和 V 写入 256 维隐状态。N 看同一时刻与初始记忆，V 额外看短时间窗内的历史。实现见 [arms_core.py](srcfield/handoff/session5_state/clean_arms_v3/arms_core.py)。

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/m141-e`](https://github.com/lulinliu/Dynamic/tree/method/m141-e) | 显式状态 E | [`train_short.py`](srcfield/handoff/session5_state/clean_train_short_v1/train_short.py) |
| [`method/m141-n`](https://github.com/lulinliu/Dynamic/tree/method/m141-n) | 同时刻状态 N | [`train_short.py`](srcfield/handoff/session5_state/clean_train_short_v1/train_short.py) |
| [`method/m141-v`](https://github.com/lulinliu/Dynamic/tree/method/m141-v) | 短时间窗状态 V | [`train_short.py`](srcfield/handoff/session5_state/clean_train_short_v1/train_short.py) |

### 单向与双向 DiT

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/bidit-uni`](https://github.com/lulinliu/Dynamic/tree/method/bidit-uni) | 单向写入 | [`bidit.py`](srcfield/handoff/bidit20/bidit.py) |
| [`method/bidit-bi`](https://github.com/lulinliu/Dynamic/tree/method/bidit-bi) | 双向读写 | [`bidit.py`](srcfield/handoff/bidit20/bidit.py) |

### 视频初稿与状态修正

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/preview`](https://github.com/lulinliu/Dynamic/tree/method/preview) | Phase 1 · 去噪初稿 | [`preview_gen.py`](srcfield/handoff/session5_state/phase1_preview20/preview_gen.py) |
| [`method/locked-corrector`](https://github.com/lulinliu/Dynamic/tree/method/locked-corrector) | Phase 2 · 固定读出头 | [`p2_train_r2.py`](srcfield/handoff/phase2_locked20/p2_train_r2.py) |
| [`method/matched-write`](https://github.com/lulinliu/Dynamic/tree/method/matched-write) | Phase 2 · 匹配写入幅度 | [`clow_core_r2.py`](srcfield/handoff/phase2_clow20/clow_core_r2.py) |

### 运行范围与已知缺件

- 每个分支的 `methods.json` 记录入口、参数或方法选择值及文件范围。共享训练器会提到其他方法。比较多路或追踪跨分支依赖时使用 `main`。
- 后期代码保留原校验逻辑。路径调整和脱敏改变了部分文件的哈希，Joint 等模块加载时会拒绝与原版校验值不匹配的文件。正式运行需要匹配的父权重、前缀和目标缓存、冻结清单、校验记录与环境。原环境未导出，M141 仅保留启动模板，原临时启动文件缺失。
- 外部 mt3 运行依赖 `h3eval_ctx/h3e_core.py`、`protocol.py`、旧标签器 `piq_labels_v2` 及第三方 Physics-IQ 评分器、CoTracker 权重需单独提供。仅凭本仓库无法重放完整训练和实评。
- [去噪预览](srcfield/handoff/session5_state/phase1_preview20/preview_gen.py)、[评测窗口生成](srcfield/handoff/mix21_eval/c_gen_r5f.py)和[配对统计](srcfield/handoff/mix21_eval/c_report_r5h.py)分别用于诊断与评测。原始数据、运行凭据和调度服务不随代码发布。

## 早期运动推断与搬运

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/mt3-dynnet`](https://github.com/lulinliu/Dynamic/tree/method/mt3-dynnet) | mt3 · DynNet | [`h3_tia_dyn.py`](research/mt3/train/h3_tia_dyn.py) |
| [`method/motion-disc`](https://github.com/lulinliu/Dynamic/tree/method/motion-disc) | MOTION-DISC | [`h3_tia_probe.py`](research/mt3/train/h3_tia_probe.py) |
| [`method/source-field`](https://github.com/lulinliu/Dynamic/tree/method/source-field) | 逐步运动场读出 | [`h3_tia_src.py`](srcfield/ovf/h3_tia_src.py) |
| [`method/closed-loop`](https://github.com/lulinliu/Dynamic/tree/method/closed-loop) | 运动场闭环搬运 | [`h3_tia_loop.py`](srcfield/ovf/h3_tia_loop.py) |
| [`method/carrier-gate`](https://github.com/lulinliu/Dynamic/tree/method/carrier-gate) | 末帧归属与载体门控 | [`own16_gate.py`](srcfield/lpd/own16_gate.py) |

## 用合成数据检查实现

在 `main` 上准备好 PyTorch 2.x 和 NumPy 后，以下测试无需 H3 权重或视频。它们分别检查双向读写、保持显式读数不变的修正、匹配写入幅度、计划目标和计划网络。

```sh
python3 srcfield/handoff/bidit20/bidit.py selftest
python3 srcfield/handoff/phase2_locked20/p2_core.py
python3 srcfield/handoff/phase2_clow20/clow_core_r2.py
python3 srcfield/handoff/mix21_pa/pa_energy.py selftest
python3 srcfield/handoff/mix21_pa/pa_plan.py selftest
```

## 早期 LPD-DiT

<details>
<summary>展开方法分支与代码入口（M0–M27）</summary>

| 分支 | 方法 | 入口 |
| --- | --- | --- |
| [`method/lpd-direct`](https://github.com/lulinliu/Dynamic/tree/method/lpd-direct) | 直接预测 | [`train_dyn.py`](srcfield/lpd/train_dyn.py) |
| [`method/lpd-recurrent`](https://github.com/lulinliu/Dynamic/tree/method/lpd-recurrent) | 隐状态递推 | [`train_dyn.py`](srcfield/lpd/train_dyn.py) |
| [`method/lpd-structured`](https://github.com/lulinliu/Dynamic/tree/method/lpd-structured) | 结构化动力学 | [`train_dyn.py`](srcfield/lpd/train_dyn.py) |
| [`method/object-dynamics`](https://github.com/lulinliu/Dynamic/tree/method/object-dynamics) | 物体间的相互作用 | [`train_obj.py`](srcfield/lpd/train_obj.py) |
| [`method/flow-traj`](https://github.com/lulinliu/Dynamic/tree/method/flow-traj) | 轨迹 Flow Matching | [`gen_dyn.py`](srcfield/lpd/gen_dyn.py) |
| [`method/flow-rec`](https://github.com/lulinliu/Dynamic/tree/method/flow-rec) | 递归 Flow Matching | [`gen_dyn.py`](srcfield/lpd/gen_dyn.py) |
| [`method/cross-attention`](https://github.com/lulinliu/Dynamic/tree/method/cross-attention) | 交叉注意力写入 | [`render.py`](srcfield/lpd/render.py) |
| [`method/splat`](https://github.com/lulinliu/Dynamic/tree/method/splat) | 位移场前向投影 | [`render_if.py`](srcfield/lpd/render_if.py) |
| [`method/sequence-rows`](https://github.com/lulinliu/Dynamic/tree/method/sequence-rows) | 序列追加写入 | [`render_if.py`](srcfield/lpd/render_if.py) |
| [`method/in-loop`](https://github.com/lulinliu/Dynamic/tree/method/in-loop) | 去噪循环中的状态更新 | [`inloop.py`](srcfield/lpd/inloop.py) |
| [`method/transport`](https://github.com/lulinliu/Dynamic/tree/method/transport) | 画面搬运 | [`sample.py`](srcfield/lpd/sample.py) |
| [`method/lora-bridge`](https://github.com/lulinliu/Dynamic/tree/method/lora-bridge) | Bridge LoRA | [`lora_render.py`](srcfield/lpd/lora_render.py) |
| [`method/lora-read`](https://github.com/lulinliu/Dynamic/tree/method/lora-read) | Read LoRA | [`lora_render.py`](srcfield/lpd/lora_render.py) |
| [`method/trajectory-head`](https://github.com/lulinliu/Dynamic/tree/method/trajectory-head) | 外接轨迹读出头 | [`lora_traj.py`](srcfield/lpd/lora_traj.py) |
| [`method/state-token`](https://github.com/lulinliu/Dynamic/tree/method/state-token) | 每物体一个状态 token | [`dit_state.py`](srcfield/lpd/dit_state.py) |
| [`method/carrier`](https://github.com/lulinliu/Dynamic/tree/method/carrier) | Carrier Tokens | [`dit_carry.py`](srcfield/lpd/dit_carry.py) |
| [`method/dynamics-token`](https://github.com/lulinliu/Dynamic/tree/method/dynamics-token) | 逐时刻动力学 token | [`dit_dyn.py`](srcfield/lpd/dit_dyn.py) |
| [`method/state-to-carrier`](https://github.com/lulinliu/Dynamic/tree/method/state-to-carrier) | 内部状态驱动载体 | [`sample.py`](srcfield/lpd/sample.py) |
| [`method/event-align`](https://github.com/lulinliu/Dynamic/tree/method/event-align) | DiT 事件对齐 | [`dit_align.py`](srcfield/lpd/dit_align.py) |
| [`method/h3-probe`](https://github.com/lulinliu/Dynamic/tree/method/h3-probe) | 逐层物理探针 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/event-head`](https://github.com/lulinliu/Dynamic/tree/method/event-head) | 事件读出头 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/event-time`](https://github.com/lulinliu/Dynamic/tree/method/event-time) | 带时间轴的事件头 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/latent-time`](https://github.com/lulinliu/Dynamic/tree/method/latent-time) | 逐 latent 读出 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/i2v`](https://github.com/lulinliu/Dynamic/tree/method/i2v) | 单帧 I2V 基线 | [`i2v_sample.py`](srcfield/lpd/i2v_sample.py) |
| [`method/multi-trajectory`](https://github.com/lulinliu/Dynamic/tree/method/multi-trajectory) | 多候选轨迹 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/trajectory-selector`](https://github.com/lulinliu/Dynamic/tree/method/trajectory-selector) | H3 轨迹选择器 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/context-tokens`](https://github.com/lulinliu/Dynamic/tree/method/context-tokens) | 前缀 token 事件读出 | [`probe_h3.py`](srcfield/lpd/probe_h3.py) |
| [`method/cotracker-events`](https://github.com/lulinliu/Dynamic/tree/method/cotracker-events) | CoTracker 事件标注 | [`cot_events.py`](srcfield/lpd/cot_events.py) |

</details>

### 在 CPU 上验证状态更新

在 `main` 上准备好 PyTorch 2.x 和 NumPy 后运行下面两项。第一个用合成张量验证三种动力学模型的输出形状、初始静止条件和梯度。第二个检查物体模型的投影、惯性与多候选输出。

```sh
python3 srcfield/lpd/smoke_dynamics.py
CUDA_VISIBLE_DEVICES="" python3 srcfield/lpd/model_obj.py
```

### 数据、训练与评测

- **前缀和未来**　早期续写配置在 [h3rig.py](srcfield/lpd/h3rig.py)。17 帧前缀编码成 5 个 latent，随后 90 帧对应 27 个 latent。图生视频基线只给一帧。
- **缓存**　[数据准备](probe_prep/README.md)说明仿真轨迹、切片和标签。先看 [gt_tracks.py](srcfield/lpd/gt_tracks.py)，再看 [cache_feats.py](srcfield/lpd/cache_feats.py) 和 [cache_lat.py](srcfield/lpd/cache_lat.py)。注意原生 30 fps 和重采样片段的时间映射。
- **环境**　训练和采样需要匹配的 CUDA、PyTorch、NumPy、PyAV、MiniMax H3 权重及支持所用 H3 接口的 diffusers。旧环境版本见数据准备文档。早期 `srcfield/lpd` 的 Python 入口默认以仓库为根目录。若数据与权重放在别处，可以把 `DYNAMIC_WORLD_ROOT` 设为包含 `data/` 和 `models/` 的绝对路径。外部依赖和额外输入随方法而变，详见分支说明。Slurm 脚本中的路径、分区和账户只适用于当时的环境。
- **评测**　[eval_gt.py](srcfield/lpd/eval_gt.py) 用仿真真值检查成片，[piq_eval.py](srcfield/lpd/piq_eval.py) 是早期 Physics-IQ 入口。注意区分轨迹误差、成片中物体的位置与外观、交互事件的命中和误报。真值轨迹注入只给出执行上限。

## 如何读实验记录

[实验表](srcfield/EXPERIMENTS.md)按 M0–M27 列出输入、读出方式、测试集和更正。[历史交接](srcfield/HANDOFF.md)保留当时的设计取舍，[最初的研究概览](https://github.com/lulinliu/Dynamic/blob/1c7a5429f4d2518e8c71e82019a15bd758f13220/README.md)解释了为什么转向交互事件。

例如 M27 的事件头显式保留时间后，预测哪些物体会起动和预测具体起动时刻仍是两项任务。把 27 个未来 latent 先取平均会丢掉时间信息。要核对影响，可以并排读 [事件头](https://github.com/lulinliu/Dynamic/tree/method/event-time) 与 [逐 latent 读出](https://github.com/lulinliu/Dynamic/tree/method/latent-time) 的输入配置。

代码快照不包含训练数据、权重、推理视频或运行日志。请按对应实验的协议解读记录。分支存在只说明收录了实现，不能据此认定训练已完成或方法已优于基线。
