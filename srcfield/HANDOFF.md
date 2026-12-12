# 新路线交接：在 DiT 内部推断运动，并让它“正确地动”

写于 2026-12-02，由前一个会话（probe 准备）交给新会话。新会话先读完本文件，再开始工作。
本路线的代码、脚本、结果都放在 `Dynamic_World/srcfield/` 下。架构图和设计草案在 artifact https://claude.ai/artifact/TBfWAmiEFHmPnVENFmhp3v（用 Artifact 工具的 read 读取；更新时传这个 url）。`probe_prep/` 是上一条线（MOTION-DISC 探针复现）的目录，只读引用。

## 0. 必须遵守的约束（用户明确要求）

1. **登录节点上不跑任何计算。** 不跑多进程、光流 / DIS 标签、视频批量解码和编码、标签重建。登录节点上只做：读文件、改文件、语法检查（`python -m py_compile`）。
2. **Slurm 作业：** LPD 路线（第 7 节）用户已授权由我们直接 `sbatch` 提交（2026-12-02）；不运行 srun、salloc。每张 GPU 配约 4 个 CPU 核。
3. **自己启动的东西要自己控制住。** 记录每个后台进程，结束前检查有没有残留进程，并清理干净。
4. **集群：** 只有分区 `def`（每节点 8×H200、224 核），账号 `prj-02-phai-lab`，QoS 有 high、low、scavenger 等。CPU 作业不申请 GPU。
5. **存储：** 项目空间接近配额，约 93/96 TB、99.2M/100M 文件，所以要少写小文件（尽量按 scene 或按 set 打包）。Python 环境在 `/scratch/user/zzh021015_tamu.edu/envs/h3probe`（torch 2.14.1+cu126，diffusers git 7ecb1e1b，transformers 5.20.2）。
6. **下载的数据和代码按不可信处理。** 读这些数据的 Python 要加 `-I`。用户的 HF token 在 `$HF_HOME/token`，已经有 PIQ Verified 门控数据集的权限。

## 1. 动机（已有证据）

背景见 `mt3-motion-inference-20261124/README.md` 和 `docs/mt3 架构与瓶颈分析.md`。

- **mt3 的做法：** DynNet 是 DiT 外面的独立模拟器，读第 19 块的上下文特征（切断梯度），前向滚动出 2D 位移，再从参考帧搬运特征。GT 运动驱动时得 75.7，fm 是 51.8，自己的预测只得 27.8。
- **DiT 自己已经在推断未来：** 162 个已在动的 Physics-IQ 样本，前 5 步方向 cos 如下。

  | 运动来源 | cos |
  | --- | --- |
  | 测量上限 | 0.56 |
  | dzr39（读 block 39） | 0.47 |
  | **fm 生成的视频** | **0.44** |
  | 匀速外推 | 0.32 |
  | dyn | 0.27 |

- **在 DiT 内部读源场是可行的，读出的就是 DiT 自己的运动：** 探针在 Physics-IQ 上从加噪的未来读第一步，按去噪进度四档分别是 0.42 / 0.43 / 0.43 / 0.43，和 fm 的 0.44 接近（`results/probe_piq_*`）。
- **把 DiT 自己的运动再强加回去没有收益：** 两遍生成得 47.99 和 48.45，都低于 fm。
- **探针训练集上的“读不出未来”有偏差：** 1009 个保留样本中有 807 个在最高噪声档，最低噪声档只有 22 个。原因是训练器 σ = 12u/(1+11u)，u 均匀。
- **原设计稿本来就是“内部源场”：** `docs/earlier/基于 MiniMax H3 的物理感知视频生成架构.md` 第 1、4 节。每个候选层有一个 offset head，读当前 hidden state，每个去噪步都重算，输出后向偏移 Δp、K 个来源、置信度 c 和新内容程度 n，再用搬运场 T = Σ w_k·Sample(H_src, r_k) 注入。实现时因为 motrans v2 的结果，偏离成了外部 planner（见 `h3-motion-adaptive/docs/design.md` 第 37 行起）。

## 2. 路线原则（用户定的）

1. **先确认动机，再做方法。**
2. **预测的量不一定是运动本身。** 可以类比相机位姿用 Plücker ray：用少量结构化参数加几何，推出逐像素的量。对应到刚体运动：
   - 每个物体一个刚体运动：3D twist（ω, v），轴可以用 Plücker 坐标表示；或者 2D 相似变换。
   - 加上“哪些 token 属于同一个物体”。
   - 源场由这两样推出。
   - 刚体解释不了的部分交给 n，由 H3 自己生成。
3. **不能独立于 DiT。** DiT 推断未来该怎么动；我们负责让它正确地动。
4. **评测不只用 Physics-IQ Verified，也用 WISA 和 NVIDIA 数据。**

**设计草案（待验证）：** 每个去噪步，从 DiT 状态读出源场 → 投影到结构化空间（物体内刚性一致、两次事件之间动量连续、事件处允许跳变）→ 用校正后的源场构造搬运场并注入 → DiT 在下一步继续推断。

校正能不能涨分，取决于 DiT 的运动错在哪一类：
- **不一致类**（速度衰减、变形、漂移、动量丢失）：结构化校正能修。
- **决策类**（碰撞后方向错、该动的没动）：结构化校正修不了。

## 3. 待做的确认实验（用户已批准，按这个顺序）

| # | 内容 | 状态 |
| --- | --- | --- |
| 1 | 用基础 H3 在三套数据上做 V2V 生成，再把运动误差分成“不一致类 / 决策类” | 数据已就绪（见第 4 节）；生成和分析脚本**还没写** |
| 2 | NVIDIA 仿真数据能不能给出 twist / 源场标签 | **已完成**（结论见第 5 节） |
| 3 | 用均匀 σ 分布重测“从 DiT 状态读源场”，读出目标换成后向源场 | 做法已定，**还没写** |

### 实验 1 的方案（已定）

- **模型：** 只有基础 H3（`models/MiniMaxAI__MiniMax-H3`，revision 42ed227）。fm 的 LoRA 在 Adobe S3 上，本集群拿不到。
- **生成核心直接复用：** `mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py` 的 `Sampler.sample(..., n_ctx=5, ctx_mode='clean')`，它不依赖 S3。PIQ 的输出映射用同目录的 `protocol.py`（`prep_condition`、`to_protocol`、`write_video`）。
- **需要新写的部分：** 原来的 `text_worker.py` 和 `gen_worker.py` 依赖 S3，要写本地版本：
  - **条件缓存：** fl2va `before_encode` + `text_encoder` 得到 prompt_embeds，keyframe = 上下文第 0 帧，再加 `encode_ctx` 得到的 ctx_lat。
  - **生成：** 加载 t2va 去掉 encode 和 audio decode 的剩余部分，pipeline 用 bf16。
  - **组织方式：** 一个 GPU 作业，8 个分片；先做条件缓存，释放显存后再生成。62 GB 的文本编码器和 64 GB 的 transformer 不要同时放在一张卡上。

| 数据集 | 样本 | 分辨率 / 帧数 | 上下文 | prompt |
| --- | --- | --- | --- | --- |
| PIQ Verified | 198（take-1，66 个场景 × 3 个视角） | 512×896，141 帧（17 + 124），按 `h3eval_ctx/PROTOCOL.md` 原样 | `h3e_data.piq_context(sid)` → `prep_condition`。需要把 `h3e_data.VER` 和 `DESC` 改到本地路径 | `descriptions_base.csv` 的 description |
| NVIDIA | 120：保留集中有 setup caption 的 52 段，加上训练集按 md5 排序、按 scene 轮流取的 68 段 | 384×672，107 帧（17 + 90） | `data/nvsynth/mt3sub/clips/<stem>.mp4` 的第 0–16 帧 | `captions_h3_hf.jsonl` 的 `caption_h3_i2va_setup`（只描述初始状态） |
| WISA | 170（17 个标签 × 10） | 384×672，107 帧 | WISA 片段的第 0–16 帧 | 建议：固定前缀 + caption 的第一段，避免写出后面的结果 |

- **种子：** PIQ 用 1000 + sid；其他用 1000 + md5(stem) 的值。
- **分析（CPU 作业）：** 在生成视频和 GT 上用同一个 DIS 标签器，逐个 latent 转移计算。标签器是 `h3-motion-adaptive/viz/piq_labels_v2.py` 的 `Labeler.step_mov`，转移的帧是 tf(k) = 17·(k//5) + [0,4,8,12,16][k%5]。
  - **逐步指标：** 运动 token 的 IoU、多出的运动、漏掉的运动、cos、速度比、生成视频自身的时间一致性。
  - **按 GT 事件切分：** 事件之前的误差属于“不一致类”，事件之后的属于“决策类”。
  - **PIQ 另算 take-1 对 take-2：** 作为物理差异的下限。
  - **NVIDIA 的事件** 可以直接从质心轨迹的加速度跳变得到。

### 实验 3 的方案（已定）

- **均匀 σ：** 训练器 `deps/rtc_20261017/cdiag/kcut/h3_train_k.py` 第 422 行 `Stream.draw` 抽 u。在作业包里放一份打了补丁的副本：σ 在 [0.02, 0.98] 上均匀，再反解 u = σ/(12 − 11σ)，用配置键控制。做法参考 `probe_prep/scripts/make_bundle.py` 的 `OBS_VALID` 补丁：断言替换，不改原文件。H3 是冻结的，只训练探针头，所以改 σ 分布不影响 H3。
- **后向源场标签：** 每个未来 token 在前一个 latent 里的来源偏移，定义在后一个 latent 的网格上。
  - DIS 版：`Labeler.step_mov(x1, x0)`。
  - 仿真真值版：在 `simgt_labels.labels()` 里改用 b 帧的 token 计数，位移取 −d。
  - obs 行（3）和 fut 行（4）都用后向，这样 cv_fut 基线仍然有意义。
  - 探针代码不用改，只需要新的标签根目录。

## 4. 已有数据和代码

| 路径 | 内容 |
| --- | --- |
| `data/physiq/physics-IQ-benchmark-verified/` | PIQ Verified（HF `Anates-Labs-Research/Physics-IQ-Verified`），5.5 GB：conditioning/30FPS、switch-frames、full-videos take-1/take-2 30FPS、testing/16FPS、video-masks/real/16FPS。下载脚本 `probe_prep/scripts/dl_piq_verified.py` |
| `data/physiq/physics-IQ-benchmark/` | 官方仓库（git clone）：`descriptions/best_practice/descriptions_base.csv`、评分代码 |
| `data/wisa/` | WISA-80K：`wisa-80k.json`（标注），`zip_index.tsv`（128 个 zip、79,480 个成员）。视频只在 HF 版本 `dddbd568` 的 zip 里，用 `probe_prep/scripts/wisa_remote.py` 按 HTTP 范围读取 |
| `data/wisa/raw/` | 408 个候选原视频（3 GB），由 `wisa_select.py` 选出，规则写在文件头 |
| `data/wisa/clips/` | 目前只有 1 个片段。`probe_prep/scripts/wisa_clips.py` 在登录节点运行时被打断（这是违规的，不要再这样跑）。要改成 sbatch 重跑：把 Pool 大小改为 `$SLURM_CPUS_PER_TASK`；已完成的片段会跳过 |
| `data/nvsynth/mt3sub/` | 677 段 NVIDIA 片段（672×384、107 帧），两套标签（`labels_dis`、`labels_simgt`），captions，manifest。见 `probe_prep/README.md` |
| `data/nvsynth/meta/` | 按 scene 打包的物理数据（质心、颜色）、相机、captions |
| `models/MiniMaxAI__MiniMax-H3/` | H3 权重，135 GB |
| `probe_prep/` | 上一条线：探针的作业包、配置、sbatch（均未提交）、标签脚本 |
| 会话临时目录 `.../3dcba0ea-.../scratchpad/segdl/` | NVIDIA 分割分片 shard 5（27 GB）。属于旧会话的临时目录，随时可能被清掉；需要时用 `probe_prep/scripts/dl_seg_shards.sh` 重新下载 |

## 5. NVIDIA 仿真数据的事实（2026-12-01 已核对）

数据集是 HF `nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes`。

- **physics：** 每个 run、每个相机有 `_com`、`_rot`、`_spin`、`_velocity` 四个文件，每个物体（分割颜色）一行，共 150 帧。
  - **质心和线速度：** 在相机坐标系（USD：y 向上，−z 向前），单位米和 m/s，二者和差分一致。
  - **`_rot` 四元数：** 顺序是 **wxyz**，在相机坐标系，可信。9 个场景里，它推出的角速度在相机之间的变换都和线速度一致（偏差 0.0°）。
  - **`_spin`：** 单位 deg/s，**不在相机坐标系**（偏 14–180°），方向不能用；静止的骨牌上也有非零值。
  - **快速旋转的球：** 台球每帧接近 180°，用相邻帧算转速会混叠。但每个 latent 步的位姿变换 R = R_b·R_aᵀ、t = c_b − R·c_a 是精确的，源场需要的正是这个。
- **depths：** `<cam>.mkv` 是 FFV1 gray16，1920×1080，**有 150 帧**（容器标 60 fps，实际是 30 fps）。比例按文件归一化：同一个 run 的三个相机分别约 10,849、10,305、13,552 单位/米，TopDown 的远端饱和。使用前要逐文件标定，例如用物体质心标定。早先写的“深度只有 3 帧”是错的，已经改正。
- **cameras：** JSON 给出逐帧的 focal_length、principal_point（归一化）和 `pose_world2cam`。早先发现部分 run 的 JSON 焦距偏 6–7%；`simgt_labels.py` 会对每个 run 和相机重新拟合。
- **segmentation：** 颜色表不可靠，需要按轨迹匹配到物体，见 `probe_prep/scripts/simgt_labels.py`。还要用包围盒检验，排除被遮挡导致的“假运动”。
- **结论：** 可以做逐像素的 twist 图（按物体）。精确的逐像素 3D 源场还需要逐文件的深度比例。

## 6. 未决问题

1. 没有 fm 的 LoRA。只能用基础 H3（Verified 49.92）分析“DiT 自己的运动”；fm（51.8–53.7）要用户从 S3 取回，或者重新训练。
2. PIQ 官方打分代码在 `data/physiq/physics-IQ-benchmark/`，需要在计算节点上配环境运行。原协议的打分方式见 `h3eval_ctx/PROTOCOL.md` 第 6 条和 `p1eval_piqscore.py`。
3. WISA 的 prompt 策略（只用第一段）是我的建议，要和用户确认。
4. 用户说过“我们之前讨论过搬运场、源场”。那次讨论不在这台机器上，第 1 节的定义来自设计稿；新会话应该先和用户核对定义。

## 7. LPD 路线（2026-12-02 起，用户提出）：Extract → Evolve → Render

用户的新方向：在 DiT 内部维护一个沿真实时间演化的 Latent Dynamics State，物理时间 t 和扩散时间 τ 分开。三个函数：S₀ = E(H_DiT(V_obs))，S_{t+1} = F(S_t, G, Δt)，v = G(x_τ, τ, c, S_{1:T})。
**主干用 MiniMax H3（用户 2026-12-02 定的），不用 Wan 2.1。** 第 0 节的约束照旧。

### 实验 E0（已运行，结果见下面“进展”）：不生成视频，先验证 Extract + Evolve

问题：同一个动力学算子、同样的监督下，用冻结 H3 的 hidden state 初始化 S₀，预测未来运动是否比 RGB / VAE latent /（V-JEPA）更准，尤其是分布外；共享的递归转移（v2、v3）在长时程和分布外是否胜过一次性预测（v1）。

| 文件 | 内容 |
| --- | --- |
| `lpd/gt_tracks.py` | 677 段 NVIDIA 片段的真值：每个刚体质心投影到图像的逐帧轨迹（精确），加上第 16 帧每个 token 的归属（静止 / 某个刚体 / 未知） |
| `lpd/cache_feats.py` | 只看 17 帧上下文的冻结特征：`h3ctx`（序列里只有 5 个上下文 latent）、`h3fut1`（上下文 + 纯噪声未来，即 V2V 采样的第一步）、`vae`、`rgb`、可选 `vjepa`。H3 特征取 block 输入（1 起算，同探针） |
| `lpd/model.py` | 提取器 E（多层加权投影 + 2 层时空注意力）和三种动力学：v1 一次性预测、v2 共享递归（纯 latent）、v3 结构化（p、u、z，显式积分，按当前位置做旋转位置编码）。三者输出同一种量：第 16 帧每个 token 上物质的位移场 |
| `lpd/train_dyn.py` | 训练和评测。训练到未来 68 帧，评测到 88 帧。对照：匀速外推 `cv`、不动 `zero`、`oracle`（只给真值运动历史，不给图像） |
| `configs/e0_matrix.txt` | 38 个 run：来源 × 变体（分布内）、H3 单层对比、留出一个场景（wrecking_ball、billiards）、留出最快的四分之一 |
| `slurm/lpd_prep.sbatch` | 1 张 GPU：真值 + 特征（约 57 GB）+ 每个变体 30 步冒烟测试 |
| `slurm/lpd_train.sbatch` | 8 张 GPU：跑完整个矩阵，结束时写 `runs/lpd-e0/report.md` |
| `lpd/model_obj.py`、`lpd/train_obj.py`、`slurm/lpd_obj.sbatch` | 物体版状态（M11）：一个刚体一个节点 + 成对消息；1 张 GPU 一个运行 → `runs/lpd-obj/<name>` |
| `slurm/lpd_mix.sbatch` | 1 张 GPU 跑一个 `train_dyn.py` 运行（M12 选层；先做逐 token 选层的单元检查）→ `runs/lpd-e0n/<name>`。`--mix token` = 每个 token 自己选层权重 |

提交顺序：
```bash
cd /scratch/project/prj-02-phai-lab/lulin/Dynamic_World
sbatch srcfield/slurm/lpd_prep.sbatch      # 先看日志末尾的冒烟结果，再提交下一步
sbatch srcfield/slurm/lpd_train.sbatch
```

已知的局限：
- 缓存的特征一律不截断：H3 hidden state 有离群通道（block 39 最大绝对值 2.9e6），所以用 float32 存（每个文件 18.3 GB，共约 110 GB），用的时候按通道标准化。
- 只有 677 段、每段一个相机、一个随机种子。来源之间的小差距不能下结论，要加种子（`EXTRA="--seed 1" SUFFIX=-s1`）。
- 稠密 token 目标用质心平移近似（不含绕质心的转动），只作辅助损失；所有指标用精确的质心轨迹。
- V-JEPA 2 权重已下载到 `models/facebook__vjepa2-vitg-fpc64-384`，特征 `feat_vjepa.npy` 已缓存，run 在 `configs/e0_vjepa_matrix.txt`。
- 判读要对照旧证据：mt3 的 DynNet 同样是“读上下文特征 → 向前滚动”，自己的预测只有 27.8（fm 51.8）；探针从上下文推第一步未来和匀速外推差不多。所以 E0 的及格线是明显胜过 `cv`，特别是 triggered 类（第 16 帧静止、之后才动的物体）。

### 进展（2026-12-02 晚）

**E0 第一轮**（`runs/lpd-e0/report.md`，按刚体加权、单种子）。ade68，单位 token：
- 分布内：不动 5.39，匀速 11.00，RGB 2.76–3.17，VAE 2.33–2.47，H3（19+29+39 层）2.20–2.24，oracle 2.12–2.16。
- triggered（第 16 帧静止、之后才动）：不动 2.40，H3 1.50–1.54，VAE 1.71–1.84，RGB 2.07–2.37。
- 留出 billiards：H3 2.92–2.98，VAE 3.67–3.73，不动 3.75。留出 wrecking_ball：H3 4.03–4.13，不动 4.79，triggered 约等于不动。留出最快四分之一：H3 2.06–2.20，不动 3.06。
- v1 / v2 / v3 之间差距不超过 0.04，分不出来。H3 单层 2.26–2.31。`h3fut1` 约等于 `h3ctx`。
- 注意：`oracle` 只拿到每个刚体自己的真值运动历史，没有图像和场景，**不是上界**，不能据此说“瓶颈不在特征”。

**E0 第二轮**（`runs/lpd-e0n`，排队中）：改成按片段归一（`--norm clip`，指标后缀 `_c` 按片段平均、`_s` 按场景平均），3 个种子，加 V-JEPA。作业 1255638 / 1255639 / 1255640（种子 0 / 1 / 2），V-JEPA 1256114–1256116。`lpd/report.py runs/lpd-e0n` 把只差种子的 run 合成一行（均值 ± 标准差）。

**R1（Render，作业 1256110，依赖 E0n 种子 0 和缓存作业）**：冻结 H3，在 block 8、14、20、26、32、38 的输入处加 6 个适配器（未来 27 个 latent 的视频 token 对 252 个状态 token + 252 个场景 token 做交叉注意力，输出零初始化）。E / F 用 E0 的模块，只看上下文特征。损失 = 未来行的 flow matching + 0.1 × 状态损失。
- 文件：`lpd/cache_lat.py`（全片段 latent `lat_full.npy`）、`lpd/render.py`、`lpd/render_report.py`、`configs/r1_matrix.txt`、`slurm/lpd_cache2.sbatch`、`slurm/lpd_r1_smoke.sbatch`、`slurm/lpd_r1_train.sbatch`。
- 8 组：`base`（无适配器）、`ctrl`（状态不演化）、`gtd`（给真值位移）、`lpd-v1/v2/v3`、`lpd-v3-frz`（E / F 冻结）、`lpd-v3-free`（无状态损失、从头训）。
- 评测：留出片段在 σ = 0.6 / 0.9 / 0.98 的 FM 误差（全部 / 运动 / 静止 token），与 base、ctrl 配对比较；`shuf` = 换成别的片段的状态。结果写 `runs/lpd-r1/report.md`。
- 冒烟测试（1255656）全部通过：H3 的 block 必须开激活检查点，否则 143 GB 显存不够；开了以后峰值约 73 GB，每步 3.2–4.0 秒，3000 步约 3 小时。
- 这一轮没有做的：真正采样生成视频并评测运动、路径 A / B 一致性损失。

## 8. 校正实验（实验 1 的具体做法，2026-12-02 晚，目录 `srcfield/corr/`）

**问题：** 内置线的三个部件里，读出（探针 0.43）和注入（Transport，GT 驱动 75.7）已有证据，只有校正没有。只读出再注入，等于把 DiT 自己的运动搬回去（两遍生成 47.99 / 48.45，没有收益）。所以先测：**对 DiT 自己的运动做结构化校正，是否更接近真实？** 这一步不注入，只在运动场上比较；如果这里没有收益，注入也不会有收益。

**做法：**
1. `gen_base.py`（GPU）：用基础 H3 做 V2V，完全按 PIQ 协议（fl2va、5 个干净上下文 latent、30 步、无 CFG）。NVIDIA 449 段（只用 `setup_usable` 的 caption，caption 只写初始状态），PIQ 198 个，WISA（片段建好后加入）。
2. `label_base.py`（CPU）：用同一个 DIS 规则（`piq_labels_v2.Labeler.step_mov`）给生成视频和真实视频打运动场。PIQ 的真实视频用 full-videos 的 take-1 和 take-2，切换帧是第 89 帧。
3. `corr_eval.py`（CPU）：结构化投影只用被校正的场本身，不用任何真值：
   - 分组：连通域，速度明显分成两簇时再拆开。
   - 组内：2D 相似变换。
   - 组间：跨行连成轨迹，速度做分段常速（cv）或分段匀加速（ca）拟合，用动态规划选择分段，λ 为惩罚。上下文行参与拟合，作为动量连续的锚。
   - 变体和 λ 在 NVIDIA 非留出片段上选，留出片段、PIQ、WISA 直接沿用。
   - **对照：** 同一个算子作用在真实视频的场上（NVIDIA：真实 DIS 对仿真；PIQ：take-2 对 take-1）。校正在生成场上的收益必须明显大于对照，才算校正了运动，而不只是平滑了测量噪声。
   - **物体级（NVIDIA）：** 沿生成物体积分，和精确质心比较 ADE，并按第一个真值事件（质心轨迹的 jerk）切分前后。决策标记有三种：漏动、多动、方向错，并统计决策类物体占原始误差的比例。

**提交顺序**（自检和 WISA 片段不依赖生成，可以先跑）：
```bash
cd /scratch/project/prj-02-phai-lab/lulin/Dynamic_World
sbatch srcfield/slurm/corr_selftest.sbatch          # CPU：把真实 DIS 场当“生成场”，验证代码并给出对照数字
w=$(sbatch --parsable srcfield/slurm/corr_wisa_clips.sbatch)   # CPU：WISA 片段
sbatch srcfield/slurm/corr_gen_smoke.sbatch         # 1 GPU：各取 2 个样本跑通整条链
# 冒烟通过以后：
g=$(sbatch --parsable --dependency=afterok:$w srcfield/slurm/corr_gen.sbatch); sbatch --dependency=afterok:$g srcfield/slurm/corr_post.sbatch
```
输出在 `runs/corr-base/`，报告在 `report/corr_report.md`。

**判读：**
- 生成场在校正后的误差下降，要明显大于对照组的下降，才说明校正有效，下一步再做注入（复用 R1 的 `gtd` 适配器，或训练 Transport 适配器）。
- 如果误差主要来自“事件之后”和决策标记，结构化校正就修不了，需要换思路（例如让 DiT 的事件决策本身变好）。

### 待办（2026-12-02 晚，用户确认）

**现在的 Evolve 的问题**
- F 是注意力网络，不是线性外推（匀速外推 11.00，模型约 2.2）。但它是确定性回归，学到的是条件均值：未来有多种可能时输出各种可能的平均，表现为“动得太少”。
- 迹象（还没有直接验证是均值塌缩）：留出 billiards 时预测速度只有真值的约 0.3 倍；留出 wrecking_ball 时被触发的物体基本没动。
- 另外两个弱点：状态滚完就固定，不会被去噪过程修正；v1 / v2 / v3 打平，递归还没显示出作用。

**按顺序做**
1. 已排队的 R1 先跑完。关键看 `gtd`（给真值位移；判断问题在 Render 还是 Evolve）和 `lpd-v3-free`（无物理监督；判断没有真值时状态还有没有用）。
2. Evolve 改成生成式：状态轨迹用 flow matching 采样，条件是 S₀ 和 G，有自己的噪声变量，和视频的 τ 独立；Render 不用改。和确定性版本对比，重点看分布外和被触发的物体。要守住三条：
   - 状态多步采样，不能一步出，也不能对多个样本取平均再喂给 H3。
   - 一次生成只采一条状态轨迹，H3 整个去噪过程读同一条。
   - 评测要换：ade68 本身奖励均值，要加 best-of-K 误差、速度比、样本间离散度。
3. 补 WISA 需要的三处，并准备 WISA 数据（目前只切出 1 个片段，评测指标没定）：
   - 监督可替换：没有仿真真值时用点跟踪或光流伪标签，或者只用 FM 损失；NVIDIA 和 WISA 混合训练，按样本屏蔽损失项。
   - 新内容通道：液体、烟、燃烧、相变不是“搬运”，p、u 解释不了的部分交还给 H3 自己生成；相机运动要和物体运动分开。
   - 多解性：真实视频的未来不确定，生成式 Evolve 在 WISA 上是必须的。
   - 能承诺的是设计不锁死在刚体仿真上，不是保证 WISA 上有效。
4. **把状态放进去噪循环（用户 2026-12-02 明确说这一点很重要，必须做，不只是“之后的对照”）。** 两种做法：每个去噪步重新读 / 修正状态；或者状态和视频联合去噪。目的是让状态和画面互相修正。要正视的代价：t 和 τ 不再完全分开，和最初提案的前提相反，所以要和“状态滚一次就固定”的版本做对照。具体方案还没定，做之前先和用户对一下设计。

## 9. 部件过拟合测试（2026-12-03，目录 `srcfield/ovf/`；用户：先在小数据上过拟合，看哪些能力不行，再谈泛化；只用我们自己的 mt3 代码，和 LPD 无关）

- **数据：** `ovf18.txt`，9 个场景各 2 段（`select_ovf.py`：setup caption 可用、不在探针留出桶、仿真标签里未来有运动，按 md5 取）。缓存用原来的 `cachecode` 脚本（`slurm/ovf_cache.sbatch`）。
- **训练器：** `ovf/kcut/h3_train_k.py` = 原训练器 + 一个补丁（配置 `sigma_uniform`：σ 在 [0.02, 0.98] 上均匀）。冻结 H3，不加 LoRA，不加 guidance 损失，只用 setup caption，1500 步，1 张 GPU（`slurm/ovf_train.sbatch`，`ARM=inj|src`）。
- **注入（ARM=inj）：** `h3_tia_dyn.py` 原样，`dyn_mode=oracle`（GT 运动驱动 Transport，scaled，block 19/29/39/49）。评测 `slurm/ovf_inj_eval.sbatch`：同一批片段和种子，分 4 组（base、gt、shuf、zero），比较生成视频的 DIS 场和片段自己的真值，以及和驱动注入的那个运动场 → `runs/ovf-inj-eval/report.md`。
- **读出（ARM=src）：** 新插件 `ovf/h3_tia_src.py`（和探针同接口），读 block 19/29，从加噪的未来读出每一行的运动场（r0 回归、c9 相关），静止 token 也监督。按 σ 分 8 档、按行分 3 段统计拟合度，基线是匀速外推和零运动 → `runs/ovf-src/src_report.md`（`ovf/src_report.py`）。
- **校正实验缩小规模：** `corr/corr_subset.py`：NVIDIA 72 段（每场景 8 段）、PIQ 51 个、WISA 34 个，两个单 GPU 作业。质心轨迹改用自己的 `corr/com_tracks.py`。NVIDIA 在 md5 为偶数的片段上调参，在奇数片段上测试。PIQ 和 WISA 的对照是“算子作用在真实场上的失真量”。
- **PIQ Verified 的 take-2 不能用：** 所有 take-2 完整视频（h264）第 90 帧以后解码失败（“missing picture in access unit”），只能解出 90 帧；take-1（mpeg4）完整，切换帧和条件段末帧的差为 0。
- 作业号记在 `srcfield/logs/corr_jobs.txt`。
- **take-2 已修复：** 改用原版 Physics-IQ（GCS）的 take-2，放在 `data/physiq/physics-IQ-benchmark-orig-take2/full-videos/take-2/30FPS`（198 个文件，每个 240 帧，切换帧与 Verified 相同；`corr/label_base.py` 只在 198 个文件齐全时使用）。
- **WISA 切片已修复：** 候选全是 4K，`probe_prep/scripts/wisa_clips.py` 原来整段解码进内存，第一次运行 OOM 后卡死 2 小时（1259575）。现在改为两遍解码（只保留窗口内 107 帧），进程崩溃时直接报错，检查结果实时写入 `clip_checks.partial.jsonl` 以便断点续跑。重跑 1260350 用 4 分 52 秒、峰值 5.6 GB；408 个候选通过 203 个（相机在动 183，画面静止 15，太短 7），保留 157 个（`data/wisa/wisa_set.jsonl`），子集中 WISA 34 个。
- **部件测试看板（本节专用，与下面 LPD 的看板无关）：** https://claude.ai/artifact/XeqAmMF3pReCitGWZJdqrf 。数据在 artifact 数据库 `data/progress/tasks`（A 校正 / B 注入 / C 读出 / D 闭环）和 `data/progress/results`，用 ArtifactData 带 `if_version` 更新。每完成一项就打勾并写结果。
- **闭环代码（D1，2026-12-03）：** `ovf/h3_tia_loop.py`，只在采样时用，不训练。每个被激活的前向在 block 19 入口：C 的读出头读出全部行的运动场（上下文行只作锚点）→ A 的结构化校正（`corr_eval.Structure`，变体 raw / S / cvλ / caλ）→ 当作 B 里 GT 的位置驱动 Transport（dyn 的 oracle 路径，D = v × mask）。打包和每组检查点用 `ovf/make_loop_bundle.py`，评测用 `ovf/ovf_loop_eval.py`（生成视频的运动 + 逐步记录的读出场和驱动场，对仿真真值打分），作业脚本是 `slurm/ovf_loop_eval.sbatch`。`gen_base.py` 加了两个带 hasattr 判断的钩子（attach_sampler 取 σ，end_sample 写逐步记录），对其他插件没有影响。CPU 冒烟测试 `ovf/test_loop_cpu.py`（1260413）通过。**要点：** 采样 shift 12，B 只在前 20 步注入，这些步的 σ 都 ≥ 0.86，所以闭环成不成，关键看 C 在最高两档 σ 的读出精度。

### 里程碑和看板（2026-12-03，用户要求）

- 看板：https://claude.ai/artifact/PUzYp71znUBbNbkxRdinrP （Data 类型的 artifact）。概览页：https://claude.ai/artifact/LAemMocJ8SPXH2XbxP5DUT 。文献调研报告：`reports/LPD DiT 相关工作调研.md`，笔记在 `research_notes/`。
- **规则（用户要求）：每做完一项任务或一个里程碑，就更新看板——打勾，并写明做了什么、结果怎么样。**
- 看板的数据在 `docs/dashboard/{milestones,tasks,results}.json`，页面是 `docs/dashboard/index.html`。更新步骤：改 JSON → 用 Artifact 工具 `asset: true` 把改过的文件上传到看板的 url → 用 ArtifactData `update` 把 `datasets/<id>` 的 `source.url` 换成新的 `/_blob/<id>`，并更新 `updated.at`（先 `get` 拿到 version，写入时带 `if_version`）。页面只在改版式时才动（`files/index.html`，内容是 `{text: <html>}`）。
- 里程碑：M0 基础设施与 E0 第一轮（完成）；M1 E0 结论做扎实（3 种子、V-JEPA）；M2 R1 状态注入 H3；M3 诊断“动得太少”；M4 采样评测（真正生成视频、遵从度、Physics-IQ Verified V2V）；M5 生成式 Evolve；M6 Render 接口对比（交叉注意力 / 序列内 token / AdaLN）；M7 状态进入去噪循环（状态和视频各有噪声变量，三种调度直接对比）；M8 WISA 与真实视频；M9 受控对比总表与定位。
- 调研后的定位：不说“第一个隐式模拟器”（MotionCore arXiv 2611.08904 已发表，v3 还用了 MiniMax H3）；主张“同一个冻结 DiT 读出–演化–写回的闭环 + 状态来源 × 动力学形式的受控对比”。

### 并行安排（2026-12-03 凌晨，用户要求：尽可能同时开工，不要串联）

- **排队情况决定了做法：** GPU 作业现在要等约 5 小时，CPU 作业几秒就开始。所以（1）不过 H3 的代码先用 CPU 作业冒烟；（2）GPU 作业把冒烟和正式运行放在同一个作业里，只排一次队；（3）有依赖的作业用 `--dependency` 提前提交，自动接续。
- **冻结的共享文件（排队中的作业会读它们，不要改语义）：** `lpd/model.py`、`train_dyn.py`、`render.py`、`cache_feats.py`、`cache_lat.py`、已有的 sbatch 和 matrix。新工作一律写新文件。
- **公共模块：** `lpd/h3rig.py`（R1 的 H3 代码原样搬出来：`Rig` 前向 / FM 误差 / 30 步采样 / hidden state 读取 / VAE 解码；`R1State` 从 R1 检查点重建一组并装上注入）。
- **所有新提交的作业记在 `srcfield/logs/lpd_jobs.txt`**（作业号、名字、用途）。
- 各条线（互不依赖结果，文件互不重叠）：

| 线 | 里程碑 | 文件 | 输出 | 依赖 |
| --- | --- | --- | --- | --- |
| 诊断 | M3 | `lpd/diagnose.py`、`slurm/lpd_diag.sbatch`、`configs/m3_matrix.txt` | `runs/lpd-m3/` | 无（第一轮检查点）；损失消融重训排 GPU |
| 采样评测 | M4 | `lpd/sample.py`、`sample_report.py`、`slurm/lpd_sample.sbatch` | `runs/lpd-s1/` | base 无；带状态的组等 R1 检查点（作业依赖） |
| 生成式 Evolve | M5 | `lpd/gen_dyn.py`、`slurm/lpd_gen*.sbatch`、`configs/g1_matrix.txt` | `runs/lpd-g1/` | 无 |
| 接口对比 | M6 | `lpd/render_if.py`、`slurm/lpd_if.sbatch`、`configs/if_matrix.txt` | `runs/lpd-if/` | E0 主作业 1258963 的检查点（作业依赖） |
| 去噪循环 | M7 | `lpd/inloop.py`（待写） | `runs/lpd-l1/` | 代码用 `gen_dyn.py` 和 `h3rig.py`；不等实验结果 |
| WISA 准备 | M8 | `lpd/cache_wisa.py`、`wisa_tracks.py`、`slurm/lpd_wisa_*.sbatch` | `data/wisa/lpd/` | 无 |

- Physics-IQ（M4 的一部分）排在后面：R1 的适配器是 384×672、32 个 latent、空 prompt、无关键帧；PIQ 协议是 512×896、42 个 latent，需要先让网格大小可变并现场提取状态。

### M7 设计：状态进入去噪循环（2026-12-03，用户强调的重点；代码 `lpd/inloop.py`，输出 `runs/lpd-l1/`）

- **两个噪声变量：** 视频 σ（H3 自己的，shift 12）和状态 s（M5 的生成式 Evolve：状态 X = 23 个节点 × 252 token × 2 的位移场，x_s = (1−s)·x0 + s·ε，网络预测 x̂0）。训练时 s 和 σ 独立采样（另加 s=1 和 s=0 两个角上的质量），所以一个模型覆盖所有调度。
- **Render 读什么：** 读状态去噪器当前的估计 x̂0(X_s, s)（外加 s 的嵌入），不是带噪的 X_s。s=1 时 x̂0 就是条件均值，也就是现在 R1 的确定性做法；s=0 时是采样出的轨迹。两种旧做法都是它的特例。
- **状态读什么：** 状态去噪器多一路输入 `extra`：这一次 H3 前向在 block 19/29/39 入口、27 个未来 latent 上的 hidden state（带噪画面上 H3 自己对未来的判断），按通道标准化后投影到 d，再按状态当前估计的位置 grid + D̂ 双线性取样（拉格朗日读取，和 Render 的“位置跟着物质走”对称），映射到 23 个节点。`extra` 以 50% 概率置空，所以同一个去噪器既能单独用（M5），也能在循环里用。
- **训练一步（一次 H3 前向）：** x̂0_a = den(X_s, s, 无 extra) → 构造注入 memory（位置用 D̂，stop-grad）→ H3 在 σ 上前向（FM 损失；同时记下 hidden state，detach）→ x̂0_b = den(X_s, s, extra) → 损失 = FM + w·(状态损失 a + 状态损失 b)。
- **采样（不增加 H3 前向次数）：** 第 i 步先用上一步前向留下的 hidden state 更新状态估计，再注入、做第 i 次 H3 前向。调度都由同一个检查点给出：
  - `fixed-mean`：s 恒为 1，不读画面（= R1 现在的做法）；
  - `fixed-sample`：状态先完整采样（不读画面），之后固定（= M5 接到 Render）；
  - `loop-mean`：s 恒为 1，但每步读画面（只测“读画面”这件事，不涉及状态采样）；
  - `ahead`：状态在前 ρ·N 步内从 1 降到 0，始终比画面干净，每步读画面；
  - `sync`：状态和画面同进度。
- **评测必须基于采样**（FM 误差在不同调度之间不可比）：M4 的生成视频运动误差和遵从度、最终状态对真值质心轨迹的误差（读画面之后状态是否更准）、状态与生成画面的一致性、耗时、不同种子间的多样性。训练期间另记一张表：固定 σ 下 FM 误差随 s 的变化（状态越干净，去噪是否越准）。
- **不等 M5 的实验结果：** 状态去噪器从头联合训练一版；M5 的检查点出来后再加一版从它初始化的。

- **不跑多种子（用户，2026-12-03）：** E0n 的种子 1、2 作业（1261256–1261271）已取消，只保留种子 0（主作业 1258963 + 8 个单卡作业 1261248–1261255）。之后各实验默认单种子，除非用户另说。V-JEPA 已有的 3 个种子保留，可用来估计种子间波动的量级。
- **真值位移场修正（2026-12-03，R1 开跑前）：** `gen_dyn.gt_field`（`render.py` 的 gtd、`h3rig.R1State`、`render_if.py` 共用）：物体出画后保持最后一个位移（原来跳回 0）；约一个 token 大的小物体拥有其质心读出用到的 token（原来只按 `tok`，质心处读出只有真值的 0.52 倍）。E0 的 `dbody` / `dsta` 损失仍然用旧的场，这是“动得太少”的一个结构性来源，由 M3 的损失消融来量化。

### M3 诊断结果和用户的方向（2026-12-03 04:20）

- **M3 评测部分（`runs/lpd-m3/diag.md`，第一轮检查点，速度比 = 预测位移 ÷ 真值位移，第 68 帧中位数）：** 分布内 0.90（训练集 0.94）；留出 billiards 0.31、留出 wrecking_ball 0.33；billiards 在训练集里时 0.86；留出最快四分之一 0.93。留出 wrecking_ball 的被触发物体 0.10，31% 的物体几乎不动。质心读出主要落在静止 token 上的物体只有 0.33，但只占 3%。**结论（待损失消融确认）：0.3 倍主要来自没见过的场景，不是损失，也不是小物体。** 损失消融 4 组在 `runs/lpd-m3/w-*`（作业 1261314–1261317）。诊断那个子任务被用户的打断终止了，作业本身都跑完了，报告是我直接读的。
- **用户（2026-12-03，原话被打断，未说完）：“之前的一些 probe 的结果我们可以吸取，但是还是按照我们开始讨论……”** 我的理解：架构仍按最初讨论的 Extract → Evolve → Render（p、u、z；v1 / v2 / v3；FM + 状态 + 多步滚动 + 路径一致性），不另起一套先验；第 1 节的探针证据要落到设计里。对应关系：
  - DiT 自己在推断未来，各噪声档都读得出（0.42–0.43，接近它自己生成的 0.44）→ 状态要读未来行的 hidden state，M7 是主线而不是附加项。
  - 把 DiT 自己的运动原样送回去没有收益（47.99 / 48.45 < fm）→ 状态必须带来 DiT 没有的东西（有监督的动力学和结构）；M7 评测要对照“只读不改”。
  - 只读上下文向前滚的外部模拟器是 mt3 的失败模式（27.8，真值运动驱动是 75.7）→ 瓶颈在状态准不准，不在 Render。M3 在 LPD 上重现了这一点（没见过的场景 0.31）。所以生成式 Evolve 单独解决不了留出场景的问题。
  - 探针训练集的 σ 偏向高噪声 → 读未来的模块要按 σ 分档评测。
- `lpd/e0_hist.py`（作业 1261486、1261487）是我自己加的参照探针（H3 hidden state + 观测到的上下文运动），不属于最初的架构，只当参照线。

### 原则（用户，2026-12-03 04:30）：状态决定运动

- 用户原话：“瓶颈在于状态准不准。一个画面的运动是由于状态去决定的，而不是说取决于 diffusion 见过的 data 的采样。”
- **对 Render 的含义（我的推论）：** 如果用“预测的状态 + 真实视频”训练 Render，状态一错，FM 损失就教 Render 不听状态，运动又回到由 H3 的先验决定。所以 Render 应该用和目标视频一致的状态（真值状态）训练，学到“状态说怎么动就怎么动”；推理时给它预测的状态，画面错就是状态错，责任清楚。评 Render 的首要指标是遵从度（含反事实状态：0×、1.5× 位移），不是 FM 误差。
- 相应新增：
  - `inloop.py --inject gt`（作业见 `logs/lpd_jobs.txt`，`runs/lpd-l1/l1-traj-gt`）：Render 始终读真值轨迹训练；默认的 `est` 版（读估计值，学会按 s 决定信多少）作为对照。
  - `sample.py --state-from <E0 检查点>`（环境变量 `LPD_STATE_FROM`）：把 E0 预测的位移场注入“真值状态训练的 Render”（R1 的 gtd 组）。组名 `gtd-e0v3`，和 `lpd-v3`（联合训练）对比。

### 第一批并行作业的结果（2026-12-03 09:30，单种子）

报告文件：`runs/lpd-e0n/report.md`、`runs/lpd-r1/report.md`、`runs/lpd-if/report.md`、`runs/lpd-s1/report.md`、`runs/lpd-g1/*/result.json`、`runs/lpd-m3/w-*/report.md`。

- **M1（E0，分布内 ade68_c，不动 3.44）：** 仿真器真值状态（oracle）1.95–2.08；H3 hidden state 2.12–2.16；V-JEPA 2 2.12 ± 0.03（3 种子）；VAE 2.40–2.65；RGB 2.83–2.99；H3 + 上下文观测运动（`e0_hist`，参照线）2.06–2.08。H3 好于 VAE / RGB；H3 与 V-JEPA 2、v1 / v2 / v3 之间单种子分不出。留出场景：billiards 2.98–3.09（不动 3.91），wrecking_ball 4.28–4.46（不动 5.07），速度比 0.3–0.4。
- **状态精度的平台（2.1）：** 换提取来源（含 oracle）、换变体、换损失、换成生成式都在 2.0–2.2。训练损失一直降，验证误差从第 1000 步起不动；训练集 521 段。第一轮检查点在训练集上的 ADE 是 1.46，测试 2.20（`runs/lpd-m3/diag.md` T3）。首要怀疑：数据量。检验：`train_dyn.py --train-frac`（新增，只子采样训练集），`configs/e0_frac_matrix.txt`，作业 1263134–1263138 → `runs/lpd-e0frac`（那里的 report.md 会把不同比例当成种子合并，不要用，直接读 result.json）。磁盘上每个 run 有 4 个相机的原始视频和真值（`data/nvsynth/raw_rgb`、`mt3sub/simgt_allcam`），现在每个 run 只用了 1 个；HF 上还有其他 shard 没下载（下载要用户同意，配额紧张）。
- **M2（R1，交叉注意力接口）：否定结果。** 运动 token 去噪误差相对 base：ctrl −2.9 / −9.7 / −18.6 %，gtd −3.0 / −11.1 / −19.0 %；gtd − ctrl = −0.14 ± 0.18 / −1.53 ± 1.31 / −0.47 ± 0.73。shuf（别的片段的状态）与自己的状态相同。lpd-v3-free 的状态误差 16.1（无意义）但去噪误差相同。结论：这个接口没有用上状态，19% 来自适配器对数据的适应。
- **M6（接口）：** `splat-gtd` 对 `splat-ctrl`：−7.37 ± 1.64（σ 0.9）、−13.26 ± 1.78（σ 0.98）；shuf 后增益大部分消失（对 base −17.5 → −5.1，−29.8 → −11.9）。`xattn-gtd` 复现 R1 gtd。seq 两组训练中（7.5 秒 / 步，峰值 96 GB，gate 0.1）。**之后凡是要让画面跟状态走的实验都应该用 splat（或 seq，如果它更好），不要再用 xattn。**
- **M3 结论：** 损失消融（`w-base / nosta / nodense / movonly`）留出 billiards 速度比 0.39 / 0.40 / 0.34 / 0.48，都没消掉；生成式 Evolve 也是 0.34–0.36 且样本不分散。原因是没见过的场景。
- **M5（生成式 Evolve）：不更好。** 分布内 sampleK 2.152、bestK(8) 2.105（确定性 v2 2.118）；留出 billiards 3.061 / 3.008，wrecking_ball 4.193 / 4.161。样本标准差 0.06–0.13 token（第 68 帧），真值离样本均值 26–68 个标准差：模型给的是确定但不准的答案。traj 略好于 rec。
- **M4（采样）：** 全流程跑通，`sample.py` 对 `render.py` 的数值对齐 3e-5（base、ctrl、gtd、lpd-v1/v2、lpd-v3-frz）。base（73 段）：PSNR 18.99，token EPE4 0.766（真实解码 0.336），cos 0.473（0.872），速度比 2.66（1.13），物体 ADE 5.00（真实 3.64，不动 5.54：物体级指标的测量下限太高，以 token 级为准）。作业 1261342 状态为 FAILED 只是因为冒烟阶段用了修正位移场之前的 `sm-gtd` 检查点（对齐差 4%）；正式结果完整。
- **`sample.py` 现在能读 `render_if.py` 的检查点**（自动识别；seq 走它自己的前向）。组名约定 `if-<接口>-<状态>`。作业 1263139（`if-splat-gtd`）、1263140（`if-splat-ctrl`）、1263141（`if-splat-gtd-e0v3`，`LPD_STATE_FROM` = E0 v3）。反事实测试只在组自带状态时做（`--state-from` 时跳过）。
- **M7：** 两版冒烟通过，训练中。它们的 Render 是 xattn（`inloop.py` 复用 `render.Injector`），按上面的结论很可能测不出“画面跟状态走”；状态读 H3 的那张表仍然有效。待办：把 splat 接进 `inloop.py`。
- 清理：`runs/_smoke_{e0n,g1,l1,r1,vjepa}` 已删；`_smoke_s1/j*`、`_smoke_if/12613{56,57}` 属于还在跑的作业，结束后再删。

### 第二批结果（2026-12-03 11:40，单种子）

**学习曲线（M1-7，`runs/lpd-e0frac/*/result.json`；自动生成的 report.md 把不同比例当种子合并，已删）**
分布内 test dyn ade68_c（不动 3.444）：H3 v2 — 65 段 2.699，130 段 2.465，260 段 2.248，521 段 2.118（每翻倍 −0.23 / −0.22 / −0.13，在变平）。
oracle v3 — 130 段 2.193，260 段 2.320，521 段 1.948（不单调 → 单种子波动约 0.1–0.2）。结论：数据量起作用，但光加数据到不了 1.5 以下。

**采样评测（M4 / M6-4，`runs/lpd-s1/report.md`，73 段，30 步）**
| 组 | latent mov | EPE4 | cos | 速度比 | obj ADE |
| base | 0.5875 | 0.766 | 0.473 | 2.66 | 5.00 |
| xattn ctrl / gtd | 0.3698 / 0.3629 | 0.469 / 0.459 | 0.648 / 0.658 | 1.38 / 1.17 | 4.32 / 4.28 |
| splat ctrl | 0.3658 | 0.476 | 0.673 | 1.32 | 4.32 |
| splat gtd（真值状态） | 0.3419 | 0.433 | 0.742 | 1.17 | 3.91 |
| splat gtd ← E0 v3 预测状态 | 0.3664 | 0.444 | 0.692 | 1.17 | 4.32 |
| 真实视频解码（测量下限） | – | 0.336 | 0.872 | 1.13 | 3.64 |
配对（同片段同噪声）：splat-gtd − splat-ctrl：obj ADE −0.416 ± 0.109，EPE4 −0.052 ± 0.011，cos +0.094 ± 0.023，PSNR +0.43 ± 0.12；
splat-gtd-e0v3 − splat-ctrl：obj ADE −0.008 ± 0.085，EPE4 −0.031 ± 0.009；xattn gtd − ctrl：obj ADE −0.043 ± 0.056。
改动状态（24 段，物体路程相对 1×）：splat 0× → 0.497，1.5× → 1.016（latent 变化 0.034 / 0.020；obj ADE 1× 1.63，0× 2.37，1.5× 1.85）；
xattn 各组 0× / 1.5× 都是 1.00（latent 变化 < 0.001）。
结论：(a) splat 读状态，真值状态让生成的视频更接近真值（物体误差关掉 ctrl→下限 的约 60%）；(b) 换成预测状态（误差 2.14）后物体级增益全部消失
→ 状态准确度是当前瓶颈，在视频层面测到了；(c) splat 只跟方向 / 位置，不跟速度大小（0× 减半，1.5× 不变）。推测原因：训练中状态和 5 个干净上下文
latent 从不矛盾，速度可以从上下文读，模型没有理由听状态的。待定方案：Render 训练时减少上下文帧，或用变速片段训练（需用户决定）。

**去噪循环（M7，`runs/lpd-l1/l1-traj`、`l1-traj-gt`）**
状态读 H3 taps：test ade68_c a（不读）2.1248，b（读）2.1236–2.1246 → 没有变化；训练中 st_a ≈ st_b 到第 4 位，alpha_tap 一直 0.33/0.33/0.34，
TapEnc 输出基本为 0。注意 `--lr-dyn 0`（状态模型冻结）、每步 1 段、末层零初始化 → “没学到”不等于“没有信息”，原因未定。
Render 读状态：mean / samp / gt / shuf 的 FM 误差相同（σ0.98 mov 0.2402 / 0.2404 / 0.2397 / 0.2387）→ xattn 不读状态（预料之中）。两版（est / gt 注入）无差别。
→ M7 需要用 splat 重做；状态←H3 这个方向与“运动由状态决定”相反，是否继续待用户决定。

**新选项**：`sample.py --state-mix a`（环境变量 `LPD_STATE_MIX`）：配合 `--state-from`，对注入真值的组注入 真值 + a·(预测 − 真值)。
**在跑 / 排队（11:40）**：1261356 / 1261357（seq-gtd / seq-ctrl，约 2700/3000 步）；1263660–1263662（`lpd-s1-if-splat-gtd-mix25/50/75`）。

### 第三批结果（2026-12-03 12:50）：序列内 token 接口、状态混合诊断

**M6 收尾（`runs/lpd-if/report.md`）**：seq-gtd 相对 seq-ctrl 的运动 token FM 误差 +0.82 ± 0.24 / −2.29 ± 1.25 / −8.00 ± 2.37 %（σ 0.6 / 0.9 / 0.98），
shuf 后增益消失 → 读了状态；但相对 H3 本身 seq-ctrl 是 +2.7 / +1.8 / +5.3 %、seq-gtd +3.5 / −0.6 / −3.1 %（门控 0.1 起步使 step0 在 σ0.98 高 37%），
7.7 s/步、96 GB（splat 3.4 s/步、70 GB）。**结论：Render 接口定为 splat。**

**状态混合（M4-6，`runs/lpd-s1/if-splat-gtd-mix{25,50,75}`）**：注入 真值 + a·(E0 v3 预测 − 真值)，a = 0 / .25 / .5 / .75 / 1：
obj ADE 3.908 / 4.102 / 4.049 / 4.188 / 4.317（ctrl 4.324，下限 3.641）；配对 vs ctrl −0.416 ± 0.109 / −0.222 ± 0.118 / −0.275 ± 0.090 / −0.136 ± 0.099 / −0.008 ± 0.085；
cos 0.742 / 0.715 / 0.709 / 0.702 / 0.692（ctrl 0.673）；EPE4 0.433 / 0.431 / 0.427 / 0.428 / 0.444（ctrl 0.476，下限 0.336）；latent mov vs ctrl −0.024 / −0.008 / −0.007 / −0.003 / +0.001。
解读：物体级增益随状态误差逐步消失（a=0.25 已丢约一半）；token 级 EPE4 对状态误差不敏感，且真值状态也只补上 ctrl→下限 的 31% → Render 的遵从度本身是另一个瓶颈。
注意：预测场里“在动”的 token 是真值的 3 倍（124547 对 40388 个样本，阈值 0.25 token）：预测状态给静止背景加了小位移，splat 的动 / 静通道因此被污染，这是状态误差里可单独修的一部分。
所有 LPD 作业已结束；`runs/_smoke_*` 已清空。
**追加诊断（12:55 提交）**：`sample.py --state-part mov|bg`（`LPD_STATE_PART`）：预测状态只放在真正在动的 token 上（其余用真值），或只放在真正静止的 token 上。
作业 1264042（`if-splat-gtd-predmov`）、1264043（`if-splat-gtd-predbg`）→ `runs/lpd-s1/`。用来分开“运动物体的轨迹误差”和“静止背景被预测出小位移”各损失多少。
**状态误差分解的结果（14:00，`runs/lpd-s1/if-splat-gtd-pred{mov,bg}`）**：obj ADE — 真值 3.908；predbg（运动 token 用真值、静止 token 用预测）4.059；
predmov（静止 token 用真值、运动 token 用预测）4.186；全预测 4.317；ctrl 4.324。配对 vs ctrl：−0.416 ± 0.109 / −0.265 ± 0.082 / −0.138 ± 0.078 / −0.008 ± 0.085。
cos：0.742 / 0.725 / 0.698 / 0.692（ctrl 0.673）。两部分损失大致可加（0.15 + 0.28 ≈ 0.41）：约 2/3 来自运动物体轨迹，约 1/3 来自背景泄漏。
背景泄漏可以便宜地修（E0 的静止项 / 加一个动静掩码头），但主要损失仍在运动物体的轨迹上。所有 LPD 作业已结束，队列里没有我的作业。

### 2026-12-04：Render 换方式——状态直接搬运画面（M10，`lpd/transport.py`）

**起因（用户 2026-12-04）**：“使用全部真值也不能实现很好的效果，是不是该换一种方式了？”——同意。两个原因：
1. 加性接口（xattn / splat / seq）里状态只是给冻结 H3 的提示，H3 从 17 帧上下文已能猜出大部分运动，训练里没有东西逼它听状态（位移乘 1.5 画面不变）。
2. **之前所谓“真值状态”很薄**：`gen_dyn.gt_field` = 每个刚体质心的平移，只落在质心读数用到的几个 token 上（“a body about one token wide owns the tokens its COM readout uses”），
   没有物体的轮廓范围，没有转动。采样评测里 uncovered = 0.67–0.73：生成视频里在动的 token 有七成上面没有任何“状态在动”的物质。
   而 `labels_simgt`（评测用的仿真 token 场）是按实例分割给整个轮廓赋质心位移的，比它稠密得多。

**新 Render（不训练）**：状态的位移场把第 16 帧的内容按 32×32 块搬到每个未来帧 → 粗视频（空洞用模糊填）→ VAE 编码成预览行 xa；
H3 照常采样，但 σ > s_lo 时把“有内容被搬到”的 token 每步重置为 (1−σ)·xa + σ·eps（`Rig.anchor`，h3rig.py 里新增，默认 None 时数值不变），空洞 token 一直自由，σ ≤ s_lo 全部放开。
`sample.py --transport dense|com --tr-slo S [--tr-preview]`（环境变量 `LPD_TRANSPORT / LPD_TR_SLO / LPD_TR_PREVIEW`；sbatch 里设了 LPD_TRANSPORT 就不需要检查点）。
`Transport` 实现了 sample.py 对状态组的接口（kind / arm / disarm / xs / args / field），遵从度、0× / 1.5× 反事实、`--state-from` 都照常工作。
dense = `labels_simgt` 沿转移积分出的拉格朗日位移（最近 token，帧间线性）；com = 旧的 gt_field。`checks.transport` 里记录 com 场覆盖了 dense 场多少运动 token。

**已提交（06:09）**：1273974 `tr-prev-dense`、1273975 `tr-prev-com`（只评粗视频本身 = 该状态分辨率下的上限）；1273976–78 `tr-dense-s90/s70/s50`；1273979 `tr-com-s70`（与 splat-gtd 同一份状态，直接比 Render 方式）。
**事先的预期**：prev-dense 的 token EPE4 接近测量下限 0.336、cos > 0.8；tr-dense 介于预览和 ctrl 之间，s_lo 越低越接近预览；反事实 0× → 路程比接近 0，1.5× → 1.3–1.5。
如果 H3 放开后把运动改回去（路程比回到 1）就是意外。之前的对照数字：splat-gtd obj ADE 3.91 / EPE4 0.433 / cos 0.742；ctrl 4.32 / 0.476 / 0.673；真实解码 3.64 / 0.336 / 0.872。

### 搬运 Render 第一批结果（2026-12-04 07:50，`runs/lpd-s1/tr-*`，73 段，单种子）

| 组 | obj ADE | EPE4 | cos | PSNR | missed | 0× 路程 | 1.5× 路程 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 真实解码（测量上限） | 3.641 | 0.336 | 0.872 | – | 0.150 | – | – |
| tr-prev-dense（粗视频） | 3.457 | 0.293 | 0.930 | 19.78 | 0.111 | 0.000 | 1.408 |
| tr-prev-com（粗视频） | 3.372 | 0.378 | 0.854 | 20.56 | 0.076 | 0.000 | 1.423 |
| tr-com-s70 | **3.746** | **0.405** | **0.796** | 21.48 | 0.192 | 0.000 | 1.063 |
| tr-dense-s50 | 4.104 | 0.461 | 0.728 | 21.36 | 0.264 | 0.000 | 1.375 |
| tr-dense-s70 | 4.125 | 0.476 | 0.691 | 21.35 | 0.273 | 0.000 | 1.310 |
| tr-dense-s90 | 4.486 | 0.540 | 0.581 | 21.26 | 0.250 | 0.000 | 1.059 |
| if-splat-gtd（训练过） | 3.908 | 0.433 | 0.742 | 23.75 | 0.203 | 0.497 | 1.016 |
| if-splat-ctrl（训练过） | 4.324 | 0.476 | 0.673 | 23.32 | 0.224 | – | – |
| base H3 | 5.004 | 0.766 | 0.473 | 18.99 | 0.217 | – | – |

配对（同片段同噪声）：tr-com-s70 − splat-gtd：obj ADE −0.162 ± 0.094，EPE4 −0.030 ± 0.009，PSNR −2.27 ± 0.29；tr-dense-s70 − tr-com-s70：obj ADE +0.379 ± 0.103，EPE4 +0.045 ± 0.009；
补全的损失（tr − 自己的粗视频）：dense obj ADE +0.668 ± 0.089、EPE4 +0.146 ± 0.011；com +0.375 ± 0.080、+0.019 ± 0.004。`checks.transport`：com 场覆盖 dense 运动 token 的 37.7 %（2577 / 6839）；
有内容的 token 占比 dense 0.816、com 0.908（其余是空洞，从一开始就自由）。

**对照预期**：prev-dense 达到上限 ✓；反事实 0× = 0、dense 1.5× = 1.31–1.38 ✓（com 只有 1.06）；tr-dense “介于预览和 ctrl 之间” 只在 obj ADE 上成立，EPE4 与 ctrl 持平。
**意外**：稠密场补全后不如质心场（预览时稠密更好）。集中在 billiards / bowling / wrecking_ball（物体走得远的场景）。
**看样片（`lpd/montage.py` → `runs/lpd-s1/_montage/cell{0,1,3}.png`，行 = real / prev-dense / tr-dense-s70 / prev-com / tr-com-s70 / splat-gtd）得到的原因**：
1. 物体搬走后留下的空洞从 σ = 1 起就是自由的，H3 看着 17 帧上下文把物体又画回原位（billiards：玻璃球本该滚出画面，tr-dense 里一直留在原地；黑球出现“一个走、一个留”的重影）。稠密场的空洞是质心场的两倍。
2. **我的缺陷**：`warp` 的填洞只用一个 65 px 窗口，宽于它的空洞被填成纯黑（0 / 1e-3），稠密场里常见；黑块旁边 H3 生成了深色的假物体。已修（v2：65 / 129 / 257 多尺度，再不行用全局均值；`stats` 记录 `hole_px_beyond_65`）。
3. 稠密场把“只沾到物体 16 个像素”的 token 整块（连同桌面）一起搬走，粗视频里是成片的方块。
4. 两种场都有：32 px 方块痕迹在补全后仍可见；状态只有平移，倒下 / 滚动的物体表达不了（bowling 里积木只平移，H3 放开后画出拉长的木条）。
**所以**：“状态直接决定运动”这件事在构造上成立（粗视频达到上限、反事实完全跟随）；剩下的差距全在“H3 补全”这一步。Extract / Evolve 的目标先不改成稠密场。
之前“真值状态只覆盖三成运动 token（依据 uncovered 0.67–0.73）”的说法：直接统计是 37.7 %，结论方向对；但 uncovered 这个量在稠密粗视频上也有 0.63，它主要反映 DIS 光流的外溢，不能当覆盖率用。

**新选项（v2）**：`--tr-holes free|bg`（`LPD_TR_HOLES`；bg = 空洞 token 在 σ > s_lo 时也锁在背景填充上）；`--ckpt` 与 `--transport` 可同时给（`transport.WithAdapter`：
锚定搬运内容的同时已训练的适配器照常工作；gtd 适配器读同一份 com 场，ctrl 适配器不读状态；sbatch 里同时设 `LPD_TRANSPORT` 和 `CKPT`）。
**第二批已提交（07:58）**：1275280 `tr2-prev-dense`；1275281 `tr2-dense-s70`；1275282 `tr2-dense-s70-bg`；1275283 `tr2-com-s70`；1275284 `tr2-com-s70-bg`；1275285 `tr2-com-s50`；1275286 `tr2-com-s90`；
1275287 `tr2-com-s70-splatgtd`；1275288 `tr2-com-s70-splatctrl`。
**事先的预期**：修掉黑块后 tr2-dense-s70 的 obj ADE 从 4.13 降一些（≤ 4.0）；空洞锁背景后 missed 明显下降（dense 0.27 → < 0.20，com 0.19 → < 0.15），dense 不再比 com 差很多；
加适配器后 PSNR 回到 23 左右且 obj ADE 不高于 3.75，其中读状态的 splat-gtd 适配器最好。若锁背景后 missed 不降，说明“把物体画回去”不是空洞造成的，需要再想。
其它作业：1275262 / 1275263 `lpd-montage`（CPU，抽帧拼图，已结束）。

### 搬运 Render 第二批结果（2026-12-04 09:40，`runs/lpd-s1/tr2-*`，填洞 v2）

| 组 | obj ADE | EPE4 | cos | PSNR | missed | 1.5× 路程 |
| --- | --- | --- | --- | --- | --- | --- |
| tr2-prev-dense | 3.464 | 0.294 | 0.932 | 20.92 | 0.110 | 1.425 |
| tr2-dense-s70 | 4.157 | 0.474 | 0.695 | 21.56 | 0.282 | 1.209 |
| tr2-dense-s70-bg | 3.627 | 0.336 | 0.882 | 20.84 | 0.171 | 1.403 |
| tr2-com-s70 | 3.722 | 0.401 | 0.799 | 21.62 | 0.184 | 1.094 |
| tr2-com-s70-bg | **3.470** | 0.380 | 0.849 | 21.20 | **0.080** | 1.456 |
| tr2-com-s50 | 3.641 | 0.395 | 0.820 | 21.60 | 0.168 | 1.258 |
| tr2-com-s90 | 4.222 | 0.468 | 0.663 | 21.71 | 0.204 | 1.075 |
| tr2-com-s70-splatgtd | 3.576 | 0.380 | 0.837 | **22.27** | 0.160 | 1.193 |
| tr2-com-s70-splatctrl | 3.622 | 0.381 | 0.830 | 22.27 | 0.160 | 1.078 |

配对：填洞修复 tr2 − tr（dense-s70）obj ADE +0.032 ± 0.045、PSNR +0.21 → **黑块不是运动变差的原因**（上一节原因 2 更正：只影响画质 0.2 dB；空洞像素里 14.5 %（dense）/ 11.6 %（com）超出 65 px 窗口）。
空洞锁背景 − 放开：dense obj ADE −0.531 ± 0.097、EPE4 −0.100 ± 0.010、PSNR −0.72；com −0.252 ± 0.054、−0.013 ± 0.003、−0.42 → **“H3 把物体画回空洞”是主要原因，已确认**（missed 降到预期以下）。
锁背景后 dense − com：obj ADE +0.157 ± 0.075、EPE4 −0.043 ± 0.008（各有胜负）。适配器：splatgtd − 无 obj ADE −0.145 ± 0.031、PSNR +0.65；splatgtd − splatctrl −0.046 ± 0.023（读不读状态几乎一样）；
splatgtd + 搬运 − if-splat-gtd：obj ADE −0.332 ± 0.084、EPE4 −0.043 ± 0.008、PSNR −1.48 ± 0.25。
**看样片（`runs/lpd-s1/_montage2/`）**：bg 两组的成片几乎等于粗视频——模糊的填充和方块原样留在画面里（σ ≤ 0.7 之后 H3 不再重画纹理）。所以 bg 的运动指标好，但画面不能用；
空洞放开 + 适配器（tr2-com-s70-splatgtd）的画面是干净的。注意：这套运动指标在这里已经饱和（多组好于“真实解码”），它不衡量画面是否干净，之后要同时看 PSNR 和样片。
**代码**：`Rig.anchor` 的第三项可以是每 token 一个阈值；`Transport(…, holes, s_hole)`、`--tr-shole`（`LPD_TR_SHOLE`）：空洞 token 在 σ > s_hole 时锁在填充上（默认 = s_lo；holes=free 时为 1 = 从不）。
**第三批已提交（09:41–09:46）**：1276745 `tr2-com-s70-bg-splatctrl`；1276746 `tr2-dense-s70-bg-splatctrl`；1276747 `tr2-com-s50-bg`；1276749 `tr2-com-s70-h90-splatctrl`；1276723 `tr2-prev-com-e0v3`、1276748 `tr2-com-s70-bg-e0v3`（M10-5：E0 v3 预测的状态）；
1276737 `tr2-com-s70-h90`、1276738 `tr2-com-s70-h80`、1276739 `tr2-dense-s70-h90`（空洞只锁到 σ 0.9 / 0.8）。注意：1276720 / 21 / 22 / 24 启动时我正在改 h3rig / transport（旧 h3rig + 新 transport 会在自检里报错），已取消并重交为上面的 1276745–48。教训：有作业在启动阶段时不要改 `lpd/` 下的代码。
**事先的预期**：h90 / h80：missed 接近 bg（< 0.12）而 PSNR 不低于空洞放开（≥ 21.6），成片里没有模糊块；若 missed 回到 0.18，说明 σ 0.9 之前锁不住“这里没有物体”。
预测状态：`tr2-prev-com-e0v3` 的 obj ADE 就是 E0 状态自身在视频指标下的精度，我估计 4.3–4.8（E0 动得偏小、背景有泄漏；ctrl 4.32、不动 5.54）；搬运成片与它相差 < 0.2。
若粗视频就比 ctrl 差，说明现在的状态模型还不如 H3 自己猜，下一步的重点就是状态精度。

### 搬运 Render 第三批结果（2026-12-04 11:35，`runs/lpd-s1/tr2-*`；样片 `_montage3/`（空洞时机）、`_montage4/`（预测状态））

| 组 | obj ADE | EPE4 | cos | PSNR | missed |
| --- | --- | --- | --- | --- | --- |
| tr2-com-s70（空洞放开，对照） | 3.722 | 0.401 | 0.799 | 21.62 | 0.184 |
| tr2-com-s70-h90 | 3.636 | 0.385 | 0.818 | 21.32 | 0.145 |
| tr2-com-s70-h80 | 3.513 | 0.383 | 0.837 | 21.25 | 0.106 |
| tr2-com-s70-bg（对照） | 3.470 | 0.380 | 0.849 | 21.20 | 0.080 |
| tr2-com-s50-bg | 3.401 | 0.378 | 0.855 | 21.18 | 0.081 |
| tr2-dense-s70-h90 | 3.994 | 0.394 | 0.764 | 20.97 | 0.314 |
| tr2-com-s70-splatctrl（对照） | 3.622 | 0.381 | 0.830 | 22.27 | 0.160 |
| tr2-com-s70-h90-splatctrl | 3.626 | 0.376 | 0.827 | 21.54 | 0.160 |
| tr2-com-s70-bg-splatctrl | 3.403 | 0.373 | 0.847 | 21.34 | 0.093 |
| tr2-dense-s70-bg-splatctrl | 3.620 | 0.326 | 0.886 | 21.01 | 0.174 |
| **预测状态（E0 v3）** tr2-prev-com-e0v3（粗视频） | 3.961 | 0.302 | 0.596 | 18.95 | 0.129 |
| **预测状态** tr2-com-s70-bg-e0v3 | 4.041 | 0.318 | 0.636 | 19.11 | 0.155 |
| 参考：ctrl / if-splat-gtd-e0v3（旧接口 + 同一预测状态）/ if-splat-gtd（旧接口 + 真值） | 4.320 / 4.317 / 3.908 | 0.469 / 0.444 / 0.433 | 0.648 / 0.692 / 0.742 | 23.34 / 23.22 / 23.75 | 0.223 / 0.244 / 0.203 |

**对照预期**
1. **空洞提前放开（预期不成立）**：是一条单调的折中线，没有“两头都要”。h90 − 放开：obj ADE −0.086 ± 0.042、PSNR −0.30 ± 0.12；h80 − 放开：−0.208 ± 0.047、−0.37 ± 0.13；h80 − bg：+0.043 ± 0.035、PSNR +0.05。
   样片：h90 的成片里填充块反而更显眼（billiards 中间一片米色方块）。原因：σ > 0.9 这几步定下的是低频（大块颜色），填充的平均色被定下来，之后 H3 只在上面加细节；而填充取自邻域，混进了刚搬走的物体的颜色。
   dense-h90 的 missed 0.314（比放开的 0.282 还高）：σ 0.9–0.7 之间 H3 仍会把物体画回去。
2. **锁背景 + 适配器（预期不成立）**：PSNR 只到 21.34（预期 ≥ 22）。适配器的画质增益在空洞放开时 +0.65，h90 时 +0.22 ± 0.02，bg 时 +0.14 ± 0.01 → 适配器的增益主要来自“空洞里它知道该画数据集里的背景”。h90 + 适配器相对放开 + 适配器：运动 +0.005 ± 0.034，PSNR −0.74 ± 0.09（纯亏）。
3. s50-bg 比 s70-bg 运动略好（−0.070 ± 0.050），符合预期。
4. **预测状态（超出预期，往好的方向，但画面不可用）**：我估计 obj ADE 4.3–4.8，实际粗视频 3.96、成片 4.04。配对：粗视频 − ctrl obj ADE −0.359 ± 0.093、EPE4 −0.154 ± 0.016、cos −0.069 ± 0.029、PSNR −4.39 ± 0.41；
   − 旧接口同一状态 −0.355 ± 0.095；− 旧接口真值 +0.053 ± 0.083（持平）；− 真值粗视频 +0.590 ± 0.087。成片 − ctrl：obj ADE −0.279 ± 0.093、PSNR −4.23 ± 0.40。
   **我估错的原因**：我是从“旧接口 + 预测状态 = 4.317 ≈ ctrl”推的，把没有增益归给了状态不准。同一个状态换成搬运就有 −0.36：旧适配器是在真值状态上训练的（只有 4.0 万个运动样本），预测状态有 12.5 万个（3 倍），分布不同，而且旧接口本来只跟随 28 %。也就是说以前的 Render 把状态里的信息丢了。
   **但画面被毁**：预测状态让 21.8 % 的像素成了空洞（真值 7.2 %），只有 57 % 的 token 被锚住（真值 91 %）；样片里背景和物体被撕成碎块（同一物体的各 token 位移不一致，背景块有小位移）。PSNR 18.95 ≈ 完全不加条件的 base（18.99）。方向也比 ctrl 差（cos 0.60 对 0.65）。
   注意运动指标对“方块搬运”的视频偏宽：真值粗视频 3.37 比真实视频自身的 3.64 还低，所以 3.96 对 4.32 的差里有一部分是测量偏好，不能当成净收益。
5. **新发现（指标没反映）**：obstruction 这类小物体场景，**真值状态**的粗视频（tr-prev-com）也把静止的柱子撕碎——32 px 的 token 里同时有小球和柱子，整块跟着小球走。按场景 PSNR（ctrl → tr2-com-s70-splatctrl）：obstruction 26.8 → 22.4，rolling_ramp_objects 23.0 → 21.4，ramp_obstruct 22.1 → 20.2，dominoes 23.6 → 22.7；billiards 31.0 → 30.5、bowling 22.2 → 22.6、objects_falling 16.3 → 18.0、wrecking_ball 17.3 → 17.7。
   所以“按 token 方块搬运像素”这条路的画质上限受 32 px 粒度限制，物体比 token 小或与静物共用 token 时不可用。

**结论**：(a) Render 跟随状态这件事已经成立，而且预测状态里确有旧接口用不上的信息；(b) 免训练的像素搬运不能作为最终 Render：方块粒度、空洞、对状态噪声零容忍（状态的每个 token 误差直接变成画面碎块）；(c) 状态需要的不只是“平均位移准”，还要“哪些 token 动”干净、同一物体内一致。
**代码**：`sample.py --state-thr`（`LPD_STATE_THR`）：预测场里最大位移低于阈值的 token 整个置零（免训练的泄漏过滤）。

**第四批已提交（11:30，预测状态诊断）**：1278166 `tr2-prev-com-e0v3-pmov`（只在真正运动的 token 上用预测值）；1278167 `tr2-prev-com-e0v3-pbg`（运动 token 用真值，其余用预测 = 只有泄漏）；
1278168 / 69 / 70 `tr2-prev-com-e0v3-t05 / t10 / t20`（阈值 0.5 / 1 / 2 token）；1278171 `tr2-com-s70-splatctrl-e0v3`（干净配置：空洞放开 + 适配器，预测状态）。样片作业 1278172 / 1278173（已结束）。
**事先的预期**：pmov：PSNR 回到 ≈ 20.5（真值粗视频 20.56），obj ADE 落在 3.37–3.96 之间——接近 3.9 说明差距在“动多少 / 往哪动”，接近 3.4 说明差距在泄漏；pbg：obj ADE ≈ 3.4–3.5、PSNR ≈ 19（泄漏单独就毁画面）。
阈值：PSNR 随阈值升高，我猜 1.0 时空洞占比 < 0.12、PSNR ≈ 20、obj ADE ≤ 4.1；若要恢复画质就得把 obj ADE 推回 ≥ 4.3，说明泄漏和真运动按幅度分不开，要在状态模型里加“动 / 不动”的头（需要训练）。
splatctrl-e0v3：obj ADE 4.1–4.2，PSNR ≈ 20.5。

### 搬运 Render 第四批结果（2026-12-04 19:18，预测状态 E0 v3 的诊断，`runs/lpd-s1/tr2-*-e0v3*`）

| 组 | obj ADE | EPE4 | cos | PSNR | missed | 空洞像素 | 状态运动样本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 真值粗视频 tr-prev-com（对照） | 3.372 | 0.378 | 0.854 | 20.56 | 0.076 | 0.072 | 40388 |
| 预测粗视频 tr2-prev-com-e0v3（对照） | 3.961 | 0.302 | 0.596 | 18.95 | 0.129 | 0.218 | 124547 |
| pmov：真正运动的 token 用预测，其余真值（0） | 4.022 | 0.368 | 0.659 | 20.91 | 0.133 | 0.092 | 44397 |
| pbg：真正运动的 token 用真值，其余用预测 | 3.366 | 0.294 | 0.796 | 19.22 | 0.069 | 0.224 | 120538 |
| 阈值 0.5 / 1.0 / 2.0 token | 3.979 / 3.967 / 3.989 | 0.315 / 0.318 / 0.332 | 0.600 / 0.602 / 0.635 | 19.53 / 19.64 / 20.09 | 0.123 / 0.122 / 0.130 | 0.191 / 0.182 / 0.140 | 102620 / 96047 / 71923 |
| 干净配置 tr2-com-s70-splatctrl-e0v3（空洞放开 + 适配器） | 4.204 | 0.363 | 0.667 | 21.10 | 0.227 | 0.218 | 124547 |
| 参考：ctrl / 干净配置 + 真值 | 4.320 / 3.622 | 0.469 / 0.381 | 0.648 / 0.830 | 23.34 / 22.27 | 0.223 / 0.160 | – / 0.072 | – |

**对照预期**
1. pmov / pbg（符合预期，结论清楚）：pmov − 真值粗视频 obj ADE +0.651 ± 0.097、PSNR +0.36 ± 0.21；pbg − 真值粗视频 obj ADE −0.005 ± 0.049、PSNR −1.34 ± 0.33。
   → **轨迹差距（0.6）全部来自“真正运动的 token 动多少 / 往哪动”预测不准；其余 token 的乱动不影响物体轨迹，只毁画质（−1.3 dB）。**
   注意 pbg 的 EPE4（0.294）比真值质心场（0.378）还低 0.064 ± 0.010，等于稠密场粗视频的 0.294：所谓“泄漏”里有一部分其实是物体的完整轮廓（质心场只覆盖稠密运动 token 的 37.7 %）。但预测状态的空洞 22 % 仍比稠密真值的 13 % 多。
2. 阈值过滤（预期不成立）：阈值 2 个 token（64 px）时仍有 7.2 万运动样本（真值 4.0 万）、空洞 14 %，PSNR 只回升 1.1 dB（pmov 能回升 2.0）。**多出来的运动不是小位移，而是大位移**，按幅度滤不掉；obj ADE 不变。免训练的办法到此为止，需要状态模型自己给出“哪些 token 动”（或物体级的一致性）。
3. 干净配置 + 预测状态（符合预期）：obj ADE 4.204（预期 4.1–4.2），PSNR 21.10。对 ctrl：obj ADE −0.116 ± 0.084（不显著）、EPE4 −0.107 ± 0.012、PSNR −2.24 ± 0.28、missed 0.227 对 0.223。
   → **用现在的预测状态，整条链路在干净配置下轨迹没有明显好于 H3 自己猜，画质差 2.2 dB。** 上一节粗视频的 −0.36 在空洞放开后只剩 −0.12。

**结论（M10 收尾）**：Render 已经能忠实地把状态画出来，所以现在看得很清楚：瓶颈是状态。(1) 运动 token 的预测误差决定全部轨迹差距（真值 3.37 → 预测 3.96–4.2，H3 自己猜 4.32）；E0 的状态误差平台 2.1（oracle 输入也只有 1.95–2.08）≈ H3 自己的隐式预测水平。
(2) 状态里“哪些 token 动”不干净，直接毁画质。(3) Render 侧剩下的是画质：方块粒度、空洞、小物体场景，需要训练（在搬运锚定下训练适配器，或像素级轮廓）。
**待用户决定**：先攻状态精度（磁盘上另外 3 个相机 = 4 倍数据，不用下载但要缓存特征，配额紧张；状态加“动 / 不动”头或物体级结构），还是先训练 Render（搬运锚定下训练适配器，约 3–4 GPU 小时一组），或两者并行。
清理：本批 6 + 2 个作业全部结束，`runs/_smoke_s1` 为空；我名下没有 lpd 作业在跑。

### M11：状态按物体组织 + 显式相互作用（2026-12-05 17:45 开始；用户同意试）

**动机**：M10 表明 Render 已能如实画出状态，瓶颈是状态预测（Evolve）。token 版（`model.py` v1 / v2 / v3）无论输入是什么都停在 ade68_c 2.0–2.2（oracle 输入 1.95）。
推断：每个 token 各自一个位移，没有“哪些 token 是同一个物体”“谁会撞到谁”的结构；而且 252 个 token 装不下一段里最多 185 个刚体（共用 token 的物体只能得到同一个答案）。
**做法**（`lpd/model_obj.py`、`lpd/train_obj.py`、`slurm/lpd_obj.sbatch` → `runs/lpd-obj/<name>`）：一个刚体一个节点 (p, u, z)；初始特征 = Extract 的 S0 在物体质心处的双线性读数 + 物体自己那些 token 的 S0 均值（可选再加物体在上下文里的观测运动 `--hist`）；
每步：与最近的 k = 8 个物体做成对消息（相对位置、相对速度、距离；求和）→ 对静态场景记忆 G 做交叉注意力（相对当前位置的旋转编码）→ MLP → 加速度、u、p、z 更新（各步共享权重，dt = 2 帧）。直接输出每个物体的位移，不再经过 token 场读数。
训练 / 评测与 E0 完全相同（同样的片段划分、目标、地平线日程、优化器、按验证集 ade68_c 选检查点、同一个 `score()`），数字可直接和 `runs/lpd-e0n/*-v3-s0` 比。
**用到的额外真值（要讲清楚）**：第 16 帧“哪个 token 属于哪个物体”（`gt.npz` 的 `tok`）和物体在第 16 帧的质心。它们描述的是已观测到的一帧（相当于给了第 16 帧的实例分割），不含未来信息。这一步回答“如果分组给定，按物体组织有没有用”；学出分组是后面的事。
`model_obj.body_field()`：物体位移 → token 场（同一物体的 token 一起动，其余严格为 0），以后给 Render 用。

**已提交（6 个单 GPU 作业）**：见下一行作业号。组：`id-obj-h3ctx`（k = 8）、`id-obj-h3ctx-k0`（去掉物体间作用的消融）、`id-obj-h3ctx-hist`、`id-obj-oracle-hist`（不看图，只有运动学）、`lo-bl-obj-h3ctx`（留出 billiards）、`lo-wb-obj-h3ctx`（留出 wrecking_ball）。
**对照基线（test ade68_c，动态物体；不动 3.444）**：h3ctx v3 2.142（moving 2.134 / triggered 1.578，静止物体被预测移动 0.84 token），h3ctx+hist v3 2.080，oracle v3 1.948。按场景（v3）：obstruction 2.88、rolling_ramp_objects 2.61、ramp_obstruct 2.97、wrecking_ball 2.21、billiards 1.82、objects_falling 1.83、towers 1.66、bowling 1.39、dominoes 0.92。
**事先的预期**：我的估计是 `id-obj-h3ctx` 落在 1.9–2.05（比 2.14 好一些，但不会大幅突破，因为连精确运动学的 oracle 也只有 1.95）。判据：≤ 1.9 算“按物体组织有效”；增益应集中在物体密集的场景（obstruction、两个 ramp）和 triggered 物体；
k = 0 应比 k = 8 差（triggered 上至少差 0.1），否则“显式相互作用”没起作用；静止物体的误动应远小于 0.84。若仍在 2.05–2.15：组织方式不是瓶颈，剩下的怀疑是看不到的量（三维、质量、接触几何）和数据量。

**M11 第一轮结果（2026-12-05 18:27，`runs/lpd-obj/*/result.json`，test ade68_c 动态物体；不动 3.444）**

| 组 | test | moving / triggered | 训练集（73 段子集） | 最佳步 | 对照（token v3） |
| --- | --- | --- | --- | --- | --- |
| id-obj-h3ctx（k = 8） | 2.150 | 2.186 / 1.518 | 0.763 | 2000 | 2.142（2.134 / 1.578） |
| id-obj-h3ctx-k0（无物体间作用） | 2.196 | 2.168 / 1.553 | 0.843 | 2000 | – |
| id-obj-oracle-hist（不看图，精确运动学） | 1.968 | 1.948 / 1.331 | 0.850 | 2200 | oracle v3 1.948 |
| id-obj-h3ctx-hist | 2.335（**无效**：训练在 1400–1800 步发散，mov 损失 0.7 → 4.5） | – | 2.125 | 2000 | h3ctx+hist v3 2.080 |
| lo-bl-obj-h3ctx（留出 billiards）分布内 / 留出 | 2.258 / 2.938 | – | 0.640 | 2800 | 2.339 / 3.066（不动 3.906，速度比 0.49 对 0.37） |
| lo-wb-obj-h3ctx（留出 wrecking_ball）分布内 / 留出 | 2.223 / 4.434 | – | 0.905 | 1600 | 2.105 / 4.295（不动 5.067） |

**对照预期**：我估计 1.9–2.05，实际 2.15 → 落在事先写的“组织方式不是瓶颈”那一支。k = 0 只差 0.05（单种子波动约 0.1–0.2，不显著），triggered 上 1.52 / 1.55 / 1.58 也没差别 → 显式相互作用没有带来可见收益。
按场景也没有“密集场景受益”的规律（obstruction 2.79 对 2.88，rolling_ramp_objects 2.56 对 2.61，ramp_obstruct 3.18 对 2.97）。静止物体的误动 1.04（v3 0.84），没有变好。
**新的现象（重要）**：物体版在训练集上的误差是 0.76（v3 约 1.46），测试 2.15；训练损失一路降到 0.31，验证误差在第 1400–2000 步见底后回升。换句话说模型完全有能力拟合，但拟合的是记住的片段，不是可迁移的规律。
连“精确的逐物体运动学 + 物体结构 + 相互作用”也是训练 0.85 / 测试 1.97。所以平台 2.0–2.2 不是表示方式的问题，而是泛化问题：521 段训练片段、9 类场景、二维投影下看不到深度 / 质量 / 接触几何，以及这类场景本身对初始条件敏感。
数据事实：一段里物体数中位数 22、最多 301；`tok` 里只有 18.8 % 的有效物体（动态物体 22.3 %）拥有至少一个 token——多数物体比 32 px 的 token 小或被遮住，它们的图像特征只能靠质心处的双线性读数。
误差随时间（test，物体版 h3ctx）：第 20 帧 1.88（不动 4.31），第 68 帧 3.18（不动 7.44）。

**第二轮已提交（18:28）**：1323501 / 02 `id-obj-h3ctx-f25 / f50`、1323503 / 04 `id-obj-oracle-hist-f25 / f50`（数据量曲线：130 / 260 / 521 段）；1323505 `id-obj-h3ctx-small`（dim 128、2 层）；1323506 `id-obj-h3ctx-hist-lr1`（lr 1e-4 重跑发散的那组）。
**事先的预期**：数据量曲线仍在下降但很缓（每翻倍 −0.1 到 −0.2，与 token 版的 −0.13 相近）；若 260 → 521 几乎不降，说明不是加几倍数据能解决的。小模型：测试误差不变（±0.1），训练误差升高——即过拟合不是容量造成的。hist 重跑：约 2.05–2.10（与 token 版 2.08 相当）。

**M11 第二轮结果（2026-12-05 19:07）**：数据量曲线（test ade68_c）：物体版 h3ctx 130 / 260 / 521 段 = 2.413 / 2.311 / 2.150（每翻倍 −0.10 / −0.16）；oracle-hist 2.237 / 2.197 / 1.968（−0.04 / −0.23）。仍在降、没有变平，但每翻倍只有 0.1–0.2（符合预期）：按这个斜率到 1.5 需要 8–16 倍数据。
小模型（dim 128、2 层，3.1 M 参数）：test 2.188、训练集 0.760——测试不变（符合预期），训练集误差也没升：过拟合不是容量造成的。
`id-obj-h3ctx-hist-lr1`（lr 1e-4，稳定）：**1.968**（moving 1.960 / triggered 1.380，训练集 0.479；token 版 h3ctx+hist 2.080；我预期 2.05–2.10，略好于预期，但混了学习率的变化）。
**对照已提交（19:08）**：1324211 `id-obj-h3ctx-lr1`（只换学习率，分清 1.968 来自 hist 还是 lr）；1324212 `id-obj-h3ctx-hist-lr1-k0`（在最好的配置上重做“去掉物体间作用”）。预期：lr1 ≈ 2.10–2.15（增益来自 hist）；k0 比 1.968 差不到 0.1（相互作用仍无显著作用）。
**M11-7 物体版状态接 Render（19:12 提交）**：`sample.py --state-from` 现在能读 `train_obj.py` 的检查点（物体位移 → `gt_field` 的归属图上的 token 场；预测帧之间线性插值；无效物体置零）。
作业：`tr2-prev-com-obj`、`tr2-prev-com-objhist`（粗视频）、`tr2-com-s70-splatctrl-obj`、`tr2-com-s70-splatctrl-objhist`（空洞放开 + 适配器）。
**事先的预期**：物体版的场只让属于物体的 token 动，所以粗视频 PSNR ≈ 20.9（M10 的 pmov 20.91；token 版预测 18.95）、空洞 ≈ 7–9 %，obj ADE 3.9–4.05（pmov 4.02）；干净配置 PSNR ≈ 22（真值 22.27，token 版预测 21.10），obj ADE 4.0–4.2（token 版预测 4.20，ctrl 4.32）；objhist 的轨迹再好 0.05–0.1。若 PSNR 没回到 20.5 以上，说明画质损失不只来自“哪些 token 动”。

**M11 对照结果（2026-12-05 20:26）**：`id-obj-h3ctx-lr1`（只换 lr 1e-4）test 2.165（moving 2.164 / triggered 1.605，训练集 0.634，静止物体误动 1.08）——与 lr 3e-4 的 2.150 相同 → 1.968 来自物体的观测运动（hist），不是学习率（预期 2.10–2.15，结论一致）。
`id-obj-h3ctx-hist-lr1-k0`（最好配置去掉物体间作用）2.015（moving 1.985 / triggered 1.544，训练集 0.749，静止误动 0.71）：比 1.968 差 0.047（预期 < 0.1，一致）；差别集中在 triggered（1.544 对 1.380，+0.16）。单种子，整体差别在波动内；“被撞后才动的物体”上有一点迹象，不足以下结论。
小结（状态层面）：物体版 + H3 特征 + 观测运动 = 1.97，是目前看图条件下最好的（token 版同输入 2.08，不看图的精确运动学 1.95–1.97）；按物体组织本身没有带来突破。

**M11-7 结果：物体版状态接 Render（2026-12-05 20:26，`runs/lpd-s1/{tr2-prev-com-obj, tr2-prev-com-objhist, tr2-com-s70-splatctrl-obj, tr2-com-s70-splatctrl-objhist}`，73 段）**

| 组 | obj ADE | PSNR | EPE4 | cos | 空洞 | 被锚定 | 静止处潜变量误差 | missed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 粗视频，真值状态（tr-prev-com） | 3.372 | 20.56 | 0.378 | 0.854 | 0.072 | 0.908 | 0.209 | 0.076 |
| 粗视频，token 版预测（e0v3） | 3.961 | 18.95 | 0.302 | 0.596 | 0.218 | 0.570 | 0.409 | 0.129 |
| 粗视频，token 版预测只放在真动的 token 上（pmov，用了真值掩码） | 4.022 | 20.91 | 0.368 | 0.659 | 0.092 | 0.869 | 0.194 | 0.133 |
| 粗视频，物体版（obj） | 3.981 | 19.96 | 0.355 | 0.623 | 0.110 | 0.843 | 0.226 | 0.121 |
| 粗视频，物体版 + 观测运动（objhist） | 3.956 | 20.09 | 0.377 | 0.677 | 0.109 | 0.845 | 0.221 | 0.115 |
| 干净配置，真值状态 | 3.622 | 22.27 | 0.381 | 0.830 | 0.072 | 0.908 | 0.128 | 0.160 |
| 干净配置，token 版预测 | 4.204 | 21.10 | 0.363 | 0.667 | 0.218 | 0.570 | 0.228 | 0.227 |
| 干净配置，物体版 | 3.994 | 21.05 | 0.374 | 0.654 | 0.110 | 0.843 | 0.163 | 0.211 |
| 干净配置，物体版 + 观测运动 | 4.066 | 21.16 | 0.383 | 0.696 | 0.109 | 0.845 | 0.161 | 0.197 |
| ctrl（H3 + 适配器，无状态） | 4.320 | 23.34 | 0.469 | 0.648 | – | – | 0.113 | 0.223 |

配对差（同片段同噪声，均值 ± 标准误）：粗视频 obj − token 预测：PSNR +1.01 ± 0.20，obj ADE +0.02 ± 0.06；obj − pmov：PSNR −0.95 ± 0.14；objhist − obj：PSNR +0.13 ± 0.07，ADE −0.03 ± 0.07。
干净配置 obj − token 预测：ADE −0.21 ± 0.10，PSNR −0.05 ± 0.13，静止处潜变量误差 −0.065 ± 0.005；obj − ctrl：ADE **−0.33 ± 0.11**，PSNR −2.29 ± 0.28（token 预测 − ctrl：ADE −0.12 ± 0.08，PSNR −2.24 ± 0.28）；obj − 真值状态：ADE +0.37 ± 0.08，PSNR −1.22 ± 0.15；objhist − obj：ADE +0.07 ± 0.07，PSNR +0.11 ± 0.08。
**对照预期**：轨迹符合（粗视频 3.98 / 3.96，预期 3.9–4.05；干净配置 3.99 / 4.07，预期 4.0–4.2）。**画质不符合**：粗视频 PSNR 19.96 / 20.09（预期 ≈ 20.9），空洞 11 %（预期 7–9 %）；干净配置 21.05 / 21.16（预期 ≈ 22），和 token 版预测的 21.10 没有差别。objhist 的轨迹没有更好（预期好 0.05–0.1；差别在噪声内——状态层面 0.18 的差距折到视频指标上小于标准误）。
**为什么（由现有数据推断，验证作业 1325965 在跑）**：物体版的场去掉了“背景在动”，但没有去掉“本该静止的物体在动”。证据：(a) 状态层面静止物体被预测移动 1.04 token（token 版 0.84，加观测运动 0.68–0.71）；(b) 状态让动的 token·帧数：真值 40 388，物体版 62 715（多 55 %），token 版 124 547；
(c) 与 pmov 的 PSNR 差按场景集中在静止物体多的场景：obstruction −2.08 ± 0.23、bowling −1.73 ± 0.57、dominoes −1.54 ± 0.61，而 wrecking_ball −0.19、towers −0.41；(d) objhist 的静止误动更小，PSNR 相应高 0.13，dominoes 高 0.9。
干净配置的 PSNR 为什么和 token 版一样：H3 补全时本来就会把“背景被小幅搬动”修回去（token 版 粗视频 18.95 → 成片 21.10，+2.15；物体版 19.96 → 21.05，+1.09），剩下的差距（比真值状态低 1.2 dB）来自物体被放到了错的位置——Render 忠实地照画，PSNR 对“清晰但位置错”罚两次。
所以这里的 PSNR 主要在量状态误差，不是画面干净程度；静止处的潜变量误差（0.228 → 0.163，真值状态 0.128）才反映了物体版把静止区域弄干净了多少。
**正面结果**：物体版预测状态驱动的成片，物体轨迹误差比无状态的 H3 低 0.33 ± 0.11（3σ；token 版预测只有 0.12 ± 0.08）。状态层面两者误差相同（2.15 对 2.14），视频上物体版更好，推断是因为同一物体的 token 得到同一个位移、被锚定的画面从 57 % 升到 84 %，Render 收到的是一致的指令。
**验证作业（20:24 提交）**：1325965 `tr2-prev-com-obj-pmov`（物体版状态只放在真动的 token 上）。预期：若上面的解释对，PSNR ≈ 20.9（token 版 pmov 20.91）、空洞 ≈ 9 %、obj ADE ≈ 4.0；若仍在 20.0 附近，解释错。它也是“给物体加一个‘动 / 不动’判断”能拿回多少画质的上限。

**验证结果（2026-12-05 20:55，`runs/lpd-s1/tr2-prev-com-obj-pmov`）**：物体版状态只放在真动的 token 上：PSNR **20.59**（物体版 19.96，token 版 pmov 20.91，真值粗视频 20.56），空洞 0.098，被锚定 0.871，obj ADE 3.986，静止处潜变量误差 0.200。
配对：− 物体版 PSNR +0.63 ± 0.10（ADE +0.01 ± 0.01）；− token 版 pmov −0.32 ± 0.09；− 真值粗视频 +0.03 ± 0.21。按场景的增益：bowling +1.46、dominoes +1.25、obstruction +1.20、billiards +0.59、ramp_obstruct +0.49，其余 ≤ 0.2。
**对照预期**：预期 ≈ 20.9，实际 20.59 → 解释成立三分之二：0.95 dB 的差距里 0.63 来自“本该静止的物体被预测成会动”（集中在静止物体多的场景，与推断一致）；还剩 0.32 ± 0.09 没解释，集中在 obstruction（−0.88 ± 0.15）和 rolling_ramp_objects（−0.50 ± 0.18）。
对剩余部分的推断（未验证）：这两个场景小物体多，归属图把整块 32 px 的 token 判给某个物体，物体一动整块都跟着走；token 版可以给这类 token 较小的位移。“动 / 不动”判断能拿回的粗视频画质上限是 +0.63 dB，对轨迹没有影响。
**M11-10 已提交（20:55）**：三个免训练的“动 / 不动”判断（物体的预测位移全程不超过 0.5 / 1 / 2 token 就按不动处理）：`tr2-prev-com-obj-t05 / t10 / t20`。
**事先的预期**：PSNR 20.1 / 20.2 / 20.4，都到不了 20.59（token 版上同样的过滤是 19.53 / 19.64 / 20.09，说明误动多是大位移）；obj ADE 3.98–4.02；missed 随阈值略升。若 t20 ≥ 20.5，就不需要另训一个判断头。

**M11-10 结果（2026-12-05 21:29，`runs/lpd-s1/tr2-prev-com-obj-t{05,10,20}`，粗视频）**

| 阈值（token） | PSNR | obj ADE | 空洞 | 被锚定 | missed | 静止处潜变量误差 | 状态让动的 token·帧 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 无（obj） | 19.96 | 3.981 | 0.110 | 0.843 | 0.125 | 0.226 | 62 715 |
| 0.5 | 20.00 | 3.987 | 0.109 | 0.848 | 0.125 | 0.223 | 62 227 |
| 1 | 20.31 | 3.986 | 0.103 | 0.866 | 0.128 | 0.210 | 58 666 |
| 2 | 20.70 | 3.997 | 0.089 | 0.894 | 0.141 | 0.191 | 47 459 |
| 只放真动处（pmov，用真值） | 20.59 | 3.986 | 0.098 | 0.871 | 0.127 | 0.200 | 54 372 |

配对：t20 − obj PSNR +0.74 ± 0.12，ADE +0.02 ± 0.02；t20 − pmov +0.12 ± 0.06。
**对照预期**：预期 20.1 / 20.2 / 20.4，实际 20.00 / 20.31 / **20.70**——2 token 那档好于预期，并且超过了我说的“上限”20.59。我错在把 pmov 当成上限：阈值还会把“真会动、但预测位移很小”的物体按住（missed 0.125 → 0.141），PSNR 对“不动”比对“动错地方”宽容，所以还能再涨一点。
这 0.74 dB 里因此有一小部分是靠少动换来的，不全是“更对”；轨迹误差没有变（+0.02 ± 0.02）。物体版的误动比 token 版更集中在小位移上（token 版同样阈值只把空洞从 0.218 降到 0.140，物体版 0.110 → 0.089，已接近真值的 0.072）。
按事先的判据（t20 ≥ 20.5）：不需要另训“动 / 不动”判断头，阈值 2 token 就够。
**已提交（21:29）**：成片验证 `tr2-com-s70-splatctrl-obj-t20`、`tr2-com-s70-splatctrl-objhist-t20`（干净配置 + 阈值 2 token）。
**事先的预期**：PSNR 21.4–21.6（无阈值 21.05 / 21.16；H3 补全会修掉一部分，所以增益小于粗视频的 0.74）；obj ADE 3.95–4.10（无阈值 3.99 / 4.07）；missed 升 1–2 个点（0.211 / 0.197）。若 ADE 升过 4.15，说明阈值按住了该动的物体，得不偿失。

**M11-11 结果（2026-12-05 22:36，`runs/lpd-s1/tr2-com-s70-splatctrl-{obj,objhist}-t20`，成片）**：物体版 + 阈值 2 token：obj ADE **4.012**、PSNR **21.41**、EPE4 0.382、cos 0.664、空洞 0.089、被锚定 0.894、missed 0.223、静止处潜变量误差 0.148；物体版 + 观测运动 + 阈值：4.089 / 21.33 / missed 0.205。
配对：obj-t20 − obj（无阈值）PSNR +0.36 ± 0.08，ADE +0.02 ± 0.02；objhist-t20 − objhist +0.17 ± 0.06 / +0.02 ± 0.03；obj-t20 − ctrl ADE −0.31 ± 0.10，PSNR −1.93 ± 0.25；obj-t20 − 真值状态 ADE +0.39 ± 0.08，PSNR −0.86 ± 0.13；obj-t20 − token 版预测 ADE −0.19 ± 0.10，PSNR +0.31 ± 0.17；objhist-t20 − obj-t20 ADE +0.08 ± 0.06。
**对照预期**：符合（PSNR 预期 21.4–21.6，实际 21.41 / 21.33，后者略低于下沿；ADE 预期 3.95–4.10；missed +0.7 / +0.3 个点）。
按场景 obj-t20 − ctrl：轨迹改善在 wrecking_ball −0.72 ± 0.26、billiards −0.69 ± 0.37、ramp_obstruct −0.42 ± 0.17、objects_falling −0.34 ± 0.21；PSNR 损失最大的是 obstruction −4.42 ± 0.34、ramp_obstruct −3.07、ramp_objects −2.81（小物体多，32 px 整块搬运撕裂静止结构——M10 已见过，真值状态下也有）；objects_falling 反而 +1.34 ± 0.35。
**M11 小结**：(1) 状态层面：按物体组织 + 显式相互作用没有突破 2.1（2.15；加观测运动 1.97，增益来自观测运动）；平台来自泛化（训练 0.5–0.8 / 测试 2.0–2.2，数据每翻倍 −0.1 到 −0.2）。
(2) 视频层面：物体版状态是目前最好的“预测状态 → 成片”配置：物体版 + 2 token 阈值 + 搬运（空洞放开）+ splat 适配器，obj ADE 4.01（ctrl 4.32，真值状态 3.62），PSNR 21.41（ctrl 23.34，真值状态 22.27）。到真值状态的轨迹差距 0.39 要靠状态更准；到 ctrl 的画质差距主要是整块搬运在小物体场景里的撕裂 + 状态误差。
(3) 仍用了真值分组（第 16 帧的实例分割）；学出分组（M11-6）未做。
**待用户定的方向**：加数据（另外 3 个机位，需缓存特征，存储近配额）／ 换目标（单一真值轨迹的 ADE 下限可能高）／ 在搬运条件下训练 Render（块状、空洞、小物体撕裂）。

## 2026-12-06：动机表的读法、选层实验、肉眼检查（用户要求）

**动机表（第 1 节那张 Physics-IQ cos 表）的更正**：0.56 不是“标签器自身的一致性”，而是“用真值运动驱动旧注入模块生成的视频里量出来的运动”对标签的 cos（来源：`mt3-motion-inference-20261124/docs/mt3 架构与瓶颈分析.md`）；它混了标签噪声、旧模块没照做、生成随机性，不是严格上限。
绝对值低的原因：PIQ 的“真值”是真实视频上的 DIS 光流标签（32 px 一格），逐格 cos 的平均被慢速格子拉低；同一套测量在有仿真真值的 NVIDIA 上真实视频是 0.87。0.47 对 0.44 没有误差条，只能说相当；第一步未来探针 0.42 = 原样往后搬 0.42。
更干净的证据是 E0 的精确真值表（test ade68_c，v3）：cv 11.87、不动 3.44、rgb 2.99、vae 2.65、H3 block 9 / 19 / 29 / 39 = 2.39 / 2.21 / 2.19 / 2.13、三层混合 2.14、vjepa 2.15（三种子 2.12 ± 0.02）、oracle 1.95。
**用户的要求（2026-12-06）**：评测不只看官方分数，更重要的是肉眼看是否真的改善（已记入记忆）。之后每个改变结论的结果都要出对比截图并自己看。

**选层实验（用户提议：自适应选层 + 多层合在一起看误差）**
已有事实：Extract 本来就有可学的层权重（全局 softmax）。19 / 29 / 39 三层学到的权重是 0.29 / 0.33 / 0.38（各次运行几乎一样，接近均匀、略偏深层）；三层混合 2.142，只用 block 39 是 2.133。
新增：`model.Extractor(mix='token')`——每个 token、每个上下文帧自己选层权重，w = softmax(alpha + gate(各层投影拼接))，gate 零初始化（起点等于全局混合）；`train_dyn.py / train_obj.py --mix token`，结果里 `mix_w` 记录权重在“之后会动的物体 / 静止物体 / 背景”token 上的均值和跨 token 的标准差。`sample.py` 能读带 mix 的检查点（层必须是 19,29,39）。`slurm/lpd_mix.sbatch`（先做单元检查）。
**已提交（07:35）**：1343282 `id-h3ctx-l4-v3-s0`（9,19,29,39 四层，全局权重）；1343283 `id-h3ctx-l4tok-v3-s0`（四层，逐 token 选）；1343284 `id-h3ctx-l3tok-v3-s0`（三层，逐 token 选）；1343285 `id-obj-h3ctx-hist-lr1-l4tok`、1343286 `id-obj-h3ctx-hist-lr1-l3tok`（目前最好的物体版配置 1.968 上加逐 token 选层）。
**事先的预期**：token 版三个都落在 2.08–2.20（基线 2.142，单种子波动约 ±0.05–0.1），物体版两个 1.92–2.03（基线 1.968）。理由：换来源（含 V-JEPA、精确运动学 1.95）都停在 2.0–2.2，瓶颈不在“读哪层”。判据：比基线低 0.1 以上才算有效。
若逐 token 权重的跨 token 标准差 < 0.02，说明模型没有用上自适应（各处选的一样）；若会动的物体和背景上的权重明显不同，即使误差不降也是一条有用的观察。

**肉眼检查 M11 的成片（2026-12-06 07:38，`runs/lpd-s1/_montage5/cell{0..7}.png`；每张 6 行 = 真实 / ctrl / token 版预测 / 物体版 / 物体版 + 阈值 / 真值状态，6 列 = 第 16 / 30 / 50 / 70 / 90 / 106 帧）**

| 片段 | ctrl（无状态） | token 版预测 | 物体版 / + 阈值 | 真值状态 |
| --- | --- | --- | --- | --- |
| billiards | 干净；球几乎不动（错） | 球拖影、碎块 | 干净；玻璃球离场（对），黑球停在半路（错）；无阈值时右上有一块红墙被搬走，阈值去掉了它 | 干净，黑球走到顶部（对） |
| bowling | 干净；木块倒下（大致对） | 满地碎块 | 干净；木块没倒、黑圆柱变形（无阈值），右侧多出残留的球 | 木块倒下、圆锥滚走，基本对，略有残影 |
| dominoes（大球滚向镜头） | 干净；球变大（对） | 球周围全是方块 | 球只平移不变大，上方一大片灰白涂抹 | 球只平移不变大，外圈一圈灰白残影 |
| objects_falling | 干净；沙发翻起飞到上方（错） | 碎块 | 阈值版几乎静止且干净，最接近真实；无阈值版右上有碎块 | 沙发左侧多出一块残片 |
| obstruction（很多柱子 + 小球） | 干净；柱子完整 | 柱子被撕成方块 | 柱子被撕成方块，蓝柱缺角 | **同样撕裂**，蓝色碎块落到地上 |
| rolling_ramp_objects（上百个小物体） | 干净；物体逐渐滚走 | 大片方块 | 成片的绿色方块被搬到木地板上 | **同样**：绿色方块在木地板上 |
| rolling_ramp_obstruct | 干净；柱子完整，物体滚走 | 碎块 | 柱间满是方块碎片 | **同样**有方块碎片 |
| towers（塔倒塌） | 干净；塔不倒（错） | 碎块 | 塔部分散开，漂浮的方块 | 倒塌画成一堆方块，大致有形 |

**肉眼结论**：(1) 物体版比 token 版干净，8 段都看得出来——这条改善是真的。(2) 阈值去掉了零星的误搬（billiards 的红墙块、objects_falling 的碎块），看得出来但幅度小。
(3) **和无状态的 ctrl 比，成片并没有“看起来更好”**：8 段里 1 段更好（objects_falling），2 段各有得失（billiards、bowling：干净，但运动不对或没动），5 段明显更差（方块、撕裂、残影）。其中 4 段连真值状态也一样坏。
所以“物体轨迹误差比 ctrl 低 0.31”在画面上不成立为“更好”：指标只看运动场，看不到撕裂。ctrl 的问题相反：画面干净但物理常常是错的（球不动、塔不倒、沙发飞起）。
(4) 坏的原因是 Render 的搬运方式本身（32 px 整块平移），不是状态不准：小物体会带着整块背景走（绿色方块）、平移表达不了变大 / 旋转 / 倒塌、离开处留残影。**这修正了 M10 的结论**：“Render 忠实跟随状态”只在运动场指标上成立；肉眼看，Render 现在也是瓶颈，而且是先要解决的那个——状态再准，画出来也是真值状态那一行的样子。

**M12 结果：选层（2026-12-06 08:28，test ade68_c；不动 3.444）**

| 运行 | 层 | 选层方式 | test | moving / triggered | 静止物体误动 |
| --- | --- | --- | --- | --- | --- |
| id-h3ctx-l39-v3-s0（已有） | 39 | – | 2.133 | 2.136 / 1.500 | 0.949 |
| id-h3ctx-v3-s0（基线，已有） | 19,29,39 | 全局权重 0.29 / 0.33 / 0.38 | 2.142 | 2.134 / 1.578 | 0.844 |
| id-h3ctx-l4-v3-s0 | 9,19,29,39 | 全局权重 0.21 / 0.22 / 0.28 / 0.30 | 2.104 | 2.094 / 1.449 | 0.868 |
| id-h3ctx-l4tok-v3-s0 | 9,19,29,39 | 逐 token | 2.113 | 2.098 / 1.512 | 0.899 |
| id-h3ctx-l3tok-v3-s0 | 19,29,39 | 逐 token | 2.144 | 2.101 / 1.656 | 0.882 |
| id-obj-h3ctx-hist-lr1（基线，已有） | 19,29,39 | 全局权重 | 1.968 | 1.960 / 1.380 | 0.681 |
| id-obj-h3ctx-hist-lr1-l4tok | 9,19,29,39 | 逐 token | 2.007 | 1.966 / 1.465 | 0.774 |
| id-obj-h3ctx-hist-lr1-l3tok | 19,29,39 | 逐 token | 2.003 | 2.016 / 1.344 | 0.751 |

**对照预期**：符合。token 版三个 2.10–2.14（预期 2.08–2.20，基线 2.142），物体版两个 2.00–2.01（预期 1.92–2.03，基线 1.968）；没有一个比基线低 0.1 → 选层方式和多并一层都不改变状态精度。
**模型确实用上了自适应选层**（跨 token 的权重标准差 0.12–0.32，远大于 0.02），而且选得有规律（四层逐 token，最后一个上下文帧）：物体所在的 token 上 block 39 占 0.60、block 9 只占 0.06；背景上四层接近均匀（0.30 / 0.26 / 0.23 / 0.21）。
物体版也一样（block 39：物体 0.50，背景 0.29）。时间上：第 1 个上下文帧偏浅层（block 9 占 0.43–0.63），后面的帧偏深层。但“之后会动的物体”和“静止物体”选的层没有差别（block 39：0.605 对 0.601）——选层区分的是“物体 / 背景”，不是“会不会动”。（静止物体的 token 只有 112 个，这一格噪声大。）
结论：深层特征对物体更有用这点被模型自己学出来了，和单层结果（越深越好）一致；但误差不降，瓶颈不在读哪层，仍是 M11 的泛化问题。状态没有变准，所以没有再出成片（同样的状态误差不会给出不同的画面）。

## M13：状态精度怎么提升（2026-12-06 18:00 起）

**用户的问题**：换来源、换组织方式、选层都停在 2 附近，精度该怎么提升。

**现有结果里已有的线索（不用新作业）**
- 记住了训练集，没学会规律：最好配置（物体 + 观测运动）训练集 0.48，测试 1.97；小模型训练误差相同、测试更差。
- 不是只在后段才坏：同一配置第 20 / 68 / 88 帧的终点误差 1.60 / 3.03 / 3.21 token，不动是 4.31 / 7.44 / 7.70，即 37% / 41% / 42%。缩短预测时长本身解决不了。
- “谁会动、动多快”大体对（第 68 帧速度比中位数 0.98，98% 该动的都动了），错在方向和落点（方向余弦 0.84）。
- 按场景：obstruction 2.88、两个 ramp 2.61 / 2.97 最差，dominoes 0.92 最好——差的都是结果取决于接触几何和三维位置的场景。
- 数据量曲线仍在降（每翻倍 −0.10 / −0.16），是唯一有直接证据的杠杆；给精确二维运动学（oracle）也只有 1.95，说明缺的是二维运动学以外的量（三维位置、形状和接触、质量）。

**候选杠杆（按证据强弱）**：(1) 更多事件：先用磁盘上另外 3 个相机（不用下载），再考虑 HF 上其他 shard（要用户同意）。(2) 状态改成三维：p、u 用相机坐标系三维量（磁盘上有精确质心、速度、深度、相机），重力作为内置加速度，Evolve 只学接触带来的残差，再投影回二维给 Render；同一事件的 4 个相机在三维里是同一条轨迹。(3) 闭环（M7）不提高开环精度，另算。

**M13-1 多相机检查（不占存储、不下载）**：`lpd/gt_tracks.py --allcam` → `data/nvsynth/mt3sub/lpd/gt_allcam.npz`（每个片段 × 每个相机一行，只有标签；片段自己的相机那一行直接取自 gt.npz）。`train_obj.py --gt gt_allcam.npz --extra-cams K`：训练集 = 训练片段的自己相机 + K 个其他相机；验证和测试只用自己相机，和以前完全相同的 73 段。只能配 `--source oracle`（其他相机没有缓存特征）。
作业：1353261 标签；1353262 c1（K=0，新代码路径的对照）、1353263 c2（K=1）、1353264 c4（K=3）、1353265 c4-s8k（K=3，8000 步）→ `runs/lpd-obj/id-obj-oracle-hist-c*`。基线 id-obj-oracle-hist 1.968。
**事先的预期**：测试集“不动”必须仍是 3.444（n = 2147），否则测试集变了、结果作废。c1 1.87–2.07（单种子波动 0.1 左右）；c2 1.85–2.00；c4 1.75–1.95；8000 步与 c4 相差 < 0.1。判据：c4 ≤ 1.80 且 c1 > c2 > c4 → 多视角有用，值得给其他相机缓存 H3 特征（约 83 GB、9 个文件，不用下载）；c4 与 c1 相差 < 0.1 → 同一事件多看几个视角代替不了新事件，要新的仿真。意外：c4 < 1.6 或 > 2.1。

**用户决定（2026-12-06 18:11）**：“我觉得去做吧 增加到4个shard”，并提醒“我不是也想让你用WISA的一些数据吗”。于是三件事并行：(a) NVIDIA 加 3 个 shard，(b) 状态改三维，(c) WISA 并进训练。

**M13-2 三维状态（`model_obj.py` geom '3d'，`train_obj.py --geom 3d`）**
- 坐标系：所有片段共用一个名义针孔相机（x = GW/2 + 21·X/d，y = GH/2 + 21·Y/d，d 是深度）。不需要内参：换成别的内参，能正确投影的三维点只是真实点的线性变换（深度不变），匀速仍是直线、恒定加速度仍恒定。监督只需要物体质心的真实深度（`gt_tracks.py --depth gt.npz` → `lpd/gt_depth.npz`，作业 1354020 / 1354021；中位数 5.3 m，5%–95% 为 0.33–10.7 m；自己相机的重算投影与 gt.npz 相差 0）。
- 状态 p = (X, Y, d) 米、u 米/帧。第 16 帧深度由节点特征预测（有真值处监督 log 深度），X、Y 由观测到的二维质心和深度反投影。物体间作用用三维相对位置和速度（近邻按三维距离取）。加速度 = 学到的残差 + 门控 × 每个片段一个的重力向量（从场景记忆读出，初值为沿画面向下的 g，门初值接近关）。输出投影回二维，指标不变。没有深度的片段（WISA）只通过投影训练。
- 自测 `python lpd/model_obj.py`（作业第一阶段）：投影与反投影互逆；沿光轴靠近时画面绕中心放大的解析式；新头有梯度；给定深度被采用；二维模型初始静止。
- 作业（`slurm/lpd_obj2.sbatch`，最好配置 h3ctx + hist + lr 1e-4，基线 1.968）：1354084 `id-obj3-h3ctx-hist`（完整）、1354085 `-nodep`（不监督深度：只测参数化）、1354086 `-z0gt`（第 16 帧给真深度：深度估计误差的代价）、1354087 `-nograv`（去掉重力向量）、1354088 `id-obj3-oracle-hist`（只有运动学输入，基线 1.968）。
- **事先的预期**：没有先例，把握不大。完整版 1.85–2.05；≤ 1.87 才算有效，而且增益应集中在 obstruction 和两个 ramp（依赖三维位置的场景）。z0gt ≤ 完整版；nodep ≥ 完整版；nograv 与完整版相差 < 0.1（重力向量是否有用看 objects_falling、towers）。第 16 帧深度的中位相对误差估计 10%–25%。意外：任何一组 > 2.2（比二维差得多 → 先查实现），或 < 1.7。

**M13-3 WISA 并进训练（M8-2 / M8-5）**
- 做法（`train_obj.py --wisa eval|train [--no-nv]`）：WISA 没有物体分组，所以**每个 token 是一个节点**：节点 i = 第 16 帧 token i 里的物质，目标是它的稠密轨迹伪标签（`data/wisa/lpd/tracks.npz`，链式光流，是测量不是真值），观测运动是它在上下文里的轨迹；只取第 17 帧和整个上下文都有效的 token。没有深度。157 段按 stem 的 md5 分：桶 0–1 测试、桶 2 验证、其余训练。NVIDIA 的 73 段测试集不变。
- 作业：1354089 `id-obj-h3ctx-hist-wisaeval`（只用 NVIDIA 训练，在 WISA 上打分 = 零样本；同时是 1.968 的复现）、1354090 `-wisatrain`（混合）、1354091 `-wisaonly`（只用 WISA 训练）、1354092 `id-obj3-h3ctx-hist-wisatrain`（三维 + 混合）。
- **事先的预期**：wisaeval 在 NVIDIA 测试集上 1.87–2.07（复现）；在 WISA 测试集上接近或差于“不动”（节点从“物体”变成“token”，域也变了）。混合训练：NVIDIA 测试误差与 1.968 相差 < 0.1（不伤害），WISA 测试误差低于“不动”（比值 0.8–0.95）并且不差于 wisaonly。WISA 测试集只有约 30 段，分辨不出 0.1 以内的差别。显存估计 116 GB（上限 143）：若溢出把 bs 降到 24 重交。

### M13 第一批结果（2026-12-06 18:56；test ade68_c，73 段，不动 3.444；单种子，波动约 0.1）

**M13-1 多相机（只有运动学输入，不看图）——按预期，判据满足**
| 训练集 | test | moving / triggered | 训练集误差 |
|---|---|---|---|
| 1 个相机（新代码路径的对照；旧基线 1.968） | 2.008 | 1.978 / 1.345 | 0.68 |
| 2 个相机 | 1.891 | 1.855 / 1.347 | 1.28 |
| 4 个相机 | **1.795** | 1.835 / 1.165 | 1.20 |
测试集“不动”仍是 3.444（n = 2147）→ 测试集没变。单调下降，4 个相机 ≤ 1.80（预期 1.75–1.95）；训练误差从 0.68 升到 1.2（记忆变少）。→ 同一事件多看几个视角有用。8000 步那组（1353265）结果见后。标签核对：自己相机重算与 gt.npz 完全一致（位置差 0，tok 0 处不同）。

**M13-2 三维状态——没有提升（落在事先写的“无效”一支）**
| 组 | test | 第 16 帧深度的中位相对误差 | 学到的重力（g 的倍数，右 / 下 / 深） | 训练集误差 |
|---|---|---|---|---|
| 二维基线（复现：wisaeval） | 1.968（1.963） | — | — | 0.48（0.51） |
| 三维完整 | 2.073 | 6% | −0.86 / 0.97 / −0.31 | 0.67 |
| 三维，不监督深度 | 1.962 | 深度无意义（比值 0.12） | −0.02 / 0.98 / 0.02 | 0.57 |
| 三维，第 16 帧给真深度 | 2.037 | 0 | −0.11 / 1.05 / 0.00 | 0.63 |
| 三维，去掉重力向量 | 2.070 | 6% | — | 0.66 |
| 只有运动学输入：二维 / 三维 | 1.968 / 1.987 | — / 7% | | 0.85 / 1.42 |
- 预期完整版 1.85–2.05、≤ 1.87 才算有效；实际 2.07，略高于区间上沿。深度读得比预期准（6%，预期 10%–25%），给真深度也只有 2.04 → **缺的不是深度**。按场景也没有预期的集中增益：obstruction 2.12 → 2.36，两个 ramp 2.35 / 3.25 → 2.24 / 3.21，dominoes 反而 0.65 → 1.22（静止物体被预测移动 0.68 → 0.89）。重力向量没有可见作用（2.073 对 2.070）。
- 不监督深度时，三维参数化等价于二维（1.962）。
- 结论：在 521 段训练片段上，三维状态没有让规律更容易学；我之前“状态改三维”的建议在这个数据量上没有得到支持。数据量上来以后再用同一组对照复查一次（见下）。

**M13-3 WISA（每个 token 一个节点；WISA 测试 23 段，“不动”0.579，匀速 0.594——WISA 的运动幅度远小于 NVIDIA）**
| 训练集 | NVIDIA test | WISA test | WISA：方向余弦 / 该动的动了的比例（第 68 帧） |
|---|---|---|---|
| 只 NVIDIA（零样本） | 1.963 | 1.037 | 0.27 / 0.98（速度比 2.9：动得太多） |
| NVIDIA + WISA | 1.973 | **0.507** | 0.25 / 0.72 |
| 只 WISA（119 段） | 3.233 | 0.506 | 0.51 / 0.63 |
| 三维 + 混合 | 2.095 | 0.555 | 0.51 / 0.86 |
- 全部符合预期：零样本比“不动”差得多；混合训练不伤 NVIDIA（1.973 对 1.968），WISA 误差是“不动”的 0.88 倍，与只用 WISA 训练相同。
- 但 WISA 上的提升很小，方向余弦只有 0.25–0.5：模型主要学到“动多少”，没学到“往哪动”。119 段训练片段、23 段测试，分辨不出 0.1 以内的差别。
- 显存峰值 102.5 GB（估计 116）。

**新数据（NVIDIA shard 6 / 7 / 8，分支代理完成，2026-12-06 18:56 前全部作业 COMPLETED）**：`data/nvsynth/nvx/`，2,700 个 run（每个 shard 每个场景 100 个，全部保留；in_mt3：shard 6 829、shard 7 833、shard 8 0），4 个相机的原始视频、物理数据、仿真真值标签（`simgt_allcam/`）、manifest、片段 `clips/`（每个 run 一个相机）。相机选择规则与 mt3sub 不同：按仿真真值标签里运动 token 最多的相机（mt3sub 用 DIS 光流；同一规则在 mt3sub 上只有 371 / 677 选中同一个相机）。标签质量与 mt3sub 相当（相机重拟合保留 0.885 对 0.888，每个运动 token 的未知比例 0.194 对 0.191）；所选相机焦距 < 0.8× JSON 的有 44 个（其中 23 个是 rolling_ramp_objects，未查原因）。存储：raw_rgb +44 GB / +10,800 文件，nvx 3.5 GB / 5,527 文件；分割分片 80 GB 在 `/scratch/user/zzh021015_tamu.edu/nvseg/`（用户空间 835 GB / 1 TB，保留）。脚本：`slurm/lpd_nvx_{dl,meta,simgt,clips}.sbatch`、`probe_prep/scripts/nvx_clips.py`。
- 1356433 `slurm/lpd_nvx_cache.sbatch`：gt.npz（2,700 段、123,138 个物体）、深度、全相机标签、H3 特征（19 / 29 / 39 层，约 219 GB）。`gt_tracks.py` / `cache_feats.py` 用环境变量 `LPD_SUB`、`LPD_META`、`LPD_LIST` 指向另一个数据集。
- 训练：`train_obj.py --extra <nvx/lpd>`（额外数据集全部进训练集，验证 / 测试不变）；`--feat-dev host`（特征留在内存，按批送显卡；4 个 shard 的特征约 290 GB，放不进 143 GB 显卡）。

**M13-7 四个 shard，只看运动学（2026-12-06 18:57 提交）**：1356592 `id-obj-oracle-hist-x4`（4 个 shard、每段 1 个相机，训练 3,221 段，8000 步）、1356593 `-x4c4`（4 个 shard × 4 个相机，约 12,900 个视角，8000 步）、1356594 `-x4c4-s16k`（同上 16000 步）、1356620 `id-obj3-oracle-hist-x4c4`（三维，同样的数据：数据量上来后复查三维）。测试集仍是原来的 73 段。
**事先的预期**：新事件应比新视角更有用。x4 1.60–1.80；x4c4 1.45–1.70；16000 步与 8000 步相差 < 0.1；三维与二维 x4c4 相差 < 0.1。意外：x4 > 1.9（新事件没用 → 先查两批数据的分布差异，例如新 shard 的相机选择规则不同），或 x4c4 < 1.3。

**意外并已查明（2026-12-06 19:40）**：1356620 `id-obj3-oracle-hist-x4c4` 报 test 2.260、训练集 2.276，远差于预期（与二维相差 < 0.1）。原因：lr 3e-4 下训练发散，第 2751 步损失变成 NaN（此前 sta 损失已升到 2.5），保存的是第 2600 步的检查点 → **这个数无效，不能当作三维对二维的比较**。同一学习率下单相机的三维运动学组（1354088）也有不稳的迹象（第 2000 步验证 2.55 后恢复）；用 lr 1e-4 的 5 组 H3 三维运行都没有 NaN，那批比较仍然成立。M11 里二维 + hist 在 lr 3e-4 也发散过一次。已用 lr 1e-4 重交：1358619 `id-obj3-oracle-hist-x4c4-lr1`。同时二维 x4c4 的验证误差在第 5600 步已到 1.57（521 段时最好约 1.89）。

### M13-7 结果：4 个 shard，只看运动学（2026-12-06 20:08；test ade68_c，不动 3.444）
| 训练数据 | 训练视角数 | test | moving / triggered | 训练集误差 | 最佳步 |
|---|---|---|---|---|---|
| 1 shard × 1 相机 | 521 | 2.008 | 1.978 / 1.345 | 0.68 | 3000 |
| 1 shard × 4 相机 | 2,084 | 1.795（8000 步 1.851） | 1.835 / 1.165 | 1.20 | 3400 |
| 4 shard × 1 相机 | 3,221 | 1.684 | 1.661 / 1.196 | 1.21 | 4400 |
| 4 shard × 4 相机 | 12,881 | **1.604** | 1.588 / 1.142 | 1.28 | 8000（最后一步，还在降） |
全部落在预期区间（x4 1.60–1.80，x4c4 1.45–1.70）。按场景（billiards / bowling / dominoes / objects_falling / obstruction / ramp_objects / ramp_obstruct / towers / wrecking_ball）：1 shard 1 相机 1.65 / 1.59 / 0.44 / 1.91 / 2.05 / 2.22 / 3.65 / 1.70 / 2.23 → 4 shard 4 相机 1.10 / 1.25 / 0.36 / 1.58 / 1.74 / 2.08 / 2.93 / 1.28 / 1.59。静止物体误动 0.57 → 0.22。第一次明显低于 2 的平台。16000 步（1356594）和三维 lr 1e-4 重跑（1358619）在跑。
新 shard 的相机选择规则与测试集不同（仿真标签对 DIS），没有妨碍增益。

**新 shard 的 H3 特征缓存完成**（1356433，74 分钟）：`data/nvsynth/nvx/lpd/feat_h3ctx_l{19,29,39}.npy` 各 (2700, 5, 252, 5376) float32，统计量与 mt3sub 一致（rms 384.9 / 483.9 / 1374.7 对 384.1 / 484.0 / 1380.4）。
**内存特征路径**（`--feat-dev host`）：第一版用 memmap 分块拷贝，加载 47 MB/s、每步 2 秒；改成顺序 readinto + 锁页缓冲 + 提前一步预取后，加载约 0.9 GB/s、每步约 0.7 秒，200 步检查结果与改前一致（2.380 对 2.375）。
**M13-8 已提交（H3 特征，4 个 shard，8000 步，--mem=350G，NOSMOKE=1）**：`id-obj-h3ctx-hist-x4`、`id-obj-h3ctx-hist-x4-wisa`、`id-obj3-h3ctx-hist-x4`（作业号见 logs/lpd_jobs.txt）。
**事先的预期**：521 段时 H3 与运动学输入相同（1.968 对 1.968–2.008），所以 x4 预期 1.60–1.80；加 WISA 后 NVIDIA 误差与之相差 < 0.1、WISA 误差约 0.50；三维与二维相差 < 0.1。意外：x4 > 1.9 或 < 1.45；三维发散。

### M13-8 结果：H3 特征，4 个 shard（2026-12-06 21:51；test ade68_c，不动 3.444；每组 1 个种子，噪声约 0.1）
| 状态模型 | 训练片段 | NVIDIA test | 训练集误差 | 最佳步 | 备注 |
|---|---|---|---|---|---|
| H3 + 观测运动，1 shard（原最好） | 521 | 1.968 | 0.48 | 3000 | `id-obj-h3ctx-hist-lr1` |
| H3 + 观测运动，4 shard | 3,221 | **1.762** | 1.01 | 4000 | `id-obj-h3ctx-hist-x4`，之后验证误差回升（8000 步时训练损失还在降） |
| 同上 + WISA 119 段 | 3,340 | 1.771 | 0.92 | 5000 | WISA test **0.515**（不动 0.579，匀速 0.594）|
| 同上，三维状态 | 3,221 | 1.799 | 1.10 | 6200 | 深度中位误差 6%；重力向量 −1.31 / 0.50 / −0.33 g |
| 只看运动学，4 shard × 4 相机，8000 步 | 12,881 | 1.604 | 1.28 | 8000 | M13-7 |
| 同上，16000 步 | 12,881 | 1.633 | 1.33 | 8400 | 步数加倍没有用 |
- 四组在预期内（H3 x4 预期 1.60–1.80；加 WISA 相差 < 0.1、WISA ≈ 0.50；三维与二维相差 < 0.1；16000 步与 8000 步相差 < 0.1）。
- 按场景（billiards / bowling / dominoes / objects_falling / obstruction / ramp_objects / ramp_obstruct / towers / wrecking_ball），H3 1 shard → 4 shard：1.68 / 1.27 / 0.65 / 1.78 / 2.12 / 2.35 / 3.25 / 1.59 / 2.26 → 1.29 / 1.20 / 0.57 / 1.81 / 1.84 / 2.17 / 3.14 / 1.41 / 1.86。billiards、obstruction、wrecking_ball 降得最多；objects_falling 和两个 ramp 基本没动。
- **H3 输入（1.762）还是比“只看运动学 + 4 个相机”（1.604）差**，同样是 4 个 shard、1 个相机时两者接近（1.762 对 1.684）。差距来自视角数：H3 特征只缓存了每段自己的相机（其余相机的特征约 1 TB，没有缓存）。H3 模型仍在记忆（训练 1.01 / 测试 1.76，最佳步 4000），运动学 × 4 相机的模型基本不记忆（1.28 / 1.60）。
- 三维在 4 个 shard 上仍然没有增益（1.799 对 1.762，在噪声内），与 521 段时的结论一致。

**意外（2026-12-06 21:51，第二次）：三维 + 4 相机重跑仍然发散，结果无效。** 1358619 `id-obj3-oracle-hist-x4c4-lr1`（lr 1e-4）报 2.043 / 训练集 1.925，预期是与二维 1.604 相差 < 0.1。日志：到第 2200 步正常（val 1.95–2.06），第 2400 步（预测时长刚升到 64 帧）mov / sta 损失同时跳到 170 / 191、val 1433，之后反复，5000 步起停在 600 以上；没有 NaN，梯度已按范数 1.0 裁剪。保存的是第 3200 步（val 1.990）。**这个数不能用来比较三维和二维。**
- 排查 1（数据，CPU 作业 1364531 `lpd/diag_depth.py`）：其他相机的深度分布与自己相机几乎一样——第 16 帧深度 < 0.5 m 的物体占 8.0% 对 8.0–8.4%，中位 5.2 m 对 4.3–4.7 m；未来 90 帧内走到相机平面后面（深度 ≤ 0.05 m）的占 2.2–2.4% 对 0.7%（mt3sub）/ 1.7%（nvx）。**“其他相机有更多贴近相机的物体”这个解释不成立**。顺带发现：两批数据都有约 8% 的物体深度 < 0.5 m（p1 = 0.2 m），在名义针孔模型里它们每米对应 40–420 个 token（中位 4–5），这是三维展开对数值最敏感的地方。
- 排查 2（日志）：只看运动学输入时，深度读不准——d0 损失 0.5–0.9，H3 输入是 0.25–0.36；单相机的 `id-obj3-oracle-hist` 在第 2000 步也出现过一次 val 2.55 的尖峰后恢复。即：运动学输入的三维本来就在稳定边缘，4 个相机把它推过去了。H3 输入的三维（包括 4 shard）没有这个问题。
- 对照（已提交，1364550 `id-obj3-oracle-hist-x4c4-z0gt`）：同一配置但第 16 帧给真深度。稳定且 ≤ 1.7 → 原因是深度猜不准；仍然发散 → 是三维展开 / 投影本身（小深度处 1/d）。
- 无论对照结果如何，带 H3 输入的三次三维对比（2.073 对 1.968、2.095 对 1.973、1.799 对 1.762）都没有增益，三维分支先搁置。

**M13-9 成片（2026-12-06 21:51 提交）**：1364532 `tr2-com-s70-splatctrl-objx4-t20`（状态来自 `id-obj-h3ctx-hist-x4`）、1364533 `-objx4w-t20`（状态来自加 WISA 的模型），配置与之前的 `tr2-com-s70-splatctrl-objhist-t20`（状态 1.968，成片物体 ADE 4.09）完全相同，只换状态模型。检查点自带输入归一化参数（`feat`，已确认存在），sample.py 用它。
**事先的预期**：状态误差 1.968 → 1.762（−10%），成片物体 ADE 4.09 → 3.7–4.0，PSNR 不变（±0.3）；画面上 billiards、wrecking_ball 的物体位置更接近真值，ramp 类没有变化。意外：物体 ADE 不降或上升（> 4.1）→ 先查归一化路径（新加的 `feat`）。
**注意**：集群对不申请 GPU 的作业给出警告“Jobs without a GPU request will soon be rejected”（lpd_gtall / lpd_montage / --wrap 的 CPU 作业目前仍可提交）。

### M13-9 结果：4 个 shard 的状态模型出成片（2026-12-06 23:09；73 段，单种子；Render 仍是 32 px 整块搬运 + splat-ctrl）
| 成片 | 状态误差 | 物体位置误差（越低越好） | PSNR | token EPE4 |
|---|---|---|---|---|
| 不带状态（ctrl） | — | 4.32 | 23.32 | 0.476 |
| 原状态模型 | 1.97 | 4.09 | 21.33 | 0.391 |
| 4 个 shard | 1.76 | **3.93** | 21.52 | 0.378 |
| 4 个 shard + WISA | 1.77 | 3.99 | 21.42 | 0.384 |
| 真值状态 | 0 | 3.62 | 22.27 | 0.381 |
| 真实视频（测量下限） | | 3.64 | | 0.336 |
- 符合预期（3.7–4.0，PSNR ±0.3）。按场景的物体位置误差（ctrl / 原状态 / 4 shard / 真值状态）：billiards 3.09 / 2.61 / 2.16 / 1.43；dominoes 1.33 / 1.07 / 0.79 / 0.62；wrecking_ball 4.62 / 3.82 / 3.65 / 3.41；ramp_obstruct 9.32 / 9.14 / 8.88 / 8.54；bowling、objects_falling、obstruction、ramp_objects、towers 基本不变。
- **肉眼（`runs/lpd-s1/_montage6/cell{0..7}.png`，行 = 真实 / ctrl / 原状态 / 4 shard / 4 shard + WISA / 真值状态；看了 cell0 billiards、cell4 obstruction、cell7 towers）**：billiards 里黑球的路线明显更接近真实（原状态停在画面中部，新状态一路滚到上边，和真实一致）——这条改善是真的。但 obstruction 和 towers 里所有带搬运的行（包括真值状态那一行）都是一样的方块、撕裂、漂浮碎块，新旧状态模型看不出差别；billiards 左上角也都有被整块搬走的墙块。结论和早上一致：**状态变准在画面上只在简单场景看得出来，其余被 32 px 整块搬运盖住了。**

### M13-10 结论：三维 + 4 个相机为什么发散（2026-12-06 23:09）
对照 1364550 `id-obj3-oracle-hist-x4c4-z0gt`（给真深度）：没有再爆到几百，但第 3200–4000 步（预测时长 68 帧）验证误差仍从 1.95 冲到 5.83、静止物体损失 0.28 → 1.6，之后慢慢回落到 2.24；最佳检查点 1.889（训练集 1.69）。所以：深度猜不准把不稳定放大了（给真深度后爆炸幅度从 600+ 降到 6），但不是唯一原因，三维展开在多相机数据上本身就不稳。无论哪种，三维 + 4 相机都没有接近二维的 1.604。**三维分支搁置**；以后要用（例如给 Render 提供缩放）需先解决长时展开的稳定性。

## M14：Render 改成按物体轮廓的逐像素搬运（用户 2026-12-06 23:00：“把整块搬运换成按物体轮廓的逐像素搬运”）
**做法**（`lpd/mask16.py`、`lpd/transport.py` 的 `Layers` / `warp_pix` / `Transport.pix`、`sample.py --tr-warp block|pix|pixs`，环境变量 `LPD_TR_WARP`）：
- 每个物体在第 16 帧的像素轮廓来自仿真的实例分割（shard 5 的分割包还在旧会话临时目录 `.../3dcba0ea-.../scratchpad/segdl`，27 GB）。`slurm/lpd_mask16.sbatch`（CPU，1 分钟）→ `data/nvsynth/mt3sub/lpd/mask16.npz`（677 段，一个文件）。
- 颜色 → 物体：会动的行用已有的轨迹匹配（`owner`）；其余颜色（静止物体、轨迹匹配漏掉的运动物体）用“颜色表可信则按编号，否则取投影质心最近的行”；大面积的面（地面、墙、坡道）只能挂到不动的行上。**必须给静止物体也配轮廓**，否则“有轮廓 = 将来会动”，等于把未来告诉了 Render。
- 覆盖率（677 段）：画面内的运动物体 60% 有轮廓（billiards 0.98、bowling 0.96、ramp_obstruct 0.79、towers / wrecking_ball / objects_falling 0.72、obstruction 0.59、ramp_objects 0.54、dominoes 0.40），静止物体 73%。位置规则在已知归属的颜色上只有 57% 找到同一个物体（ramp_objects 0.35，其余约 0.75）——位置匹配的那部分轮廓有相当比例挂错了相邻物体。**没有轮廓的物体在新 Render 里不会被搬动**（整块搬运里每个物体至少搬一个 token）。
- 搬运：每个有轮廓的物体是一层（像素 + 1 px 边缘），按**物体**的位移整体平移（不再是 token 的位移），位移大的在上；空出来的轮廓用 Telea 修补（原来是模糊填充）。预测状态时用状态模型的逐物体位移（`body_src`），“预测位移 < 2 token 不动”的规则同样按物体执行。锚定方式不变（噪声水平 > 0.7 时钉在粗视频上，洞占比 ≥ 10% 的 token 一开始就放开）。
- `pixs`：在 pix 上再按真深度比 depth(16) / depth(t) 绕质心缩放——只用于真值状态，看“状态带深度”对画面值多少。
- 仍然表达不了：旋转、倒塌、阴影（阴影不在轮廓里，会留在原地）。
**已提交（2026-12-06 23:09）**：1368191 `tr3-pix-prev-com`、1368192 `tr3-pixs-prev-com`（只评粗视频）；1368193 `tr3-pix-com-s70-splatctrl`、1368194 `tr3-pixs-com-s70-splatctrl`（真值状态）；1368195 `tr3-pix-com-s70-splatctrl-objx4-t20`（4 shard 预测状态）。对照（整块）：粗视频 `tr-prev-com` PSNR 20.56 / 物体误差 3.37；真值状态 22.27 / 3.62；预测状态 21.52 / 3.93；ctrl 23.32 / 4.32。
**事先的预期**：粗视频 PSNR 明显高于整块（22–25，背景不再被搬走）；成片 PSNR 真值状态 ≥ 22.8、预测状态 ≥ 22.0（接近 ctrl 的 23.3）；物体位置误差比整块差一点（真值 3.6–3.9、预测 3.9–4.2），因为 40% 的运动物体没有轮廓、不会动。肉眼：obstruction / towers / ramp 不再有方块和撕裂。意外：PSNR 不升；或物体误差 > ctrl 的 4.32（轮廓覆盖太低，或 H3 放开后把物体画回原处）。

## M15：NVIDIA 以外的数据（用户 2026-12-06 23:00：“能不能去试试其他的数据 别老是做 NVIDIA 的数据 only”）
分支代理在做（不改 transport / sample / HANDOFF）：(A) WISA 从 157 段扩到约 1,500 段以上（同一套筛选、切片、轨迹、H3 特征流程，新集合单独目录，原 23 段测试集保留）；(B) Physics-IQ 做成只测不训的第三个域（take-1 198 段，按我们的 384×672 / 107 帧格式，第 16 帧 = 切换帧；take-1 对 take-2 给出物理噪声下限）；(C) NVIDIA 4 shard + 全部 WISA 混合训练、只 WISA 训练，在原 WISA 23 段、新 WISA 测试集、Physics-IQ 上分别报告。结果回来后由主会话写入这里。

### M14 第一批结果：粗视频（不经过 H3，真值状态；2026-12-06 23:48；73 段）
| 搬运方式 | PSNR | 物体位置误差 | token EPE4 / 方向 cos | 路程比（真实 0.86） |
|---|---|---|---|---|
| 整块 32 px（`tr-prev-com`） | 20.56 | 3.37 | 0.378 / 0.854 | 0.95 |
| 逐像素（`tr3-pix-prev-com`） | **22.74** | 3.64 | 0.369 / 0.877 | 0.61 |
| 逐像素 + 真深度缩放（`tr3-pixs-prev-com`） | 23.00 | 3.72 | 0.370 / 0.880 | 0.52 |
- 符合预期（PSNR 22–25；物体误差比整块差一点）。测试集上 2,307 个应当移动的物体里 1,610 个（70%）有轮廓被搬动，空洞只占画面 3.1%。物体误差 3.64 正好等于真实视频自己的测量值 3.64；整块的 3.37 比真实视频还低，说明这个指标偏向整块（一整块 32 px 在动，光流更容易量到）。路程比 0.61：没有轮廓的 30% 物体不动。
- 深度缩放只多 0.26 dB，物体误差略差 → “状态带深度”对画面的价值目前很小，不值得为它去修三维分支。
- **肉眼（`runs/lpd-s1/_montage7/cell{0,4,7}.png`，行 = 真实 / 整块 / 逐像素 / 逐像素 + 缩放）**：obstruction 里整块那一行是成片的方块和模糊，逐像素那一行场景完整、柱子没有被撕开、小球各自移到了大致正确的位置——改善非常明显。towers 里整块有黑洞和碎块，逐像素干净，但倒塌被画成“一根根立着的零件各自平移”（没有旋转，和真实的倒塌不像）。billiards 干净，但球离开后**阴影留在原地**（地上留着几个影子），玻璃球的折射残影也留着；滚出画面的球停在画面边缘（位移在出画后保持最后一个有效值）。
- 留下的三个问题按可见程度：阴影不跟着走；没有旋转；出画的物体卡在边缘。成片（H3 在 σ ≤ 0.7 补细节）的三组在跑，看 H3 能修掉多少。

## 状态误差为什么这么大（2026-12-07 00:04；用户：“这个误差也太大了吧……我们一起来找找原因”）
诊断脚本 `lpd/diag_err.py`（GPU，1 分钟；模型 `id-obj-h3ctx-hist-x4`，输出 `runs/lpd-obj/id-obj-h3ctx-hist-x4/diag_err.json`）和 `lpd/diag_vel.py`（CPU，只用真值轨迹）。单位 token = 32 px；“事件” = 真值离开“按上下文速度匀速走”的路线超过 1 token 的第一帧。
- **误差随时间**（测试，模型 / 不动 / 匀速）：未来第 2 帧 0.30 / 0.39 / 0.50；第 20 帧 1.34 / 2.77 / 6.46；第 68 帧 2.56 / 4.68 / 23.8。匀速外推从第 2 帧起就比“不动”差。
- **93% 的误差在事件之后**（测试 0.93，训练 0.94）。事件前模型 0.47（匀速 0.43）；事件后模型 2.14（训练集上 1.29；不动 4.08）。94% 的运动物体在 68 帧内有事件，事件帧的四分位是未来第 6 / 10 / 16 帧——**上下文正好结束在动作中间**，任务基本等于“预测碰撞的结果”，不是外推。模型知道什么时候出事（97.5% 的事件物体模型也离开了匀速路线，时间差中位 +2 帧），错在出事之后往哪走、走多远。
- **训练集上也拟合不了**：事件后 1.29，整体 1.0（按物体平均 1.62 对测试 1.93）。不是单纯的泛化问题。
- **不是少数坏样本**：按物体的误差中位 1.62、p75 2.58、p90 3.68；误差 < 1 token 的物体只有 27%；最差 25% 的物体占总误差 49%；相对误差（误差 / 实际走的路程）中位 0.37。
- **连最简单的也做不好**：68 帧内一直匀速的物体（125 个，6%）模型 0.96，匀速外推 0.28；其中 42% 被模型带离了匀速路线。模型没有守住惯性（初速度是网络从特征预测的，不是直接用观测速度）。
- **上下文速度对之后的速度**（真值，4 帧平均）：方向余弦中位 0.98，但速度比（之后 / 之前）中位 0.90、q10 0.27、q90 1.42，|Δv| 的中位是速度的 42%。按场景：billiards、obstruction、dominoes、wrecking_ball 基本匀速（|Δv| 中位 ≤ 0.02）；objects_falling 速度比 0.44、ramp_obstruct 0.60、ramp_objects 0.87（占全部运动物体的 63%）——这些场景在上下文结束时正在落地 / 撞障碍。
- **顺带发现（数据流程）**：片段是从 30 fps 源视频按“最近帧”抽成 24 fps 的，每 4 帧里有 1 步跨了 2 个源帧。真值的逐帧二阶差分呈周期 4 的锯齿（第 4k−1、4k 帧 0.22–0.65，其余 0.08–0.14）。标签与视频一致（同一批帧），4 帧间隔的量是精确的（正好 5 个源帧），所以不是误差的主因；但给 H3 的视频本身有这种顿挫，逐帧速度会跳 2 倍。
- **已有的旁证**：只看运动学（完全不读 H3）在同样数据上是 1.68，读 H3 特征是 1.76——H3 特征没有带来碰撞需要的信息（形状、大小、朝向、深度）；状态节点是没有大小的点。
**判断**：误差大的主因是“事件之后”的预测，而模型在这件事上连训练集都拟合不好；现在的模型更像“给定初始位置和速度的平均走法”。候选原因按可检验程度：(1) 状态里没有碰撞所需的几何（大小 / 形状 / 朝向 / 深度）；(2) 确定性回归在多解的碰撞结果上给出平均值；(3) 惯性没有被结构保证；(4) 数据量（每 4 倍数据约降 0.15–0.3，单靠数据到不了 1 以下）。
**关于冻结 H3（用户问：不冻结会不会好一点）**：对状态误差，H3 只是特征来源，换层、选层、换成不读 H3 的运动学输入，误差都不变，所以解冻不是这里的杠杆。对 Render，冻结确实是问题的一部分：冻结 H3 + 适配器时 H3 不听状态（位移 ×1.5 画面不变），才改成搬运；给 H3 加 LoRA 并带着状态条件训练是让它“听状态”的常规做法，也是 M7（状态进入去噪循环）要做的，值得做一组。

## M16：针对误差来源的四项改动（用户 2026-12-07 00:24：“我觉得这四点确实应该被重点关注”）
用户的四点：(1) 把 fps 问题解决掉；(2) 碰撞几何能不能隐式学会；(3) 怎么避免“这类场景的平均走法”；(4) 惯性怎么由结构保证。
**(1) fps**：两个分支代理在重建数据（主会话不改数据脚本）。NVIDIA：新目录 `data/nvsynth/mt3sub30`、`nvx30`，原生 30 fps、连续源帧（片段第 k 帧 = 源帧 13 + k，第 16 帧仍是源帧 29，与现在同一时刻；未来 90 帧 = 3.0 秒），同样的片段 / 相机 / 划分，重建片段、4 相机标签、gt、深度、轮廓、latent、H3 特征，并在新数据上重跑两个基线。WISA（25→24 fps，每 25 帧跳 1 帧）和 Physics-IQ（30→24）同样改成原生帧率连续帧，旧的 157 段 WISA 并入同一套。重采样数据上的结果一律标“初步”。
**在旧数据上先做模型实验的办法**：模型步长改成 4 帧（`--step 4`）。4 个片段帧正好是 5 个源帧，所有输入（上下文位移）、目标和评测帧（4 的倍数）都不受顿挫影响；步长 2 时相邻两步交替跨 2 / 3 个源帧。代价是碰撞的时间分辨率变粗，所以配了同步长的基线。
**(4) 惯性（`--inert`）**：初速度 = 观测到的速度（上下文最后 4 帧）+ 零初始化的修正；加速度乘一个门 sigmoid(gate(h))，门初始关闭（偏置 −2）。初始化时模型就是精确的匀速运动（自测断言）。注意匀速本身是很差的起点（全体平均误差 11.9，远差于不动的 3.44），所以它需要学会减速；这个改动针对的是“一直匀速的物体模型 0.96、匀速外推 0.28”。
**(2) 隐式几何**：`--rad`：每个物体一个等效半径 r = softplus(head(节点))（初值 0.5 token），端到端学、没有标签；物体间消息多看“间隙 |dp| − r_i − r_j”、接触指示 sigmoid(−4·间隙) 和两个半径（物体从点变成圆盘）。`--geo-aux`：半径头和一个深度头另外用仿真值监督（训练时的目标，推理时不需要任何额外输入）。`--geo-in`（对照）：真实大小和深度直接作输入，看几何信息值多少。物体大小来自 `mask16.npz`（等面积圆的半径；nvx 的轮廓 1371171 已补做，2,700 段、59% 的物体有轮廓）。**数据事实**：物体半径中位只有 0.29–0.30 token（约 9 像素），p90 1.1 token——大多数物体比一个 32 px 的 token 小得多，H3 的 token 级特征里很难有它们的形状。
**(3) 平均走法（`--modes K`）**：每段预测 K 个假设：节点初值加 K 个可学的模式向量之一（整个场景共用一个模式，物体之间保持一致），滚 K 次，另有打分头。训练用“胜者通吃”（每段取损失最小的模式，0.95 × 最好 + 0.05 × 平均），打分头学会指出最好的模式。报告两个数：`model` = 打分头选中的模式（采样时用它）；`model_minK` = 用真值挑的最好模式（“多解”能解释多少误差）。M5 的扩散式生成 Evolve 之前样本塌成一个（样本标准差 0.06–0.13 token），这里的分散是结构强制的。
代码：`lpd/model_obj.py`（PairMP / ObjDynamics / ObjLPD 新参数，自测覆盖四个选项）、`lpd/train_obj.py`（`body_rad`、`geo_of`、`loss_modes`、`pick`、evaluate 里的 minK / 半径统计）、`sample.py` 与 `diag_err.py` 能读新检查点、`slurm/lpd_obj_smoke.sbatch`（每个选项 30 步，前三次自测抓到 3 个错：无效物体的初速度没屏蔽、自测自身的梯度检查、多假设下旋转位置表不能复制）。
**已提交（2026-12-07 00:24；H3 特征、4 个 shard、步长 4、8000 步；作业 1371520–1371529）**：`s4-base`、`s4-inert`、`s4-rad`、`s4-geoaux`（rad + geo-aux）、`s4-geoin`（对照）、`s4-modes4`（bs 24）、`s4-all`（inert + rad + geo-aux）、`s4-all-modes4`；只看运动学 × 4 相机：`s4c4-base`、`s4c4-inert-rad`。
**事先的预期**：s4-base 1.76 ± 0.1（步长 2 时 1.762）。inert：匀速物体的误差明显下降（0.96 → < 0.5），总体变化 ≤ 0.1（这类物体只占误差的 2%）；风险是从匀速出发更差。rad：若接触几何重要，事件后误差下降，总体 0–0.15。geo-in：≥ 0.2 的下降说明缺的是几何信息；与基线相同说明不是（或模型用不上）。geo-aux 介于基线和 geo-in 之间。modes4：选中的模式 ≈ 基线（±0.1）；min-of-4 比基线低 > 0.2、模式间分散 > 0.5 token 才说明多解是主要问题。意外：任何一组比基线差 > 0.15，或发散。

### M14 第二批：预测状态的逐像素搬运成片（2026-12-07 00:24）
`tr3-pix-com-s70-splatctrl-objx4-t20`：PSNR 22.50（整块 21.52，ctrl 23.32），物体位置误差 4.03（整块 3.93，ctrl 4.32），EPE4 0.403。符合预期（PSNR ≥ 22.0，物体误差 3.9–4.2）。真值状态两组还在跑，出来后一起做截图。

### M15 中期状态（数据分支，2026-12-07 00:45；最终报告未到）
**原生帧率的数据集已建好**（恒定源帧步长，片段自己的帧率，第 16 帧与原来同一源帧 / Physics-IQ 的切换帧；只缓存 h3ctx 19 / 29 / 39 + vae + rgb + 轨迹，没有 lat_full）：
- `data/wisa/nat/a/lpd`：第一批的 134 段（train 101 / val 11 / test 22；原 23 段测试里的 22 段在这里，1 段在 c）。
- `data/wisa/nat/b/lpd`：第二批 1,272 段（train 903 / val 124 / test 245）；特征约 01:15 完成（作业 1371290）。
- `data/wisa/nat/c/lpd`：266 段，源是 50–60 fps，每隔一帧取一帧（精确 2:1），单独放着，用不用再定。3 段源帧率 43–45 fps 的被剔除（`data/wisa/nat/left_out.jsonl`）。
- `data/physiq/nat/lpd`：396 段（take-1 198 + take-2 198，30 fps 连续帧），只测不训。silk-cover 的 3 个 take-2 文件切换帧在源帧 90（靠匹配切换帧图片找到）。
- 用法（不用改代码）：`--wisa eval|train --wisa-cache <nat/a/lpd> --wisa-more wisa2:split:<nat/b/lpd>,wisac:test:<nat/c/lpd>,piq:test:<data/physiq/nat/lpd> --feat-dev host`。轨迹在第 68 帧的有效率：WISA 0.70 → 0.73，PIQ 0.82 → 0.84。
**初步结果（重采样的旧片段上，只评测已有检查点；ade68_c）**：
| 测试集 | 不动 | 匀速 | 4 shard（没见过 WISA） | 4 shard + WISA 119 段 |
|---|---|---|---|---|
| 新 WISA 测试（294 段） | 0.507 | 0.561 | 0.886 | 0.452 |
| 原 WISA 测试（23 段） | 0.579 | — | 0.904 | 0.515 |
| Physics-IQ take-1（198 段） | 0.688 | 0.980 | 1.184 | 0.702 |
- **Physics-IQ 的重复下限**：把 take-2 的轨迹当作 take-1 的预测，误差 0.261（同一掩码上“不动”是 0.554），两次拍摄的方向余弦 0.89。也就是这个指标在真实视频上有真实的提升空间，而现在的模型在 Physics-IQ 上只相当于“不动”。
- 正在跑：只用 WISA 训练（重采样集，初步；原生集 a + b），以及两个已有检查点在原生集上的评测。混合 NVIDIA + WISA 的训练等 mt3sub30 / nvx30。分支的训练用 00:24 冻结的一份训练代码副本（`runs/lpd-obj/_code/pre0024`，`slurm/lpd_obj3.sbatch`），新开关全关。

### M14 结果：逐像素搬运的成片（2026-12-07 00:49；73 段，H3 去噪 30 步，splat-ctrl 适配器，单种子）
| 成片 | PSNR | 物体位置误差 | token EPE4 / cos | 跟随率 |
|---|---|---|---|---|
| 不带状态（ctrl） | 23.32 | 4.32 | 0.476 / 0.673 | — |
| 整块，真值状态 | 22.27 | 3.62 | 0.381 / 0.830 | 0.82 |
| **逐像素，真值状态** | **23.33** | 3.70 | 0.384 / 0.856 | 0.65 |
| 逐像素 + 深度缩放，真值状态 | 23.62 | 3.76 | 0.385 / 0.850 | 0.62 |
| 整块，预测状态（4 shard） | 21.52 | 3.93 | 0.378 / 0.712 | 0.81 |
| **逐像素，预测状态** | **22.50** | 4.03 | 0.403 / 0.740 | 0.66 |
- 全部在预期内（真值 PSNR ≥ 22.8、预测 ≥ 22.0；物体误差真值 3.6–3.9、预测 3.9–4.2）。真值状态下 PSNR 追平了不带状态的 ctrl（23.33 对 23.32），同时物体位置误差仍低 0.6。反事实照常成立（状态 ×0 → 物体路程比 0；×1.5 → 1.08）。
- 按场景：obstruction 的 PSNR 22.39 → 26.46（ctrl 26.84），ramp_objects 21.41 → 22.69，ramp_obstruct 20.16 → 20.83。物体误差 ramp_objects 变差（4.22 → 4.93，这个场景只有 54% 的物体有轮廓），bowling 变好（2.23 → 1.78），billiards 1.43 → 1.76（指标偏向整块，见粗视频一节）。
- 跟随率 0.82 → 0.65：没有轮廓的物体不动。
- **肉眼（`runs/lpd-s1/_montage8/cell{0,4,5}.png`，行 = 真实 / ctrl / 整块真值 / 逐像素真值 / 整块预测 / 逐像素预测）**：
  - obstruction：整块两行都是碎块和撕裂；逐像素真值那一行干净、柱子完整、小球位置合理。逐像素预测那一行也基本干净，但能看到**状态的错误直接变成了画面上的错误**：蓝色箱子被整个搬走了一部分、白色圆柱缺了一块（静止物体被预测成会动，或轮廓挂错了物体）。
  - billiards：两行逐像素都干净，球的路线对；**球走后阴影留在原地，H3 没有把它们修掉**；出画的灰球卡在顶部红墙上。
  - rolling_ramp_objects：整块把成片的绿色方块搬到了木地板上；逐像素没有方块、背景完整，但**约一半的物体留在坡上没动**（没有轮廓），和真实（全部滚下去）差得明显。ctrl 则是物体慢慢淡出。
- **结论**：逐像素搬运解决了撕裂和方块，画质回到不带状态的水平，物体仍跟着状态走。现在画面上剩下的问题按明显程度：(1) 40% 的运动物体没有轮廓、不动；(2) 阴影不跟着走；(3) 没有旋转 / 倒塌；(4) 出画的物体卡在边缘；(5) 预测状态时，状态错在哪个物体，画面上就能看到哪个物体错——Render 不再掩盖状态的错误。

## M17：给 H3 加 LoRA（用户 2026-12-07 01:14：“我真的很怀疑我们不 finetune MiniMax H3 能行吗？我们可以使用 lora”）
**H3 的结构（作业 1372607 列出）**：50 个 block，共 33.1 B 参数；每个 block 的注意力有 to_q / to_k / to_v（5376 → 7168）和 to_out.0。
**LoRA 放在哪**：Render。理由：(a) 搬运 Render 里，官方 30 步采样网格上 sigma > 0.7 的有 25 步，H3 只在最后 5 步是自由的，而且它从没被训练过“从一个粗视频出发”，所以肉眼看它不会修阴影、旋转、边缘；(b) 对状态误差，H3 只是特征来源，不读 H3 的模型一样准，给真值几何作输入（s4-geoin）训练中途也没有拉开差距。Extract 一侧的 LoRA 先不做。
**做法（`lpd/lora_render.py`，`slurm/lpd_lora.sbatch`，`sample.py --lora` / 环境变量 `LPD_LORA`）**：注意力 q / k / v / out 上 rank 16 的 LoRA，全部 50 个 block，200 层，40.1 M 可训练参数；基座权重不动。
- `bridge` 臂：把采样器的低噪声段训练成“从粗视频到真实视频”的流。sigma* = 网格上大于 0.7 的最后一个值 = 0.7059；被钉住的 token 在 sigma* 时的状态是 (1 − sigma*)·xa + sigma*·eps（xa = 粗视频的 latent）。训练路径 x_sigma = (1 − r)·x0 + r·((1 − sigma*)·xa + sigma*·eps)，r = sigma / sigma*；目标 v = (x0 − eps) + (1 − sigma*) / sigma* ·(x0 − xa)。xa = x0 时就是 H3 原来的目标，所以 LoRA 只需学“粗视频 → 真实”的修正。空洞 token 和 sigma > sigma* 的部分按采样器实际喂的方式构造，只在自由 token 上算损失。粗视频用**真值状态** + 逐像素搬运生成（教 Render“状态正确时画面该是什么样”），测试时换成预测状态。
- `ctrl` 臂：同样的 LoRA，用 H3 自己的目标在同样的片段上训练，没有粗视频——区分“在这些场景上微调”和“学会听状态”。
- 每步 1 段片段，约 3.7 秒 / 步，峰值显存 72–82 GB；3000 步约 3 小时。
**已提交（2026-12-07 01:14）**：1372639 `lora-bridge-pix`、1372640 `lora-ctrl`，数据是旧的 24 fps mt3sub 的 521 段训练片段（30 fps 的新数据还没有 latent；建好后重训）。冒烟通过。训练前的验证损失（16 段）：bridge 在 sigma* 处被钉住的 token 上 0.158，ctrl 的标准损失 0.025——粗视频和真实视频之间的差距就是 LoRA 要学的东西。
**训练完后的出片对照**：(1) 不带状态 + ctrl-LoRA；(2) 逐像素搬运 + 真值状态 + bridge-LoRA；(3) 逐像素搬运 + 预测状态 + bridge-LoRA；对照是已有的 splat-ctrl 适配器版本（23.33 / 3.70；22.50 / 4.03；ctrl 23.32 / 4.32）。
**事先的预期**：bridge 的验证损失在 sigma* 处明显下降（0.158 → < 0.08）；成片 PSNR 真值状态 ≥ 23.8、物体误差 ≤ 3.70；肉眼上留在原地的阴影减少。ctrl-LoRA 的成片 PSNR 与 splat-ctrl 的 23.3 相近（±0.5）。意外：bridge 的成片物体误差升到 ctrl 水平（LoRA 学会了忽略粗视频），或画面变糊。521 段训练片段偏少，过拟合是已知风险。

### M16 首批结果（只看运动学 × 4 相机，步长 4；2026-12-07 01:14）
`s4c4-base` 1.620（步长 2 时 1.604，训练集 1.36）；`s4c4-inert-rad` 1.708（训练集 1.38）。惯性 + 等效半径在只看运动学的输入上没有改善（差 0.09，在噪声边缘，未到“意外”的 0.15）。H3 输入的 8 组还在跑。

### M16 结果（H3 特征、4 shard、步长 4；2026-12-07 01:31；10 组里 7 组已完成，geoaux / modes4 / all-modes4 还在跑）
| 运行 | test | 训练集 | 事件后（测试 / 训练） | 匀速物体（模型；匀速外推 0.29） |
|---|---|---|---|---|
| s4-base | 1.752 | 1.11 | 2.13 / 1.52 | 1.05（51% 被带离匀速） |
| s4-inert（惯性） | 1.728 | 0.88 | 2.12 / 1.15 | 0.84（30%） |
| s4-rad（等效半径） | 1.815 | 1.08 | — | — |
| s4-geoin（对照：真值大小和深度作输入） | 1.767 | **0.66** | — | — |
| s4-all（惯性 + 半径 + 几何头） | 1.769 | 0.93 | 2.17 / 1.21 | 0.80（37%） |
| s4c4-base（运动学 × 4 相机） | 1.620 | 1.36 | | |
| s4c4-inert-rad | 1.708 | 1.38 | | |
- 步长 4 的基线 1.752 与步长 2 的 1.762 相同（预期 1.76 ± 0.1）：**顿挫（fps）本身不是状态误差的来源**，修 fps 的理由是 H3 看到的视频和数据的正确性。
- **没有一项改动把测试误差拉出噪声范围**（1.73–1.82，基线 1.75）。惯性：匀速物体 1.05 → 0.84（预期 < 0.5，没达到），被带离匀速的比例 51% → 30%，方向对但幅度不够；事件后的误差没变。
- **对照组说明缺的不是几何信息**：给了真实大小和深度，训练集误差从 1.11 降到 0.66，测试仍是 1.77——模型用几何把训练片段记得更牢，没有学到能泛化的碰撞规律。
- 事件后的测试误差在所有变体里都是 2.1–2.2（“不动”4.1），训练集上 1.15–1.5：这是现在这个数据量下确定性预测的一个稳定水平。
诊断输出：`runs/lpd-obj/{s4-base,s4-inert,s4-all}/diag_err.json`。

### 论文对照：Being Before Seeing: Persistent Video Worlds on Geometric Scaffolds（arXiv 2612.07009，Meta / 港大；用户 2026-12-07 01:31 让看）
另开的 agent 读了全文。要点：
- “being” = 渲染之前就定下来的**三维几何脚手架**（深度可渲染即可）；“seeing” = 以脚手架深度、相机射线和一块**体素面上的外观记忆**为条件的视频渲染器（Wan2.2-TI2V-5B）。**没有学习的状态或动力学**：脚手架是给定的，运动来自外部模拟器 / 脚本；他们回避了我们卡住的“状态怎么滚”这一步。
- 渲染器是**训练过的**（双向教师 → 块因果 → 少步蒸馏 LoRA），不是冻结的。
- 外观怎么进渲染器：按几何把记忆特征投到当前视角，经一个**学到的读取卷积（输入 = 渲染出的特征图 + 占用掩码）残差加进 DiT 多层**，另有参考 latent。没有逐帧像素搬运，没有硬覆盖 latent；空洞读零，交给生成器。旋转、缩放、视差由三维重投影自然得到。阴影没有提。
- 局限：记忆会压住动态纹理（水波）。
与我们的相同点：先定“存在什么、在哪”，再生成外观。不同点：他们的“存在”是给定的静态三维几何，我们是从 DiT 里读出、再学着滚的物体状态；他们是读取 + 残差注入 + 训练渲染器，我们是二维刚性搬运 + 硬锚定 + 冻结 H3。
**可借鉴的（按可行性）**：(1) 搬运的内容让模型“读”而不是硬覆盖：特征 + 占用 / 置信掩码经学到的层残差注入，由模型决定每个位置信多少——已做成 LoRA 的 `read` 臂（见下）；(2) 空洞不预先修补，读零 + 掩码；(3) 每个元素一个置信度（他们用视距和入射角，我们可以用多假设的分散度或是否有轮廓）；(4) 三维重投影解决旋转 / 缩放——需要每个物体的三维几何，我们现在没有。

### M17 追加：`read` 臂（自适应搬运；用户：“如果我们能够 adaptive 地去搬运，是不是可以更好地生成？”）
1374719 `lora-read-pix`：不锚定任何东西。粗视频 latent xa 和“有内容被搬到”的掩码经一个零初始化的线性层，在**每一步前向**加到 H3 未来 token 的输入嵌入上（`ReadIn`，挂在 proj_in 的输出）；LoRA + 这一层用 H3 自己的目标在真实片段上、全部噪声水平训练。模型自己决定每个 token、每一步保留多少搬运来的内容。这也是“状态进入去噪循环”（M7）的一个具体形式：状态渲染成粗视频，H3 每一步都读它。与 M6 里失败的加性接口的区别：H3 本身通过 LoRA 可调；读的是像素对齐的画面而不是抽象的位移 token。
采样：`LPD_TRANSPORT=com LPD_TR_WARP=pix LPD_LORA=<ckpt>`，sample.py 在 arm 时把预览交给 ReadIn 并取消锚定；反事实（状态 ×0 / ×1.5）照常运行——这是检验“H3 是否真的听状态”的关键数字（冻结 + 适配器时 ×1.5 画面不变）。
**预期**：验证损失低于 ctrl-LoRA（多了正确的位置信息）；反事实 ×1.5 的物体路程比 > 1.2（听状态）；成片 PSNR ≥ 逐像素锚定版的 23.3。意外：×1.5 时路程比 ≈ 1（仍然不听）。

**NVIDIA 30 fps 重建的分支在 01:25 因 API 529 中断，已发消息恢复**（作业本身没断：cache-m / cache-x 在跑，id30 的运动学基线已在训练）。

## M18：让 H3 自己决定怎么搬，并用轨迹真值监督它（用户 2026-12-07 01:47 对四点计划说“去吧”）
四点：(1) 让 H3 自己来搬并训练它；(2) 状态和画面一起去噪；(3) 数据继续加，尤其真实视频；(4) 每次给一个明确的走法。
**(1)+(2) 的第一步（`lpd/lora_traj.py`，`slurm/lpd_ltraj.sbatch`）**：状态不再由外挂小模型从上下文一口气算 90 帧，而是**在 H3 给未来帧去噪时从它的隐藏状态里读**。一次 H3 前向（5 个干净上下文 latent + 27 个未来 latent 在噪声 sigma）→ 取第 19 / 29 / 39 层输入处全部 32×252 个视频 token 的隐藏状态 → `TrajHead`（每个物体一个查询 = 第 16 帧质心 + 上下文里的运动；4 层解码器，交叉注意全部 token、物体之间自注意）→ 每个物体在未来第 4、8、…、88 帧的位移，以及每帧“还在不在画面里”的判断（对应“消失”的决定）。
- `probe` 臂：H3 冻结，只训读出头——H3 的隐藏状态里本来有多少未来运动。
- `lora` 臂：LoRA（rank 16，全部 50 个 block 的注意力）+ 读出头，轨迹损失 + 10 × H3 自己的流匹配损失——**教 H3 把东西搬准**，流匹配项保证它生成的仍是视频。
- 40% 的训练步用 sigma = 1（未来行是纯噪声）：这时读出头只能靠上下文预测，**这个数与 train_obj.py 的状态误差直接可比**；更低的 sigma = 去噪中途读到的状态。
- 评测：73 段测试片段，sigma = 1 / 0.9 / 0.7 / 0.5 的 ade68_c，旁边是不动和匀速。按验证集 sigma = 1 的误差选检查点。
**已提交（2026-12-07 01:47）**：1375338 `ltraj-probe`、1375339 `ltraj-lora`，各 3000 步；数据是旧 24 fps 的 mt3sub 521 段训练片段（nvx 没有 latent；30 fps 两个集合建好后用 3,221 段重训）。冒烟通过。
**可比的基线**：同样 521 段训练片段的小状态模型 1.97（H3 特征 + 观测运动）/ 2.01（只看运动学）；“不动”3.44。
**事先的预期**：probe 在 sigma = 1 处 1.9–2.3（冻结 H3 的隐藏状态 ≈ 之前缓存的上下文特征，只是多了未来 token 上的计算）；lora 若低于 1.8，说明训练 H3 确实让它搬得更准（方向 1 成立）；sigma 降到 0.5 时两臂都应明显更低（读到了真实未来）。意外：lora 不比 probe 好（LoRA 没学到运动），或流匹配损失明显变差（视频被训坏）。
**下一步（等这两组和 read 臂的结果）**：闭环——采样的每一步从 H3 读出状态 → 渲染成粗视频 → 经 ReadIn 喂回 H3（M7）。
**(3) 数据**：WISA 1,406 段 / Physics-IQ 396 段已就绪，混合训练等 NVIDIA 30 fps。加新的 NVIDIA shard 之前要先腾空间（见下）。**(4)** 等 s4-modes4 / s4-all-modes4。

### 磁盘占用（2026-12-07 01:47，用户问）
`Dynamic_World` 986 GB + 用户 scratch 约 115 GB（分割包 80 GB + 旧会话临时目录 28 GB + 环境 7 GB）。/scratch 文件系统共 96 TB、只剩 1.5 TB（所有人共用）。明细：`data` 822 GB（nvsynth/nvx 218、mt3sub 112、mt3sub30 57（在建）、nvx30 11（在建，还要 +约 220）、raw_rgb 59；wisa 297 = x2 146（重采样，已被 nat 取代）+ nat 135 + lpd 13；physiq 72 = lpd 33（重采样）+ nat 32）；`models` 139 GB（H3）；`runs` 26 GB。
可以腾出的（**都还没删，等用户确认**）：已被原生帧率版本取代的 `data/wisa/x2` 146 GB、`data/physiq/lpd` 33 GB；mt3sub 里现在没有实验读的特征层（l09、h3fut1 ×2、vjepa）约 59 GB；30 fps 重建完成并验证后，旧的 `nvx` 218 GB、`mt3sub` 的其余特征，以及两处分割包 107 GB（可重新下载）。

### M16 全部结果（2026-12-07 02:00；10 组都完成，无发散）
补上后 3 组：`s4-geoaux`（半径 + 几何头监督）1.767（训练集 0.99；半径头学得不错：与真值的对数相关 0.82、中位对数误差 0.26——**节点里确实装进了物体大小，但动力学没有因此变准**）；`s4-modes4` 选中的假设 1.755 / 4 个里最好的 **1.614**；`s4-all-modes4` 1.805 / 1.635。
- **多假设**：4 个假设确实分开了（第 68 帧假设间平均相差 0.65–0.72 token，M5 的扩散式只有 0.06–0.13），每个假设都有片段选它；但最好的那个也只比基线低 0.14（预期 > 0.2 才算“多解是主因”），打分头选对的比例 0.33–0.36（随机 0.25）。结论：**“平均走法”只解释了误差的一小部分**；单独做多假设不值得，除非有更好的办法选假设。
- **M16 总结**：fps 顿挫、惯性、碰撞几何、平均走法四项逐一检验后，测试误差都在 1.73–1.82（基线 1.75），最好情况（用真值挑假设）1.61。四项都不是主因。剩下与全部证据一致的解释：从头训练的小模型在三千段数据上学不出能泛化的碰撞规律——这支持把“搬运的决定”交给训练过的 H3（M18）。
- 已删除（用户同意）：`mt3sub/lpd` 里 4 个没有实验在读的特征文件（l09、h3fut1 ×2、vjepa，59 GB；`feats.json` 里标注了）。待删：`data/wisa/x2`（146 GB）和 `data/physiq/lpd`（33 GB），等 1371570 跑完。

### 更正：“训练集也拟合不了”这个说法不对（2026-12-07 02:14；用户：“train 也生成的不好，这个不科学吧”）
用户的质疑是对的。之前报告的训练集误差（1.0–1.3，事件后 1.29）是在**验证集最好的那一步**的权重上量的，而那一步很早：`s4-base` 的最佳步是 2600 / 8000，`id-obj-h3ctx-hist-x4` 是 4000 / 8000。训练损失此后一直在降（s4-base 的 mov 项：第 4000 步 0.87 → 第 8000 步 0.49），验证误差原地不动（1.65–1.69）。521 段时在最佳步训练集误差就已经是 0.48。所以实际情况是**标准的过拟合：训练集越拟合越好，测试不动**，不是“拟合不了”。M16 里“训练集上也拟合不了”“不只是泛化问题”的表述应读作：早停的权重在训练集上也还有 1.0–1.3 的误差。
为把这点钉死，提交了三组（都记录最后一步的权重，`--select last`）：1378058 `ovf64-h3`、1378059 `ovf64-kin`（只用 64 段训练片段、6000 步：模型能不能把它训练的片段拟合到接近 0）；1378060 `long-x4`（4 shard 基线训练 24000 步：训练误差能降到多少，测试怎么变）。预期：64 段的训练误差 < 0.3（做不到就说明输入决定不了输出或优化有问题，要继续查）；long-x4 训练误差 < 0.6、测试 ≥ 1.75。
### 测试集是怎么来的（用户问：是留出集吗）
是留出集。mt3sub（shard 5）的 677 段按片段名的 md5 分桶：桶 0 → 测试 73 段，桶 1 → 验证 83 段，其余 521 段训练；规则沿用原探针项目的 `nv_heldout`。后加的 shard 6–8（2,700 段）全部进训练，和测试集没有重名片段（代码里有断言）。**每种场景只有一个环境**（run 名里的 hash 每种场景只有一个），不同 run 只是随机种子不同（初始条件 / 物体不同）：所以测试集是“同样 9 个环境、没见过的随机种子”，属于最容易的一种留出。局限：只有 73 段（towers 只有 2 段），单种子下 0.1 以内的差别分辨不出；全部来自 shard 5。“不动”基线在训练子集 / 验证 / 测试上是 2.99 / 3.74 / 3.44，运动量分布相近。
### 已删除（2026-12-07 02:14，用户同意）
`data/wisa/x2/lpd`（121 GB）、`data/wisa/x2/clips`（2.4 GB）、`data/physiq/lpd`（33 GB）。保留了 `data/wisa/x2/raw`（23 GB 源视频：原生帧率的 `data/wisa/nat` 是从它们切出来的）和 x2 的筛选记录。连同之前的 59 GB，共腾出约 215 GB。

### NVIDIA 30 fps 数据就绪（fps 分支中期报告，2026-12-07 02:20；最终报告等 H3 基线）
用法：`--cache <DW>/data/nvsynth/mt3sub30/lpd --extra <DW>/data/nvsynth/nvx30/lpd`（片段名、相机、训练 / 验证 / 73 段留出与旧集合完全相同；**不要把旧的 --cache 和新的 --extra 混用**，train_obj.py 不检查）。两个 lpd 目录都有 gt、深度、全相机标签、mask16、h3ctx 19 / 29 / 39、rgb、vae；mt3sub30 还有 lat_full（677 段）、片段、labels_simgt、labels_dis；nvx30 的 lat_full 在算（作业 1374910，约 2.7 小时）。
- 时间映射：片段第 k 帧 = 源帧 13 + k；写在 `<set>/time.json`，定义在 `probe_prep/scripts/nvtime.py`，盖进 gt*.npz / mask16.npz 并由 gt_tracks / mask16 / finalize 检查。
- 顿挫消失：逐帧二阶差分第 16–29 帧为 0.124、0.113、0.102、0.092 … 0.082（平滑）；之前是 0.376、0.111、0.097、0.241、0.242、0.083 …（周期 4）。
- 只看运动学的基线（同 id-obj-oracle-hist-x4 的参数）：`id30-obj-oracle-hist-x4` **1.513**，不动 3.160，匀速 9.354，比值 0.479（旧数据 1.684 / 3.444 / 11.868，比值 0.489）。“不动”只降了 8% 而不是 20%：运动集中在前段（+20 帧处位移中位是原来的 0.84 倍，+68 帧处 0.97 倍）。H3 基线（1373222）在跑。
- sample.py 用新集合需要 `LPD_SUB=<DW>/data/nvsynth/mt3sub30`（h3rig.py、render.py 的 SUB 已改成读这个环境变量；cache_lat.py 本来就读）。Render 的适配器（splat-ctrl）是在旧片段上训练的。
- 环境警告：今晚 dgx013、dgx003 两个节点在项目文件系统上出过 OSError [Errno 5]（换节点重跑正常）。项目配额 94.52 / 96 TB，文件数 98.4M / 100M。

## M19：状态放进 DiT 里（用户 2026-12-07 02:36：“我不觉得你是在外面加一个小模块就能实现什么事情，你得去改 dit 的结构才行”）
**到现在为止状态都在 H3 外面**：小状态模型读缓存特征（train_obj.py）、粗视频塞给 H3（transport.py）、读出头读隐藏状态（lora_traj.py）。今晚的 LoRA 动了 H3 的权重，但没动结构。
**这一版（`lpd/dit_state.py`，`slurm/lpd_dstate.sbatch`）**：状态是 H3 序列里的第四类 token（文本 / 音频 / 视频 / **状态**）。
- 每个刚体一行，追加到序列末尾。位置 = 它第 16 帧质心在视频 token 网格上的旋转位置坐标（最后一个上下文 latent 的时间，h / w 取亚 token 精度），注意力天然把它和对应的画面联系起来；时间步 = 它自己的噪声水平 s（与视频的 sigma 独立）。
- 进：线性层（[加噪的未来轨迹 22 帧 × 2（单位 4 token）、上下文里的运动、质心]）+ 一个可学的类型向量。出：最后一个 block 在状态行上的输出 → LayerNorm → 降到 384 维 → LayerNorm + MLP → **干净的轨迹**（x0 预测）和每帧“是否还在画面里”。
- 50 个 block 把视频行和状态行一起处理：状态读视频（并互相读 = 物体间作用），视频读状态。LoRA（rank 16，全部 block 的注意力）让 H3 学会用新的行。行的机制沿用 render_if.SeqRows（位置、标签、逐行时间步、在 block 0 入口写入内容）。
- 训练：视频 sigma 与状态 s 独立采样，包含三个角：s = 1（状态纯噪声 = 必须推断出来，50% 的步）、s = 0（给真状态 = 视频必须跟它走，15%）、sigma = 1（未来视频纯噪声 = 只靠上下文预测，40%）。损失 = 轨迹项 + 10 × 流匹配。
- 两臂：`lora`（LoRA + 新层）、`frozen`（H3 冻结，只训新层——M6 里冻结 H3 + 额外行被忽略的那种情形，作“LoRA 是否关键”的对照）。
- 评测（73 段）：(sigma, s = 1) 下一次前向预测的轨迹 ade68_c（sigma = 1 即只靠 17 帧上下文，与小状态模型 1.97、读出头直接可比）；**“听不听”**：sigma = 0.9 时，状态行放纯噪声 / 真值 / “都不动”三种情况下视频的流匹配误差——真值明显低于另外两种才说明视频去噪用了状态 token。
**提交记录**：第一次（1378416 / 1378417）150 步后取消：读出层直接从 5376 维线性读出，优化器每步能把输出推动约 1 token，静止物体的误差从 0.29 升到 1.25。改成先降维 + 归一化 + MLP，新层学习率 3e-4 → 1e-4 后重新提交：**1379557 `dstate-lora`、1379558 `dstate-frozen`**（2026-12-07 02:36，各 3000 步，约 3.5 小时；数据与读出实验相同：旧 24 fps 的 mt3sub 521 段）。冒烟里未训练的状态行放进序列后视频流匹配误差 0.020–0.028（sigma 0.9），没有把视频搞坏。
**事先的预期**：frozen 臂的“听不听”三个数相同（冻结的 H3 不读新行），轨迹误差靠状态行自己读视频能到 2.0–2.4；lora 臂轨迹误差 ≤ 读出头（ltraj-lora），“真值”那一格的流匹配误差低于“纯噪声”至少 5%。意外：lora 臂也不听（三个数相同）→ 说明需要更强的结构（例如状态行按帧展开、或专门的状态–视频注意力层）。
**读出实验的中途数字（ltraj，仅验证集前 32 段，不可与测试集数字直接比）**：probe（H3 冻结）sigma = 1 处 1.73 → 1.69 → 1.65 → 1.63（第 1000–2500 步，同一批片段上“不动”2.26）；lora 第 500 步 1.82。

### M15 中期结果 2（数据分支，2026-12-07 02:38）：只用 WISA 训练，1,004 段原生帧率片段（基线配置）
| 测试集 | 模型 / 不动（比值） | 第 68 帧方向余弦 |
|---|---|---|
| WISA a 测试（22 段，原来那批测试片段） | 0.432 / 0.584（0.74） | 0.54 |
| WISA b 测试（245 段） | 0.339 / 0.492（0.69） | 0.66 |
| WISA c（266 段，50–60 fps 源隔帧取，从未训练） | 0.369 / 0.473（0.78） | 0.61 |
| Physics-IQ take-1（198 段，从未训练） | 0.736 / 0.821（0.90） | 0.50 |
- Physics-IQ 的重复下限（take-2 当 take-1 的预测，两次都有效的点上）：0.309，对“不动”0.658、模型 0.598。
- **WISA 数据从 119 段加到约 1,000 段**：误差从“不动”的 0.88 倍降到 0.69–0.76 倍，方向余弦从约 0.3 升到 0.54–0.67。**加数据在真实视频上同样有效。** 修 fps 本身对 WISA 的比值影响 ≤ 0.02，Physics-IQ 从 0.94 到 0.90。训练 / 测试差距仍然很大（训练 0.11，测试 0.34）。
- 同一组在重采样片段上（初步）：原 23 段 0.442 / 0.579，新 294 段 0.348 / 0.507，Physics-IQ 0.646 / 0.688。
- 混合 NVIDIA 30 fps + WISA 的训练（1379062 `id30-obj-h3ctx-hist-x4-wnat`）在跑，约 04:30。

### 过拟合检查的结果（2026-12-07 02:38）
`ovf64-kin`（64 段训练片段、只看运动学、6000 步、取最后一步的权重）：**训练集误差 0.093 token（“不动”3.08），第 68 帧 0.16**；测试 2.54。`ovf64-h3` 第 4600 步的训练损失 0.049，走势相同（结果待出）。结论：模型能把它训练的片段拟合到约 3 像素以内，输入能决定输出，流程和标签没有问题；问题纯粹是泛化。`long-x4`（24000 步）还在跑。

### 状态（2026-12-07 03:38）
- **读出实验，H3 冻结（`ltraj-probe`，完成）**：测试 sigma = 1（只靠上下文）**2.523**（不动 3.444，训练子集 2.185）；sigma 0.9 / 0.7 / 0.5 是 2.529 / 2.533 / 2.537——给它看一部分真实未来也没变好。比事先的预期（1.9–2.3）差，也比同数据量的小状态模型（1.97）差。**但训练量不可比**：这里每步 1 段、3000 步 = 每段片段只见约 6 次；小状态模型是 8000 步 × 32 段 = 每段约 490 次。验证曲线在结束时还在降（1.73 → 1.63）。所以这个数只能读作“6 轮训练下的水平”，不能读作“H3 的隐藏状态不如缓存特征”。H3 每次前向 1–4 秒是这类实验的硬成本。
- `ltraj-lora` 第 1500 步：验证（前 32 段，sigma = 1）1.754（probe 同一步 1.689）；sigma = 1 处的流匹配误差从冻结时的 0.254 降到 0.076。
- `dstate-frozen` 第 500 步：轨迹 2.235（同批片段“不动”2.264）；“听不听”：状态行放噪声 / 真值 / 不动时视频流匹配误差 0.0422 / 0.0433 / 0.0434——冻结的 H3 不读状态行（符合预期）。
- **`dstate-lora` 第一次提交（1379557）在 dgx003 上 18 秒后失败**：python 导入 torch 报错（节点的文件系统问题，不是代码；另一臂在别的节点正常）。到 03:33 才发现（等待脚本没有报早期失败）。已用 `--exclude=dgx003,dgx013` 重新提交为 **1382104**，冒烟通过，约 07:00 出。此后每次提交都排除这两个节点并在提交后立即检查状态。
- 过拟合检查：`ovf64-h3` 训练集 0.076 / 测试 2.576；`ovf64-kin` 0.093 / 2.540。`long-x4` 第 11200 步：训练损失 0.41，验证 1.673（不动）。
- **WISA 再扩充**（用户 2026-12-07 03:38：“你可以增到 WISA 的数据量吧”）：已让数据分支再加约 3,000 段原生帧率片段（新块 `data/wisa/nat/d`，把每个标签的上限从 100 提到约 300，不放松质量检查），只缓存 tracks + h3ctx 三层（约 245 GB），然后跑只 WISA（a + b + d）和混合 NVIDIA30 + WISA 两组。

### NVIDIA 30 fps 重建：最终报告（fps 分支，2026-12-07 03:59）
两个新集合完整可用（`data/nvsynth/mt3sub30` 57 GB、`nvx30` 217 GB，共 9,572 个文件；旧集合未动）；只剩 nvx30 的 lat_full（1374910，约 1 小时）。
**基线（模型不变，步长 2，不用新开关；测试 73 段）**
| 运行 | 误差 | 不动 | 匀速 | 误差 / 不动 | 旧数据上的比值 |
|---|---|---|---|---|---|
| `id30-obj-oracle-hist-x4`（只看运动学） | 1.513 | 3.160 | 9.354 | 0.479 | 0.489 |
| `id30-obj-h3ctx-hist-x4`（H3 特征） | **1.543** | 3.160 | 9.354 | 0.488 | 0.512 |
两个比值都在旧值的 0.05 以内、略好；最佳步 5400 / 4800（训练集 0.94 / 0.79）。在新数据上 H3 输入与运动学输入基本相同（1.54 对 1.51）。**今后 30 fps 数据上的参照数是 1.54（H3）/ 1.51（运动学），不动 3.16。**
**质检**：(1) 顿挫消失：逐帧二阶差分第 15–20 帧 旧 0.333 / 0.374 / 0.109 / 0.096 / 0.235 / 0.240 → 新 0.147 / 0.130 / 0.111 / 0.098 / 0.092 / 0.091；视频帧差按 k mod 4：旧 [1.65, 1.65, 1.69, 2.37] → 新 [1.93, 1.90, 1.93, 1.98]。(2) 帧对得上：新旧第 16 帧 PSNR 42.9–49.1 dB；新片段第 k 帧与源帧 13 + k 最匹配。(3) 标签等价但不完全相同：物体数逐段相同；运动 token 数 mt3sub 48.96 万 → 52.66 万、nvx 225.7 万 → 224.1 万；有效标定的相机 0.889 → 0.873 / 0.885 → 0.864；第 16 帧质心差中位 0.03 token、p99 1.0–1.4、最大 10–19（每个 run 的相机重拟合落点不同，这种不稳定原来就有）；nvx30 的物体 token（tok）少 13%；mask16 像素一致 0.93–0.95。(4) 特征 rms 与旧集合一致。
**时间映射**：唯一定义在 `probe_prep/scripts/nvtime.py`（`near24` = 旧映射、默认；`seq30` = 第 k 帧 = 源帧 13 + k）；集合用 `<set>/time.json` 声明；gt*.npz、mask16.npz 带 `time_mode` / `src`，标签带 `cf`，gt_tracks / mask16 / nv_reclip / qa_nv30 检查。train_obj.py 现在也检查：`--cache` 与 `--extra` 的 time_mode 不同会直接报错（主会话 2026-12-07 03:59 加的断言）。
**没有重建的**：Render 的适配器（splat-ctrl、R1 base）是旧片段上训练的；l09、h3fut1、vjepa、caption 没有缓存。
**新文件**：`probe_prep/scripts/{nvtime,nv_reclip}.py`、`lpd/qa_nv30.py`、`slurm/lpd_nv30_{clips,simgt,post,cache,lat,qa}.sbatch`；改动：prep_nv_clips / nvx_clips / simgt_labels / hfnv（`NV_LOCAL_ONLY=1`）/ finalize_labels、gt_tracks / mask16 / cache_lat / diag_vel。

### M15 中期结果 3（数据分支，2026-12-07 04:09）：NVIDIA 30 fps + WISA a + b 混合训练（`id30-obj-h3ctx-hist-x4-wnat`，4,225 段 = 3,221 NVIDIA + 1,004 WISA）
| 测试集 | 混合（模型 / 不动，比值，cos68） | 只用 WISA |
|---|---|---|
| NVIDIA 30 fps | 1.571 / 3.160（H3 基线 1.543：差 0.03，在噪声内） | 3.479（= 不动，旧片段上评的） |
| WISA a（22） | 0.452 / 0.584（0.77），0.43 | 0.432 |
| WISA b（245） | 0.355 / 0.492（0.72），0.60 | 0.339 |
| WISA c（266） | 0.381 / 0.473（0.80），0.54 | 0.369 |
| Physics-IQ（198） | 0.769 / 0.821（0.94），0.45；重复下限 0.309（该掩码上不动 0.658） | 0.736 |
- 混合训练不伤 NVIDIA（wrecking_ball 1.90 对 1.79、towers 1.29 对 1.40，其余场景 0.08 以内）；真实视频各测试集比只用 WISA 差 0.01–0.03。一个可见的原因：混合训练按 NVIDIA 验证集选检查点，停在第 3,600 步，只 WISA 的在第 6,600 步（WISA 验证误差下降得更久）。全部在分支事先说的范围内（Physics-IQ 超出 0.003）。
- **WISA 块 d（用户 03:33 要求）**：作业 1382291 在跑。候选 5,999 个 = 12 个标签在前两次选择后剩下的全部 + liquid motion / reflection / rigid body motion / scattering 各 600；explosion 已经没有剩余（合格的 132 个全用完），melting 剩 82、solidification 50、vaporization 72。每个标签上限 300，预计保留约 3,000 段（约 245 GB 特征；超过 3,700 段会在缓存前停下）。之后 1382302（只 WISA a + b + d）、1382303（NVIDIA30 + a + b + d）。预计块 06:30 就绪，两组约 08:30。

## 2026-12-07 05:15 四个结果一起到，其中三个在预期之外（已停下来分析）
| 实验 | 结果 | 事先的预期 | 判定 |
|---|---|---|---|
| `long-x4`（4 shard 基线训练 24000 步，取最后一步） | 测试 1.734，训练子集 0.318 | 训练 < 0.6、测试 ≥ 1.75 | 符合：训练误差可以压到 0.3，测试不动 → 就是泛化 / 数据量的问题 |
| `lora-ctrl`（普通微调对照） | 验证损失 sigma* 0.0250 → 0.0230，0.25 处 0.0683 → 0.0588 | — | 正常 |
| `lora-bridge-pix` | sigma* 处被钉住的 token 0.158 → 0.114；0.5 处 0.080 → 0.049 | < 0.08 | **没达到** |
| `lora-read-pix`（第 2500 步） | sigma* 0.02309（ctrl 0.02307）；0.9 处 0.02643（ctrl 0.02649）；0.98 处 0.0482（ctrl 0.0497） | 低于 ctrl | **没达到：读了正确的粗视频，损失和不读一样** |
| `dstate-lora`（第 1000 步） | 状态行放噪声 / 真值 / 不动：视频误差 0.03742 / 0.03766 / 0.03766 | 真值比噪声低 ≥ 5% | **没达到（还在训练）** |
| `ltraj-lora` | 测试 2.621（probe 2.523）；sigma 0.9 / 0.7 / 0.5：2.619 / 2.624 / 2.627；训练子集 2.203 | lora < probe；sigma 降低时明显更低 | **意外：LoRA 不比冻结好；给它看半干净的未来也完全一样** |
| `dstate-frozen`（第 2000 步，验证 32 段） | 1.600（同步数时 ltraj-probe 1.648、ltraj-lora 1.753） | 2.0–2.4 | 好于预期：状态行放在 DiT 里读得比外挂读出头快 |

**为什么（三个实验同一个模式：H3 可训练了，但没有学会用状态 / 读未来）**
1. **损失里几乎没有“运动”的份额。** 流匹配损失是 27 × 252 个未来 token 的平均。运动物体很小（半径中位 0.29 token），依赖状态的 token 只占百分之几；背景由上下文就能定。一个完全不看状态的模型几乎不吃亏，所以梯度不推它去看。read 臂的损失和 ctrl 一样、状态行给真值也不降，都是这个现象。
2. **训练量太小。** 每步 1 段、3000 步 = 521 段各看约 6 遍（小状态模型是约 490 遍）。读出头在 sigma = 0.5 时输出和 sigma = 1 完全一样，说明它根本没学会去未来 token 里找物体，只用了每个物体自带的位置 / 历史输入——“6 遍”学不出跨帧对应。所以 ltraj 的两个数只能读作“训练不足”，不能读作“H3 的特征不行”或“LoRA 没用”。
3. bridge 没到 0.08：剩下的是粗视频里不可知的部分（40% 的运动物体没有轮廓、留在原地；修补的空洞、阴影），不是这一轮能靠训练消掉的。成片数字出来再判断。

**已做的对应措施（05:10 提交）**
- 新增 `lpd/motw.py`：“运动 token”= 真值状态说会变的未来 token（物体离开的位置 + 到达的位置，外扩一圈）。`lora_render.py` / `dit_state.py` 加 `--w-mot`（这些 token 的损失权重 1 + w_mot），验证表加 `mot` / `still` 两列；`lora_render.py --eval <ckpt>`（sbatch 里 `EVAL=`）只出验证表，read 臂同时给出“不给粗视频”的一列。
- 1385975 / 1385976：ctrl、bridge 检查点的运动 token 验证表（read 的等它训练完再交）——直接回答“在运动 token 上，读状态到底有没有用”。
- 1385977 `lora-read-pix-wm30`、1385978 `dstate-lora-wm30`：同样的设置，只把运动 token 的权重加到 31。**预期**：运动 token 占 2%–5%；加权后 read 臂在运动 token 上的损失比“不给粗视频”低 ≥ 20%，反事实 ×1.5 的路程比 > 1.2；dstate 的“真值”一格在运动 token 上比“噪声”低 ≥ 10%。若仍然不听 → 问题在训练量（要多卡 / 更长），不是损失。
- 三组成片在跑：1385784 `lora-ctrl`、1385785 `tr3-pix-com-s70-lorabridge`（真值状态）、1385786 `…-objx4-t20`（预测状态）。

### 更正（2026-12-07 05:25）：“损失里几乎没有运动的份额”这个解释不成立
1385975 / 1385976 量出来：按 `motw.py` 的定义，**运动 token 占未来 token 的 23%**（我事先估计 2%–5%，错了：一个物体占的 token 外扩一圈、起点和终点都算、多物体场景多）。ctrl-LoRA 在运动 / 静止 token 上的流匹配误差：sigma* 0.041 / 0.016，0.9 处 0.060 / 0.013，0.98 处 0.113 / 0.023。也就是 **运动 token 已经承担了大约一半的损失**，而且那里的误差是静止处的 3–5 倍——“把东西画对位置”能降下来的损失很大（0.9 处总损失大约可以从 0.026 降到 0.017）。
所以 read 臂没学会用粗视频，不是因为没有梯度信号，而是 **这个接口本身难学**：把粗视频 latent 经一个零初始化线性层加到输入嵌入上，对 H3 是一种没见过的输入方式，521 段 × 6 遍学不会（M6 的加性接口也是同样的失败）。状态行里放轨迹数字（dit_state）同理。运动加权的两组（1385977 / 1385978）仍然跑完，但预期收益下调：权重 31 只是把运动 token 的份额从约 50% 提到约 90%。

## M20：载体 token——状态直接在 H3 的序列里“搬 token”（`lpd/dit_carry.py`，`slurm/lpd_carry.sbatch`）
**想法**：把状态用 H3 本来就会读的形式给它——**干净的视频 token + 位置**。H3 平时就是靠注意力从干净的上下文 token 里抄内容；位置由旋转位置编码决定。
- 对最后一个上下文 latent（第 16 帧）里属于运动物体的每个 token、每个未来 latent 行，往序列里加一行“载体”：内容 = H3 自己对该上下文 token 的嵌入（block 0 的输入，外加一个零初始化的类型向量）= 物体的外观 z，随时间不变；位置 = （该未来行的时间，原位置 + 状态给的位移），可以是小数 = 状态的 p(t)；时间步 = 干净（和上下文行一样）。
- 状态把物体带出画面 → 那些行没有载体（“消失”由状态决定）。不钉住、不覆盖任何未来 token，它们照常去噪，只是多了可以注意的载体。
- 这正是提案里的“持久的动力学 token（p, u, z）”：z 来自 DiT 自己的表示，p 来自状态，H3 通过注意力读。与 read 臂的区别：不新增输入方式；与 dit_state 的区别：状态行携带外观并且每个未来帧一行、放在目标位置。序列只多几百行（约 +5%）。
- 训练：H3 自己的流匹配目标，LoRA rank 16 + 类型向量；10% 的步不给载体。验证：sigma* / 0.9 / 0.98 处，载体在真值位置 / 不给 / 同样的载体但位移 ×0（最后一步再加 ×1.5），分别看全部 / 运动 / 静止 token 的误差。
**已提交（05:23）**：1386459 `carry-lora`（3000 步）、1386460 `carry-frozen`（H3 冻结只训类型向量，1000 步；第 0 步的验证回答“冻结的 H3 对载体有没有反应”）。
**事先的预期**：第 0 步（冻结、没见过载体）：给载体后误差不降、可能略升。carry-lora 训练后：sigma 0.9 处运动 token 的误差，真值载体比不给载体低 ≥ 20%（不给时约 0.060），位移 ×0 和 ×1.5 都比真值差。意外：真值 ≈ 不给（连 H3 原生的输入形式也学不会）→ 瓶颈是训练量，要上多卡 / 更长训练；或给载体后静止 token 的误差明显变差（载体干扰了正常生成）。

### M15：WISA 原生帧率 d 块就绪（数据分支 2026-12-07 06:03）
`data/wisa/nat/d/lpd`（tracks.npz + feat_h3ctx_l19/29/39，224 GB；没有 lat_full）。2,752 段（连续帧 2,342，隔帧取 410；训练 1,896 / 验证 265 / 测试 591；与 a / b / c 无重复）。第三次筛选 5,999 个候选通过 2,826 个（0.47）。按类别：explosion、melting、solidification、vaporization 已用完；还有余量的只有 liquid motion（约 1,000）、reflection（约 3,400）、rigid body motion（约 280）、scattering（约 500）。轨迹质量与 a / b 一致（第 68 帧有效 0.75）。原始视频 17 GB、片段 3.9 GB。
排队中（要 600–820 GB 内存，等优先级）：1382302 只用 WISA a+b+d、1382303 NVIDIA30 + a+b+d。用法：`--wisa-more wisa2:split:<nat/b/lpd>,wisad:split:<nat/d/lpd>,wisac:test:<nat/c/lpd>,piq:test:<data/physiq/nat/lpd>`。

### 2026-12-07 06:00 结果补记
- `lora-read-pix` 验证（1387672）：运动 token 上，给 / 不给粗视频 0.0596 / 0.0606（sigma 0.9）、0.1095 / 0.1124（0.98）→ read 臂基本不读。
- `dstate-frozen`（1379558）：测试 2.651（训练子集 2.428；sigma 0.9 / 0.7 / 0.5：2.612 / 2.610 / 2.607），预期 2.0–2.4，没达到；验证 32 段上的 1.60 偏乐观（验证子集比测试容易）。外挂读出头 2.52 / 2.62、状态行 2.65：三种读法在“每段 6 遍”的训练量下都比不过小状态模型（1.97）。
- 载体 token 第 0 步（冻结 H3，16 段，sigma 0.9，运动 token）：不给 0.076 / 真值位置 0.142 / 留在原位 0.319 → 冻结的 H3 强烈响应载体的位置，但未训练时给载体比不给差。首次提交因一段片段全部 252 个 token 都在动（6,804 行 > 上限 6,000）报错，上限改为 27 × 252 后重提（1388126 / 1388127）。训练片段被搬运 token 数：中位 39、90% 分位 78、4 段为全部 252。

### 用户 2026-12-07 06:10：“在 DiT 内部的话 train 的误差是多少？不止看 test，train 你也得看”
已有的数（同一指标，521 段训练片段里取 73 段；“不动”训练 3.447 / 测试 3.444）：
| 运行（3000 步 = 每段约 6 遍） | 训练 | 测试 | 训练时的轨迹损失（第 500 → 3000 步） |
|---|---|---|---|
| dstate-frozen（DiT 内状态行，H3 冻结） | 2.428 | 2.651 | 3.29 → 2.27，仍在降 |
| ltraj-probe（外挂读出头，H3 冻结） | 2.185 | 2.523 | 3.04 → 2.06 |
| ltraj-lora（外挂读出头 + LoRA） | 2.203 | 2.621 | 3.06 → 2.09 |
| 小状态模型 4 shard，8000 / 24000 步 | 约 1.1 / 0.32 | 1.76 / 1.73 | — |
**读法**：H3 在环的三组，训练误差 2.2–2.4，只比测试低 0.2–0.4，离“不动”的 3.45 也只走了三分之一——**这是欠拟合，不是过拟合**。和小状态模型正相反（训练 0.3、测试 1.7）。所以这三组的测试数字说明不了结构好坏，它们连训练集都还没学会；损失曲线到结束还在线性下降。
**为此提交（06:22；1390316 / 1390317）**：`dit_state.py` 加 `--ntrain`，并且每次验证都记录训练集误差（`train_ade`）。
- `dstate-lora-ovf64`：只用 64 段训练 3000 步（每段 47 遍）。预期训练误差 < 1.5（小模型同样的检查到 0.08，但那是 3000 遍）；若仍 > 2 → 不是训练量的问题，是结构 / 优化（例如只从最后一个 block 读、学习率）有毛病。
- `dstate-lora-long`：521 段、12000 步（23 遍，约 14 小时）。预期训练 ≤ 1.5、测试 ≤ 2.3。

### M17 成片结果（2026-12-07 06:50；73 段测试片段，30 步）
| 成片 | PSNR | 物体位置误差 | 说明 |
|---|---|---|---|
| 不带状态，适配器（`if-splat-ctrl`） | 23.32 | 4.32 | 旧对照 |
| 不带状态，ctrl-LoRA（`lora-ctrl`） | 23.17 | 4.51 | 普通微调没有改善运动（预期 ±0.5 内） |
| 逐像素搬运 + 真值状态，适配器 | 23.33 | 3.70 | M14 |
| 逐像素搬运 + 真值状态，**bridge-LoRA**（`tr3-pix-com-s70-lorabridge`） | **24.58** | 3.70 | 预期 ≥ 23.8、≤ 3.70：达到 |
| 逐像素搬运 + 预测状态，适配器 | 22.50 | 4.03 | M14 |
| 逐像素搬运 + 预测状态，**bridge-LoRA**（`…-lorabridge-objx4-t20`） | **23.29** | 3.98 | |
真实视频自己的物体误差 3.64。反事实（bridge，真值）：状态 ×0 → 物体路程比 0.01；×1.5 → 1.07（搬运的部分跟着状态，最后 5 步 H3 往回拉一些）。跟随率 0.64（与适配器版相同：没有轮廓的物体仍然不动）。
**肉眼（`runs/lpd-s1/_montage9`，行 = 真实 / 适配器 ctrl / ctrl-LoRA / 真值+适配器 / 真值+bridge / 预测+适配器 / 预测+bridge）**
- billiards：适配器版每个球的旧位置都留着一块阴影；bridge 版阴影全部消失，背景干净，球的位置不变。
- towers：真实是整座塔向左倒下。两个不带状态的版本塔一动不动；真值+适配器只有零星碎片移动、塔还立着；真值+bridge 塔倒了、构件落到地面，接近真实的结局，但构件发虚、没有正确的旋转。预测+bridge 塔半倒、白色拖影。
- obstruction：预测+适配器把静止的蓝色箱子撕碎了（预测状态误动了静止物体）；预测+bridge 箱子完整。小球位置在预测状态下仍然错。
**结论**：bridge-LoRA 修掉了“阴影留在原地”和“撕裂”，PSNR +1.25 / +0.8；物体位置误差不变——位置由状态决定，状态不准就不准（3.70 → 3.98）。还没解决：旋转、没有轮廓的 40% 物体。read 臂的两组成片在跑（1387673 / 1387674）。

### 视频对比页（用户 2026-12-07 07:00：“弄个 video viz 的 html”“push 到 hf 上面弄个 space”）
- `lpd/viz_videos.py`（`slurm/lpd_viz.sbatch`）：从各出片臂的 samples.npy 用 VAE 全分辨率解码，每段片段一个四宫格 mp4（真实 / 不带状态 / 真值状态 + bridge / 预测状态 + bridge；H.264，1344 × 768，107 帧），外加 viz.json。`lpd/viz_page.py`（标准库）生成 `space/index.html` + README.md。`slurm/lpd_viz_push.sbatch`：抽帧检查 + 上传到 Hugging Face 静态 Space（token 只从环境变量读，不落盘）。
- 结果：`runs/lpd-s1/_viz1/`（台球、保龄球、多米诺、塔倒塌各 2 段，按真实运动量取最大）。Space：https://huggingface.co/spaces/luuuulinnnn/lpd-dit-video-viz （**私有**；要公开需用户同意后改）。
- 肉眼（第 70 帧抽帧）：保龄球片段里真实视频是最左边的圆柱被撞倒；不带状态时倒的是右边的蓝色圆柱（错的物体）；真值状态下左边的圆柱被平移并发虚（没有倒下的转动）；预测状态下几乎没动。

### `dstate-lora` 完成（2026-12-07 07:05）
测试 2.237、训练子集 2.008（H3 冻结 2.651 / 2.428；外挂读出头 2.52 / 2.19；不动 3.44）。加 LoRA 后训练和测试都低了 0.4，但仍是欠拟合（训练 2.0）。视频仍不读状态行（给噪声 / 真值 / 不动：0.0511 / 0.0513 / 0.0513）。预期“轨迹 ≤ 读出头”：达到；“真值比噪声低 ≥ 5%”：没达到。

## M21：状态来自 DiT 内部——四个优化方向（用户 2026-12-07 07:20：“状态也应该来自于内部……学习率或者要更改的东西要多一点……可以往 rope 的方向想一想，包括选层、teacher student distillation”）
**出发点**：`dstate-lora`（状态行，轨迹写成数字）3000 步后训练 2.01 / 测试 2.24，欠拟合；视频不读状态行。64 段过拟合检查（1390316）第 1000 步训练误差已到 1.33（不动 4.38）→ 结构能学，缺训练量 / 容量 / 更好的接口。载体 token（M20）证明 H3 会读“干净 token + 位置”（LoRA 1000 步：sigma 0.98 处运动 token 真值位置 0.095 / 不给 0.121 / 留在原位 0.159）。
| 方向 | 运行 | 改了什么 |
|---|---|---|
| 学习率 + 容量 | 1393180 `dstate-lora-hi` | LoRA rank 64（alpha 64），LoRA 和新层 lr 3e-4（基线 rank 16、1e-4） |
| 选层 | 1393181 `dstate-lora-ml` | 状态行在第 20 / 30 / 40 / 50 个 block 之后读（`--read-blocks`），基线只读第 50 个 |
| RoPE | 1393551 `dyn-lora`（新脚本 `lpd/dit_dyn.py`，`slurm/lpd_dyn.sbatch`） | **动力学 token**：每个物体 × 每个未来 latent 行一行；内容 = 物体中心所在上下文 token 的嵌入 + 类型向量 + linear(观测到的运动)；位置 = 旋转位置编码里的（该行的时间，起点 + 当前位移估计）；时间步 = 状态噪声水平 s。位移估计 = (1 − s) × 真值（0 < s < 1 时加 0.5 token 抖动）：s = 1 全在起点，s = 0 就是载体。读出：第 20/30/40/50 层的行 → 干净位移 + 是否在画面里。推理：先全在起点读一遍，再把 token 挪到预测位置重读（s = 0.5、0.25）。 |
| 师生蒸馏 | 1393552 `dyn-lora-dis` | 同上 + `--distill 1`：同一片段同样的 token 跑两遍，教师（不回传）视频噪声 0.1–0.4，学生 ≥ 0.9，各读出层的行做 1 − cos 对齐 |
都是 521 段、3000 步、每次验证同时记训练误差（`train_ade`）。冒烟：四组都通过（dyn 两组第一次在最终测试评测时遇到没有物体的测试片段报错，修后重提）。冒烟里未训练的动力学 token（2 段）：放在真值位置时运动处的视频误差 0.039、不给 0.044、放在起点 0.070。
**事先的预期**
- `dstate-lora-hi`：训练误差明显低于 2.0（≤ 1.6），测试 ≤ 2.2；风险是 lr 3e-4 不稳（静止物体误差上升）。
- `dstate-lora-ml`：训练 / 测试都比基线低 0.1 以上才算选层有用。
- `dyn-lora`：关键是 **视频噪声 0.3 时的误差明显低于噪声 1（< 1.5）**——这说明 token 在物体旁边时能“看着未来跟踪”，之前所有读法在这一点上都失败（0.5 和 1 一样）。噪声 1：训练 ≤ 1.8、测试 ≤ 2.2；3 遍 ≤ 1 遍。视频一侧：运动 token 上真值位置 < 起点，且 ≤ 不给。
- `dyn-lora-dis`：若教师确实更准（上一条成立），学生在噪声 1 的训练 / 测试误差比 `dyn-lora` 低 ≥ 0.1；教师不比学生准时蒸馏无效。
- 意外：噪声 0.3 与噪声 1 仍然一样 → RoPE 局部性没有带来跟踪，要查位置单位 / 读出层。
**评价（用户 07:40）**：不只看指标，还要看画面；Physics-IQ Verified 也用来评。已开分支接 Physics-IQ Verified 的视频评测（官方指标 + 对比视频 + 肉眼），先出冻结 H3 和 ctrl-LoRA 两个基线；新增文件，不改在用的脚本。架构页 https://claude.ai/artifact/Dj55YWc4VRGHumW9W3FMog 在旧版下面加了“新版设计”一节（版本 3）。

## M22：跨粒度（用户 2026-12-07 07:50，引一篇论文的 “Cross-Granularity Proxy Training”：模型要能理解不同精细程度的条件——低：空间布局和运动轨迹；中：姿态；高：细粒度几何和交互——而不是依赖某一种固定的条件表示；“我们用 H3 好像也出了一样的问题……多开几个 arm 去尝试；之前的 bridge lora 不要停，接着去做”）
（论文没有搜到原文，按用户贴的那一节理解；要链接。）
**我们这边对应的问题**：bridge-LoRA 只在一种条件上训练（真值状态 + 逐像素轮廓搬运）。测试时条件变粗 / 变差就出问题：40% 的运动物体没有轮廓 → 不动；预测状态有误差；只有平移没有旋转。载体 / 动力学 token 同理：只见过一种粒度。
**粒度的定义（低 → 高）**
| | 粗视频（bridge） | 序列里的 token（载体） |
|---|---|---|
| 低：布局和轨迹 | `block`：整块 token 按物体位移搬 | `centre`：每个物体只有中心一个 token |
| 中 | `mix`：有轮廓的逐像素，没轮廓的按块 | `com`：物体占的全部 token，同一个位移 |
| 高：细几何 | `pix`：沿轮廓逐像素 | `dense`：仿真器的逐 token 位移场（含旋转、形变） |
**代码**：`transport.py` 加 warp `mix`（`warp_pix(..., base=)`；没有仿真 token 标签的集合不再因统计项报错）；`sample.py --tr-warp mix`；`lora_render.py --warp xg`（每步随机 block / pix / mix，验证 pix + mix）；`dit_carry.py --gran xg`（每步随机 centre / com / dense，验证各粒度）。
**已提交（07:45）**
- 1394098 / 1394099 `tr3-mix-com-s70-lorabridge`（真值）/ `…-objx4-t20`（预测）：现有 bridge-LoRA（只见过 pix）直接配 mix 粗视频出片——不训练，先看“没轮廓的物体按块动起来”有没有用。
- 1394100 `lora-bridge-xg`：跨粒度 bridge，521 段、3000 步（对照 = `lora-bridge-pix`）。
- 1394102 `lora-bridge-xg30`：bridge 继续做大——跨粒度 + nvx30 的训练集（原生 30 fps，约 2,000 多段）、6000 步。
- 1394101 `carry-lora-xg`：跨粒度载体。
**事先的预期**
- mix 出片（旧 LoRA）：跟随率 0.64 → ≥ 0.75、物体路程比 0.78 → ≥ 0.85（更多物体动了）；PSNR 可能降一点（块状边缘，旧 LoRA 没见过）：≥ 24.0。意外：PSNR < 23.3（块把画面弄坏、LoRA 修不了）。
- `lora-bridge-xg`：pix 上的验证损失与只训 pix 的相差 < 10%（0.114），mix / block 上明显低于旧 LoRA；配 mix 出片 PSNR ≥ 24.6 且跟随率 ≥ 0.75。
- `carry-lora-xg`：三种粒度下真值载体都比不给低；dense（含旋转）在运动 token 上最低。意外：centre 一个 token 就和 com 一样好（那就用最粗的，状态最容易预测）。
- `lora-bridge-xg30`：验证（nvx30 自己的验证集）单调下降；之后在 mt3sub30 测试集出片，与同集上的不带状态对照比。

### M15 收尾：WISA 扩到约 4,400 段后的结果（数据分支最终报告，2026-12-07 08:00；1382302 / 1382303 完成）
指标 ade68_c（token）；括号里是“÷ 不动”。
| 测试集 | 不动 | 只用 WISA a+b（1,004 段） | 只用 WISA a+b+d（2,900 段） | NVIDIA30 + a+b（4,225） | NVIDIA30 + a+b+d（6,121） |
|---|---|---|---|---|---|
| NVIDIA30（72 段） | 3.160 | — | 2.763 | 1.571 | 1.572（基线 1.543） |
| WISA a（21） | 0.584 | 0.432 | 0.409 | 0.452 | 0.411（0.70） |
| WISA b（233） | 0.492 | 0.339 | 0.325 | 0.355 | 0.322（0.65） |
| WISA d（579，新） | 0.520 | — | 0.346 | — | 0.350（0.67） |
| WISA c（260，隔帧取） | 0.473 | 0.369 | 0.334 | 0.381 | 0.338（0.71） |
| Physics-IQ take-1（172） | 0.821 | 0.736 | 0.701 | 0.769 | 0.716（0.87） |
- 方向余弦（第 68 帧）WISA b：0.66 / 0.72 / 0.60 / 0.73（匀速外推 0.69）；Physics-IQ：0.50 / 0.59 / 0.45 / 0.62。
- Physics-IQ 的重复下限（take-2 当作 take-1 的预测，两次都有效的节点）：0.309，对“不动”0.658；模型 0.575–0.639 → 真实视频上还有一半以上的空间。按类别（模型 ÷ 不动）：Optics 0.67、Magnetism 0.80、Solid Mechanics 0.85、Thermodynamics 0.94、Fluid Dynamics 0.96。
- 混合训练加 d 后选到第 7,400 步，和只用 WISA 一样好：一个模型同时覆盖仿真和真实视频，NVIDIA 只贵 0.03。只用 WISA 仍明显记忆（训练 0.19、测试 0.33–0.35）。
- 数据：`data/wisa/nat/{a 134, b 1,272, c 266（只测）, d 2,752}`、`data/physiq/nat/lpd` 396（只测）；`data/wisa` 共 403 GB。注意：`wisa_clips_native.py` 重跑 a / b 会因 `data/wisa/x2/clips` 已删而失败。
- 预期之外：多 10 倍 WISA 的收益比预估大（0.69，预估 0.75–0.92）；原生帧率下“不动”基线没有变低（部分解释：原生轨迹保留了更多快速运动的节点）。

### M21 第一批读数（第 500 步，2026-12-07 08:25）和一次节点故障
| 运行 | 第 500 步：训练 / 验证（不动 2.95 / 2.26） | 备注 |
|---|---|---|
| `dstate-lora`（基线，只读最后一层） | — / 2.23 | 第 1000 步验证 1.93 |
| `dstate-lora-ml`（读第 20/30/40/50 层） | **2.59 / 1.94** | 500 步就到了基线 1000 步的水平：选层有效 |
| `dstate-lora-hi`（rank 64，lr 3e-4） | 2.96 / 2.24 | 没有更快 |
| `dyn-lora`（RoPE 动力学 token） | 2.93 / 2.23；3 遍 2.23；视频噪声 0.5 / 0.3：2.24 / 2.24 | 还没开始学；每段中位 22 个物体 × 27 行，最多 301 个物体（8,127 行），5.3 秒 / 步 |
- 节点故障：1390316 `dstate-lora-ovf64` 和 1390317 `dstate-lora-long` 同在 dgx011，运行 1 小时 30 分时同时 Bus error（节点问题）。`--exclude` 加上 dgx011，从头重提为 1395886 / 1395887。ovf64 死前：第 1000 步训练误差 1.33（不动 4.38）、验证 2.11，第 1200 步轨迹损失 1.01 仍在降 → 结构能拟合训练集。长训练重提时改用多层读出（`--read-blocks 20,30,40,50`）。

## M23：Physics-IQ Verified 作为成片评测（数字 + 画面）（2026-12-07 09:20；用户：“不只是 metrics 还有 visual；可以使用 Physics IQ verified 去 eval”）
**新文件（只新增，没有改任何已有脚本）**：`lpd/piq_eval.py`（sample / ref / viz 三种模式）、`lpd/piq_agg.py`（标准库汇总，可在登录节点跑）、`slurm/lpd_piq_eval.sbatch`。结果在 `runs/lpd-piq/`（共 2.3 GB：四个出片 run 各 585 MB 的 latent，其余是 jsonl / mp4 / jpg）。
**协议决定**：用我们自己的 rig（384 × 672、17 帧上下文 + 90 帧生成、空 prompt——LoRA / 载体都是在这个布局里训练的）续写“第 16 帧 = 切换帧”的片段，再按 `h3eval_ctx/protocol.py` 的规则映射到官方布局（16 FPS，第 k 帧在切换帧后 k/16 秒，324 × 576，H.264 crf 12），用官方的四个指标和 Verified 公式打分。指标函数从官方仓库逐行移植（环境里没有 pandas，官方模块无法 import）：生成视频的掩码 = 官方的背景差分（阈值 10、5×5 开闭、mp4v 写出再读回），真实掩码用官方提供的，全部在真实视频 1/4 尺寸上算；每个视角 = 三个 IoU / 物理方差、方差 MSE / MSE，各自截到 [0, 1] 后取平均，×100，198 个视角平均。
**与官方协议 / h3eval-v1（基础 H3 49.92）的差别——所以数字只能在 LPD 各臂之间比，不能和 49.92 比**：(1) 只有 90 帧生成 → 官方 80 帧里只有前 60 帧（24 fps 片段，3.75 秒）或前 48 帧（原生 30 fps 片段，3.0 秒）；**所有项（包括 take-1 对 take-2 的物理方差）都在同一段上算**。(2) 384 × 672 而不是 512 × 896。(3) 没有文字 prompt、没有关键帧（rig 是空 prompt 的 t2va 布局；h3eval-v1 的 prompt 里写明“场景里只有所述装置和动作、固定机位”）。(4) 24 fps 上下文取最近源帧（`data/physiq/clips`，和训练 LoRA 的 NVIDIA 片段同一形式），不是线性混合的 24 fps。
**两个时间基**：`p24` = `data/physiq/clips`（24 fps）；`nat` = `data/physiq/nat/clips`（连续 30 fps 源帧，真实视频状态模型和 PIQ 轨迹 / 特征用的片段，状态臂必须用它）。
**参考值（同一把尺子）**：real2 = 把真实的 take-2 当作“生成视频”；vae = 真实 take-1 经过 rig 的 VAE 往返（rig 的上限）；static = 切换帧重复（什么都不动）。布局核对：片段映射到官方布局后对官方 16 FPS 测试视频的 MSE 0.00029（take-1 对 take-2 是 0.0017）→ 时间和空间都对齐。
| run（198 个视角） | p24（前 60 帧）分数 | nat（前 48 帧）分数 | PSNR（p24） | 生成 / 真实的运动像素占比（p24） |
|---|---|---|---|---|
| vae（真实 take-1 过 VAE，上限） | 78.83 | 79.78 | 38.99 | 0.0069 / 0.0067 |
| real2（真实 take-2） | 77.20 | 77.04 | — | 0.0071 / 0.0067 |
| static（不动） | 29.07 | 27.99 | — | 0 / 0.0067 |
| 冻结 H3（不带状态，空 prompt） | **29.84** | **31.54** | 21.75 | **0.0484** / 0.0067 |
| H3 + ctrl-LoRA（NVIDIA 上普通微调） | **44.73** | **45.69** | 26.50 | 0.0093 / 0.0067 |
配对差（ctrl − 冻结，按 66 个场景自助法）：p24 +14.89 分 [+10.05, +20.38]，145 个视角变好 / 50 个变差；nat +14.15 [+9.29, +19.61]。按类别（p24，冻结 → ctrl；上限 vae）：固体力学 28.9 → 46.6（85.4），流体 35.9 → 44.1（79.5），光学 26.9 → 29.7（48.5），磁 13.6 → 45.3（72.6），热 30.8 → 63.9（76.8）。
- 注意上限只有约 79：真实视频自己映射到 324 × 576 后重新算掩码，就已经和官方提供的真实掩码不完全一致——这是官方协议本身的性质。
- **冻结 H3 在我们的 rig 里只有“不动”的水平（29.8 对 29.1）**，生成视频里的运动像素是真实的 7 倍。看画面就知道原因（下）。它不是 h3eval-v1 里 49.92 的那个基线（那个有 prompt 和关键帧）。
**肉眼（`runs/lpd-piq/_viz_p24/`：5 类共 8 个场景；`_viz_p24_solid/`：固体力学 6 个；每个场景一个 mp4（真实 | 冻结 H3 | ctrl-LoRA，24 fps）和一张 jpg（列 = 第 16 / 40 / 64 / 88 / 106 帧））**
- **冻结 H3 最大的毛病是凭空出现人手 / 人**：magnet-wrench 里一只手伸进来掀开黑盖子露出食物；paper-fall-water 里夹子飞走、两只手拿着夹子伸进碗里；silk-cover 背景里出现一个人；double-cradle 里夹子自己伸过去拨球。没有 prompt 约束“场景里只有装置”时它会续写成“有人来操作”，这解释了 7 倍的运动像素和接近“不动”的分数。物理本身有对的：weight-on-paper 壶铃把纸杯压扁并立住（接近真实），magnet-domino、两个转台光学场景基本正确；match-blows-balloon 火苗有了但气球没爆；liquid-overfill 什么都没发生。
- **ctrl-LoRA 把人手去掉了（机位和场景保持不动），这是 +15 分的主要来源；但它把 NVIDIA 仿真的“刚体玩具物理”带了进来**：weight-on-paper 壶铃侧翻倒下、纸杯完好地被挤开（真实是压扁）；light-on-mug-block 转台上的杯子翻倒滚落（真实只是随转台转）；match-blows-balloon 火柴棍像自由刚体一样垂下去、气球不爆；double-cradle 小球碰撞后散落、像没有绳子约束；liquid-overfill 杯子本身“化”成一滩红色（物体恒存错误）；paper-fall-water 纸团落进碗里是对的，但夹子的橙色部件掉了下来、上方又多出一个纸团。solid-ball-peakaboo 两个版本都把篮子提起来了，但下面没有球（上下文里看不到球，谁也猜不到）。
- 结论：在真实视频上，“只在 NVIDIA 片段上微调”主要学会了“没有人、镜头不动”，不是学会了物理；它引入的刚体先验在形变、流体、约束（绳、转台）场景是错的。**之后带状态的臂要和 ctrl-LoRA（45）比，而不是和冻结 H3（30）比**，否则会把“去掉人手”的收益算到状态头上。
**带状态的臂还缺什么（脚本已留好接口，没跑）**：`MODE=sample NAME=carry-nat TIME=nat ARGS="--carry <dit_carry 检查点> --fields <npz>"`，npz 里每个 stem（`piq_<sid>_t1`）一个 (90, 252, 2) 的 token 位移场。
1. 检查点：`runs/lpd-carry/carry-lora/ckpt.pt`（在训练；只在 NVIDIA 24 fps 片段、仿真器的物体归属场上训练过）。
2. 位移场的来源：(a) 真值上限——`data/physiq/nat/lpd/tracks.npz` 的 `D`（396 × 90 × 252 × 2，原生 30 fps 片段上每个 token 的光流链轨迹）配 `valid` / `moving`，只差一个十来行的导出（需先核对它是“从该 token 出发的物质的位移”这个约定）；(b) 预测——用 WISA 训练的真实视频状态模型（`runs/lpd-obj/id30-obj-h3ctx-hist-wnat-abd-only`、`…-x4-wnat-abd`）在 PIQ 上的预测，`train_obj.py` 目前只打分、不导出预测场，要加一个导出选项。两者都在 nat 时间基上，所以对照是 base-nat 31.5 / ctrl-nat 45.7。
3. bridge-LoRA 臂在 PIQ 上跑不了：它要按物体轮廓逐像素搬运，真实视频没有 mask16。
用法：`MODE=sample NAME=<run> TIME=p24|nat [ARGS=…] SHARD=i/n sbatch --export=ALL --exclude=dgx003,dgx013 slurm/lpd_piq_eval.sbatch`（每个视角约 44 秒，2 个分片约 75 分钟）；`python3 lpd/piq_agg.py --base ctrl-nat <run> …`；`MODE=viz NAME=_viz_x TIME=… ARGS="--runs run=标签,run=标签 [--cat Solid_Mechanics] --nviz 8"`（标签里的空格写成 `_`）。

## 2026-12-07 09:30 一批结果：选层有效、动力学 token 没在学（在预期之外，已分析并改版）、混合粒度出片、read 版出片
### M21 读数（训练 32 段 / 验证 32 段，token；不动：训练 2.95 / 验证 2.26）
| 运行 | 第 500 步 训练 / 验证 | 第 1000 步 | 第 1500 步 | 第 1500 步、视频噪声 0.7 时的验证 |
|---|---|---|---|---|
| `dstate-lora-ml`（读 20/30/40/50 层） | 2.59 / 1.94 | 2.20 / 1.63 | **1.95 / 1.71** | **1.39** |
| `dstate-lora-hi`（rank 64，lr 3e-4） | 2.96 / 2.24 | 2.63 / 1.92 | 1.98 / 1.63 | 1.63 |
| `dyn-lora`（RoPE 动力学 token v1） | 2.93 / 2.23 | 2.89 / 2.22（3 遍 2.18；噪声 0.5 / 0.3：2.23 / 2.24） | — | — |
| `dyn-lora-dis`（+ 蒸馏） | 2.92 / 2.23 | 2.92 / 2.27（3 遍 2.53） | — | — |
- 基线 `dstate-lora`（只读最后一层）3000 步：训练 2.01 / 测试 2.24。`dstate-lora-wm30`（运动 token 损失 ×31）完成：**测试 2.258 / 训练 2.013**，与基线一样；视频仍不读状态行（运动 token 上 0.0802 / 0.0807 / 0.0807）→ 加权没有用，结束。
- **选层**：1500 步已到基线 3000 步的训练误差；而且视频噪声 0.7 时验证 1.39 < 噪声 1 的 1.71 —— 多层读出的状态行第一次“看着未来”读得更准（此前所有读法 0.5 和 1 一样）。跟踪能力来自选层，不是来自 RoPE。
- **学习率 + 容量**：前 1000 步慢，1500 步追上（训练 1.98）；代价是视频的 flow-matching 误差高一点（0.084 对 0.078）。
- **动力学 token v1：1000 步没学（预期之外）**。训练误差 = 不动；未来可见时也不变好；蒸馏版一样。
  - 分析：v1 让坐在“起点 + 当前估计”的 token 读出**总位移**。旋转位置编码给 token 的是相对于**自己**的偏移（= 真值 − 当前估计），总位移还需要它自己的偏移这个数，而它没有这个数。一半的训练步（s < 1）在逼它学一个它算不出来的量。另外 s = 1 时 token 都放在起点 = “留在原位”的载体，冻结 H3 把它读成“物体没动”，视频误差被推高（第 50 步 fm 0.73，状态行版 0.28），LoRA 前几百步在修这个。
  - 改版 `--resid 1`（v2）：读出 = 当前估计 + 修正量；0 < s < 1 时当前估计 = (1 − s) × 真值 + s × 1.5 token 噪声。
- 新开 4 组（09:24）：1397756 `dyn2-lora`（v2）；1397757 `dyn2-lora-ovf64`、1397758 `dyn-lora-ovf64`（v2 / v1 各在 64 段上过拟合，分清“结构学不了”还是“学得慢”）；1397759 `dstate-lora-mlhi`（选层 + rank 64 + lr 3e-4）。
- **事先的预期**：`dyn-lora-ovf64`（v1）第 1000 步训练误差仍 > 2.5（不动 4.38）→ v1 结构本身学不了；`dyn2-lora-ovf64` 第 500 步 ≤ 2.2、第 1000 步 ≤ 1.5（状态行版 1.99 / 1.33）；`dyn2-lora` 第 1000 步验证 ≤ 2.0，且噪声 0.3 比噪声 1 低 ≥ 0.2，3 遍 ≤ 1 遍；`dstate-lora-mlhi` 第 1500 步训练 ≤ 1.8、验证 ≤ 1.6。v2 的 ovf64 也学不动 → 问题不在读出目标，要查行的内容 / 时间信息。

### M22 混合粒度粗视频 + 现有 bridge LoRA（预测状态，73 段）；M17 read 版出片
| 版本 | PSNR | 物体位置误差（真实视频 3.64） | 跟随比例 | 没被覆盖的运动 token |
|---|---|---|---|---|
| 逐像素 + bridge，预测状态（之前） | 23.29 | 3.98 | — | — |
| **混合粒度 + bridge，预测状态**（1394099） | 23.20 | 3.98 | 0.65 | 0.60 |
| read 版 LoRA，真值状态（1387673） | 23.16 | 4.47 | 0.44 | 0.74 |
| read 版 LoRA，预测状态（1387674） | 23.09 | 4.44 | 0.41 | 0.72 |
- 混合粒度在预测状态下与逐像素打平（真值状态那组 1394098 还在跑，冒烟 2 段：跟随 0.86，×0 → 0.06，×1.5 → 1.01）。
- read 版：×0 路径比 0.985、×1.5 0.999 —— 完全不读状态（与预期一致），位置误差与不带状态的普通 LoRA（4.51）一样。read 接口到此结束。
- 载体 `carry-lora` 第 2500 步：噪声 0.98 真值 / 不给 / 留在原位 0.090 / 0.121 / 0.142；0.9：0.062 / 0.063 / 0.072。出片已排队（1397760 真值、1397761 预测，等训练结束）。`carry-lora-xg` 第 1000 步（0.98）：整个物体 0.098、只有中心 0.106、逐 token 0.105、不给 0.122。
- 1394098（混合粒度，**真值状态**）完成：PSNR 24.41（逐像素 24.58）、位置误差 3.73（3.70）、跟随 0.66（0.64）、×0 路程比 0.01、×1.5 1.06。预期（跟随 ≥ 0.75、PSNR ≥ 24.0）只达到 PSNR：只见过逐像素条件的 LoRA 用不上整块条件；有轮廓的 4 个场景数字完全一样，差别只在没轮廓的场景（PSNR 低 0.4–0.7）。真正的检验是跨粒度训练的 `lora-bridge-xg`。
- **肉眼**（`runs/lpd-s1/_montage10/cell{0..7}.png`，行：真实 / lora-ctrl / 逐像素真值 / 混合真值 / 混合预测）：物体下落场景里真值状态的两版几乎一样，椅子成了发虚的碎片、沙发被拉变形（不带状态的版本画面更清楚但运动不对）；遮挡场景真值状态两版球的位置都对。**混合 + 预测状态在遮挡场景里出现一大片灰色拖影**：状态模型把静止的大圆柱误判为运动，整块搬运把它拖过了画面（逐像素版里这个物体没有轮廓、不会被搬，所以以前看不到这个误报）。粗粒度条件会把状态的误报直接暴露出来 → 预测状态要有“动 / 不动”的把关（阈值 2.0 不够）。
- 1397801 `carry-lora-30`（09:28）：载体 LoRA 在原生 30 fps 的 nvx30 上训练 6000 步，给 Physics-IQ / WISA（30 fps 时间基）用。
- M23-2 分支（09:30 开）：把载体 token 接到 Physics-IQ（先导出跟踪得到的“真值”位移场并核对约定；对照：同一个 LoRA 不给载体、位移 ×0），出分数和对比视频。
- 看板已更新（milestones v32 / tasks v32 / results v26）。

## M23-2：带状态的版本（载体 token）接到 Physics-IQ Verified 上（分支，2026-12-07 09:45 起）
**做法**
- 状态 = “跟踪出来的真值”（oracle）：真实视频没有仿真器，用 `lpd/wisa_tracks.py`（链式 DIS 光流 + 前后向检查）量出第 16 帧每个 token 里的材料此后 90 帧的位移。它用了真实的未来帧，所以是上限检验（“状态对了，H3 在真实视频上跟不跟”），不是预测。
- 时间基准：只有原生 30 fps 的 Physics-IQ 轨迹缓存（`data/physiq/nat/lpd/tracks.npz`）；24 fps 的那份在 02:13 随重采样特征一起删了。现有载体 LoRA（`carry-lora`）是 24 fps NVIDIA 片段训练的 → 给 24 fps 片段（`data/physiq/clips`）重跑了同一个跟踪器（1397802，CPU，只重建 `data/physiq/lpd/tracks.npz`，63 MB）。30 fps 的载体 LoRA（1397801 `carry-lora-30`）训完后用 `fields_nat.npz` + `TIME=nat`，命令见本节末尾。
- 新文件 `lpd/piq_fields.py`（`export`：tracks.npz → `runs/lpd-piq/fields_<p24|nat>.npz`，每个 take-1 片段一份 (90, 252, 2) 位移场 + (90, 252) 有效标记 + 帧率；`rows`：按有效标记造载体行）和 `slurm/lpd_piq_fields.sbatch`。`lpd/piq_eval.py` 加 `--state true|none|x0`，并断言“片段 / 位移场 / 载体 LoRA 训练集”三者帧率一致。
- 约定检查（在画面上做，不靠读代码）：对被搬动的 token，把第 16 帧的 32 px 小块和未来帧在 +D、−D、x/y 互换、原位四个位置的小块比较，+D 必须赢（≥ 60%），否则任务直接失败。
- 与训练时的差别：训练用仿真器的刚体场（一个物体的所有 token 同一个位移，精确）；这里每个 token 是自己量出来的位移（含转动 / 形变，物体边缘的 token 可能跟着背景走）。轨迹丢失（遮挡、模糊、出画）之后该 token 不再放载体。第 16 帧之后才进画面的东西没有 token，状态表达不了。
- 三组（各 198 个视角、30 步、种子与基线相同）：(a) 载体 LoRA + 真值位移场；(b) 同一个 LoRA 不放载体（把 LoRA 本身的作用和状态的作用分开）；(c) 同样的 token 但让它们留在原位（×0）。

**事先的预期**（看结果之前写的）
- (b) 不放载体 ≈ 普通微调 LoRA（44.7；相差 3 分以内）：两者都是在同一批 NVIDIA 片段上用同一个目标训的 LoRA。
- (a) 真值状态比 (b) 高 ≥ 3 分（配对区间不含 0），空间 IoU 三项上升 —— 如果 H3 在真实视频上也跟载体走。风险：每段被搬动的 token 很少（原生缓存里每段约 9 个运动 token），而且 LoRA 只见过刚体场。
- (c) ×0 比 (b) 低 ≥ 2 分，向静止画面（29.1）靠。
- 肉眼：(a) 里物体应该走到跟踪所指的位置；不该出现人手；NVIDIA 刚体玩具式的错误物理（壶铃侧翻等）应减少，因为运动被状态定住了。
- 预期之外：(a) ≤ (b)（状态在真实视频上没被跟随）；或 (b) 与普通微调相差 > 5 分。出现就停下来分析。

### 2026-12-07 09:52 读数补记（更正：动力学 token v1 不是“学不了”，是起步晚）
| 运行 | 步 | 训练 / 验证（不动 2.95 / 2.26） | 未来可见时的验证 |
|---|---|---|---|
| `dyn-lora`（v1） | 1500 | 2.60 / **1.86**（3 遍 1.84） | 噪声 0.5 / 0.3：2.06 / 2.06（**反而更差**） |
| `dstate-lora-ml` | 2000 | 1.71 / 1.47 | 噪声 0.7：1.24 |
| `dstate-lora-hi` | 2000 | 1.72 / 1.44 | 噪声 0.7：1.49 |
| `dstate-lora-ovf64`（64 段） | 1000 | 1.29（不动 4.38）/ 2.32 | — |
- v1 在 1000 步的平台之后开始学（基线状态行也是 500 步平台后才动）。所以 09:30 写的“v1 学不了”说早了；“读总位移 vs 读修正量”的解释还没有证据，要看两个 ovf64 和 `dyn2-lora` 的对比。
- 但关键检验是反的：未来可见时更差（2.06 对 1.86）。多层读出的状态行在同一检验上是正的（1.24 对 1.47）。token 放在起点时没有在“跟踪”可见的未来。
- `carry-lora` 完成（1388126，4 h）：噪声 0.9 运动 token 真值 / 不给 / 留在原位 / ×1.5 = 0.0618 / 0.0629 / 0.0728 / 0.0678（训练前 0.142 / 0.076 / 0.319）。出片 1397760（真值）、1397761（预测）09:49 开始。

### 2026-12-07 10:14 过拟合检查否定了我的假设（动力学 token “读修正量”版更慢）；转向：在见效的选层上加蒸馏 + 读出层对比
| 64 段过拟合，第 500 步（不动 4.38） | 训练 | 验证（不动 2.26） |
|---|---|---|
| 状态行（`dstate-lora-ovf64`） | 1.99 | 2.45 |
| 动力学 token v1（`dyn-lora-ovf64`） | 2.30 | 2.95 |
| 动力学 token v2 读修正量（`dyn2-lora-ovf64`） | **3.80** | 3.46 |
- 预期是 v1 学不动、v2 ≤ 2.2；实际相反。v1 能拟合（比状态行略慢），v2 更慢。521 段上 `dyn2-lora` 第 500 步 2.945 / 2.223，与 v1 一样。
- 为什么 v2 更差：s < 1 的训练步里，token 被放到“(1 − s) × 真值 + 1.5 s × 噪声”，目标是“真值 − 所在位置”。token 并不知道自己被挪了多少（这一点和原来的判断一样），所以噪声那一项对它是不可约的目标噪声，占一半训练步，把梯度淹了。v1 的目标是总位移，不含这项噪声。结论：**“token 能从旋转位置编码里读出自己相对物体的偏移”这个前提目前不成立**；v1 的问题只是起步晚，不是目标定义。
- 处理：取消 1397756 `dyn2-lora`、1397757 `dyn2-lora-ovf64`。`dyn-lora`、`dyn-lora-dis`、`dyn-lora-ovf64` 跑完留作对照。
- 新开（都在状态行 + 多层读出上，`dit_state.py` 加了 `--distill`）：
  - 1398188 `dstate-lora-ml-dis`：师生蒸馏。多层读出的状态行在未来可见时确实更准（噪声 0.7：1.24，对 1.47），所以这里**有教师**；动力学 token 那组没有。视频噪声 ≥ 0.9 的步，同一段同一状态行在噪声 0.1–0.4 下无梯度再跑一遍，各读出层的行做 1 − cos，权重 0.5。
  - 1398189 / 1398190 / 1398191 `dstate-lora-r20 / r30 / r40`：读出层对比（20+50、30+50、40+50），看运动信息在哪一层。
- **事先的预期**：`ml-dis` 第 1500 步训练 ≤ 1.85、验证 ≤ 1.60（`ml`：1.95 / 1.71）；dis 项前 200 步不应掉到接近 0（掉到 0 = 行不再看视频，塌缩）。读出层对比：某一组第 1000 步验证 ≤ 1.75（四层一起 1.63，只读最后一层 1.93）；按以前探针的经验猜 30 或 40 最好。

**真值位移场的质量（看成片结果之前，10:25）**
- 约定检查通过（198 个 take-1 片段里有被搬动 token 的 186 段、位移 ≥ 1 token 的 510 个 token×帧）：+D 位置的小块最像的占 66%，−D 8%，x/y 互换 7%，原位 19%；平均灰度差 +D 21 对 40–53。原生 30 fps 那份：69% / 7% / 7% / 16%。方向、x/y 顺序、token 顺序没问题。
- 第一次跑 24 fps 时任务失败在我自己定的门槛上（抽 24 段时 +D 59.4% < 60%）：门槛是随手定的，约定本身是对的（−D 和互换各 4%）。改成“+D ≥ 3 ×（−D、互换）且是最常赢的”，并改为全量检查、按类别列表。
- **按类别差别很大**：固体力学 +D 赢 73.5%（原位 14%）；光学 42%（原位 34%）；流体 29%（原位 45%）。光流在流体、光影上量不出“材料去了哪”，这两类的“真值状态”本身不可靠。
- 每段被搬动的 token：中位 11、平均 19.7、最多 112；12 段一个都没有（状态为空，等于不放载体）。到第 90 帧还跟得住的只有 53%；快速运动的丢得更早（例：`ball-and-block-fall` 36 个 token × 27 行里 80% 的行因轨迹丢失没有载体）。1 段（`piq_0159_t1`）全局运动 0.39 token，其余 < 0.25。
- 冒烟（6 步、2 个视角）三组都通过，载体行在真实视频上能跑；`carry-lora` 用的是第 3000 步的最终权重。

**结果（11:25；198 个视角，24 fps 片段，前 60 个协议帧 = 3.75 秒；分数 ×100；1397868–1397873 全部完成，载体 LoRA = `carry-lora` 第 3000 步）**
| 版本 | 分数 | 空间 | 加权空间 | 时空 | MSE | PSNR | 运动像素占比（真实 0.0067） |
|---|---|---|---|---|---|---|---|
| 普通微调 LoRA（`ctrl-p24`，之前） | 44.73 | 49.3 | 39.0 | 45.6 | 44.9 | 26.50 | 0.0093 |
| (b) 载体 LoRA，不放载体（`carry-p24-none`） | 44.54 | 48.5 | 38.6 | 45.6 | 45.5 | 26.59 | 0.0104 |
| **(a) 载体 LoRA + 跟踪出的真值状态**（`carry-p24-true`） | **49.15** | 53.8 | 43.9 | 50.0 | 48.9 | 26.98 | 0.0093 |
| (c) 同样的 token 留在原位 ×0（`carry-p24-x0`） | 35.81 | 30.4 | 23.2 | 46.9 | 42.8 | 25.91 | 0.0050 |
| 参考：冻结 H3 29.84，静止画面 29.07，真实视频经 VAE 78.83 | | | | | | | |
- 配对差（按 66 个场景自助抽样的 95% 区间）：(b) − 普通微调 **−0.18 [−2.00, +1.69]**；(a) − (b) **+4.61 [+2.24, +7.04]**（91 个视角更好 / 58 个更差）；(a) − 普通微调 +4.42 [+1.36, +7.56]；(c) − (b) **−8.73 [−12.03, −5.81]**。
- **三条预期都成立**：LoRA 本身不带来差别；状态带来 +4.6；让 token 留在原位掉 8.7。H3 在真实视频上也跟着载体走。
- 按类别 (b) → (a)：固体力学 48.3 → **55.0**（114 个视角）；流体 39.5 → 42.1；光学 29.6 → 32.4；磁 42.5 → 37.3（只有 6 个视角）；热 63.5 → 63.3。收益集中在真值场可靠的固体力学。
- 按被搬动 token 的数量：1–5 个 +1.5（37 个视角）；6–15 个 +5.8；16–40 个 +5.2；41 个以上 +6.6（PSNR 20.58 → 22.03）。没有被搬动 token 的 12 个视角 (a) 与 (b) 逐位相同（确定性检查）。全体 token×行里只有 62% 有载体，其余因轨迹丢失而空着。
- 66 个场景里 25 个提高 > 2 分，10 个下降 > 2 分。最好：stable-blocks +33.8、ball-hits-duck +29.1、rolling-reflection +25.2、weight-on-paper +23.9；最差：blow-balloon −19.5、light-on-mug −10.7、light-on-statue −8.4、magnet-wrench −6.7。

**肉眼（14 个场景的五联视频都已生成，看了其中 9 张截图）**
- **状态定住了位置，而且去掉了 NVIDIA 刚体玩具式的错误**：`weight-on-paper` 壶铃竖直落下压扁纸杯并立住（普通微调是侧翻；真值状态版位置与真实一致，只是提手变形）；`light-on-mug-block` 杯子留在转台上跟着转、影子也跟着变（普通微调和不放载体都是杯子从转台上掉下去）；`solid-ball-peakaboo` 篮子升到画面顶部并停住，和真实一样（不放载体时篮子直接飞出画面）；`magnet-domino` 骨牌跟着转台走到对的位置。
- **×0 是真的被定住**：壶铃停在纸杯上不落、茶壶不转、篮子不升。
- **平移载体表达不了“转过去”**：`ball-behind-rotating-paper` 白纸本来会转（不放载体时转了一部分），给了状态反而一动不动（0.18 → 0.03）；`light-on-statue` 雕像应转到背面，给了状态后停在正面、影子变形（0.28 → 0.21）。原因：载体是第 16 帧外观的干净 token，只能被搬到别处；物体绕竖轴转时外观在变、位移却很小，载体等于在说“保持这个样子”。`teapot-rotates` 不受影响（转动本来就对）。
- **流体没有变对**：`liquid-overfill` 给不给状态都是从上方倒下一股液体（真实是从瓶底漏出），分数上升（0.53 → 0.72）是蒙版重合，不是物理变对。
- **状态表达不了的**：`double-cradle` 牛顿摆仍然不对（只有 8 个被搬动 token、117 行）；`solid-ball-peakaboo` 篮子下面的球仍然没有（第 16 帧看不见的东西没有 token）。
- 所有版本都没有再出现人手。

**与正式协议的差别 / 没有核实的**
- 分数沿用上一节的移植版指标（未与官方脚本数值对拍；只有前 3.75 秒；384×672；无文字提示），只能在我们自己的版本之间比。
- 状态是用真实未来帧跟踪出来的，是上限检验，不是预测。
- 载体 LoRA 只在 NVIDIA 仿真的刚体场上训过；这里给的是逐 token 的跟踪场。`carry-lora-xg`（训练时也见过逐 token 场，约 12:00 训完）更对口，值得用同样三组再跑一遍。
- `piq_agg.py` 重写了 `ctrl-p24` / `base-p24` / `ref-p24` 的 `scores.json`（数值不变）。`data/physiq/lpd/` 重新出现，但只有 `tracks.npz` + `tracks_qa.json`（63 MB）。`runs/lpd-piq/` 现在 4.1 GB。

**文件**
- 新：`lpd/piq_fields.py`、`slurm/lpd_piq_fields.sbatch`；改：`lpd/piq_eval.py`（`--state`、位移场有效标记、帧率断言）。没有动 `dit_carry.py` 等在用脚本。
- `runs/lpd-piq/fields_p24.npz`、`fields_nat.npz`（+ `.json`：每段被搬动 token 数、约定检查按类别）；`runs/lpd-piq/carry-p24-{true,none,x0}/`（潜变量、逐视角记录、`scores.json`）；`runs/lpd-piq/_viz_p24_carry/`（8 个场景）和 `_viz_p24_carry_solid/`（6 个固体力学场景）：每个场景一个 mp4（真实 | 普通微调 | 载体 LoRA 不放载体 | + 真值状态 | 留在原位）和一张截图。

**30 fps 载体 LoRA（1397801 `carry-lora-30`）训完后的命令**（原生 30 fps 片段，前 48 个协议帧；基线 `ctrl-nat` 45.69 已有）
```
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; CK=$DW/runs/lpd-carry/carry-lora-30/ckpt.pt; FL=$DW/runs/lpd-piq/fields_nat.npz
for st in true none x0; do for sh in 0 1; do
  if [ $st = none ]; then AR="--carry $CK --state none"; else AR="--carry $CK --fields $FL --state $st"; fi
  MODE=sample NAME=carry-nat-$st TIME=nat SHARD=$sh/2 ARGS="$AR" sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-piq-carry-nat-$st-$sh srcfield/slurm/lpd_piq_eval.sbatch
done; done
python3 srcfield/lpd/piq_agg.py --base ctrl-nat carry-nat-none carry-nat-true carry-nat-x0
```
`piq_eval.py` 会拒绝帧率不一致的组合（片段 / 位移场 / 载体 LoRA 的训练集）。

**预测状态那一组还缺什么**
1. 30 fps 的载体 LoRA（上面这个，在训）。
2. 真实视频状态模型（`runs/lpd-obj/id30-obj-h3ctx-hist-wnat-abd-only` 或 `…-x4-wnat-abd`，输入特征 `data/physiq/nat/lpd/feat_h3ctx_l19/29/39.npy` 已有）把预测结果导出成同样的 npz：每个 `piq_<sid>_t1` 一份 (90, 252, 2) 位移场 + `__valid`（预测没有“丢失”，全真）+ `__fps__` = 30。`train_obj.py` 目前只打分、不导出，需要加一个导出选项（那是主线在用的脚本，分支没有动）。
3. 然后同样三组 + 配对差。预测版不会比这里的 +4.6 高：这里的状态用了真实未来。
4. 表达力上的缺口（转动、新进入画面的东西、流体）不是换成预测状态能解决的，要靠状态本身带外观 / 转动（跨粒度的逐 token 场或可见性）。

## 2026-12-07 11:30 一批最终读数；两处更正；集群维护

**集群维护**：`scontrol show reservation` 显示全部节点 2026-12-08 08:00 → 2026-12-10 23:59 维护。时间上限跨过明早 8 点的作业不会启动。现在在跑的都能在此前结束（`dstate-lora-long` 约 21:45，`carry-lora-30` 上限 23:28，`lora-bridge-xg30` 上限 21:45）。新作业的 `--time` 必须保证在 08:00 前结束。

### M21 状态行：选层 / 大学习率的最终结果（521 段训练，73 段测试，单位 token；不动：测试 3.444，训练子集 2.949）

| 组 | 测试，只看上下文 | 测试，未来部分可见 0.9 / 0.7 / 0.5 | 训练子集 | 验证（32 段）1.0 / 0.7 |
|---|---|---|---|---|
| `dstate-lora`（只读最后一层，基线） | 2.237 | 约 2.24（不变） | 2.008 | 1.444 / 1.480 |
| `dstate-lora-ml`（读 20/30/40/50 层） | 2.183 | 2.030 / 1.915 / 1.905 | 1.998 | 1.409 / 1.230 |
| `dstate-lora-hi`（rank 64，学习率 3e-4） | 2.186 | 2.083 / 1.995 / 2.033 | 1.893 | 1.395 / 1.361 |
| 小状态模型（H3 外面） | 1.97 | — | — | — |

**更正（我 09:30 的说法偏乐观）**：选层在"只看上下文"这个真正要用的条件下只把测试误差从 2.24 降到 2.18，训练误差没变（2.00）。它真正带来的是"未来部分可见时能读得更准"（0.7：1.92 对 2.24）——也就是有了教师，但学生（只看上下文）还没因此变好。小状态模型 1.97 仍然领先。

- `dstate-lora-mlhi`（选层 + 大学习率）：第 500 / 1000 / 1500 步训练 2.90 / 2.45 / 2.06，验证 2.17 / 2.00 / 1.75。**预期（1500 步训练 ≤ 1.8、验证 ≤ 1.6）没达到**，不比单独任何一组好：大学习率推迟起步，选层的早期优势被抵消。
- `dstate-lora-ml-dis`（选层 + 师生蒸馏）：第 500 步 2.68 / 1.99（`ml` 是 2.59 / 1.94）；蒸馏项 0.33 → 0.16，没有塌到 0。还要看 1500 步。
- 读出层对比，第 500 步训练 / 验证：`r20` 2.92 / 2.20，`r30` 2.88 / 2.16，`r40` 2.52 / 1.92；四层全读 2.59 / 1.94，只读最后一层验证 2.23。**早期的增益来自第 40 层**，20 和 30 层在 500 步时没有贡献。
- `dstate-lora-ovf64`（64 段过拟合）：训练 1.99 / 1.29 / 0.84 / 0.65 / 0.55（第 500…2500 步），验证 2.45 / 2.32 / 2.23 / 2.34 / 2.37（不动 2.264）。能背下 64 段，但一点都不迁移。
- `dstate-lora-long`（选层，12000 步）：第 1000 / 2000 步训练 2.37 / 1.76，验证 1.86 / 1.55（0.7：1.53 / 1.33）。

### M21 动力学 token 原版：第二次更正（我 10:20 说"RoPE 这条路暂时没有证据支持"，说早了）

`dyn-lora`（v1）起步晚（前 1000 步不动），之后追上并超过状态行：

| 步数 | 训练 | 验证，1 遍 | 验证，3 遍 | 未来可见 0.5 / 0.3 | 成片对 token 位置的反应：真值 / 留在起点 / 不放 |
|---|---|---|---|---|---|
| 1500 | 2.60 | 1.86 | 1.84 | 2.06 / 2.06 | 0.0832 / 0.0922 / 0.0797 |
| 2000 | 2.07 | 1.48 | 1.60 | 1.87 / 1.90 | 0.0816 / 0.0893 / 0.0791 |
| 2500 | 1.98 | **1.355** | 1.61 | 1.65 / 1.70 | 0.0815 / 0.0892 / 0.0789 |

同一步数的状态行验证是 1.51（基线）/ 1.44（选层）。三点：

1. **只看上下文的预测，动力学 token 现在是 DiT 内部几种写法里验证误差最低的**（32 段验证，噪声大，等 3000 步的测试数）。
2. **成片对 token 的位置有反应**：token 留在起点时运动 token 上的视频误差高 9%（0.0892 对 0.0815）。状态行那边三种情况完全一样（0.0762 / 0.0762 / 0.0753），视频不看它。这是 DiT 内部状态第一次被视频支路读到。但"不放 token"仍然最好（0.0789）——token 目前对视频是轻微干扰，还不是帮助。
3. **两处反常**：多遍细化更差（3 遍 1.61 对 1 遍 1.36）；未来可见时更差（1.65 对 1.36）。
   - 多遍更差，我的解释（未验证）：训练时后几遍的 token 只见过"真值附近"的位置，推理时放的是自己的预测，分布不一致。→ 新开 `dyn-lora-sc` 检验。
   - 未来可见时更差：0.5 的数一直在降（2.06 → 1.87 → 1.65），比 1.0 的落后约 500 步，可能只是还没学到；`dyn-lora-ovf64` 里它是反过来的（见下）。先不下结论。

- `dyn-lora-ovf64`（64 段）：第 1000 / 1500 步训练 1.78 / 1.07，验证 1.98 / 2.07，未来可见 0.5：1.76 / 1.59。**同样 64 段，状态行的验证是 2.2–2.4（不比"不动"好），动力学 token 是 2.0，未来可见时 1.6**——位置放在 RoPE 里的写法迁移得更好。
- `dyn-lora-dis`（+ 蒸馏）：第 2000 步 2.21 / 1.73，比不加蒸馏慢（2.07 / 1.48）。蒸馏在这条线上目前是负作用（这里教师并不比学生好，符合预期）。
- 改版 v2（读修正量）仍然是否定的，不恢复。

**新开**（都要在维护前结束）：
- 1400350 `dyn-lora-sc`：`--selfc 0.3`，30% 的步把 token 放到模型自己第一遍的预测 ×(1−s) 处（s = 0.5 / 0.25，和推理时的细化完全一致）。预期：第 2500 步 3 遍 ≤ 1 遍，1 遍与 `dyn-lora` 相差 0.1 以内。
- 1400352 `dyn-lora-long`：9000 步、17 小时上限（原想 12000 步，会撞上维护）。预期：6000 步时验证 ≤ 1.30、训练 ≤ 1.6。和 `dstate-lora-long` 对照。

### M20 载体 token + 预测状态的成片（`carry-lora-objx4-t20`，73 段测试）

PSNR 22.95，物体位置误差 4.00（真实视频量出来 3.64），跟随率 0.553，路程比 0.643；状态模型的误报 265 个物体、漏报 471 个。对照：bridge LoRA + 预测状态 23.29 / 3.98 / 0.65；不带状态的 LoRA 23.17 / 4.51。载体 token 配预测状态比 bridge LoRA 略差，PSNR 低于不带状态。真值状态那组（1397760）还在采样，等它出来再看剧照。

### M23-2 Physics-IQ 上的载体 token（分支完成；详见上面 "M23-2" 一节）

24 fps，198 个视角，分数 ×100：对照 LoRA 44.73；载体 LoRA 不放载体 44.54；**放跟踪得到的真实状态 49.15**（配对差 +4.61，95% 区间 [+2.24, +7.04]）；让 token 不动 35.81（−8.73 [−12.03, −5.81]）。固体力学 48.3 → 55.0。这里的状态是从真实未来帧跟踪出来的，是"状态对了成片跟不跟"的上限测试，不是预测。

我自己看了两张剧照：weight-on-paper 里壶铃直直落下压扁纸杯并立住（对照 LoRA 是侧翻），提手变形；ball-behind-rotating-paper 里给了状态后纸**不转了**（真实视频里纸转开露出球）——只有平移的载体说不出"绕竖轴转"。让 token 不动时壶铃停在杯子上、纸不动，符合预期。

预测状态版本还缺：30 fps 的载体 LoRA（1397801 在训）和 `train_obj.py` 的预测导出选项；维护前只能做到前者。

### M20 载体 token 成片：真值状态出来了，剧照看过（`runs/lpd-s1/_montage11/`，11:35）

| 73 段测试 | PSNR | 物体位置误差 | 跟随率 | 位移 ×0 后的路程 | 位移 ×1.5 后的路程 |
|---|---|---|---|---|---|
| 不带状态（普通微调 LoRA） | 23.17 | 4.51 | — | — | — |
| bridge LoRA + 真值状态 | 24.58 | 3.70 | 0.64 | 0.01 | 1.07 |
| **载体 token + 真值状态** | 23.80 | 3.73 | 0.59 | 0.06 | 0.99 |
| bridge LoRA + 预测状态 | 23.29 | 3.98 | 0.65 | — | — |
| 载体 token + 预测状态 | 22.95 | 4.00 | 0.55 | — | — |

真实视频自己量出来的位置误差是 3.64。四个尺子准的场景（载体真值 / 真实视频）：台球 1.68 / 1.66，保龄球 1.72 / 1.86，多米诺 1.07 / 1.12，塔 1.37 / 1.30——都在测量下限上。预测状态：2.20 / 2.23 / 1.07 / 1.67。

- 位置和 bridge LoRA 一样准，PSNR 低 0.8 dB。
- ×0 能让物体停下（0.06），**×1.5 不会让物体多走**（0.99；bridge 是 1.07）：载体只在训练见过的位移范围内被跟随，外推不动。
- 肉眼（台球 / 塔 / 遮挡三张）：
  - 台球：球到的位置和 bridge 一样，原位置没有残影。
  - 塔：载体版塌得干净，没有 bridge 的白色拖影，黑色板子像真实视频一样平躺在地上；但整座塔都塌成一堆，真实视频里右侧仍然立着的那部分也没了，构件布局和真实不同。
  - 遮挡：小球在动，但右侧的蓝色条纹大球丢了；预测状态下没有出现混合粒度 bridge 的那种灰色大拖影（被误判的静止圆柱留在原地）。
- 载体的优势不在这张表里：它不需要轮廓、不覆盖任何 token，所以能直接跑真实视频（Physics-IQ +4.6）。bridge 做不到。

**已排队（训练结束自动开始）**：跨粒度 bridge LoRA 的混合粒度出片 1400369（真值）/ 1400370（预测）；跨粒度载体出片 1400371 / 1400372；跨粒度载体上 Physics-IQ 1400373–1400376（放状态 / 不放，各 2 片）。`lora-bridge-xg` 实际约 14:15 训完（7.8 秒 / 步，之前说 12:00 是估错了）。

## 2026-12-07 12:20 动力学 token 的测试数出来了：验证集把我带偏了（第三次更正）

**最终（3000 步，73 段测试；不动 3.444）**

| 组 | 测试，只看上下文 | 3 遍细化 | 未来可见 0.5 / 0.3 | 训练子集 | 验证（32 段） |
|---|---|---|---|---|---|
| 状态行，只读最后一层 | 2.237 | — | — | 2.008 | 1.444 |
| 状态行，读四层 | 2.183 | — | 1.905（0.5） | 1.998 | 1.409 |
| **动力学 token 原版** | **2.441** | 2.866 | 2.569 / 2.698 | 2.184 | **1.329** |
| 小状态模型（DiT 外） | 1.97 | — | — | — | — |

- 验证集上动力学 token 最好（1.33 对 1.41），**测试集和训练子集上它最差**（2.44 对 2.18；2.18 对 2.00）。我 11:30 写的"验证误差是 DiT 内部几种写法里最低的"只是 32 段验证子集的偶然，不成立。
- 64 段过拟合检查的最终测试：状态行 3.03（训练 0.76），动力学 token 3.33（训练 1.65，未来可见时 2.97）。两者都不迁移；"位置写进 RoPE 迁移更好"也不成立（那也是验证集上的数）。
- **仍然成立的**（测试集上复现）：
  - 成片对 token 位置有反应：token 留在起点，运动处视频误差 0.0939，对真值位置 0.0831（+13%）。放在真值处和不放一样（0.0831 / 0.0832）。状态行没有任何反应。
  - 多遍细化更差（2.87 对 2.44）；未来可见时更差（2.57 / 2.70）。
- **规则（以后照此执行）**：32 段验证子集比测试集容易（不动 2.26 对 3.44），差 0.1–0.2 的排名不可信，这次直接排反了。**各组之间的比较只用最终的 73 段测试 + 训练子集**；验证集只用来看"学没学起来"。
- 为什么验证集偏：没有单独验证，推测是 32 段里场景分布和测试不同（验证子集里慢速、小位移的片段多）。

**现在对 M21 的判断**：3000 步时，DiT 内部的所有写法（测试 2.18–2.44）都不如外面的小状态模型（1.97），而且都还欠拟合（训练 2.0–2.2，离"不动"只走了三分之一）。选层、学习率、蒸馏、RoPE 位置这些改动在 3000 步的预算里差别都在 0.05–0.25 之间，没有一个改变量级。决定性的是两组长训练（状态行 12000 步约 21:45 完；动力学 token 9000 步约明早 03:00 完）：训练误差能不能降到 1.5 以下、测试能不能过 1.97。

其它读数：`dstate-lora-ml-dis` 第 1000 步 2.30 / 1.79（不加蒸馏 2.20 / 1.63），蒸馏目前更慢；`r20 / r30 / r40` 第 1500 步训练 1.84 / 2.01 / 1.74（四层全读 1.95）——都在噪声范围内，等测试数；`dstate-lora-mlhi` 第 2000 步 1.75 / 1.44，与单独两组相同。`carry-lora-xg` 训完（噪声 0.9 运动处：真值 0.0623 / 不给 0.0624 / 留在原位 0.0774），出片和 Physics-IQ 已开始。

## 2026-12-07 14:25 跨粒度载体的成片和 Physics-IQ；几组训练的最终测试数；新开 M24（全内部链路）
### M22 跨粒度载体 token（`carry-lora-xg`：训练时每步随机"只给中心 / 整个物体 / 逐 token 位移"）
**73 段 NVIDIA 测试片段**（括号里是单一粒度的 `carry-lora`）

| 版本 | PSNR | 物体位置误差（真实 3.64） | 跟随 | 路程比（真实 0.86） | ×0 路程 | ×1.5 路程 |
|---|---|---|---|---|---|---|
| 真值状态 `carry-lora-xg-true` | 23.74 (23.80) | 3.70 (3.73) | 0.618 (0.590) | 0.80 (0.74) | 0.05 (0.06) | 1.05 (0.99) |
| 预测状态 `carry-lora-xg-objx4-t20` | 22.99 (22.95) | 3.99 (4.00) | 0.572 (0.553) | 0.65 (0.64) | — | — |

- 预期（PSNR、位置误差与单一粒度相差 0.2 以内）达到。跟随、路程比略升；×1.5 从 0.99 到 1.05，开始能"多走"。
- 四个尺子可信的场景，位置误差（真实视频自身）：台球 1.69 (1.66)、保龄球 1.81 (1.86)、多米诺 0.90 (1.12)、塔 1.43 (1.30)。预测状态：2.26 / 2.38 / 0.99 / 1.68。
- 剧照 `runs/lpd-s1/_montage12/`（真实 / 普通微调 / 载体真值 / 跨粒度载体真值 / 载体预测 / 跨粒度载体预测），我看了塔、遮挡、保龄球三格：
  - 塔：单一粒度版整座塔塌成一堆；跨粒度版右侧框架保持站立（与真实视频一致），但左侧黑色立柱没有倒下（真实视频里倒了）。
  - 保龄球：普通微调里圆柱和圆锥化成一团雾；两个载体版都保住形状并向右移动。跨粒度 + 预测状态在最后两帧圆柱有变形。
  - 遮挡：两版差不多，小球在动，黄球走到右侧与真实一致。

**Physics-IQ Verified（24 fps，198 个视角，状态 = 从真实未来帧跟踪出的位移场，是上限检验）**

| 版本 | 总分 | 固体 | 流体 | 光学 | 磁（6 个视角） | 热 |
|---|---|---|---|---|---|---|
| 普通微调 LoRA | 44.73 | 46.6 | 44.1 | 29.7 | 45.3 | 63.9 |
| 载体 LoRA，不放载体 | 44.54 | 48.3 | 39.5 | 29.6 | 42.5 | 63.5 |
| 载体 LoRA + 跟踪状态 | 49.15 | 55.0 | 42.1 | 32.4 | 37.3 | 63.3 |
| 跨粒度载体 LoRA，不放载体 | 45.00 | 48.1 | 42.4 | 29.7 | 39.8 | 62.7 |
| 跨粒度载体 LoRA + 跟踪状态 | 50.80 | 56.7 | 44.9 | 32.0 | 37.3 | 64.3 |

- 配对差：跨粒度 放 − 不放 = +5.80（95% 区间 +3.16 到 +8.61；预期 ≥ +4.6，达到）；对普通微调 +6.07（+2.96 到 +9.31）；对单一粒度的带状态版 +1.65（+0.09 到 +3.56，下界贴着 0）。
- 解释：真实视频上的位移场是逐 token 的（含转动、形变），单一粒度 LoRA 只见过"一个物体一个位移"的刚体场；跨粒度 LoRA 训练时见过逐 token 的场，所以更合用。这是用户引的那段"不要依赖一种固定的条件表示"在我们这里第一次有正面数字。
- 还在跑：跨粒度的"token 留在原位"对照（1402686 / 1402687），对比视频 `runs/lpd-piq/_viz_p24_carryxg{,_solid}/`（1402684 / 1402685）。

### M21 又出了四个最终测试数（521 段训练，73 段测试，token；不动 3.444；小状态模型 1.97）

| 组 | 测试（只看上下文） | 训练子集 | 备注 |
|---|---|---|---|
| 状态行，只读最后一层 `dstate-lora` | 2.237 | 2.008 | 基线 |
| 读 20/30/40/50 层 `-ml` | 2.183 | 1.998 | |
| 读四层 + rank 64 / 3e-4 `-mlhi` | 2.162 | 1.941 | 两项改动不叠加；未来可见 0.7 / 0.5 时 1.93 / 1.90 |
| 读 30 + 50 层 `-r30` | 2.316 | 2.168 | 比只读最后一层还差 0.08（单种子，噪声量级） |
| 动力学 token `dyn-lora` | 2.441 | 2.184 | 3 遍 2.866 |
| 动力学 token + 蒸馏 `dyn-lora-dis` | 2.342 | 2.230 | 3 遍 2.700；token 位置的反应 0.0814 / 0.0910 / 0.0818 |

- 蒸馏在动力学 token 上测试降了 0.10，训练没降（2.23 对 2.18）；仍落后于状态行。
- 3,000 步下所有改动都在 2.16–2.44 之间。结论不变：决定性的是长训练（`dstate-lora-long` 约 21:45，`dyn-lora-long` 约 03:00）。

### M24（新）：全内部链路——DiT 内部读出的状态直接驱动 DiT 内部的 Render
- 之前"预测状态"的成片用的都是 DiT 外面的小状态模型（`train_obj.py`，1.97）。现在把 `dit_state.py` 读出的状态接到载体 / bridge LoRA 上：Extract 在 H3 里（状态行），Render 也在 H3 里（载体 token），中间只有一个文件。
- 代码：`dit_state.py --export`（检查点在测试片段上的预测 → `runs/lpd-dstate/<name>/pred_test.npz`，并与该次训练的测试分数核对，差 > 0.05 就失败）；`sample.py --state-file` / `LPD_STATE_FILE`（每个物体在第 4, 8, …, 88 帧的位移，中间线性插值，89–90 帧沿最后一段延长；token 归属和 `LPD_STATE_THR` 与 `--state-from` 相同）；`slurm/lpd_dstate_export.sbatch`。
- 提交：1403016 导出 `dstate-lora-mlhi`（测试 2.162）→ 1403017 跨粒度载体出片、1403018 跨粒度 bridge LoRA 出片；`dstate-lora-long` 训完后自动导出并出片（1403019 → 1403020 / 1403021）。
- 预期（看结果前写的）：与外部小模型驱动的版本（22.99 / 3.99 / 跟随 0.572）相差 PSNR 0.3、位置误差 0.15、跟随 0.04 以内，略差（状态误差 2.16 对 1.97）。预期之外：比"不带状态"（23.17 / 4.51）还差，或者比外部模型明显好。
- 注意：两步用的是两套不同的 LoRA（读状态的 LoRA、Render 的 LoRA），还不是一次前向；合成一套是维护之后的事。

### M23-3 预测状态上 Physics-IQ：导出写好了，出片排在 30 fps 载体训完之后（2026-12-07 14:03）
- 新文件 `lpd/piq_pred.py` + `slurm/lpd_piq_pred.sbatch`：真实视频状态模型（`runs/lpd-obj/id30-obj-h3ctx-hist-wnat-abd-only`，只用 WISA 训练，每个 token 一个节点）只看 17 帧上下文，给 198 个 take-1 片段各出一份 (90, 252, 2) 位移场，格式同 `piq_fields.py`。自检：导出的预测算出的 ade68_c 0.7006 = 该模型 result.json 的 test_piq 0.7006（不动 0.821）。
- 预测场和跟踪场（真实未来）对比，按"会被放载体的 token"（位移 > 0.25 token）算：

| 门槛 | 每段载体数（跟踪场 19.6） | 找到的比例（recall） | 找对的比例（precision） | 真正在动的 token 上，预测位移 ÷ 真实位移（第 68 帧，中位） |
|---|---|---|---|---|
| 0 | 74.4 | 0.55 | 0.14 | 0.54 |
| 0.5 | 19.6 | 0.37 | 0.37 | 0.46 |
| 1.0 | 6.2 | 0.22 | 0.69 | 0 |

  也就是：真实视频上的状态模型只找到三分之一在动的东西，而且只让它走一半远。
- 输出：`runs/lpd-piq/pred_nat.npz`（门槛 0）、`pred_nat_thr0.5.npz`、`pred_nat_thr1.npz`、`pred_nat.json`。
- 排队（都等 1397801 `carry-lora-30` 训完，约 17:30）：`carry-nat-none` / `carry-nat-true`（跟踪场）/ `carry-nat-pred05` / `carry-nat-pred0`，各 2 个分片；基线 `ctrl-nat` 45.69。汇总：`python3 srcfield/lpd/piq_agg.py --base carry-nat-none carry-nat-true carry-nat-pred05 carry-nat-pred0`。
- 事先的预期：预测 − 不放 在 −3 到 +1.5 之间（没有增益）；跟踪 − 不放 ≥ +4。预期之外：预测 ≥ 不放 + 3，或 ≤ 不放 − 6。

### 30 fps 出片（NVIDIA mt3sub30 的 73 段测试，输出在 `runs/lpd-s1-30/`，不和 24 fps 的 `runs/lpd-s1/` 混）
- 1403125 冻结 H3 基线（30 fps 上第一次出片，也是这条路径的测试；30 fps 没有 parity 参考文件，跳过该检查）。
- `carry-lora-30` 训完后：真值状态 1403126、预测状态 1403127（状态模型 `id30-obj-h3ctx-hist-x4`，测试 1.543 / 不动 3.160，门槛沿用 2.0）。
- `lora-bridge-xg30`（1394102）跑得比估计慢（8.7 秒 / 步）：6,000 步要 14.6 小时，时限 14 小时（21:45 到点，改时限被拒）→ 会在约 5,760 步处超时。每次验证都存检查点，所以第 5,000 步的权重在，出片任务 1403128 / 1403129 用 afterany 接在后面。
- 命令形式：`LPD_SUB=<DW>/data/nvsynth/mt3sub30 R1=<DW>/runs/lpd-r1-30 OUT=<DW>/runs/lpd-s1-30 ARM=… sbatch … slurm/lpd_sample.sbatch`。

### 跨粒度载体在 Physics-IQ 上：分数涨了，肉眼没确认（2026-12-07 14:04，`runs/lpd-piq/_viz_p24_carryxg{,_solid}/`）
我看了 4 个场景的五行对比（真实 / 普通微调 / 跨粒度不放 / 单一粒度 + 跟踪状态 / 跨粒度 + 跟踪状态）：
- 转动的纸：两个带状态的版本纸都不动（白纸没有纹理，跟踪器给出的位移约为 0，token 等于被告知"留在原位"）。跨粒度没有修好这个。
- 壶铃压纸杯：两版一样，壶铃直直落下并立住，提手同样扭曲。
- 牛顿摆：单一粒度版保住了左边两个球；跨粒度版里它们碎成了碎片（更差）。
- 液体溢出：单一粒度版把瓶子变空、地上一摊（错，但在动）；跨粒度版和跨粒度不放都完全静止（没有溢出）。
- 跨粒度 LoRA 整体动得更少（运动像素占比 0.0071–0.0075，真实 0.0067；单一粒度 0.0093–0.0104）。所以 +1.65 里有一部分是"少做错的运动"，不是"多做对的运动"。
**结论**：跨粒度载体对"放状态 vs 不放"的增益是实的（+5.8，区间不含 0），但"比单一粒度更好"只有分数支持（+1.65，下界 0.09），画面上没有看到，不能当成已确认的改进。

### M21 读出层对比和状态行蒸馏的最终数（2026-12-07 14:39；测试只看上下文 / 训练子集；不动 3.444）
| 组 | 测试 | 训练 | 未来可见 0.7 / 0.5 时 |
|---|---|---|---|
| 只读最后一层（基线） | 2.237 | 2.008 | — |
| 读 20 + 50 层 | 2.278 | 2.162 | 2.30 / 2.26 |
| 读 30 + 50 层 | 2.316 | 2.168 | 2.19 / 2.16 |
| 读 40 + 50 层 | 2.159 | 1.961 | 1.88 / 1.86 |
| 读 20/30/40/50 层 | 2.183 | 1.998 | 1.92 / 1.91 |
| 读四层 + 师生蒸馏 | 2.179 | 1.954 | 1.91 / 1.90 |
- 多层读出的那点收益全部来自第 40 层（只加它就等于四层全读，未来可见时最好）；第 20、30 层没用。
- 状态行上的师生蒸馏在"只看上下文"时没有作用（2.179 对 2.183），预期（训练 ≤ 1.85）落空。教师（未来可见）本身只有 1.9，比学生好 0.27，可蒸馏的东西不多。
- 跨粒度 bridge LoRA + 预测状态（`tr3-mix-com-s70-lorabridgexg-objx4-t20`，73 段）：PSNR 23.42、位置误差 4.01、跟随 0.60（单一粒度 LoRA 配混合粗视频 23.20 / 3.98；不带状态的 LoRA 23.17 / 4.51）。真值状态那组还在跑。

## 2026-12-07 15:21 全内部链路第一批结果（M24）；跨粒度 bridge 真值状态；Physics-IQ "token 不动"对照；30 fps 基线
### M24：DiT 内部读出的状态（`dstate-lora-mlhi`，测试 2.16）驱动出片，73 段，门槛 2.0
| Render | 状态来源 | PSNR | 位置误差（真实 3.64） | 跟随 |
|---|---|---|---|---|
| 跨粒度载体 | 外部小模型（1.97） | 22.99 | 3.99 | 0.572 |
| 跨粒度载体 | **DiT 内部**（2.16） | 22.90 | 4.19 | 0.611 |
| 跨粒度 bridge | 外部小模型 | 23.42 | 4.01 | 0.603 |
| 跨粒度 bridge | **DiT 内部** | 22.37 | 4.13 | 0.650 |
| 不带状态的 LoRA | — | 23.17 | 4.51 | — |
- 载体：在预期之内（PSNR −0.09、跟随 +0.04），位置误差 +0.20（预期 ≤ 0.15，略超）。
- **bridge：PSNR −1.05，在预期之外，已停下来分析。** 逐段看：中位只差 −0.35，但 25 段差超过 1 dB，最差的 obstruction 1451 是 17.6 对 25.7、rolling_ramp_objects 1449 是 14.2 对 21.5。
- 原因（`lpd/diag_dstate_pred.py` + 逐段 PSNR + 剧照 `runs/lpd-s1/_montage13/`）：DiT 内状态一共让 1,668 个物体动（> 2 token），其中 1,564 个确实在动（找到率 0.85，找对率 0.94）；但有 **41 个静止物体被判成运动，分布在 26 段里**。
  - 这 26 段：bridge 21.25 对 23.05（−1.80），载体 23.06 对 22.95（+0.11）。
  - 其余 47 段：bridge 22.98 对 23.62（−0.64），载体 22.81 对 23.01（−0.20）。
  - 剧照 rolling_ramp_objects 1449：状态把**整块斜坡**（一个很大的静止物体）和上面 238 个小物体一起判成向左移动；bridge 把整块斜坡拖走，留下一片黄色空洞；同一个状态下载体的画面正常。
  - 剧照 billiards 1453：DiT 内状态下黑球只挪了一点就停了（真实视频和外部状态下它穿过台面到右上）——3,000 步的内部状态偏保守，成片照着它走。
- 两条结论：(1) **载体对状态的误报稳健，bridge 不稳健**（bridge 把粗视频钉在画面上，状态错一个大物体画面就毁；载体只是"建议"）。(2) 内部状态现在的问题有两个：静止物体误判（尤其是大物体）、位移偏小。长训练的状态今晚导出后重跑这两组和同一个诊断（1403019 → 1403020 / 1403021，诊断 1404817）。
- 还没做、值得做：状态行加一个"动 / 不动"的输出并用它做门槛（现在只靠"预测位移 > 2 token"）；静止物体的损失权重只有 0.3 且按物体数平均，一个大斜坡的错被稀释了。

### M22 跨粒度 bridge LoRA，真值状态（73 段）
PSNR 24.68、位置误差 3.66、跟随 0.635、×0 → 0.007、×1.5 → 1.075（单一粒度：24.58 / 3.70 / 0.64）。PSNR 预期（≥ 24.4）达到，跟随预期（≥ 0.70）没达到：跨粒度 bridge 与单一粒度 bridge 打平。

### M23 跨粒度载体的"token 不动"对照（Physics-IQ，24 fps）
36.52，比不放低 8.47（−11.46 到 −5.56），预期（≤ −5）达到。固体 48.1 → 38.5，光学 29.7 → 15.2。三组合起来：不动 36.5 < 不放 45.0 < 跟踪状态 50.8。

### 30 fps 基线（冻结 H3，mt3sub30 测试 73 段，`runs/lpd-s1-30/base`）
PSNR 19.28、位置误差 4.36（真实 3.05，不动 4.96）、速度比 2.30（真实 1.15）；24 fps 的冻结 H3 是 18.99，一致。30 fps 出片路径可用。

### M24 的对策：状态行加"动 / 不动"输出和物体大小输入（2026-12-07 15:23 提交）
- 代码：`dit_state.py --move-head w`（每个物体多一个输出："未来某帧位移超过 2 token"，BCE，导出为 `move`）；`--size-in`（给状态行一个物体大小：它在第 16 帧占的 token 份额的平方根。外部小模型是在物体占的那些 token 上汇聚特征的，状态行只坐在质心上，不知道自己多大）；`sample.py --state-gate move` / `LPD_STATE_GATE=move`（只让状态自己说"动"的物体动，代替"预测位移 > 2 token"的门槛）。默认全关，不影响在跑的任务。
- 1404886：新路径的端到端测试（6 步检查点 → 导出 → 诊断 → 2 段出片，载体和 bridge 各一次）。
- 1404887 `dstate-lora-r40-mv`（读 40 + 50 层 + 动 / 不动输出）、1404892 `dstate-lora-r40-mvsz`（再加大小输入），各 3,000 步，对照是 `dstate-lora-r40`（测试 2.159 / 训练 1.961）。训完自动导出、诊断、出片（跨粒度载体和跨粒度 bridge，门槛用状态自己的输出），约 21:30 出结果。
- 预期：测试误差与 r40 相差 0.08 以内；测试集上被误判为运动的静止物体 ≤ 15 个（现在 41 个）；bridge 的 PSNR ≥ 23.0（现在 22.37，外部状态 23.42）。

## 2026-12-07 18:57 30 fps 载体出片；Physics-IQ 原生帧率四组（含预测状态）；动力学 token 自条件；长训练的过拟合迹象；30 fps 状态行两组已提交
### 30 fps 载体（`carry-lora-30`，nvx30 训练 6,000 步）在 mt3sub30 的 73 段测试上出片（`runs/lpd-s1-30/`，剧照 `_montage1/`）
| 版本 | PSNR | 物体位置误差（真实 3.05，不动 4.96） | 跟随 | 路程比 |
|---|---|---|---|---|
| 冻结 H3 | 19.28 | 4.36 | — | — |
| 载体 + 真值状态 | 24.30 | 3.14 | 0.623 | 0.785 |
| 载体 + 预测状态（外部小模型 `id30-obj-h3ctx-hist-x4`，1.543） | 23.37 | 3.38 | 0.567 | 0.735 |
- 反事实（真值状态）：×0 物体路程 0.12，×1.5 1.03。
- 四个尺子场景的位置误差（真值 / 预测；真实视频下限）：台球 1.38 / 1.85（1.26），保龄球 1.68 / 2.19（1.59），多米诺 0.94 / 0.99（0.92），塔 1.26 / 1.62（1.19）。真值状态已贴近测量下限。
- 注意：没有 30 fps 的"不带状态的普通微调"对照，相对冻结 H3 的 +5 dB 里混着微调本身的收益；真值对预测的 0.93 dB 是干净的。
- 肉眼（4 个格子）：台球 1453 真值和预测状态下黑球、透明球走对了，白球停在边上且纹理变成了骰子样；保龄球 1450 真值状态几乎和真实一样（木块落平、圆柱圆锥滚向右下），预测状态多出一个不该在的球；rolling_ramp 1449 斜坡保持不动、小球滚向左边（冻结 H3 把整个场景毁掉），但小球是淡出而不是堆在左边；objects_falling 沙发有变形。
- `montage.py` 现在读环境变量 `LPD_S1`（默认 `runs/lpd-s1`）：`LPD_S1=<DW>/runs/lpd-s1-30 ARMS=… CELLS=… MOUT=… sbatch … slurm/lpd_montage.sbatch`。

### M23-3 Physics-IQ 原生 30 fps，198 个视角（30 fps 载体 LoRA；`python3 lpd/piq_agg.py --base carry-nat-none ctrl-nat carry-nat-true carry-nat-pred05 carry-nat-pred0`）
| 版本 | 分数 ×100 | 对"不放载体"的配对差（95% 区间） | 固体力学 |
|---|---|---|---|
| 普通微调 LoRA（ctrl-nat） | 45.69 | +0.59（−1.10，+2.13） | 48.0 |
| 载体 LoRA，不放载体 | 45.10 | — | 47.4 |
| 载体 + 跟踪出来的真实状态（上限） | 52.58 | **+7.48**（+4.60，+10.46） | 57.2 |
| 载体 + 预测状态，门槛 0.5 | 43.45 | −1.65（−4.15，+0.65） | 44.4 |
| 载体 + 预测状态，门槛 0 | 42.29 | −2.80（−5.91，+0.09） | 43.7 |
- 两条事先写下的预期都落在范围内（预测 − 不放 ∈ [−3, +1.5]；跟踪 − 不放 ≥ +4）。
- 肉眼（`runs/lpd-piq/_viz_nat_carry{,_solid}/`，看了 5 个场景）：壶铃——跟踪状态下直直落下压扁纸杯并立住，和真实视频几乎一样；预测状态下壶铃落下后**摊成一团**，比普通微调（侧翻）还差。转台上的多米诺——跟踪状态下跟着转台走，预测状态下几乎不动。篮子揭开——跟踪状态下篮子正确上提（下面的球生成不出来，是白色碎片）；预测状态下篮子只提起一半并歪斜。牛顿摆——预测状态下球保持完整但只是左边两个球落下来停住。液体溢出——没有一个版本对。
- 结论：真实视频上 Render 这一侧已经够用（给对的状态 +7.5 分、画面也对），**缺的是真实视频上的状态预测**（现在只找到约三分之一在动的 token、位移只有一半，放进去是负收益）。

### M21-10 动力学 token 自条件训练（`dyn-lora-sc`）最终数
测试 1 遍 2.378 / 3 遍 2.610 / 训练 2.184（不加自条件：2.441 / 2.866 / 2.184）。预期"3 遍 ≤ 1 遍"**没达到**：差距从 0.43 缩到 0.23，方向对但没消除。多遍细化仍然不如一遍。

### 长训练的状态行（`dstate-lora-long`，第 9,000 / 12,000 步）
训练误差一路降（第 1,000 → 9,000 步：2.37 / 1.76 / 1.71 / 1.53 / 1.52 / 1.41 / 1.34 / 1.27 / 1.23），验证（32 段）从第 4,000 步起停在 1.22–1.25。这是 521 段数据不够的典型形状。最终测试数约 21:45。

### 新开：30 fps 状态行，521 段对 4 倍数据（验证"数据是瓶颈"）
- `dit_state.py --extra <另一个 cache 目录>`：把那个集合的全部本机位片段加进**训练**，验证 / 测试 / 训练子集分数仍在 `--cache` 上（与 `train_obj.py --extra` 同一约定；两个集合的帧映射不同会直接报错）。
- 1407989 `dstate30-r40-mvsz`（只有 mt3sub30，521 段）和 1407990 `dstate30-r40-mvsz-x`（+ nvx30），都是读 40 + 50 层 + 动 / 不动输出 + 大小输入、7,000 步、时限 10 小时（22:00 前必须开跑才赶得上维护）。
- 预期：加数据的一组在 mt3sub30 测试（不动 3.160，外部小模型 1.543）上比 521 段那组低 ≥ 0.15，且训练 − 测试的差距更小；如果两组打平，说明数据不是 DiT 内状态的瓶颈。

## 2026-12-07 20:48 H3 物理探针（全部层 × 噪声强度）；换掉光流的成片评测；门槛对策的结果；用户确认的问题定义
### 用户今晚的话（原话）
- 探针："这篇 Seeking Physics in Diffusion Noise（arXiv 2603.14294）我觉得你可能都得好好看看 你能不能去全面的probe一下我们的minimax H3 看看我们的H3最懂物理的事在那几个层？ 然后你也得跟噪声强度扯上关系 做一个全面的分析 我要看报告"；"H3的probe做完了以后 给我看一下 写一个viz"。
- 方向："我觉得确实是在仿真上吧状态读准 然后再迁移到真实视频"；"你的仿真是可以获得GT的所以我建议你去有一个更好的eval方法 就别用光流了 光流容易丢"；三层问题定义（表面：画面合理但物理错；根因：状态不准；真正要攻：状态来自 DiT 内部并放进去噪循环）——"非常的正确"；"我现在要去睡觉了你自己去做决策吧"。

### M25 H3 物理探针（报告页 https://claude.ai/artifact/DnQQM6b7mWt9Af9hf524TF）
- 代码：`lpd/probe_h3.py`（`sim`：仿真片段，逐物体 + 整段；`gen`：我们自己的成片，论文的 verifier）、`slurm/lpd_probe.sbatch`、报告 `lpd/probe_report.py docs/h3_probe_report.html docs/h3_probe_text.json`（文字在 json 里，图和表从 `runs/lpd-probe/{sim-a,sim-b,gen}/result.json` 生成；系统 python3 即可）。
- 做法：H3 冻结；未来 27 个 latent 加噪到 σ，上下文 5 个 latent 干净；一次前向，取每个 block 的输出（第 0 层 = 进第 1 个 block 之前，第 l 层 = 第 l 个 block 之后，共 51 层）；闭式岭回归。逐物体特征 = 物体第 16 帧所占 token 的平均（上下文最后一个 latent；以及同位置在未来 latent 上的平均）。30 fps 的 mt3sub30：521 / 83 / 73，14,052 个物体。σ = 1.0 / 0.95 / 0.85 / 0.7 / 0.4 / 0.1（官方 30 步里的第 0 / 12 / 20 / 25 / 28 / 30 步）。
- **未来轨迹（测试 ade68_c；不动 3.160，输入 latent 3.05，外部小模型 1.543）**，从上下文 token 读：σ 1.0 第 36 层 2.178｜0.95 第 36 层 2.099｜0.85 第 39 层 1.980｜0.7 第 35 层 1.909｜0.4 第 35 层 1.882｜0.1 第 35 层 1.924。从未来 token 读，σ = 1：第 30 层 2.50 → 第 42 层 2.121（预测到第 33–42 层才写进未来 token）。第 45–50 层在所有噪声强度下都比第 33–42 层差。
- 已经在动的物体 3.16 → 2.13（σ 1）；上下文里静止、之后被撞动的物体 2.13 → 1.72（只降 19%，没有清楚的峰）。
- 其它量的峰：会不会动 AUC 0.93–0.95（第 33–36 层）；看见的运动 R² 最高 0.56（第 39 层）；深度 R² 0.82（第 33–36 层）；之后有没有碰撞 AUC 0.70–0.79（第 24–27 层）；倒放 AUC 0.95–0.99，但输入 latent 基线就有 0.81（偏容易，只有 σ = 1 的未来 token 一行有区分度：0.52 → 0.98）。
- 成片上的 verifier（18 个版本 × 73 段，标签 = 光流量的位置误差，按片段去均值，5 折）：成对准确率最好 0.71–0.75（第 34–42 层；输入 latent 0.65；去掉 PSNR 后 0.73–0.77）；按探针 18 选 1：3.47–3.56（平均 4.06，最好单一版本 3.37，理想 3.09）。
- 结论：**H3 的物理知识集中在第 33–42 层（深度 2/3 到 85%），不是论文说的 1/3 深度**；与我们的读出层对比一致（只有第 40 层有用）。噪声：σ 从 1.0 到 0.7 轨迹误差 2.18 → 1.91，再低不涨；采样前 20 步 σ ≥ 0.85。
- 跟进（已提交）：`sim24`（24 fps 集上同口径探针 + 读出头对照 `--xlayers 24,36,42`：加看见的运动当输入、多层、小 MLP）、`sim30x`；状态行只读第 36 + 42 层（`dit_state.py` 不再要求读最后一层）：`dstate-lora-r3642`、`dstate-lora-r364250`。

### M26 不用光流的成片评测（`lpd/maskseq.py` + `lpd/eval_gt.py` + `slurm/lpd_evalgt.sbatch`）
- 原来的"成片物体位置误差"是在解码后的视频上跑 DIS 光流再连成轨迹，真实视频自己就读 3.64，只在四个场景准。
- 新做法只用仿真真值：`maskseq.py` 用仿真的实例分割给 73 段测试片段出第 16 帧和 22 个评分帧的逐像素物体图（`<set>/lpd/maskseq_test.npz`，第 16 帧与 mask16.npz 逐像素相同）。`eval_gt.py` 对每个运动物体、每个评分帧：把真实帧在真值掩码里的外观当模板，在成片同一帧 ±128 px 内找最匹配的位置（带掩码的平方差，GPU 上 float64 卷积；与 cv2 的结果逐位相同），偏移 = 位置误差；匹配差（RMS > 30）算"没找到"，记上限 4 token。另算"区域还原度"= 1 − 成片在（真值掩码 ∪ 第 16 帧掩码）上的误差 / 永不运动的视频的误差。
- 自检（每次运行都做，不过就报错）：真实视频 0 / 找到率 1；真实视频经 VAE 0.007；平移 16 px 的视频 0.496（应为 0.5）。
- 分割包位置：shard 5（mt3sub / mt3sub30 的测试片段）在旧会话临时目录 `…/3dcba0ea-…/scratchpad/segdl`（27 GB，**删之前要问用户**；maskseq_test.npz 已经建好，不再依赖它）。
- 每段成片要 VAE 解码一次（约 11 秒），一个任务放 5 个版本约 1.5 小时。用法：`NAME=… ARMS=a,b,c [LPD_SUB=… LPD_S1=…] sbatch --export=ALL … slurm/lpd_evalgt.sbatch` → `runs/lpd-evalgt/<NAME>.json`。
- verifier 探针可以用这个标签重跑：`probe_h3.py gen --labels runs/lpd-evalgt/s1-a.json,…`。

### M24-5 "动 / 不动"输出做门槛：没达到预期
- 状态本身：`dstate-lora-r40-mv` 测试 2.138 / 训练 1.919，`-mvsz` 2.146 / 1.930（不加 2.159 / 1.961），持平。
- 诊断：动 / 不动输出（> 0.5）说 1,854 个物体会动，1,836 个真的动，命中 1,694（找到率 0.923，找对率 0.914），**把 58 个静止物体判成运动**（预期 ≤ 15；原来按位移 > 2 token 判是 41 个、找到率 0.852）。它比位移规则判得更松。
- 出片：跨粒度载体 22.79 / 4.21（mv）、22.83 / 4.23（mvsz）（不加门槛 22.90 / 4.19）；跨粒度 bridge 22.43（mv）、22.51（mvsz）（不加门槛 22.37，外部状态 23.42）。预期（bridge ≥ 23.0）没达到。
- 原因：这是分类准确率的问题，不是门槛形式的问题。探针显示"会不会动"在冻结 H3 上的 AUC 是 0.93–0.95；632 个静止物体要把误报压到 15 个以内，找到率会掉很多。bridge 对"大的静止物体被误判"天生敏感，载体不敏感。决定：不再给 bridge 调门槛；DiT 内状态走载体这条接口。

## 2026-12-07 22:08 读出头对照（冻结 H3 追平 LoRA 状态行）；长训练状态行最终数；30 fps bridge 预测状态；新评测全量结果与预期不符（在查）
### M25-4 读出头对照（`probe_h3.py sim --xlayers 24,36,42`；`runs/lpd-probe/{sim24,sim30x}/result.json` 的 `extra`；报告第 8 节）
H3 全程冻结，只换读法；测试集 ade68_c（token）。`sim24` = 状态行用的 24 fps 集（mt3sub，521 段训练），可以和状态行直接比。

| 读法 | 24 fps σ 1.0 | 24 fps σ 0.85 | 30 fps σ 1.0 |
|---|---|---|---|
| 不动 | 3.44 | 3.44 | 3.16 |
| 线性，单层（最好的一层） | 2.36 | 2.15 | 2.18 |
| 线性，第 36 层 + 看见的运动 | 2.31 | 2.12 | 2.09 |
| 线性，24 + 36 + 42 层 | 2.25 | 2.12 | 2.08 |
| 小 MLP（1024 → 512），第 36 层 | 2.17 | 1.99 | 2.08 |
| 小 MLP，24 + 36 + 42 层 | 2.20 | 1.95 | 2.06 |
| 小 MLP，只给看见的运动（不用 H3） | 2.34 | 2.34 | 2.11 |
| **小 MLP，三层 + 看见的运动** | **2.10** | 1.92 | **1.92** |
| LoRA 状态行 r40，3,000 步 | 2.16 | | |
| LoRA 状态行，12,000 步（取第 4,000 步） | 2.11 | 1.99（σ 0.9） | |
| 外部小状态模型 | 1.97 | | 1.54（4 倍数据） |

- 预期（线性 2.35–2.45；最好的读法 ≤ 2.10）达到。**冻结 H3 + 小读出头 = 训 12,000 步 LoRA 的状态行**；LoRA 没有让 H3 多懂什么。
- 增益：非线性 −0.19，看见的运动 −0.10；多层只对线性有用。H3 特征和"看见的运动"各自单用差不多（2.17 / 2.34；30 fps 2.08 / 2.11），合用再降 0.1–0.2。
- 含义：(1) 状态行不需要 LoRA：H3 特征每段只算一次缓存，读出头几分钟训完，LoRA 只留给 Render。(2) 三种做法（外部小模型、LoRA 状态行、冻结 H3 + 读出头）在 521 段上都停在 2.0–2.2 → 上限是数据量（`dstate30-r40-mvsz` 对 `-x` 约 05:00 出结果）。
- 维护后建议：缓存第 24 / 36 / 42 层逐物体特征（全部相机、全部片段，约 2,600 段），在缓存上训读出头（可加逐帧滚动、物体间注意力），看 4 倍数据能不能到外部小模型的 1.54。

### 长训练状态行 `dstate-lora-long`（1395887，12,000 步，13.5 小时）
- 测试 2.113（σ 1，只看上下文）/ σ 0.9、0.7、0.5：1.993 / 1.823 / 1.769；训练子集 1.815；验证最好在第 4,000 步，之后验证不降、训练继续降（过拟合）。预期（测试 < 1.97）没达到；比 3,000 步的 r40（2.159）只好 0.05。
- 导出 1403019 完成；诊断 1404817：说 1,715 个会动，真动 1,836，命中 1,583（找到率 0.862，找对率 0.923），静止误判 58。
- 出片 1403020（跨粒度载体）/ 1403021（跨粒度 bridge）21:58 开跑，约 01:00 出结果。

### 30 fps 跨粒度 bridge + 预测状态（1403129，`runs/lpd-s1-30/tr3-mix-com-s70-lorabridgexg30-objx4-t20`）
- PSNR 23.82 / 光流位置误差 3.31（真实 3.05）/ 跟随 0.56。对照：30 fps 载体 + 预测状态 23.37 / 3.38，冻结 H3 19.28 / 4.36。真值状态那组（1403128）还在跑。

## 2026-12-07 22:55 M26 新评测全量结果在预期之外：不是评测坏了，是成片在复杂场景里没把物体放对
### 发生了什么
- 2 段小样（都是台球）读：真状态 0.44–0.62 token、找到率 0.96。全量 72 段（`runs/lpd-evalgt/s1-{a..e}.json`，`s30-main.json`）读：真状态载体 loc 2.64 / 找到率 0.52，静止画面 2.96 / 0.50，冻结 H3 2.92 / 0.49；30 fps 真状态 2.44 / 0.57，静止 2.91。自检照常通过（真实 0 / 1，平移 16 px 0.5，VAE 0.16 / 0.98）。
- **不要再引用 2 段小样的数。**
### 查了什么（`EVALGT_DUMP=<dir> EVALGT_STRIDE=2`，作业 1409721；逐（物体，帧）6,530 行在 `runs/lpd-evalgt/_diag/tasks_diag.npz`，每个场景一张带标注的静帧 `_diag/*.jpg`：绿 = 1 token 内找到，黄 = 找到但更远，红 = 没找到）
- 真正动了 > 32 px 的物体，在真值位置外观对得上（RMS ≤ 30）的比例：真实 1.00，VAE 0.95，**平移 16 px 的真实视频 0.09**，静止 0.07，冻结 H3 0.07，真状态载体 0.10，真状态 bridge 0.12，预测状态 0.07。
- 找到的那些，误差中位数：真状态 1.8–2.0 token，静止 2.2。放宽门槛（RMS ≤ 45 / 60）找到率升到 0.9，但静止画面也升到 0.8–0.9，误差中位数不变 → 门槛不是原因。
- **命中率（找到且在 1 token 内；36 段，按行）**：真实 1.00，VAE 0.93，静止 0.126，冻结 H3 0.121，**真状态载体 0.174，真状态跨粒度 bridge 0.210，预测状态载体 0.126**。
- 按场景（真状态 bridge / 真状态载体 / 预测状态载体 / 静止）：台球 0.71 / 0.68 / 0.38 / 0.20；遮挡 0.38 / 0.25 / 0.19 / 0.21；塔 0.35 / 0.27 / 0.18 / 0.36；多米诺 0.29 / 0.35 / 0.31 / 0.20；撞球 0.29 / 0.24 / 0.18 / 0.11；保龄球 0.16 / 0.19 / 0.08 / 0.00；斜坡滚物 0.11 / 0.08 / 0.08 / 0.06；斜坡遮挡 0.10 / 0.07 / 0.02 / 0.05；物体下落 0.07 / 0.06 / 0.06 / 0.10。
- 按物体大小（真状态载体）：64–128 px 0.10，> 4096 px 0.34。按帧：前 12 帧 0.28，第 52–68 帧 0.15。
### 肉眼（9 张静帧都看了）
- 台球、多米诺的大球：真状态下球在真值轮廓里，评测判绿，对。
- 保龄球：真状态载体把横放的木块画变形了；bridge 把它画成斜的，滚动的圆柱直接消失。评测判红，对。
- 撞球：真实视频里球穿过积木塔、积木飞散；真状态下球是一团糊的白色、积木是变形的色块，位置大致对、样子不对。判红，对。
- 物体下落（俯拍，物体朝远离镜头方向落下、变小、散开）：成片里物体数量、大小、位置都和真实对不上。判红，对。
- 斜坡滚物：几十个很小的球。真状态下球群整体离开斜坡的时间对了，但单个球对不上；冻结 H3 整个场景都变了。逐物体的评测在这种场景本来就难有高分（VAE 也只有 0.84）。
### 结论
1. 评测本身成立，判定和肉眼一致。`loc`（带上限的平均）在全量上饱和（各版本都有一半物体"没找到"），主指标改成命中率 `hit1`（`hit05` = 半个 token 内）；`eval_gt.py` 已加，主要版本在重跑（1410241–44，`h-a / h-b / h-c / h30`）。
2. **之前"给了真状态，Render 就够了（位置误差贴近测量下限）"的结论要收回。**那是光流评测的下限（真实视频自己读 3.64）造成的假象：在它量不准的五个场景里，真状态和真实视频读数一样，看起来"到底了"。用真值量：真状态下只有约 20% 的运动物体被放对（台球 70%），静止画面是 13%。
3. 原因（按证据）：状态只有二维位置，没有朝向、形状、远近——翻滚的积木、倒下的木块、朝远处落的物体，位置给对了也画不对；物体只走了真实位移的约 0.6（旧评测的"跟随"）；小物体（< 256 px，不到四分之一个 token）载体表示不了。
4. 对项目的含义：台球这种"位置就是全部状态"的场景，Render 够用（70%），瓶颈确实是状态（预测状态掉到 38%）。其余场景 Render 自己就是瓶颈，状态再准也只有 6–38%。下一步 Render 要补的是朝向 / 形状（每个物体不止一个点），不是再调位置的注入方式。

## 2026-12-08 00:25 M26-4 命中率全量结果（72 段；`runs/lpd-evalgt/h-{a,b,c}.json` 24 fps，`h30.json` 30 fps）；verifier 换真值标签；读出头加数据；长训练状态的成片
### 命中率 hit1（运动物体被找到、外观对得上、在 1 token 内；每个物体对帧平均 → 每段 → 72 段平均）
| 24 fps 版本 | 全体 | 台球 | 保龄 | 多米诺 | 下落 | 遮挡 | 斜坡滚物 | 斜坡遮挡 | 塔 | 撞球 | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 真实视频 / 经 VAE | 1.00 / 0.95 | | | | | | | | | | |
| 跨粒度 bridge + 真状态 | 0.311 | 0.67 | 0.17 | 0.53 | 0.10 | 0.34 | 0.16 | 0.12 | 0.27 | 0.29 | 24.51 |
| bridge + 真状态 | 0.317 | 0.70 | 0.17 | 0.57 | 0.10 | 0.37 | 0.16 | 0.09 | 0.28 | 0.27 | 24.41 |
| 载体 + 真状态 | 0.277 | 0.60 | 0.17 | 0.56 | 0.07 | 0.28 | 0.15 | 0.09 | 0.26 | 0.22 | 23.62 |
| 跨粒度载体 + 真状态 | 0.273 | 0.60 | 0.16 | 0.55 | 0.07 | 0.27 | 0.15 | 0.09 | 0.25 | 0.20 | 23.56 |
| 跨粒度 bridge + 预测状态（外部小模型） | 0.226 | 0.46 | 0.07 | 0.45 | 0.09 | 0.26 | 0.13 | 0.07 | 0.22 | 0.21 | 23.23 |
| 载体 + 预测状态（外部小模型） | 0.212 | 0.41 | 0.09 | 0.53 | 0.05 | 0.20 | 0.13 | 0.05 | 0.18 | 0.20 | 22.76 |
| 普通微调，不给状态（ctrl / lora-ctrl） | 0.198 / 0.191 | 0.33 | 0.07 | 0.54 | 0.07 | 0.22 | 0.14 | 0.04 | 0.25 | 0.15 | 23.16 |
| 跨粒度 bridge + DiT 内状态（mlhi） | 0.189 | 0.34 | 0.04 | 0.39 | 0.11 | 0.21 | 0.12 | 0.08 | 0.24 | 0.19 | 22.16 |
| 跨粒度载体 + DiT 内状态（mlhi） | 0.182 | 0.30 | 0.08 | 0.47 | 0.06 | 0.19 | 0.13 | 0.06 | 0.22 | 0.15 | 22.71 |
| 冻结 H3 | 0.176 | 0.32 | 0.07 | 0.36 | 0.05 | 0.20 | 0.12 | 0.04 | 0.23 | 0.18 | 18.91 |
| 静止画面 | 0.147 | 0.21 | 0.01 | 0.23 | 0.12 | 0.21 | 0.10 | 0.08 | 0.25 | 0.16 | |

30 fps：真实 1.00，VAE 0.96，静止 0.166，冻结 H3 0.200，载体 + 真状态 0.331（台球 0.68），跨粒度 bridge + 预测状态 0.262，载体 + 预测状态 0.243。
- 顺序 真状态 > 预测状态 > 不给状态 > 冻结 H3 > 静止 在全体上成立；按场景只有台球、遮挡、撞球分得开，其余场景各版本都挤在 0.05–0.25（多米诺各版本都约 0.5，因为大部分评分物体是那个大球）。
- 外部预测状态比不给状态只多 0.02–0.04（台球多 0.10）；**DiT 内状态（mlhi）和不给状态一样（0.18–0.19 对 0.19–0.20）**。
- 真状态也只到 0.27–0.33：上限由 Render 决定（见上一节的原因分析：只平移的物体 0.35–0.42，外观变了的 0.09）。
### verifier 换真值标签（1410331，`runs/lpd-probe/gen-gt`，同样 18 个版本，σ 0.85 / 0.7）
- 成对准确率 0.697（第 29 层）/ 0.688（第 39 层）；输入 latent 0.525 / 0.551；去掉 PSNR 后 0.72 / 0.74；按探针 18 选 1：2.72 / 2.70（平均 2.80，理想 2.21）。预期（≥ 0.71–0.75）差一点，但比基线高出的幅度从 0.06–0.10 变成 0.15–0.17。报告第 4 版已写入。
### 冻结 H3 + 读出头，加数据（1409808，`probe_h3.py sim --extra <nvx30>`，精简模式只跑 `--xlayers` 的读出头；`runs/lpd-probe/ro30x4`）
- 训练 3,221 段（521 + nvx30 的 2,700 段），测试 mt3sub30：小 MLP 三层 + 看见的运动 1.799（521 段 1.916）；第 36 层 1.895（2.080）；只给看见的运动 1.974（2.114）。预期 1.65–1.80，落在上沿。
- 数据有用（−0.12），但离外部小模型（4 倍数据 1.543）还差 0.26。读出头每个物体单独预测、不看别的物体；外部小模型有物体间相互作用——最可能的差距来源，未验证。下一步：在缓存的逐物体特征上加物体间注意力和逐帧滚动。
### 长训练状态驱动的成片（1403020 / 1403021）和 30 fps 真状态 bridge（1403128）
- 跨粒度载体 22.85 / 光流误差 4.14 / 跟随 0.64；跨粒度 bridge 22.58 / 4.10 / 0.67（3,000 步状态：22.90 / 22.37；外部状态 22.99 / 23.42）。命中率在跑（`h-d`）。
- 30 fps 跨粒度 bridge + 真状态：PSNR 25.03 / 光流误差 3.13（真实 3.05）/ 跟随 0.59。命中率在跑（`h30b`）。

### M21-13 按探针选层的状态行（1408742 / 1408743，各 3,000 步，24 fps）
| 读哪几层 | 测试 | 训练 | σ 0.9 / 0.7 / 0.5 |
|---|---|---|---|
| 36 + 42（不读最后一层） | 2.140 | 1.955 | 1.99 / 1.88 / 1.86 |
| 36 + 42 + 50 | 2.200 | 1.969 | 2.03 / 1.95 / 1.96 |
| 40 + 50（对照） | 2.159 | 1.961 | 1.88 / 1.86 |
- 预期（≤ 2.16）达到，但只好 0.02（事先定的"选层有用"门槛是 0.05）→ 持平。结论：最后一层不需要读；第 36–42 层里具体选哪层不重要。所有状态做法在 521 段上都停在 2.1–2.2。

### M26-5 命中率：长训练版、门槛版、30 fps 真状态 bridge（`runs/lpd-evalgt/h-d.json`、`h30b.json`，72 段）
- DiT 内状态（12,000 步）→ 跨粒度载体 0.178 / 跨粒度 bridge 0.180；加"动 / 不动"门槛（r40-mv）0.187 / 0.172。全部和不给状态（0.19–0.20）一样；长训练和门槛都没让成片里的物体更对。
- 30 fps 跨粒度 bridge + 真状态 0.354（30 fps 载体 + 真状态 0.331）。
- 到这里的排序（24 fps）：真状态 0.27–0.32 > 外部预测状态 0.21–0.23 > 不给状态 0.19–0.20 ≈ DiT 内状态 0.17–0.19 > 冻结 H3 0.18 > 静止 0.15。

## 2026-12-08 02:06 读出头加物体间注意力：结果在预期之外（已停下来分析，补了对照）

作业 1411769 `ro30s`（521 段）/ 1411770 `ro30x4s`（3,221 段），30 fps，σ 1.0，测试 ade68_c（零 3.160，外部小模型 1.543）：

| 读出头 | 521 段 | 3,221 段 |
|---|---|---|
| 逐物体 MLP，只用观察到的运动 + 位置（10 维） | 2.114 | 1.974 |
| 逐物体 MLP，H3 三层特征 + 运动 | 1.916 | 1.799 |
| **物体互相注意，只用运动 + 位置（不用 H3 特征）** | 1.861 | **1.603** |
| 物体互相注意，H3 三层特征 + 运动 | 1.915 | 1.798 |
| 物体互相注意，H3 第 36 层 + 运动 | 1.949 | 1.789 |

- 事先写下的预期是"H3 特征 + 运动 + 互相注意 ≤ 1.70 ⇒ 差距来自物体间相互作用"。按字面这条没达到（1.798），但**不用 H3 特征的那一组降到 1.603**（验证集 1.670 也同向），离外部小模型 1.543 只差 0.06。
- 所以：物体间相互作用确实是缺的那一块（只用运动：1.974 → 1.603）；意外的是把 1.6 万维 H3 特征拼进去以后，互相注意的好处完全消失。
- 我的解释（待验证）：1.6 万维标准化特征和 10 维运动输入进同一个输入投影，运动输入被淹没（线性探针里当时就要把这 10 维乘 8），而物体间注意力最需要的正是精确的相对位置和速度；另外特征维度高，容易过拟合。
- 对照（1412864 `ro30t` / 1412865 `ro30x4t`，`probe_h3.py` 的 `setnet(..., Xf=)`）：双路读出头，运动一路和"只用运动"的头完全一样，H3 特征走另一路（dropout 0.3 → 64 维瓶颈 → 零初始化投影后相加；另有 256 维和只用第 36 层两组）。预期：≤ 1.55 ⇒ 冻结 H3 特征在运动 + 相互作用之外还有信息；≥ 1.59 ⇒ σ 1.0 时没有。
- 同时提交 1412866 `ro24t`：24 fps（521 段）的同一组头。

## 2026-12-08 02:06 动力学 token 长训练（1400352 dyn-lora-long，9,000 步，最好一步 6,500）

| 版本 | 测试 σ 1（1 遍 / 3 遍） | 测试 σ 0.5 | 训练子集 |
|---|---|---|---|
| 动力学 token，3,000 步 | 2.441 / 2.866 | 2.569 | 2.184 |
| **动力学 token，9,000 步** | **2.046 / 2.204** | 1.802 | 1.736 |
| 状态行，12,000 步 | 2.113 | — | 1.815 |
| 冻结 H3 + MLP 读出头（24 fps） | 2.10 | — | — |
| 外部小模型（24 fps） | 1.97 | — | — |

- 长训练把动力学 token 从落后状态行变成领先 0.07；训练 − 测试差 0.31，和状态行长训练（0.30）一样，仍是数据受限的形态。
- 视频在运动 token 上的误差（σ 0.9），给真状态 / 起点 / 不给：0.0791 / 0.0863 / 0.0804（3,000 步时 0.0831 / 0.0939 / 0.0832）：给真状态比不给低 1.6%，3,000 步时没有差别。
- 事先的预期"第 6,000 步训练 ≤ 1.6"：训练损失在 6,000 步是 1.30，但训练子集评分 1.736，未达到。

## 2026-12-08 03:15 物体互相注意的读出头：对照结果（M25-7 / M25-8，报告第 5 版第 8 节）

测试 ade68_c，σ 1.0，冻结 H3（作业 1412864 ro30t / 1412866 ro24t / 1412865 ro30x4t；`runs/lpd-probe/<name>/result.json`）：

| 读出头 | 24 fps · 521 | 30 fps · 521 | 30 fps · 3,221 |
|---|---|---|---|
| 逐物体 MLP，只给看见的运动 | 2.34 | 2.11 | 1.97 |
| 逐物体 MLP，H3 三层 + 运动 | 2.10 | 1.92 | 1.80 |
| **物体互相注意，只给看见的运动（不用 H3）** | 2.06 | 1.86 | **1.60** |
| 物体互相注意，H3 三层和运动拼成一个输入 | 2.15 | 1.92 | 1.80 |
| 物体互相注意，运动一路 + H3 三层一路（64 维） | 2.00 | 1.83 | 1.70 |
| 物体互相注意，运动一路 + H3 三层一路（256 维） | 2.07 | 1.79 | 1.72 |
| 物体互相注意，运动一路 + H3 第 36 层一路 | 2.01 | 1.79 | 1.62 |
| 不给运动：逐物体 MLP，只用 H3 三层 | 2.20 | 2.06 | 1.90 |
| 不给运动：物体互相注意，只给位置 | 3.15 | 2.85 | 2.61 |
| 不给运动：物体互相注意，位置 + H3 三层（256 维） | 2.17 | 2.00 | 1.80 |
| 外部小状态模型 | 1.97 | — | 1.54 |

结论：
1. 缺的那一块是物体之间的关系：只给"位置 + 看见的运动"，逐物体 1.97 → 互相注意 1.60（外部 1.54）。
2. 上一条里的意外已查清：H3 特征和运动拼成一个输入时，10 维运动被 1.6 万维特征淹没。分两路后不再变差。
3. 分两路以后 H3 特征也没有增益（1.62–1.72 对 1.60）：σ = 1 时，H3 对"接下来怎么动"知道的没有超出"看见的运动 + 物体间关系"。521 段上那 0.03–0.08 的优势在 3,221 段上消失。
4. 不给看见的运动时，H3 特征补回 80%（2.61 → 1.80，给运动是 1.60）。
5. 对架构：Evolve = "位置 + 速度"的物体 token + 物体间注意力（就是原设计）；H3 的任务是 Extract（把位置和看见的运动读准），现在按掩码池化后读不全，这是上真实视频前要解决的一步（逐 token 读，或外部跟踪）。
6. `probe_h3.py`：`setnet(Xin, tag, Xf=, bn=)`；`--lean` 只跑读出头。ro30u / ro30x4u 是同一代码的重复作业，只当复现检查。

## 2026-12-08 03:24 M21-12 30 fps 状态行：521 段对 4 倍数据（各 7,000 步）

| 版本 | 测试 σ 1 | 测试 σ 0.9 / 0.7 / 0.5 | 训练子集（521 段里取） | 最好一步 |
|---|---|---|---|---|
| 521 段（1407989 dstate30-r40-mvsz） | 1.863 | 1.747 / 1.585 / 1.581 | 1.560 | 3,000 |
| 521 + 约 2,700 段（1407990 -x） | **1.718** | 1.609 / 1.452 / 1.387 | 1.666 | 6,000 |

- 加数据：测试 −0.145（事先的线是 −0.15，差 0.005），训练 − 测试的差从 0.30 缩到 0.05。数据是 DiT 内状态的瓶颈之一，成立。
- 同样 4 倍数据、30 fps 的参照：冻结 H3 + 物体互相注意的读出头（只给运动）1.603（几分钟训完），外部小模型 1.543；DiT 内状态行 1.718（8 小时）。
- 视频在运动 token 上的误差，状态行给噪声 / 真值 / 不动：0.0502 / 0.0504 / 0.0503：视频仍然不用状态行。
- 加数据的一组最好一步是 6,000 / 7,000，可能还没训够。

## 2026-12-08 04:09 探针之后怎么用：文献核对 + "预测本身有多准"（讨论中，未定方案）

- 用户给了一份综述（Physics-aware Video Generation，8 条路线），问探针结果对设计有什么用、别人怎么做、能否提出 ICML / ICCV 级别的想法。两路文献核对的笔记在 `research_notes/探针之后怎么用/{internal_signal_to_generation,state_following_and_object_state}.md`（数字来自摘要型抓取工具，引用前要对 PDF 复核）。
- 关键文献事实：(1) 沿探针方向干预基本无效、整块隐藏状态替换有效（2610.03154、2612.10325、2606.05328）；(2) PILA（2606.04737）和 PhaseLock（2606.06361）都不用隐藏状态；(3) 冻结骨干 + 稠密表面点状态可以跟得很准（SCENARIO 2611.39719：中心误差 2.4 px；Particle Forcing 2611.37479 就在冻结 H3 上），所以我们"真状态命中率 0.27–0.35"是状态表示（只有质心位移）的限制，不是冻结骨干的限制；(4) 没找到的：完整的层 × 噪声因果图、用仿真真值量"内部预测 vs 实际成片"、让可读状态被因果使用的训练目标、六级阶梯、平移 / 外观变化的拆分、"DiT 内状态读对了但视频不用"、"DiT 特征在位置 + 速度 + 物体间关系之外无增益"。审稿人可要求 x̂0 读出对照（2611.24423）。
- ro24w（24 fps，521 段）：把预测换算成命中率（1 个 token 内）：不动 0.290，逐物体 MLP 0.36–0.37，最好的读出头 0.40。预测比"不动"只多 0.08–0.12：H3 "知道"的本来就不多。物体互相注意的增益主要在被撞动的物体上（2.06 → 1.54；已在动的 2.18 → 1.99）；H3 特征对被撞动的物体有用（逐物体 2.06 → 1.61）。
- 仿真元数据（`data/nvsynth/meta/physics_*.npz`）只有质心和颜色，没有旋转；稠密状态要从别处来（逐点真值 / 深度 / 分割）。

## 2026-12-08 04:22 读出头增益按物体类别拆开（1413032 ro30x4v，30 fps，3,221 段）

| 读出头 | 全部 | 已经在动 | 被撞动 |
|---|---|---|---|
| 不动 | 3.160 | 3.357 | 2.010 |
| 逐物体 MLP，只给运动 | 1.974 | 1.760 | 1.825 |
| 逐物体 MLP，只用 H3 第 36 层 | 1.895 | 1.882 | 1.469 |
| 物体互相注意，只给位置 | 2.608 | 2.647 | 1.339 |
| **物体互相注意，只给运动** | **1.603** | 1.577 | **1.167** |
| 物体互相注意，运动 + H3 第 36 层（两路） | 1.617 | 1.611 | 1.269 |

- 互相注意的增益主要在被撞动的物体上（−36%，已经在动的 −10%）：预期达到，增益确实来自物体间的相互作用。
- 逐物体读时，H3 特征对被撞动的物体有用（1.83 → 1.47），对已经在动的反而差（1.76 → 1.88）。有了互相注意以后，H3 特征两类都不再有用。

## 2026-12-08 05:06 预测换算成命中率（30 fps，3,221 段，1413300 ro30x4w）；队列已空

- 1 个 token 内 / 0.5 个 token 内：不预测 0.321 / 0.166；H3 第 36 层 0.424 / 0.210；只给运动的逐物体 MLP 0.432 / 0.214；物体互相注意只给运动 0.485 / 0.277；加 H3 第 36 层 0.492 / 0.287。
- 报告第 6 版（第 8 节第三张表）；看板 M25-9、M25-10。LPD 作业全部结束，没有作业跨过 08:00 的维护。
- 待用户决定的方向（见本文件上一节和对话）：状态决定度（同一状态换噪声种子的轨迹方差占比）+ 读写闭环（写入状态后在第 33–42 层读回必须一致）+ 稠密状态 + 小而独立的 Evolve。四个便宜的定向实验：状态决定度基线、层 × 噪声因果图（整块替换，不沿探针方向）、x̂0 读出对照、稠密状态的 Render。维护结束（12-10 23:59）后才能跑。

## 2026-12-08 早：方向定为“对齐碰撞与相互作用事件”（用户同意）

**用户决定（07:30 前后）**：否决“仿真当老师训动力学”作为主线（和 PhysCtrl / MotionCore / Particle Forcing 撞车）；提出专门对齐“未来怎么碰撞、怎么相互作用”的变量；同意沿这条线做；批准下载 CoTracker；要求以后能延伸到非刚体、流体、烟花。
论证页面（证据 + 图 + 延伸设想）：https://claude.ai/artifact/3CxQidSbLPGGdy2sQYjLoT ，生成脚本 `lpd/pivot_report.py`（`python3 lpd/pivot_report.py docs/pivot_report.html`，图片在 `docs/pivot_assets/`，发布时要带 4 张图的 files 映射）。

**维护前窗口跑完的作业（全部读完，数字在 `logs/lpd_jobs.txt`）**
- K 条候选轨迹（`probe_h3.py` 的 `setk`，`PROBE_KONLY=1` 不跑 H3）：3,221 段，一条 1.603 / 命中 0.485；4 条里最好 0.953 / 0.658；8 条里最好 0.788 / 0.730；头自己排第一的 1.870 / 0.474（挑不出来）。只给位置：2.608 / 0.362 → 8 条里最好 1.001 / 0.644。
- 命中率随时间（`fr_`）：一条轨迹 +4 帧 0.95，+12 帧 0.72，+28 帧 0.38，+68 帧 0.23。
- 事件拆分（`PROBE_WAVES=1`，`waves()`）：被撞动的测试物体 164 / 静止 802 / 已在动 1985。按开始动的时间，误差 ÷ 不预测：+16 帧内 0.44–0.56，+20..36 帧 0.77–0.97，+40 帧以后 1.2–2.1（都不如不预测）。谁会被撞 AUC：H3 第 36 层 0.750，互相注意 0.776（521 段）/ 0.827（3,221 段），8 条里最好 0.953。开始时间差 17 帧。互相注意的头并没有比 H3 在“后面的波次”上掉得少。
- H3 特征只进候选的 logits（`PROBE_SEL=1`，521 段）：没有帮助（0.428 对 0.421 / 0.409）。
- 状态决定度（`sample.py` 的 `LPD_SEEDK` / `LPD_CLIP_STRIDE`，`slurm/lpd_evalsd.sbatch`，`eval_gt.py` dump 里的种子散布汇总）：冻结 H3 四个种子的散布 1.49 token ≈ 偏差 1.47；给真状态的 LoRA 1.30 / 1.38（比值 0.87，没到事先写的 0.7）。画面上：台球是“四个种子四种结果”，多米诺是“四个种子都没倒”（事件缺失）。样本在 `runs/lpd-sd30/k{1,2,3}o{0,1,2}/`，评测在 `runs/lpd-evalgt/_sd30/`。
- CoTracker3 已下载（作业 1413820）：权重 `models/facebook__cotracker3/{scaled_offline,scaled_online}.pth`，代码 `third_party/co-tracker/src`。未读过、未运行，加载权重用 `weights_only=True`。

**文献核对（调研代理，摘要工具读的全文，引用前要核 PDF）**：没找到把视频 DiT 隐藏状态对齐到事件变量的工作。要避开的两句话：“仿真教动力学”、“并行去噪算不了连锁”（Seriality Gap 2607.13031 已说）。最近的：2610.03154（探针读碰撞量，球都在动）、PhysisForcing 2606.28128（对齐稠密轨迹）、FORCE 2611.00023（slot 模型，排除接触）、MotionCore 2611.08904（H3 上、DiT 外的接触模块）。笔记：`research_notes/探针之后怎么用/interaction_event_prior_work.md`。

**下一步（维护 12-10 23:59 结束后；判据写在论证页面第 8 节）**
1. 事件探针：层 × σ，逐 token、对 5 个上下文 latent 做注意力，读“谁被撞 / 何时”。
2. 事件头：互相注意 + 被撞物体加权 + 多候选，直接预测事件。
3. 事件对齐进 DiT（LoRA，第 33–42 层），对照同预算的稠密轨迹对齐。
4. 因果性：改一个事件看成片。
5. CoTracker 在仿真片段上检测事件，对着真值量准确率，再用于真实视频。
未定：I2V 入口是否现在排（用户未答）；旋转 / 深度的下载（用户未答，事件线暂时不需要）。

看板数据版本（2026-12-08 07:45）：milestones v47、tasks v47、results v39；本地 28 / 178 / 474 行；新里程碑 M27（任务 M27-1..12，其中 8–12 待做）。补丁脚本 dash_1208f.py 已用过一次，不要重跑。
- 论证页面第 2 版加了 4 段种子对比视频（`lpd/sd_videos.py`，作业 1413828，输出 `docs/pivot_assets/vid/`）。重新发布时页面 + 图 + 视频的 files 映射都要带；视频要写 contentType video/mp4。

## 2026-12-08 08:30：维护期间排好的作业和写好的代码（全部 PENDING，12-10 23:59 之后自动开跑）

用户："都做一下吧…然后就是去编写代码吧"。五个实验的对应关系（判据在论证页面第 8 节，事先的预期逐条写在 `logs/lpd_jobs.txt`）：

| 实验 | 代码 | 已排的作业 | 输出 |
|---|---|---|---|
| 1a 事件探针（逐层 × σ，按掩码平均的特征） | `probe_h3.py` 的 `body_probes` 加了 `hit_auc`、`onset_err_fr` | 1413833 `lpd-probe-ev30` | `runs/lpd-probe/ev30/result.json` 的 `sigma/*/layers[l]/body/{ctx,fut}` |
| 1b 事件探针（逐 token，5 个上下文 latent × 25 个 token，第 36 层） | `probe_h3.py` 的 `tokset`（`PROBE_TOK=1`，要 `--lean` 或 `--extra`） | 1413867 `ro30tok`（521 段）、1413868 `ro30x4tok`（3,221 段） | `runs/lpd-probe/ro30{,x4}tok`，键 `tok_pos_w5_*`、`tok_hist_w5_*` |
| 2 事件头 | `probe_h3.py` 的 `setev`（`PROBE_KONLY=1 PROBE_EV=1`） | 1413834 `ro30x4e`（3,221 段）、1413835 `ro30e`（521 段） | `runs/lpd-probe/ro30x4e`，键 `setev_w{1,5,20}_*`、`_ev_*` |
| 3 事件对齐进 DiT | `lpd/dit_align.py` + `slurm/lpd_align.sbatch`（本会话的分支写的，我检查过标签、损失、检查点格式） | 训练 1413857 / 59 / 61 `lpd-align-{event,traj,none}`；采样 1413858 / 60 / 62（afterok）；评测 1413863 `lpd-evalgt-align30`、1413864 / 65 `lpd-evalal-h{0,1}` | `runs/lpd-align/`，`runs/lpd-s1-30/align-*`，`runs/lpd-evalgt/align30.json`，`runs/lpd-evalgt/_al30/` |
| 4 改事件看成片 | `sample.py --event-edit freeze|delay`（`LPD_EVENT_EDIT`） | 1413851 / 1413852 采样，1413853 / 1413854 评测（afterok） | `runs/lpd-ed30/`，`runs/lpd-evalgt/_ed30/ed-h{0,1}/ev_*.json` |
| 5 CoTracker 事件标签 | `lpd/cot_events.py` + `slurm/lpd_cot_events.sbatch`（本会话的分支写的；跟踪部分我没有逐行检查） | 1413866 `lpd-cot-cot30` | `runs/lpd-cot/cot30/{result.json,rows.npz}`，日志行 `COT (a)/(b)/(c)` |

另外两组：
- 成片的事件混淆（漏掉 / 编出 / 种子决定）：`eval_gt.py` 的 `EVALGT_STILL=1`，作业 1413836–1413847 `lpd-evalsd2-*` → `runs/lpd-evalgt/_sd30/sd2-*/ev_*.json`、`still_*.npz`。
- 全部 73 段的种子对比视频：1413848–1413850 `lpd-sdvid-o{0,1,2}` → `docs/pivot_assets/vid/*.mp4` + `index_o*.json`。

**维护后收尾的步骤**：读各作业日志，对照预期写进 `lpd_jobs.txt`；`python3 lpd/pivot_report.py docs/pivot_report.html` 重新生成（会自动读 `sd2-*` 的事件混淆并把视频按错法分组；这一支代码没有数据测过，第一次生成要检查）；发布时 files 映射要带上全部 mp4（约 45 MB，接近单个页面 64 MB 的上限，超了就只放每组前几段）；看板 M27-8 到 M27-12 逐项更新。

没有数据测过、第一次运行要盯的新代码：`tokset`、`dit_align.py`、`cot_events.py`、`setev`、`body_probes` 的事件探针、`eval_gt.py` 的 STILL 段、`sample.py --event-edit`、`sd_videos.py ALL:`、`pivot_report.py` 的 `pool_ev` 一支。每个 sbatch 都先跑冒烟（`lpd_evalsd.sbatch` 和视频作业除外）。

看板数据版本（2026-12-08 08:40）：milestones v48、tasks v48、results v39；本地 28 / 179 / 474 行（dash_1208g.py 已用过一次）。

## 2026-12-08 08:50：I2V 入口和旋转 / 深度下载（用户："我觉得你现在去做吧"，我理解为这两件都做）

- **H3 的原生模式就是 I2V**（读 `mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py`）：官方序列是 [文本 | 关键帧行（1 个 latent）| 音频 | 目标视频]，关键帧加噪到 t = 0.999 后固定。我们的 LPD rig（`h3rig.py`）是自己搭的"续写"布局：没有关键帧行，5 个干净的上下文 latent。
- **I2V 基线**：`lpd/i2v_sample.py` + `slurm/lpd_i2v.sbatch`，走官方 I2V 路径（`Sampler.sample`，`n_ctx = 0`），关键帧 = 片段第 16 帧，空 prompt，生成 107 帧；`eval_gt.py` 看到 `result.json` 里的 `i2v_shift` 会把解码出的帧放到片段第 16 帧起再打分。作业 1413871–1413874（4 个噪声种子 × 73 段 → `runs/lpd-i2v30/k<K>/i2v`），评测 1413875 / 76（→ `runs/lpd-evalgt/_i2v30`）。这只是冻结模型；带状态的 I2V Render 需要一个带关键帧行的训练 rig，**还没写**。
- **旋转 + 速度**：`probe_prep/scripts/dl_nv_rot.py` + `slurm/lpd_nv_rot.sbatch`，作业 1413870 → `data/nvsynth/meta/physrot_<scene>.npz`、`data/nvsynth/nvx/meta/physrot_<scene>.npz`（键 `<run>|<cam>|rot`、`|vel`、`|colors`）。
- **深度不下载**：HF 上深度一个场景约 1 TB（台球 1,343 GB、保龄球 835 GB、多米诺 1,209 GB），全集约 10 TB。稠密状态改用 CoTracker 的点轨迹；只取 73 段测试片段的深度约需传输 110 GB，以后需要再说。
- 现在队列里共 41 个 LPD 作业，全部等维护结束。

## 2026-12-12 03:00：第一轮实验读完（维护 12-08 18:48 提前结束，41 个作业里 40 个完成，CoTracker 修 bug 后重跑完成）

逐条数字和对照预期在 `logs/lpd_jobs.txt`（2026-12-12 的几条 READ）和论文证页面第 10 节（第 5 版，https://claude.ai/artifact/3CxQidSbLPGGdy2sQYjLoT）。要点：
- **1a 达到判据**：σ = 1 时从上下文 token 线性读"谁会被撞"，第 39 层 AUC 0.89；"何时"差 17–21 帧。
- **2 差一点**：事件头 AUC 0.93，但说中（0.90）和误报（0.18）不能同时满足判据；轨迹误差随被撞物体权重变差；晚发生的事件仍不如不预测。
- **3 没达到**：事件对齐 / 轨迹对齐 / 只训 LoRA 的成片命中率都是 0.20–0.21（写入真状态 0.33）。事件对齐让成片更保守。结论：对齐没传到画面，事件要写进去。
- **4 没达到**：被撞物体的状态改成"不动"，成片里 0.66 仍离开原地（不改 0.91，不给状态 0.43）。H3 自己补碰撞 vs 撞击者遮挡，没分开。
- **5 没达到**：CoTracker 事件精确率 0.79、召回率 0.42；物体轨迹误差 2.09 token，远差于预估，**原因未查**（先看静帧 / 覆盖率 / 不可见时保持末值）。
- **成片事件混淆**：冻结 H3 说中 0.70 / 误报 0.28；真状态 0.84 / 0.10；编解码 0.98 / 0.004。
- **I2V 基线**：命中 0.110，事件 0.59 / 0.45，静止物体 41–51% 被画成动了；种子散布没有变大（1.35），偏差变大（1.77）。
- 旋转 + 速度已下载：`<set>/meta/physrot_<scene>.npz`（1.6 GB）。
- 还在跑：1499957 / 1499958 `lpd-evalpr-h{0,1}`（已有的"预测状态"成片的事件混淆 → `runs/lpd-evalgt/_pr30`），预期说中 0.70–0.78、误报 0.12–0.20。
- 新脚本：`lpd/still_tab.py`（按类别拆静止物体的表）。
- 看板：milestones v49、tasks v49、results v40；本地 28 / 181 / 500 行（dash_1212a.py 已用过）。

**已停下来向用户汇报，下一步未定。** 我的建议（未执行）：(1) 把事件头的输出接到载体写入那条路；(2) 实验 4 的混淆用"撞击者也改掉"的对照分开；(3) 查 CoTracker 轨迹误差。

## 2026-12-12 03:40：代码核查——哪些地方把时间抹掉了（用户："你不可以把 27 个 future latent 弄一起读"）

逐个文件查过（`grep` 所有对 latent / 帧取平均的地方，再读上下文）。**把时间轴压掉的读法：**

| 位置 | 怎么压的 | 受影响的结论 |
|---|---|---|
| `probe_h3.py:pool_body` | 未来特征 = 27 个未来 latent 的**平均**；上下文特征只取**最后一个**上下文 latent | 探针报告里所有"未来 token"的图；实验 1a 的"何时"（17–21 帧）；"H3 没把刚才怎么动的线性摆出来"（R² 0.56，一个 latent 里看不到位移）；读出头里的多层特征 `XM` |
| `probe_h3.py:pool_clip` | 整段层面：上下文一份，未来只分三段 | 倒放 / 碰撞的整段探针 |
| `dit_align.py`（实验 3） | 对齐头的输入 = 未来 27 个 latent 的平均 | 实验 3 的事件对齐：让一个时间平均的特征去预测"第几帧开始动"，目标本身不合理。"对齐没传到画面"这条结论要用按 latent 分开的版本重做 |
| `dit_state.py`（M21 / M24 的 DiT 内状态行） | 每个物体**一个**状态 token，时间坐标固定在最后一个上下文 latent，整条 3 秒轨迹从这一个 token 输出 | "状态行读得对但成片不用" |
| 以上全部 | 只在物体**第 16 帧所在的 token 位置**读；物体走开以后那个位置上已经不是它 | 所有按物体读的未来特征 |

**没有这个问题的：** `dit_dyn.py`（每个物体 × 每个未来 latent 一行，带时间坐标）、载体 token（逐 latent）、`tokset`（5 个上下文 latent 分开）、新写的 `tfut`（27 个未来 latent 分开）和 `setst`（每个评分帧一个 token）。

**要收回或重测的说法：** "H3 不知道什么时候"（等 `ro30tf` / `ro30x4tf`）；实验 3 的结论；"看见的运动 R² 只有 0.56"。

## 2026-12-12 04:15：实验总记录 `srcfield/EXPERIMENTS.md`

用户要求把从头到尾测过的东西写成一份文档（数据量、结果、怎么测的，尤其是“取平均的 latent 还是每个 latent 都测”）。文件 `EXPERIMENTS.md`（约 1,400 行）：第 0 节是共同设定、指标定义、时间轴读法的标签和 12-12 的代码核查；0.6 节是 58 个实验块的时间轴一览；之后 M0–M27 逐个按同一模板写；末尾列出整理时发现的记录不一致。M0–M24 由三个子代理对着 HANDOFF、看板和代码整理（分块在 `docs/experiments_parts/`），M25–M27 是我写的。重新合成：改分块后跑一遍本节上方 `lpd_jobs.txt` 里同一时间的那段合成脚本（head + 四个分块 + 附录）。还没提交到 git。
