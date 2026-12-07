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
