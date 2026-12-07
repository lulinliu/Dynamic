# LPD-DiT 尚无人做全，新意只剩闭环与对照

在这批笔记覆盖的 2023–2026 年文献（截至 2026-12-02）里，**没有找到任何一篇论文同时实现 LPD-DiT 的 Extract → Evolve → Render 闭环**，但这只是"没搜到"而不是"不存在"：笔记自己给出的把握约为 65–75%，匿名的 ICLR 2027 / CVPR 2027 投稿、最近两周的 arXiv、以及机器人"world action model"词汇下的论文这三个盲区都没有扫到。更要紧的是，标题级的想法已经被占：**MotionCore（arXiv 2611.08904，2026 年 11 月）已经发表了"带显式位置/速度的潜空间神经模拟器递归滚动 + 冻结视频扩散模型当渲染器 + Physics-IQ 刚体子集"**，而且它的 v3 版本直接把 MiniMax H3 当作第二个被驱动的冻结骨干（刚体子集 39.36 → 44.62）；Physical Registry（2610.16365）和 VR-JEPA（2609.40129）占了"预测状态在每个去噪步被 DiT 读取"，Phantom（2604.08503）是"状态与视频同一扩散时间联合去噪"的反面设计，NewtonGen、LDR 占了"显式运动学 + 学习残差"。还没被占的是三件事：把**同一个冻结 DiT 既当状态编码器又当渲染器**（从它的 hidden state 读 S0、在扩散时间之外演化、再写回它自己），**稠密拉格朗日 token 按当前位置做交叉注意力**的渲染接口，以及**状态来源 × 动力学形式的受控对比**。对下一步的两个问题：(a) "状态滚一次就固定"与"状态进去噪循环"在冻结骨干上没有任何直接对比，最接近的 Physical Registry 消融是在全量微调、66 条训练视频、基线未说明实现的条件下做的，只能算提示性证据；凡是真正消融过调度的工作都指向"状态领先于像素"，而逐步硬修正几乎无效。(b) 用 flow matching 生成轨迹已有多个先例，但全部是"采样一次后固定"，且**没有任何论文测量过回归器的预测速度/真实速度比**，"均值塌缩"是被广泛断言而非被测量的结论。本报告的大量 2026 年证据来自摘要级阅读或摘要型抓取工具，数字在写进论文前都需要对 PDF 复核。

## 最接近的几篇各占一块，没有一篇闭合"读出–演化–写回"回路

先说明证据标注。只有 MotionCore、Physical Registry、Phantom、PhysVideoGenerator 四篇是逐句读过 arXiv HTML 全文的（下文记作〔原文〕，但 PDF 与图片未看，只看了图注）；其余标〔工具摘要〕的条目是通过摘要型抓取工具读 HTML，超过约 10 万字符的页面被截断，附录常缺；〔仅摘要〕只读了 arXiv 摘要页；〔仅片段〕只见于搜索结果。所有"没有找到"的陈述都是对搜索结果的描述，不是对文献全集的断言。

下表把与本方案重合最多的工作按要素对齐。五列分别对应：物理时间状态与扩散时间 τ 分离且只滚一次；状态取自生成器自己的 hidden state；共享权重的递归转移并带显式运动学；冻结视频 DiT 在每个去噪步用交叉注意力读整条轨迹且 token 放在当前位置；状态来源与动力学形式的受控对比。

| 工作 | τ/t 分离、滚一次 | 状态来自 DiT hidden | 共享递归 + 显式 p/u | 冻结 DiT 交叉注意力、随动位置 | 受控对比 |
|---|---|---|---|---|---|
| MotionCore v3（2611.08904） | 有 | 无（外部重建 agent） | 有（逐物体刚体状态 + 256×32 场景潜变量） | 部分（骨干冻结，但接口是渲染出的逆深度视频） | 无（仅 50 步、单种子的处理器试点） |
| Physical Registry（2610.16365） | 部分（预测只算一次，每步重注入后在层内与视频共演化） | 无（V-JEPA 2.1） | 无（现成 JEPA 预测器，一次性） | 部分（每步都读，但走联合自注意力，且微调 DiT） | 部分（接口消融、内容消融） |
| VR-JEPA（2609.40129） | 有 | 无（V-JEPA 2.1） | 部分（自回归共享预测器，无运动学） | 部分（门控交叉注意力 + 调制，Wan2.2 加 LoRA） | 部分（V-JEPA vs DINOv3） |
| Phantom（2604.08503） | 无（同一 flow 时间联合去噪） | 无（V-JEPA2 目标） | 无 | 部分（冻结 Wan2.2 视觉支路，双向交叉注意力） | 部分（V-JEPA2 vs VideoMAEv2） |
| LDR（2608.09926） | 有（根本没有扩散） | 无（自训编码器） | 有（显式运动学积分 + 高阶残差） | 无（自带 warp 解码器） | 部分 |
| NewtonGen（2509.21309） | 有 | 无（提示词解析） | 有（9 维状态的神经 ODE） | 无（光流 → 噪声扭曲） | 部分 |
| Re2Pix（2604.11707） | 有 | 无（DINOv2） | 部分（自回归特征预测，无 p/u） | 无（DiT 从头训练，通道相加） | 无 |
| ViMoLa（2610.25595） | 有 | 无 | 无（一次性、仅文本） | 部分（冻结 Wan 2.2 + 零门控交叉注意力，但 token 无位置） | 部分（oracle / 预测 / 打乱） |
| Envisioning the Future（2604.09527） | 不适用（不渲染） | 无（DINOv3） | 部分到有（逐步自回归、权重复用、Δx 累积、当前位置 RoPE） | 无 | 无 |
| DreamTraj（2608.00486）/ MotionForesight（2607.16192） | 不适用（不渲染） | 有 / 部分（读冻结视频扩散模型内部表征预测轨迹；MotionForesight 加了 LoRA） | 无（一次性） | 无 | 无 |

**MotionCore 是审稿人会第一个打开的论文。** 它的状态是逐物体的显式刚体状态（位置、速度、角速度、形状代理）加一个 256×32 的场景占据潜变量，由一个共享的 latent neural operator 步骤逐帧推进，位置更新是"显式运动学积分 + 有界学习残差"，接触用解析冲量；它"从不通过视频目标训练算子"，视频骨干冻结〔原文〕（[MotionCore v3](https://arxiv.org/html/2611.08904v3)）。与本方案的差异同样明确：初始状态来自外部估计而不是 DiT hidden state，状态是每物体十几维而不是稠密的拉格朗日 token 场，生成器看到的是一段渲染出来的控制视频而不是状态 token，两个版本都没有任何进入生成器的交叉注意力，也没有路径一致性损失、没有状态来源对比、没有一次性 vs 递归的对比〔原文〕（[MotionCore v3](https://arxiv.org/html/2611.08904v3)）。

**Physical Registry 占的是"预测状态住在 DiT 里、每步都被读"。** 它把 8 个帧状 slot（Cosmos v2.5 2B 配置下共 28,160 个普通 DiT token）沿时间轴拼在视频 token 后面，用冻结的 V-JEPA 2.1 编码器加预测器从首帧出一次性预测来初始化；这些 token **既不加噪也不去噪**，每个去噪步都从同一个预测重新初始化，只在该次前向的各层里通过联合自注意力与视频 token 共演化，并在一个中间 block 上被监督去对齐真实未来的 JEPA 特征；整个 DiT 被微调〔原文〕（[Physical Registry](https://arxiv.org/html/2610.16365v1)）。所以它的"动力学"只是现成 JEPA 预测器的 7 步外推，没有学习的转移算子，没有运动学，也不读 DiT 自己的普通 hidden state。它的训练集是 212,100 条视频，来自 WISA、InternVid 和两套 NVIDIA 合成数据（SDG-PhysXSim、SDG-RobotSim），并排除 Physics-IQ 视频〔原文〕（[Physical Registry](https://arxiv.org/html/2610.16365v1)）；这与本项目关注的数据族重合，把 SDG-PhysXSim 对应到 NVIDIA 的 Synthetic-Physical-Interaction-Scenes 是笔记作者按名称做的推断，论文没有用一句话写明。

**其余几篇各自补上一角。** VR-JEPA 是"冻结预测器自回归滚出十个状态 → 门控交叉注意力适配器注入 Wan2.2"的最近公开实例，并带 V-JEPA 2.1 对 DINOv3 的状态来源消融（65.9/46.1 对 65.3/43.8，ID/OOD），但任务是视频推理而非物理，生成器加了 rank-32 LoRA〔工具摘要〕（[VR-JEPA](https://arxiv.org/html/2609.40129)）。Phantom 冻结 Wan2.2-TI2V-5B 视觉支路，从头训练一条镜像的物理支路对 V-JEPA2 潜变量做 flow matching，两条支路共享同一 flow 时间并用双向交叉注意力耦合〔原文〕（[Phantom](https://arxiv.org/html/2604.08503v3)）——它正好是"物理时间与扩散时间不分离"的对照组。LDR 用共享三层 MLP 只回归三阶及以上残差、其余走固定运动学积分链，在 PhyWorld 式基准上 ID/OOD 位置误差为 0.050/0.068，而 DiT-S 视频扩散基线为 0.086/0.592，但状态由任务内从头训练的编码器给出，渲染靠 warp，没有扩散模型〔工具摘要〕（[LDR](https://arxiv.org/html/2608.09926)）。Re2Pix 在流程形状上最像（先自回归滚语义特征、再让扩散模型渲染整条轨迹），但状态来自 DINOv2、DiT 从头训练、融合方式是通道相加并且去掉了交叉注意力〔工具摘要〕（[Re2Pix](https://arxiv.org/html/2604.11707)）。

### MotionCore 两条旧笔记互相矛盾，其实是 v1/v2 与 v3 的差别

两条早先的笔记都准确，只是各自描述了不同的 arXiv 版本而没有写版本号，不能合并引用。该论文有三个版本：v1（2026-11-06）、v2（2026-11-09，内容与 v1 相同，字符串检查能找到"28.14""control-branch LoRA""native-VACE fallbacks"而找不到"44.62""30.27""SolarRenderer""Astra"）、v3（2026-11-25，实质性重写）〔原文，版本日期来自摘要页的工具摘要〕（[v2](https://arxiv.org/html/2611.08904v2)，[arXiv abs](https://arxiv.org/abs/2611.08904)）。

在 **v1/v2** 里，生成器只有 Wan2.1-VACE-1.3B，MiniMax-H3 只是被比较的基线；接口是按实例上色的标签控制视频，另有一个 6.7×10⁴ 参数、在投影物体中心处 splat 特征的学习适配器，以及一个只被点名两次、没有任何 rank/目标/训练描述的"control-branch LoRA"；初始状态来自"允许的观测历史"；主结果是 **28.14 ± 0.41**，81 个样本里含 **20 个回退到原生 VACE 的样本**，作者明写这些分数"do not isolate a causal benefit of the simulator"〔原文〕（[MotionCore v1](https://arxiv.org/html/2611.08904v1)）。在 **v3** 里，接口换成由重建网格随预测质心平移（不施加预测旋转）后光栅化得到的逆深度视频，"不需要新的视频适配器训练阶段"；初始状态换成一个 GPT-6-Astra 辅助的场景重建 agent（输出网格、相机、材质和逐帧质心估计）；被驱动的骨干变成两个，Wan2.1-VACE-1.3B 从 20.05 升到 **30.27**，**MiniMax-H3 经"SolarRenderer"从 39.36 升到 44.62**〔原文〕（[MotionCore v3](https://arxiv.org/html/2611.08904v3)）。v1 的两条自我限定（20 个回退、未隔离因果）在 v3 中是被删掉而不是被回答：v3 不再给 ± 标准差，不说是否有回退，而且"骨干 vs 骨干 + MotionCore"并不是等信息量消融，因为加 MotionCore 的那一臂额外拿到了一个大模型 agent 的场景重建。v3 的表 1 还有从自身数字就能看出的错误：两个骨干的 ATE-3D 都变差却按改进样式标注，H3 的 MSE 变差（.0048 → .0051），H3 的 SI-MSE 增量印成 .064 而实际差值是 .0064；VACE + MotionCore 的 30.27 仍低于 CogVideoX-5B-I2V 的 30.59，与摘要"超过更大的通用模型"的说法不符〔原文〕（[MotionCore v3](https://arxiv.org/html/2611.08904v3)）。v3 重写后内部还有不一致（状态一处写 R^14、附录写 R^10，损失权重与检查点选择规则前后不同），超参数细节不可靠。

有一条只存在于 v1 附录 D.2、对本项目很有用的证据：把算子与视频损失联合训练时，物理损失权重为 1 则算子误差不变，权重为 0 则扩散梯度把算子推向"更多运动"、短程误差从 0.56 近乎翻倍到 0.96，冻结管线比联合训练臂的逐场景命中率高 0.054 ± 0.017（n=32），作者的结论是"扩散损失对物理变量携带的信号太少，不足以监督动力学模型"〔原文〕（[MotionCore v1](https://arxiv.org/html/2611.08904v1)）。

### 已有工作在 MiniMax H3 上留下的数字

本项目骨干是 MiniMax H3，下表汇总笔记里所有使用 H3 或报告 H3 数字的地方。这些数字协议各不相同，互相不可比。

| 来源 | 设置 | H3 数字 | 备注 |
|---|---|---|---|
| MotionCore v1 与 v3 表 1 | 作者自选的 81 段 Physics-IQ-Verified 刚体子集，4 个扩散种子 | Score 39.36，ST-IoU .236，MSE .0048；RigidBench IoU .202 / L2 .198 / Chamfer .328 / ATE .186 / ATE-3D 2.00 / SI-MSE .0375 | v1 与 v3 完全相同；是重跑还是抄录未逐行说明 |
| MotionCore v3 表 1 | 同上，H3 + MotionCore（深度条件经"SolarRenderer"进入 H3） | Score **44.62**，ST-IoU .424，MSE .0051；RigidBench IoU .303 / L2 .150 / Chamfer .241 / ATE .174 / ATE-3D 2.01 / SI-MSE .0311 | "SolarRenderer"在全文无定义、无引用，深度如何进入 H3 无法确定 |
| Physics-IQ Verified 官方榜（README） | 完整 198 段基准，I2V | MiniMax H3 (FL2VA) **39.8 ± 0.4**（2026-09-04）；MiniMax H3 Max 36.2 ± 0.7 | 榜上没有 H3 的 V2V 行，也没有刚体子集行 |
| Physical Registry 表 2 参考行 | Physics-IQ Verified | I2V 39.8 ± 0.3（标 * 为引用已发表值，榜上是 ± 0.4）；**V2V 37.71 ± 1.75（无 *，作者自跑）** | 目前唯一见到的 H3 V2V 数字 |
| World2Motion | 两阶段基线：先用 MiniMax-H3 生成视频再用 CameraHMR 恢复人体运动 | jerk 37.22（对比其联合模型 8.35） | H3 只作为基线的视频生成器 |

来源依次为 [MotionCore v1](https://arxiv.org/html/2611.08904v1)、[MotionCore v3](https://arxiv.org/html/2611.08904v3)、[Physics-IQ README](https://raw.githubusercontent.com/google-deepmind/physics-IQ-benchmark/main/README.md)、[Physical Registry](https://arxiv.org/html/2610.16365v1)〔以上原文〕和 [World2Motion](https://arxiv.org/html/2609.37004v2)〔工具摘要〕。三点解读：第一，MotionCore 的 39.36 在作者自选的刚体子集上，无法与榜单全量的 39.8 互相核对，只能说二者互不矛盾；Physics-IQ Verified 论文本体（2606.18943）里根本没有出现 MiniMax / Hailuo / H3〔原文〕（[Physics-IQ Verified](https://arxiv.org/html/2606.18943)）。第二，H3 开箱即强：在 MotionCore v1 的子集上未改动的 H3（39.36）远高于"1.3B 骨干 + 模拟器"（28.14），所以任何在 H3 上加状态的收益都必须对着未改动的 H3 报告。第三，Registry 自跑的 H3 V2V（37.71）低于其 I2V 引用值（39.8），而表中 Cosmos 系骨干都是 V2V 高于 I2V；这两个数来自不同来源和提示词设置，不能直接相减，但它提示 H3 在视频续写设置下的基线需要本项目自己测准。另外，探测文献里没有找到任何针对 MiniMax / Hailuo 系骨干的层 × 噪声扫描。

## 逐要素清点：真正没人占的是读出–写回闭环、随动位置的渲染和两轴对照

下表给出逐要素的结论，随后分述依据。

| 要素 | 最近的先例 | 还剩的新意 | 把握 |
|---|---|---|---|
| Extract：从冻结视频 DiT 的 hidden state 取 S0 | 探测论文（2610.03154、2606.05328）；VPP、LeanWAM 把 DiT hidden 读成预测表征给策略；DreamTraj、MotionForesight 读成未来轨迹但不渲染；ConDA 从冻结扩散潜变量学动力学状态 | "读"这一步本身不新；**把它当作递归动力学的初始条件并把滚动结果写回同一个冻结 DiT** 没找到 | 中 |
| Evolve：共享递归 + 显式 p/u + 潜变量 z | GNS 配方；WorldParticle（注意力 + 3D RoPE + 显式 p/v 更新）；LPWM/DDLP（每 patch 粒子带显式 2D 位置 + 潜变量）；OCK、NewtonGen、LDR、MotionCore | 转移本身会被说成"GNS/WorldParticle 配方搬到 2D 潜网格 token"；新意只在 token 级、免检测器、状态出自生成模型 | 低到中 |
| Render：冻结 DiT 交叉注意力读整条轨迹、token 放在当前位置 | ViMoLa（冻结 Wan + 零门控交叉注意力，token 无位置）；SlotAdapt 视频版（冻结 SD1.5 + slot 交叉注意力，无动力学）；Tracktention（高斯位置偏置）；Wan-Move（沿轨迹复制首帧潜特征） | **持久 token 集带随轨迹移动的旋转位置编码、在冻结视频 DiT 里做交叉注意力** 没找到 | 中 |
| τ 与 t 两条时间轴分离 | 所有"先预测再渲染"的管线都隐式具备；ODEWorld 已白纸黑字写出"physical time rather than the noise space" | 只能作为分析性框架并配耦合基线来主张，框架本身应引用 ODEWorld | 低 |
| 路径一致性（一步 2Δt = 两步 Δt） | Shortcut models / Dreamer 4（在去噪轴上）；Escaping the One-Step Trap（2611.38266，物理时间上的 option-semigroup）；World Models as Group Actions（2605.24578） | 仅限"用于调节冻结视频 DiT 的状态轨迹"这一应用 | 低 |
| 受控对比：状态来源 × 动力学形式 | 只有碎片：VR-JEPA、Phantom 各换一次编码器；Registry 换接口；MotionCore 换处理器 | **两轴完整对照没有先例**，是最站得住的贡献 | 中到高 |

### Extract 有充分动机，但"意外性"已被探测论文削弱

支持这一步的公开证据已经很多。"Does Physics Live in the Activations?" 报告模拟器给出的运动学与刚体量可以在去噪早期从视频 DiT 激活中线性解码，信息"全局计算、局部存储"在物体上的 token 里，探针方向还能当操控向量〔仅摘要，未知探测的是哪些 DiT、哪些层〕（[2610.03154](https://arxiv.org/abs/2610.03154)）。"The Invisible Hand of Physics" 对 Wan-1.3B、CogVideoX-2B、LTX-2B 做线性探针，物理合理性在 IntPhys + InfLevel 上平均 **81.27%（Wan-1.3B）对 71.36%（V-JEPA 2 ViT-L），VAE 潜变量在 50% 的随机水平**，最佳 block 在 0.61–0.73 的相对深度〔工具摘要〕（[Invisible Hand](https://arxiv.org/html/2606.05328v2)）。把 DiT/U-Net hidden state 读成"预测性表征"在机器人策略里已是成熟做法：VPP 用微调后的 SVD 单次前向的上采样层特征，CALVIN ABC→D 上视频扩散特征 4.33 对 Stable-VAE 2.58〔工具摘要〕（[VPP](https://arxiv.org/html/2412.14803v2)）；LeanWAM 在冻结的 Cosmos-Predict2.5-2B 上取第 18 个 block、单一 flow 时间 τ=0.75 的 hidden state，经注意力池化成 32 个"world token"〔工具摘要〕（[LeanWAM](https://arxiv.org/html/2611.31740)），配方与 E(H_DiT(V_obs)) 几乎相同，只是给策略用。DreamTraj 在冻结 I2V 扩散模型的早期去噪步读 query-key 注意力轨迹和池化 hidden state，只训练一个轻量 flow-matching Reader 解码 6-DoF 物体轨迹〔仅摘要〕（[DreamTraj](https://arxiv.org/abs/2608.00486)）；MotionForesight 把冻结的 Wan2.1 DiT 加 rank-32 LoRA 改成单步回归器预测未来 3D 轨迹〔工具摘要〕（[MotionForesight](https://arxiv.org/html/2607.16192)）。这两篇都停在轨迹，不回灌生成器。

因此本项目首个实验的结果——H3 hidden state 初始化的未来轨迹误差低于 VAE 潜变量和 RGB、分布外差距最大（单种子）——**在公开文献里没有被重复，但每个分量都有邻近先例**，审稿人可以说"读得出来是预期之中"。最需要补的是 V-JEPA 2 这一臂，因为公开证据两边都有：Wan 级特征在对应、3D 和合理性线性探针上胜过 V-JEPA 2（DiTracker 零样本对应 Wan-14B 51.2 对 V-JEPA 2 33.8），而注意力探针下 V-JEPA 家族在直觉物理上胜过 LTX-Video 13B（MVP 91–94 对 84.33），CogVideoX-2B 第 18 层在 Physion 接触预测上明显不如 86M 的 VideoMAEv2〔工具摘要〕（[DiTracker](https://arxiv.org/html/2512.20606v1)，[layerwise probing](https://arxiv.org/html/2606.09646v1)，[VideoREPA](https://arxiv.org/html/2505.23656v1)）。结论强烈依赖骨干，而 H3 没有任何公开探测数据。公平的 V-JEPA 2 对照应当深度匹配（两类模型的运动/物理信息都在中间深度），并且更强的基线是"V-JEPA 2 + 它自带的预测器"而不是"V-JEPA 2 特征 + 本项目的算子"。

关于读哪里，约十项独立探测研究的结论一致：对应/运动/物理信号集中在网络的中部到中上部（相对深度约 0.5–0.73，唯一例外是信号本身很弱的 Seeking Physics 约 0.33），低到中等噪声最佳，VAE 潜变量里几乎没有；做点匹配时，特定注意力头的 query-key 相似度比 hidden state 向量本身更好〔工具摘要〕（[DiffTrack](https://arxiv.org/html/2506.17220v2)，[HeFT](https://arxiv.org/html/2512.04619v1)，[From Image to Video](https://arxiv.org/html/2502.07001v1)）。笔记记录本项目在 40% / 60% / 80% 深度取 block 输入，这覆盖了文献给出的区间，但审稿人会期待一个对 Q–K / 选头特征的消融。还要注意，这些研究几乎全是在完整片段上读"当前"运动；从只含上下文帧的特征读"未来"运动，最接近的公开协议是 Frozen Forecasting（冻结骨干 + 潜扩散预测器，未来点轨迹平均 Jaccard：WALT 视频扩散特征 0.64，高于 VideoMAE 0.60 和 V-JEPA 0.59）〔工具摘要〕（[Frozen Forecasting](https://arxiv.org/html/2507.13942)）。

### Evolve 的每个零件都有出处，三种动力学打平是文献预期的结果

转移算子这一块最拥挤。GNS 确立了"预测加速度 → 半隐式欧拉积分"的配方〔细节为回忆，本轮未重读〕（[GNS](https://arxiv.org/abs/2002.09405)）；WorldParticle 是最接近的转移设计：粒子 token 的注意力带 3D RoPE，显式预测器积分已知外力后由学习的校正器输出位置与速度残差，短程自回归展开训练，能稳定滚过训练长度，但它是 3D 模拟器粒子、全状态监督、无外观潜变量、无渲染〔工具摘要〕（[WorldParticle](https://arxiv.org/html/2605.15305v1)）。LPWM（ICLR 2026 oral）最接近"每个网格 patch 一个持久粒子、带显式 2D 位置加潜特征"，但没有速度和显式积分，用自带的合成解码器〔工具摘要〕（[LPWM](https://arxiv.org/html/2603.04553)）。Envisioning the Future 是逐步自回归的轨迹模型：一个 transformer 跨步复用、每步用 flow-matching 头采样位移并累加，运动 token 带"当前位置、原点、时间"的轴向 RoPE，但图像编码器是 DINOv3，不渲染视频〔工具摘要〕（[Envisioning the Future](https://arxiv.org/html/2604.09527)）。

本项目首个实验里一次性 / 递归 / 结构化三种动力学在 0.04 token 内打平，这与文献是一致的，而不是反常。结构化递归明显胜出的条件是外推：LDR 的优势出现在 OOD 划分上；2611.38266 报告在截断跨度或双峰噪声下球面 semigroup flow 外推误差最低，而在全跨度、近确定性数据上"单步锚定预测"胜过耗费 16 倍计算的多步 flow〔仅摘要〕（[Escaping the One-Step Trap](https://arxiv.org/abs/2611.38266)）；DPWM 报告直接长程预测优于递归基线，且递归基线换用同样的长程端点目标后也会改善〔仅摘要〕（[DPWM](https://arxiv.org/abs/2608.07420)）；PointWorld 的一次性分块预测在 1 秒视界上减少了漂移〔工具摘要〕（[PointWorld](https://arxiv.org/html/2601.03782v1)）。Gruver 等人发现 HNN 的泛化收益来自隐式的二阶偏置而不是辛结构，Botev 等人在 17 个视觉物理数据集上发现物理先验模型没有显著优于标准方法（[Gruver et al.](https://arxiv.org/pdf/2202.04836)，[Botev et al.](https://arxiv.org/abs/2111.05458)）。连 MotionCore 自己的处理器试点也是平局：LNO、解析 MPM、Transolver、GNOT-CGPT 的 ADE/R_eq 为 0.5181 / 0.5204 / 0.5189 / 0.5184，作者自己声明这是单种子、50 次更新、不支持任何结论〔原文〕（[MotionCore v3](https://arxiv.org/html/2611.08904v3)）。"Better Slots, Better Worlds" 则把鲁棒性主要归因于冻结的预训练特征〔仅摘要〕（[2608.12078](https://arxiv.org/abs/2608.12078)），这与本项目"状态来源拉开差距、动力学形式不拉开"的格局相符。要让三种变体分开，文献指向的判别性测试是：训练视界 H、测试 2H–4H；训练 Δt、测试 Δt/2 与 2Δt；PhyWorld 式的 OOD 速度/尺寸划分；以碰撞为中心的场景；以及对运动敏感的指标而不是 token/像素误差。最后一点尤其重要，因为 "Frozen Flows Forget" 报告只用潜空间损失的 flow 会让被操作物体"根本不动"或瞬移，而"像素误差本身奖励静止的预测"〔仅摘要〕（[Frozen Flows Forget](https://arxiv.org/abs/2609.28414)）——本项目在留出场景上预测速度只有真值的约 0.3 倍，说明当前的平局很可能是在一个对运动幅度不敏感的指标上量出来的。

没有找到任何研究在架构、参数量和监督都固定的条件下，只改变"共享递归 vs 一次性 vs 显式积分"并把状态用于调节视频扩散模型。PhysCtrl 还明确以误差累积为由反对逐步递归预测，因此递归的 F 需要给出滚动稳定性证据〔工具摘要，页面截断〕（[PhysCtrl](https://arxiv.org/html/2509.20358v2)）。

### Render 的机制没人做过，但交叉注意力会被两份消融质疑

"让视频 token 看到移动到它那里的物质"这个想法已经成立：Motion-I2V 把参考潜变量按预测流前向 warp 后当 K/V，Wan-Move 把首帧 VAE 特征沿轨迹复制到后续潜帧（特征复制 FVD 83.5 / EPE 2.6，优于随机轨迹 ID 嵌入的 89.2 / 2.7），Tracktention 让轨迹 token 以"以当前位置为中心的高斯偏置"关注网格 token 再 splat 回去〔工具摘要〕（[Wan-Move](https://arxiv.org/html/2512.08765v1)，[Tracktention](https://arxiv.org/html/2503.19904v1)）。没有找到的是它的这一种实现：冻结视频 DiT 里，视频 token 对一组持久状态 token 做交叉注意力，状态 token 的旋转位置编码跟着轨迹走。RoPECraft 和 DiTraj 移动的是视频 token 自己的 RoPE，是另一种设计；DiTraj 报告重复位置会产生伪影，2609.23658 把物理不合理运动归因于早期去噪步里 RoPE 引起的空间注意力衰减〔工具摘要 / 仅摘要〕（[DiTraj](https://arxiv.org/html/2509.21839v1)，[2609.23658](https://arxiv.org/abs/2609.23658)），这两点是随动位置编码的风险提示。2026-11-30 的 ActTrail"沿预测路径聚合特征并写回其空间位置再并入视频 DiT 的潜时间槽"是最近的近邻，但只读了摘要，是否递归、是否冻结都不清楚〔仅摘要〕（[ActTrail](https://arxiv.org/abs/2611.40621)）。

与本项目当前接口（冻结 H3 的 6 个 block 上零初始化交叉注意力适配器）结构最像的是 ViMoLa：冻结 Wan 2.2 的全部 30 个 block 加 tanh(α) 门控、α 零初始化的并行交叉注意力，推理强度 0.06，强度到 0.10 质量就下降。它给出了一套现成的诊断协议：方向准确率（随机水平 0.250）无适配器 0.287、**打乱的运动码 0.283、预测码 0.442、oracle 真值码 0.531**；它的运动 token 没有位置编码，作者自己承认没有空间落地〔工具摘要〕（[ViMoLa](https://arxiv.org/html/2610.25595)）。审稿人手里有两份对交叉注意力不利的消融：Tora 的融合器消融里交叉注意力（运动 patch 当 K/V）的轨迹误差 18.36 不如自适应归一化的 14.25〔工具摘要〕（[Tora](https://arxiv.org/html/2407.21705v4)），以及下一节讨论的 Physical Registry 表 1。两者测的都是不带位置的交叉注意力，都没有测位置感知的版本，所以"有/无随动位置编码"的消融是本方案 Render 一步必须自带的证据。

## 状态进入去噪循环：唯一的近似直接对比不在冻结骨干上，调度证据指向"状态先行"

到 2026 年 12 月，"状态在去噪循环里"的做法分成四族，没有一族含有沿物理时间的显式学习转移算子——其"动力学"要么是多出来的被去噪 token，要么是冻结 JEPA 预测器的一次性预测。

**第一族是同一时间步的联合去噪。** VideoJAM 把 RAFT 光流渲染成 RGB、用同一个视频自编码器编码后与视频潜变量通道拼接，只加两个线性层但全量微调骨干，并用模型自己的含噪光流预测做 Inner-Guidance，且运动引导只在 100 步中的前 50 步施加；它最伤的消融是"推理时去掉光流"（VBench 运动分 93.7 → 90.1）。作者自陈运动表示"缺乏显式物理编码"，物体交互物理仍弱，论文里没有 Physics-IQ / VideoPhy 数字〔工具摘要〕（[VideoJAM](https://arxiv.org/html/2502.02492v2)）。Phantom 是这一族里唯一冻结视频骨干的：Physics-IQ（原版指标，单帧条件）22.10 → 29.59，VideoPhy PC 25.2 → 37.9，但 VBench-2 的多样性从 64.67 掉到 45.95、创造性从 52.50 掉到 45.51；物理损失梯度范数远大于视觉损失，需要循环式损失权重；论文说双向交叉注意力比联合注意力好但没给数字，也**没有去掉物理支路、单向 vs 双向、预计算 vs 联合去噪的消融**〔原文 / 工具摘要〕（[Phantom](https://arxiv.org/html/2604.08503v3)）。Phantom 的数字在原版 Physics-IQ 上，与 Verified 版数字不可比。

**第二族给状态和视频分开的噪声水平**，把"采样前固定"（状态时间步恒为 0）和"同步联合去噪"（两个时间步相等）都包含为特例。凡是真正消融过顺序的地方，都是"状态领先于像素"胜出。Latent Forcing（图像域，是找到的最干净的顺序研究）里，完全级联"先 25 步潜变量、再 25 步像素"最好（FID-10K 12.42，对强方差偏移 13.48 和小线性偏移 20.98），多调度模型里潜变量越领先越好（等 SNR 24.39 → 远领先 18.65）；它还发现第二阶段训练时给已生成的潜变量加最多 25% 噪声能修复曝光偏差（16.47 → 10.93），而在推理时加噪反而变差〔工具摘要〕（[Latent Forcing](https://arxiv.org/html/2602.11401)）。World2Motion（视频 + 人体运动）让运动在每个中间步都比视频干净，等偏移设置在 jerk 上差 23.5%，训练与推理调度不匹配则是灾难性的〔工具摘要〕（[World2Motion](https://arxiv.org/html/2609.37004v2)）。DUST（动作 + 未来视觉嵌入）给出找到的唯一一个"共享噪声 vs 解耦噪声"直接数字：0.382 对 0.501〔工具摘要〕（[DUST](https://arxiv.org/html/2510.27607v2)）。Motion Forcing 只训练两个极端角（RGB 纯噪声时去噪深度；深度干净时去噪 RGB），推理严格顺序，等于在一个双时间步骨干里实现了"状态采样前固定"，从未做联合去噪，也没有顺序 vs 联合的消融〔工具摘要〕（[Motion Forcing](https://arxiv.org/html/2603.10408v1)）。VPT 用独立时间步并把辅助损失权重从 0.2 余弦衰减到 0，批评 VideoJAM 式同步训练让辅助误差"在采样中被传播并逐步放大"；它在 Wan2.1-1.3B 上复现的 VideoJAM 只有 49.1/22.1（VideoPhy SA/PC，基座 47.7/21.2），VPT 自己 66.5/25.0，但大部分增益来自"角色图"而不是光流，且它没有做孤立的同步 vs 解耦消融〔工具摘要〕（[VPT](https://arxiv.org/html/2607.04653v2)）。Unison 报告不做预热的完全独立时间步训练不稳定〔仅片段〕（[Unison](https://arxiv.org/html/2605.08729v1)）。

**第三族是干净的预测 token 每步重注入、在 DiT 内共演化**，代表就是 Physical Registry。它实际上是两种体制的混合体：预测在采样前算一次（两条时间轴保持分离），但 token 在每个去噪步以当前噪声水平被 DiT 处理。它的受控表（表 1）是全部笔记里最接近"直接对比"的证据：

| 变体（Cosmos v2.5 2B，Physics-IQ Verified） | I2V | Δ | V2V | Δ |
|---|---|---|---|---|
| Vanilla fine-tuning | 41.3 ± 2.1 | – | 46.4 ± 1.0 | – |
| REPA | 41.8 ± 1.7 | +0.5 | 46.9 ± 0.9 | +0.5 |
| Cross-attention（外部上下文） | 43.1 ± 1.9 | +1.8 | 49.2 ± 1.2 | +2.8 |
| AdaLN（特征调制） | 45.1 ± 0.8 | +3.8 | 48.3 ± 0.5 | +1.9 |
| Joint generation（ReDi 式联合去噪 JEPA token） | 45.1 ± 1.8 | +3.8 | 48.0 ± 0.4 | +1.6 |
| Registry only（无对齐损失） | 45.0 ± 1.3 | +3.7 | 50.3 ± 0.9 | +3.9 |
| Physical Registry（完整） | 51.2 ± 1.5 | +9.9 | 55.1 ± 1.1 | +8.7 |

数据为〔原文〕（[Physical Registry](https://arxiv.org/html/2610.16365v1)）。这张表不能被读成"交叉注意力适配器在冻结 DiT 上不行"，原因有四：每一臂都微调了 DiT；交叉注意力和 AdaLN 两个基线在全文没有任何实现描述（token 数、池化、位置编码、作用层都未知，"cross-attention"全文只出现 5 次，其中 3 次指文本交叉注意力）；训练用的是 66 段 Physics-IQ 中间机位视频，测试是同一批场景的左右机位 132 段，41–55 这个区间是场景内适配，与其主表不可比；完整方法多了一个对齐损失而交叉注意力 / AdaLN 两臂没有，真正同条件的行是"Registry only"（+3.7/+3.9），它在 I2V 上并不明显好于 AdaLN（+3.8）。表里"Joint generation"对"Registry only"是任何论文中最接近"状态与视频一起去噪 vs 干净状态每步重注入"的比较，I2V 上两者持平（45.0 对 45.1），V2V 上后者高 2.3 分（3 个生成种子，标准差 0.4–0.9），而且两臂都微调了骨干。同一篇论文还报告：registry 的终态读出与实际生成视频特征的余弦是 0.974，而与初始预测只有 0.764，即循环内的状态跟踪的是视频"正在变成什么"而不是停在先验上；把预测清零会让 Nano 的 I2V 从 36.01 崩到 16.78，加 σ=0.5 噪声几乎无影响（35.84）；每步采样时间 1.55–1.67 倍；两个骨干上指令跟随下降〔原文 / 工具摘要〕（[Physical Registry](https://arxiv.org/html/2610.16365v1)）。PhysVideoGenerator 是另一种做法——每个反向扩散步都从含噪潜变量重新回归 V-JEPA 2 token 再用门控交叉注意力回灌——但它没有任何生成视频评测，只能作为结构先例引用〔原文〕（[PhysVideoGenerator](https://arxiv.org/html/2601.03665v1)）。

**第四族是采样器里的逐步引导或投影，结论偏负面。** WMReward 用 V-JEPA 2 的"惊讶度"做逐步梯度引导几乎没有收益（Physics-IQ 27.76 → 27.88，55.22 → 55.02），而事后 best-of-N 是 32.90 / 60.34，引导还要约 5 倍运行时间；作者给的原因是早期步的 x̂0 估计模糊、奖励不可靠〔工具摘要，页面截断〕（[WMReward](https://arxiv.org/html/2601.10553v2)）。PhysDiff（人体运动）发现只在末段做约 4 次模拟器投影最好，早期投影有害〔工具摘要〕（[PhysDiff](https://ar5iv.labs.arxiv.org/html/2212.02500)）。与此同时，关于"何时"的证据是一致的：运动与物理在高噪声步被决定（VideoJAM 只在前半程做运动引导；Phys4D 只在高噪声区间监督得 27.2、只在低噪声区间得 22.9；Seeking Physics 的探针在 t=600 就能分辨）〔工具摘要〕（[Phys4D](https://arxiv.org/html/2603.03485)，[Seeking Physics](https://arxiv.org/html/2603.14294v1)）。合起来的模式是：早期做软的特征级耦合有用，早期做硬修正无用甚至有害。

还有三条旁证值得一起看。What Happens Next? 的初步实验里，只建模轨迹（FVMD 12221 / Best-of-K 127 / LRTL 15.9）明显好于 RGB + 轨迹联合扩散（15399 / 136 / 28.2），后者又好于只有 RGB（16592 / 147 / 33.7）——联合有帮助，但运动单独建模更好〔工具摘要〕（[WHN](https://arxiv.org/html/2509.21592v2)）。Video Policy 里两阶段（冻结视频模型、单独动作头）0.63 胜过联合训练 0.57〔工具摘要〕（[Video Policy](https://arxiv.org/html/2508.00795)）。PhysCtrl 则记录了"固定状态"路线的主要弱点：当预计算轨迹与视频模型的外观先验冲突时，视频模型会无视轨迹〔工具摘要〕（[PhysCtrl](https://arxiv.org/html/2509.20358v2)）。

对问题 (a) 的直接回答是：**没有任何论文在冻结骨干、相同状态内容的条件下比较过（一）状态固定、交叉注意力适配器读取，（二）同一状态作为序列内 token 每步重注入，（三）状态带自己的时间步与视频共去噪**。Registry 只在微调骨干上覆盖了类似（一）对（二）。证据把"进循环"这个词拆成了两件事：让 DiT 在每步把状态 token 和含噪视频一起处理（registry、Phantom 的交叉支路）是有帮助的；而从含噪视频重估或修正状态、再作为硬信号推回去（奖励梯度、投影、紧同步去噪）是弱、贵或不稳的。把物理时间滚动保留为采样前算一次（或采一次）的先验、只让 token 的 hidden state 共演化，能拿到前者而不付后者的代价，并且保持两条时间轴分离。如果要真正共去噪，文献给出的配方是：状态用独立时间步，调度让状态领先，状态损失衰减或与视频通路做梯度隔离，训练调度与采样调度一致，视频阶段看到的成品状态要加噪增强。预期代价也有数：序列内 token 约 1.55–1.67 倍每步时间，额外引导前向约 2 倍，双支路 JointDiT 2.9 倍，梯度引导约 5 倍；预期风险是多样性和提示词遵循下降。一个只有循环内状态才有的副产品是早期候选筛选：Registry Selector 在 35 步中的第 10 步按 registry 读出选候选，Cosmos v2.5 上 I2V 38.36，略高于对成品视频打分的 WMReward（37.74），串行去噪步数少 64%，不过"偏离度"与质量的 Spearman 只有 0.297〔工具摘要〕（[Physical Registry](https://arxiv.org/html/2610.16365v1)）。

对本项目的含义：当前的零初始化交叉注意力适配器属于（一）。Registry 式的（二）在冻结的 H3 上能否成立是未知的——冻结的自注意力从没见过这类 token，Registry 自己是微调的。MotionCore v1 的联合训练证据提示，不要指望 flow-matching 损失去教动力学，状态监督才是把算子钉住的那一项。

## 把 Evolve 改成生成式：先例不少且全是"采一次就固定"，但均值塌缩从未被直接测量

用扩散或 flow matching 生成未来轨迹或状态、再去调节视频生成的管线已经很多，而且**无一例外都是产生一次运动、在视频去噪期间保持不变**，没有任何一篇在循环内修正它。What Happens Next?（ICLR 2026）在轨迹 β-VAE 的潜空间里做 rectified flow，交叉关注单张图的 DINOv2 token，以 Best-of-K MSE 为主指标；对确定性回归器的比较是目前唯一的定量支持：LIBERO-90 侧视角 MSE，回归器 ATM 23.07，WHN 的均值 18.32、**K=8 最小值 10.99**，另一个回归器 Tra-MoE 27.56 对 WHN 的 17.46 / 10.52〔工具摘要，页面截断〕（[WHN](https://arxiv.org/html/2509.21592v2)）。均值与最小值之间 18.32 对 10.99 的差距就是多模态效应的量级。它自己不把采样轨迹交给视频生成器。TrajLoom 把 81 帧历史的稠密轨迹用 rectified flow 外推 81 帧，源分布不是纯噪声而是"最后一个历史潜变量在未来视界上重复 + 高斯噪声"，去掉这个边界锚定是最伤的消融（Kinetics FVMD-Long 43.50 对 35.06）；预测轨迹交给 Wan-Move 当固定控制信号，视频结果只有定性展示；它"回归器会对未来取平均"的说法是论证出来的，没有回归基线〔工具摘要，页面截断〕（[TrajLoom](https://arxiv.org/html/2603.22606)）。PhysCtrl 对 2048 个 3D 点 × 24 帧整体去噪，每个输入采多少样本没有说明〔工具摘要〕（[PhysCtrl](https://arxiv.org/html/2509.20358v2)）。FOFPred 用 VLM + DiT 扩散未来光流再交给 Go-with-the-Flow，没有回归基线、没有 best-of-K，多样性只做定性声明，且光流在一步去噪内就收敛〔工具摘要，页面截断〕（[FOFPred](https://arxiv.org/html/2601.10781v1)）。

与"递归 + 生成"这一组合最接近的是 Envisioning the Future：按时间步分解分布，每步用 flow-matching 头采样位移；它在台球规划任务上 78% 准确率（模拟器 oracle 84%，视频扩散基线 8–16%），OWM 的 Best-of-5 误差 0.029 对 Wan2.2 的约 0.141（笔记注明该表难以解析）〔工具摘要〕（[Envisioning the Future](https://arxiv.org/html/2604.09527)）。Frozen Forecasting 在冻结骨干特征上训练潜扩散预测器，WALT 特征的未来点轨迹平均 Jaccard 0.64、最佳样本 0.68〔工具摘要〕（[Frozen Forecasting](https://arxiv.org/html/2507.13942)）。DreamTraj 的 Reader 本身就是在冻结 I2V 模型内部表征上的 flow-matching 解码器〔仅摘要〕（[DreamTraj](https://arxiv.org/abs/2608.00486)）。粒子/slot 一侧，LPWM 的转移是随机的潜动作条件转移，SlotDiT 用 Diffusion Forcing 让 DiT 自回归去噪未来 slot 集合（slot 提升任务成功率但在 FVD 上输给 VAE 潜变量）〔工具摘要〕（[LPWM](https://arxiv.org/html/2603.04553)，[SlotDiT](https://arxiv.org/html/2609.17414v1)）。D3WM 走折中路线：确定性 transformer 预测下一状态和异方差不确定性图，条件扩散模型只在高不确定区域生成〔仅摘要〕（[D3WM](https://arxiv.org/abs/2610.19212)）。

关于证据本身，有四点必须直说。第一，**"确定性回归塌缩到均值 / 低估运动"在这批文献里是被广泛断言的动机，而不是被测量的结果**：没有找到任何论文报告 minADE、速度比（预测/真实运动幅度）或显式的均值塌缩测量，唯一的定量支持是 WHN 对 ATM / Tra-MoE 的更低误差。本项目观测到的 0.3 倍速度因此没有可直接对照的公开数字，这既意味着它不能靠引用来"确认"为均值塌缩，也意味着报告速度比本身就在填一个空白。第二，生成式不是无条件更好：2611.38266 报告在全跨度、近确定性的数据上，单步锚定回归胜过耗费 16 倍计算的多步 flow，生成式的优势出现在截断跨度或双峰噪声下；它还记录了一种失败模式——两步 flow 会漂进没有监督的内部区域，需要端点锚定来修〔仅摘要〕（[Escaping the One-Step Trap](https://arxiv.org/abs/2611.38266)）。模拟刚体在给定完整状态时未来近乎单峰，多模态只来自未观测的状态（速度、质量、遮挡）；而 0.3 倍是在留出场景上量到的，它同样可以是分布外收缩或"潜空间损失奖励不动"的结果（见上节 Frozen Flows Forget）。这两种解释的处方不同，区分它们的办法是先看分布内的速度比、再看回归器误差是否集中在少数多解样本上——这是本报告的推断，不是笔记里某篇论文的结论。第三，多样性与合理性会互相交换：JtT 报告"对逐帧速度做扩散是唯一能捕获刚性的参数化"，同时更大的模型会为每张训练图记住单一的真值未来，变得更刚性却覆盖更少的未来，模型排名取决于规模、指标和停止时间〔仅摘要〕（[JtT](https://arxiv.org/abs/2610.16591)）。第四，预测状态与 oracle 状态之间的差距是真实存在且很少被量化的：ViMoLa 的 0.442 对 0.531，DeTAR 在自身滚动上的 88.4% 对 teacher forcing 的 89.8%（这组数字来自搜索摘要而非原文），是仅有的两个数字〔工具摘要〕（[ViMoLa](https://arxiv.org/html/2610.25595)，[DeTAR](https://arxiv.org/html/2611.40891)）。

落到设计上，这些先例给出的可迁移做法是：把源分布锚定在最后观测状态而不是纯噪声（TrajLoom）；用速度参数化（JtT）；同时报告均值误差与 Best-of-K（WHN 的惯例）并加上速度比；视频阶段对采样出的状态做噪声增强（Latent Forcing）。生成式 Evolve 与上一节的结论是相容的：带自己噪声变量的状态先采样完、再固定，正是 Motion Forcing / Latent Forcing 的级联角，也就是证据最支持的那种调度。没有任何来源测试过递归共享权重的运动预测器在下游视频物理指标上是否胜过一次性预测器，也没有先例在视频去噪期间修正一条已采样的轨迹。

## 审稿人会拿哪些论文质疑，以及怎样定位

按被引用来质疑的可能性排序，第一梯队是 MotionCore（"潜模拟器 + 显式运动学 + 递归 + 冻结渲染器 + Physics-IQ 刚体 + Kubric 数据，且已在 H3 上报告"）、Physical Registry（"噪声无关的预测状态放在专用 token 里每步被读，已在 Physics-IQ V2V 上拿到大幅提升，并且自带接口消融显示交叉注意力不如序列内 token"）和 NewtonGen（ICLR 2026，"显式状态上的学习牛顿 ODE 调节预训练生成器"）（[NewtonGen](https://arxiv.org/html/2509.21309v1)）。第二梯队是 VR-JEPA（自回归潜滚动 + 交叉注意力适配器 + 状态来源消融）、Phantom（冻结视觉支路 + 交叉注意力读物理支路）、LDR（显式运动学积分 + 结构化潜变量 + OOD）、PhiZero（"先推理后渲染"，Physics-IQ Verified IQ-score 41.2）〔工具摘要〕（[PhiZero](https://arxiv.org/html/2607.28624)）、DeTAR（自回归 delta token + 交叉注意力进 LoRA 的 Wan2.2，Physics-IQ Verified 48.1）、PhysCtrl 和 PAN〔PAN 仅片段〕。第三类是用来说"这一步是预期之中"的：探测双璧 2610.03154 / 2606.05328 针对 Extract，ODEWorld 针对两条时间轴（它写明 PT-Flow"与 flow matching 有相似之处，但运行在物理时间而不是噪声空间"）〔工具摘要〕（[ODEWorld](https://arxiv.org/html/2607.27924v4)），2611.38266 与 2605.24578 针对路径一致性，Tora 的消融针对交叉注意力，WorldParticle / GNS / LPWM 针对转移算子。最后是必备基线：VideoJAM（"两个线性层的联合头就修好了运动"）、VideoREPA、PhysMaster，以及 PhysGen / PSIVG 这条"先模拟再渲染"的谱系〔PSIVG 等仅摘要〕。

定位上，不应主张"第一个用于视频生成的潜模拟器"，也不应把"先动力学、后渲染"或"两条时间轴"当作架构首创。站得住的表述是：**视频 DiT 既是状态编码器又是渲染器，中间夹一个与噪声水平无关的小型递归运动学转移，不需要检测器、深度、标定或外部编码器；并且给出状态来源与动力学形式各自起多大作用的受控证据**。路径一致性应描述为"把 shortcut 模型的自一致性从去噪时间移植到物理时间"，并引用 2611.38266 和 2605.24578，主张只限于"用于调节冻结视频 DiT 的状态轨迹"；该文的"流形陷阱"也支持把路径一致性与对监督状态的锚定配对使用，这与本方案的状态监督项吻合。11 月的几篇（IMPACT、Point Dynamics as Proxy、LeanWAM、ActTrail、DeTAR、MotionCore v3、2611.38266）适合按同期工作处理。

能预先堵住质疑的实验，笔记里反复出现的是这几项：在 H3 上复现一个 MotionCore 式基线（外部状态估计 + 控制视频接口）和一个 Phantom 式耦合基线；在状态来源对照里加入"V-JEPA 预测当状态"一臂（Registry / VR-JEPA 式，最好含 V-JEPA 自带预测器）；做序列内 registry token 对交叉注意力的接口消融，以及有/无随动位置编码的消融；照 ViMoLa 的协议报告 oracle 状态、预测状态、错配状态三个数，错配状态应当掉回基线，用来证明适配器真的在读状态并在状态错误时平滑退化（VLIPP 去掉规划器后 Physics-IQ 从 34.9 掉到 16.2，说明被无信息运动调节的渲染器可以远差于不调节）〔工具摘要〕（[VLIPP](https://arxiv.org/html/2503.23368)）；在完整的 Physics-IQ Verified V2V 上报告而不只是刚体子集，并固定提示词扩写与 best-of-N（榜单上这两项各值好几分）；所有增益都对着未改动的 H3 报。

## 证据质量、未核实项与搜索盲区

本报告的可靠度分三层。最可靠的是 MotionCore、Physical Registry、Phantom、PhysVideoGenerator 的事实，它们来自逐句阅读 arXiv HTML，但 PDF 和图片没看，若干附录只做了关键词检索（MotionCore v1 附录 A、C；Registry 附录 C–I；Phantom 附录 A 部分）。中间一层是标〔工具摘要〕的几十篇：经摘要模型转述，长页面在约 10 万字符处截断，数字需要对 PDF 复核；笔记已标出抓取工具自己发现的内部不一致而未解决的地方，包括 WMReward 的奖励符号约定和 62.0 对 62.64、Phys4D 的正文与表格数字、Latent Forcing 的 α=9 取值（18.57 对 13.48）、DUST 摘要增益与表格、VLIPP 的 34.6 对 34.9、DiTracker 的提取层 18 对 17、Seeking Physics 的验证器 AUC 0.68 对约 0.79，以及 PhysMaster 表中的 PISA 数字与 PISA 原文差出数倍。两条笔记对 Motion Forcing 单阶段基线的 Physics-IQ 记录不一致（28.7 对 30.7），且它的"Physics-IQ"是在 Waymo 测试片段上算的、FVD/FVMD 数值与同组 Motion Dreamer 的 Physion 数字重合，应谨慎使用。Phantom 的作者单位两条笔记给得不同，权威文件只确认了论文里印的 PLAN Lab 项目链接。最弱的一层是〔仅摘要〕和〔仅片段〕：对本报告结论有分量的包括 2610.03154、2611.38266、DreamTraj、ConDA、ActTrail、Point Dynamics as Proxy、JtT、DPWM、Frozen Flows Forget、Neural Voxel Dynamics、Khora、SCENARIO、PAN、PSIVG、VideoWorld 2。

仍未解决或未核实的具体事项如下。MotionCore：v3 的"SolarRenderer"是什么、深度如何进入 H3；v3 是否仍有回退样本、种子标准差多少；H3 的 39.36 是重跑还是抄录；v3 的初始速度如何获得（正文说 agent 只收到输入图像和文本，又保留"逐帧质心估计"，部分量"由先验提供"）；两个版本都没有代码、权重或数据发布声明。Physical Registry：交叉注意力和 AdaLN 基线的实现；V2V 任务下 JEPA 预测以首帧还是 3 秒片段为条件；全量微调是从"两项损失共同优化共享 DiT"和全文无"LoRA"一词推断的；论文数字与榜单"(bpp)"条目（44.00 / 50.17）不同且未解释；代码页面写"Code soon"。名称层面："PhyEvolve"在一条笔记里查无此文，在另一条里被确认为 arXiv 2610.30717（三个 agent 改写提示词、不改模型）〔仅摘要〕（[PhyEvolve](https://arxiv.org/abs/2610.30717)）；"PhysRefine"应是 PhyRPR（2601.09255）的 PhyRefine 阶段；"UniVerse""LSlotFormer""Cosmos-style object tokens""Robot-DIFT"以及若干描述性标题没有对应到任何论文；视频版"PhysDiff"没有找到，只有 2022 年的人体运动 PhysDiff。一批旧论文的 arXiv 编号或细节来自记忆、因 API 限流未复核（GNS、DPI-Net、MeshGraphNets、HNN/LNN、TD-MPC2、Flow Map Matching 等），本报告未把它们当作证据使用。

有一批标题看上去可能更近、但没有打开的论文，需要在主张"闭环无先例"之前逐一排除：LoopFit（2611.32175，"用递归精炼改造预训练 DiT"，只见标题）、TGuide（2610.14657）、O2LaF（2611.26617，从视频 DiT 初始化正/逆动力学，摘要未说是否用 hidden state 当状态）、DreamX（2611.05377）、"World Models as Native Latent Action Models"（2611.30898）、X-World（2611.33914）、IronMan（2610.07961）、DiT4DiT（2603.10448）、DreamFree（2611.04527）、WorldWeaver world-state registers（2607.21594）、Time-JEPA（2610.23982）、Video-Point Model（2610.28594）、OptiWorld（2606.00499）、"Making Time Editable in Video Diffusion Transformers"（2606.10183，被搜索摘要描述为引入物理时间变量，机制未读）、"Probing Physics in Motion Diffusion Models Against Their Own Estimate"（2611.24423），以及一篇编号 2612.01206 的渲染器论文。

搜索盲区有四个，任何一个都可能藏着完整重合的工作。其一，匿名投稿：OpenReview 上的 ICLR 2027 和刚截稿的 CVPR 2027 投稿几乎不被网页搜索索引，唯一一次针对 OpenReview 的查询没有返回任何 ICLR 2027 条目，需要人工用"latent dynamics""physical state""video diffusion""world state tokens"等关键词检索。其二，时效：大约 2026 年 11 月下旬到 12 月 2 日的 arXiv 覆盖很薄，没有直接扫 cs.CV 的每日新增；而这个方向在 10 月 18 日到 12 月 1 日之间就出现了五篇紧邻论文，速度很快。其三，术语：机器人方向用"world action model""latent action"等词汇复用视频 DiT 内部表征的论文只读了一篇摘要，没有系统搜索是否有人从视频 DiT 特征初始化递归潜状态。其四，工具：搜索工具仅限美国区且返回模型撰写的摘要；没有做 Semantic Scholar 引用图爬取（Track4Gen、VideoJAM、DiffTrack、LDR、SlotFormer、PhysCtrl 等的施引文献），也没有查阅 OpenReview 上的审稿讨论，只出现在审稿意见或附录里的负面结果可能被漏掉。

## Conclusion

这次调研改变的主要是"新意在哪里"的判断。把潜模拟器接到冻结视频模型上已经不是新闻，而且最接近的那篇已经踩在 H3 上；但它和它的近邻全都把状态当成外部给定的东西，没有人利用"生成器自己已经算出了物理状态"这一点去闭合回路。本项目的首个实验恰好落在这条缝上：状态来源拉开了差距，动力学形式没有——这与文献的预期一致，也意味着论文的重心应当放在"DiT 既是编码器又是渲染器"和一套别人没做过的对照上，而不是放在转移算子的结构上。递归与结构化要想成为论点，需要外推视界、未见 Δt、OOD 速度和以碰撞为中心的评测，以及对运动幅度敏感的指标；在当前指标下的平局不足以支持也不足以否定它们。

对下一步的两个选择，证据给出的次序是清楚的。0.3 倍速度先要被诊断（多解平均、分布外收缩，还是损失奖励不动），因为近确定性数据上回归可以胜过生成式，而生成式 Evolve 的真正价值在状态确有多解之处；它一旦采用，就自然落在"状态先采样、再固定"的级联角上，与最受支持的调度一致。把状态放进去噪循环则应当从"让 token 被 DiT 逐步共同处理"这一软形式试起，而不是逐步硬修正。无论结果如何，在冻结骨干、相同状态内容下比较"固定读取、序列内重注入、独立时间步共去噪"三臂，再配上 oracle / 预测 / 错配状态和速度比这两组没人报告过的数字，本身就是文献里缺的那份证据。鉴于这个方向每两周就有紧邻论文出现，投稿前必须对三个盲区重搜一遍。
