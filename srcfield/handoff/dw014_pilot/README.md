# DW-014　只用历史预测真实后续

本目录是视觉预测分支的集成版。A 先读 17 帧，B 在相同 17 帧上提取冻结 MLLM 的连续隐状态，C 只编码后续 90 帧作目标。第一阶段只做表征预测。没有 H3 微调或正式数据成绩。下列命令在本目录运行。

| 入口 | 用途 |
|---|---|
| [FEATURES.md](FEATURES.md) | 源 CSV、时刻、切窗与权重要求 |
| [make_windows.py](make_windows.py) | 事前、触发附近、事后切窗和缺失清单 |
| [extract_abc.py](extract_abc.py) | 从原始 RGB 和本地 safetensors 生成 NPZ 与版本记录 |
| [run_abc.py](run_abc.py) | 先核实本地缓存哈希、顺序和时间段，再训练对照和评测 |
| [CACHE.md](CACHE.md) | Claude 缓存训练模块的原说明与通用 CLI。原件日志保存在原始 ZIP 中 |
| [recompute_dw014.py](recompute_dw014.py) | 从逐条预测独立复算完整错排匹配协议的统计表，无需导入训练代码 |

## 快速检查

使用 Python 3.10 以上。缓存训练仅需 NumPy 和 PyTorch。集成版的 RGB、V-JEPA 2 和 Qwen 接口按 [FEATURES.md](FEATURES.md) 配环境。当地验证版本为 Python 3.13.5、torch 2.9.1、torchvision 0.24.1、transformers 4.57.3、opencv 4.11.0、numpy 1.26.4、safetensors 0.8.0。

```sh
python -m unittest discover -s tests -v
python -m dw014 make-fixture --out fixture.npz --seed 0
python -m dw014 run --npz fixture.npz --out fixture_out --seed 0 --label synthetic_smoke
python recompute_dw014.py fixture.npz fixture_out
```

这套假数据手工编码了交互变量，仅验证工程。以下是第二套端到端检查，使用随机 RGB、小型随机模型和已下载的官方处理器，覆盖同一事件多窗口和不等机位数。处理器目录需要 config.json、分词器、视觉预处理配置和模板。

```sh
python -m unittest -v test_windows
python check_extraction.py "$LOCAL_VL_PROCESSOR"
python check_bridge.py "$LOCAL_VL_PROCESSOR" demo.npz
python run_abc.py demo.npz demo_out --seed 17 --preset smoke
python recompute_dw014.py demo.npz demo_out
```

## 检查训练记录和留出预测

对上面生成的合成 `demo.npz` 可执行下面的 CPU 自检。输出目录必须尚未存在。每个成员只做两步，日志中的阶段为 `check`。运行回放时保留 Python 的断言检查。

```sh
digest=$(python -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("demo.npz").read_bytes()).hexdigest())')
python audit_run.py demo.npz demo_audit --job synthetic --digest "$digest" --dry --steps 2 --bootstrap 25
python replay_weights.py demo.npz demo_audit
python gain.py demo.npz demo_audit/prediction
```

- [audit_run.py](audit_run.py) 按 optimizer 实际更新记录三折预测器和五路修正器，保存末步参数。真实运行另需固定代码指纹、作业号和输入摘要。时间不确定的 `unknown` 记录只能进入训练集。
- [replay_weights.py](replay_weights.py) 核对参数与更新记录，仅用训练集目标恢复标准化，再重算留出集预测。
- [gain.py](gain.py) 只读留出集的事前行。先在同一事件内平均，再按事件计算配对增益。多个目录必须使用同一缓存、不同种子和相同的其余配置。

## 真实输入接口

已独立复核的划分可交给 [pack_split.py](pack_split.py)。它按决定表中的 ID 顺序组装冻结缓存。每行对应一个独立事件和来源组，测试集只接收已确认的事前片段。这一路要求 3 和 15 个时段、视觉宽度 1408、MLLM 宽度 5120。决定表和实际缓存保留在私有目录，运行前核对清单摘要。

先冻结分组、标签、版本与预算。预处理和缓存使用新输出目录或新文件名。CLI 默认 3 折，每折视觉模型及五个等容量修正臂各 800 步，每个修正器的瓶颈宽度为 8。默认单 CPU 线程用于小样本，步数和维度均为工程起点。没有自动调度和外部上传。正式训练需要单独的完整运行记录与末步权重，此入口只用于 pilot。

```sh
python make_windows.py sources.csv windows.csv --offset 6
python extract_abc.py windows.csv abc.npz --visual "$VJEPA_DIR" --teacher "$VL_DIR" --processor "$VL_PROCESSOR_DIR" --device cuda
python run_abc.py abc.npz trial01 --seed 17
python recompute_dw014.py abc.npz trial01
```

本地集成的注意事项

- 使用 run_abc.py 时，A 的三个 6 帧段来自 17 帧加左侧复制的第一帧，最后两个时段中心距为 6 帧。通用 CLI 的 prefix_frames 设为 18 以保证该间隔，真实输入稳定为 17 帧。预测结果目录下 input_layout.json 会区分这两者。通用 fixture 使用自己原始的 17 帧等分假设。
- 缓存训练模块来自 Claude DW-014 v1。本地仅把纯视觉投影改成直接求内积，避免 macOS 上的矩阵库警告，并限制修正残差的计算只访问训练行。归档原版保留。默认拒绝找不到同类别异事件错排的行。独立复算脚本针对这种完整匹配。
- 按 event 计数，pre 是主分析。训练行的修正器预测刻意为空。不要将合成输出或来自训练片段的读数当作未见物理事件的结果。只有一套装置或一个种子的结果，不能支持跨装置与跨种子结论。

## 关联的实片工具

| 任务 | 当前入口 | 范围 |
| --- | --- | --- |
| DW-015 | [视频前向 r3](../dw015_qwen/dw015_probe_r3.py) · [复算](../dw015_qwen/recompute_tables.py) | 分开测 Qwen3-VL 直调和 H3 wrapper，检查时序、视频输入与 V-JEPA 2 的独立分段 |
| DW-016 | [候选筛查 r3](../dw016_wisa/dw016_first_r3.py) · [联系表辅助遮挡](../dw016_wisa/dw016_screen_r3.py) | 先按冻结事件和排除条件筛选，再人工审查。代理运动时刻不能用作事前标签，母片 ID 只代表来源 |

保留早期脚本用于复查版本差异。当前选择各自的 r3 入口。已有匿名探针结果的环境可在本目录用 `python ../dw015_qwen/recompute_tables.py "$JOB_DIR/vectors.npz" "$JOB_DIR/comparisons.csv"` 复核向量对照。输出中的行数限于脚本选中的层。

公开的 Slurm 文件是模板。使用前在私有环境指定 `DW_ROOT`（项目运行树）和 `DW_ENV_ROOT`（包含 envs 的目录），按本地调度要求设置账户、分区、日志位置与可用节点。DW-015 的模板会将项目根传到 `DW015_ROOT`。单独使用其 Python 程序时需自行提供该变量。原始模型、受限数据、冻结的 mix21 发布环境、筛选清单、旧回执和人工复查表不随仓库发布。路径与脚本变更后原哈希不能用于新作业。复核资源和本地规则后再准备新的运行记录。打包产物仅供私下审查。
