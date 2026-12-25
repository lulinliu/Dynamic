# 从普通视频生成 DW-014 缓存

只处理本地素材。需要恒定帧率、源事件分组、独立装置划分和肉眼核对过的事件时刻。视频与权重不随代码分发。不要将诊断图谱里的生成视频或 Physics-IQ 用作训练集。模型接口基于 Transformers 4.57.3，目标为含视觉塔的 Qwen3-VL 或 Qwen2.5-VL 和 V-JEPA 2。代码使用基座模型，不需要 LM head。配置或权重不全时停止。只接受 safetensors。

## 1　准备清单

输入 sources.csv 的表头如下。每行一条源视频中的一次事件。用源视频确认 frames 和 fps，禁止将可变帧率当作恒定帧率。不同 fps 请分批独立分析或事先用一套冻结的规则归一化。帧编号从 0 开始。路径相对 CSV，可以指向 RGB uint8 的 [帧, 高, 宽, 3] .npy 或 OpenCV 可解码视频。若填 sha256，必须匹配文件字节。

```csv
id,event,rig,view,split,category,path,fps,frames,onset_lo,onset_hi,sha256
```

- id 为唯一行号。event 跨机位、裁剪、重复片和前缀保持不变。rig 表示装置族，不能拿机位名或单片编号代替。split 在任何拟合前按整套装置指定为 train 或 test。category 是错排用的粗机制类别。事件标识需跨数据源唯一。没有装置分组就不能宣称跨装置。
- onset_lo、onset_hi 为触发的最早和最晚可能帧。已知精确时刻时两者相同。碰不到、支撑未撤等负例需预先规定与正例匹配的参照时刻，独立保留实际是否触发的标签，不能凭视频最后阶段判断早期输入是不是正例。
- 默认 pre 结束于最早时刻前 6 帧，near 在区间中点，post 在最晚时刻后 6 帧。未看见响应的 post 请单独标记，时间位置不能保证已经看见了结果。短片不补帧。默认保留所有可取窗口，--paired 只保留同一源行的完整三窗。另存 .audit.csv 汇总所有排除项。107 帧单窗素材可直接制作下一步的 windows.csv。
- 按真实录像盘点跨切片重复。程序检查相同路径、文件哈希和前缀像素跨分区，无法自动识别重编码或跨机位的同一次事件。切片时请使用同一次解码的 RGB，不要改动未来后全片重新压缩，防止 B 帧重编码改变前缀像素。

```sh
python make_windows.py sources.csv windows.csv --offset 6
python make_windows.py sources.csv paired.csv --offset 6 --paired
```

windows.csv 至少含以下字段。start 表示第一个观测帧，随后连续取 107 帧。相对文件路径以 windows.csv 所在目录为准。sha256 可留空。提取器会记录原文件和前缀像素指纹。

```csv
id,event,rig,view,phase,split,category,path,start,fps,sha256
```

## 2　冻结特征

在已核准的计算资源上运行。环境示例为 Python 3.13、torch 2.9.1、torchvision 0.24.1、transformers 4.57.3、NumPy、opencv-python、safetensors。CPU 小模型只用于工程测试。两个完整模型需同时驻留，先核对显存和配额。处理器如独立存放，用 --processor 指定匹配的本地配置、分词器及模板目录。

```sh
python extract_abc.py windows.csv abc.npz --visual "$VJEPA_DIR" --teacher "$VL_DIR" --processor "$VL_PROCESSOR_DIR" --device cuda
```

A 与 C 采用相同的帧率和不重叠的 6 帧时间段。RGB 先分成 17 和 90 两块。A 只在最左侧重复第一帧一次，形成 [0,0,1,2,3,4]、[5…10]、[11…16] 三段。C 为 [17…22] 至 [101…106] 共十五段，各段单独编码。V-JEPA 2 使用保留整幅的方形填边、ImageNet 归一化和段内 token 均值。默认全局池化。--grid 2 可保留四个空间区域，提高对小物体的敏感性，也增加输出宽度。比较时保持同一目标，跨网格的绝对 MSE 不能直接比较。6 帧一段只能定位到粗时间段，不能充当精确碰撞帧。

B 独立编码原始 17 帧，关闭再次抽样，处理器按双帧 patch 复制最后一帧。每个条件使用相同模板、视频和最后的 assistant 查询位置。读取 decoder 最后一层，显式检查 9 个时间单元、视觉标记、共同后缀与等长 token。--template 0 与 1 分别写入两个独立缓存，以便验证改写敏感性。两种模型家族和真实画布大小的 token 数可不同，匹配发生在同一次比较内。

输出单个非 pickle NPZ 和同名 JSON 记录清单、代码、权重、处理器、观测像素、模板、长度和结果指纹。A 为 [N,3,D]，三种 B 均为 [N,H]，C 为 [N,15,D]。元数据只能用于分组、审计与统计。源码与模型环境的任何变更均须重新留档。每个输出路径只写一次。

## 3　重放 CPU 自检

```sh
python -m unittest -v test_windows
python check_extraction.py "$QWEN3_PROCESSOR_WITH_CONFIG" "$QWEN25_PROCESSOR_WITH_CONFIG"
```

第二条只需本地处理器、tokenizer、chat template 和 config.json。测试用相同模型类的微型随机参数，固定随机种子，保存并加载临时 safetensors。分别改变目标、第 17 帧及片长，检查逐项相等、变化敏感性和拒绝短视频。未加载真实教师权重，不能评估知识迁移。
