# Dynamic World · Phase 1 · 去噪初稿

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/preview` · 视频初稿与状态修正

固定前缀和写入状态，只改变采样噪声。从中间步重建干净视频估计，检查物理偏差在何时出现。

## 代码入口

- 从 [`preview_gen.py`](srcfield/handoff/session5_state/phase1_preview20/preview_gen.py) 开始。
- 相关实现见 [`analyze_r3.py`](srcfield/handoff/session5_state/phase1_preview20/analyze_r3.py)、[`film.py`](srcfield/handoff/session5_state/clean_film_v2/film.py)。

```sh
git switch method/preview
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

这是冻结模型的推理诊断。检查同一前缀的不同随机种子下，去噪初稿发生分歧的时刻。

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
