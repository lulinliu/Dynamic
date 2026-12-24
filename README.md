# Dynamic World · Phase 2 · 匹配写入幅度

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/matched-write` · 视频初稿与状态修正

保留修正的方向，缩小每个状态行的旋转角度，匹配对照的实际写入幅度。

## 代码入口

- 从 [`clow_core_r2.py`](srcfield/handoff/phase2_clow20/clow_core_r2.py) 开始。
- 相关实现见 [`clow_film_r2.py`](srcfield/handoff/phase2_clow20/clow_film_r2.py)、[`p2_core.py`](srcfield/handoff/phase2_locked20/p2_core.py)。

```sh
git switch method/matched-write
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

冻结 M141 模型，沿用相同前缀、分叉时刻、采样噪声和写入位置。用 PyTorch 运行以下 CPU 几何自检。

```sh
python3 srcfield/handoff/phase2_clow20/clow_core_r2.py
```

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
