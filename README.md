# Dynamic World · MOTION-DISC

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/motion-disc` · mt3 · 2026-11-24

冻结 H3，分别从前缀和带噪未来读出运动，比较方向与速度。CPU 测试用小型替代模型验证钩子、读出头、留出数据和权重恢复。

## 代码入口

- 从 [`h3_tia_probe.py`](research/mt3/train/h3_tia_probe.py) 开始。
- 相关实现见 [`test_probe.py`](research/mt3/train/test_probe.py)。

```sh
git switch method/motion-disc
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## CPU 自检

在装有 PyTorch 2.x 和 NumPy 的 Python 环境中运行。自检不加载 H3，也不写入真实训练目录。

```sh
python3 research/mt3/train/test_probe.py
```

## 接入训练器

本分支保留了 2026-11-24 的 mt3 研究模块及配套测试，来源为 h3-motion-adaptive 的 `77e35ec`。训练器通过 `TIA(cfg, model)` 建立接口。在模型前向之前调用 `prepare`，之后用 `finish` 取回损失。实际训练还需要外部 H3 训练器、匹配的权重、缓存和标签。
