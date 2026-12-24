# Dynamic World · mt3 · DynNet

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/mt3-dynnet` · mt3 · 2026-11-24

从末两个前缀 latent 估计速度，用 DynNet 递推运动，再沿预测轨迹搬运特征。CPU 测试覆盖零初始化、梯度隔离、推理路径和参数往返。

## 代码入口

- 从 [`h3_tia_dyn.py`](research/mt3/train/h3_tia_dyn.py) 开始。
- 相关实现见 [`test_tia_dyn.py`](research/mt3/train/test_tia_dyn.py)。

```sh
git switch method/mt3-dynnet
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## CPU 自检

在装有 PyTorch 2.x 和 NumPy 的 Python 环境中运行。自检不加载 H3，也不写入真实训练目录。

```sh
python3 research/mt3/train/test_tia_dyn.py
```

## 接入训练器

本分支保留了 2026-11-24 的 mt3 研究模块及配套测试，来源为 h3-motion-adaptive 的 `77e35ec`。训练器通过 `TIA(cfg, model)` 建立接口。在模型前向之前调用 `prepare`，之后用 `finish` 取回损失。实际训练还需要外部 H3 训练器、匹配的权重、缓存和标签。
