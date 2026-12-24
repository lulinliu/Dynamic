# Dynamic World · 末帧归属与载体门控

[`main` 方法索引](https://github.com/lulinliu/Dynamic#readme) · `method/carrier-gate` · 源场、搬运与门控

仅按第 16 帧的实例掩码确定 token 归属，测试关闭大面积静止物体的载体写入后，成片中的误动是否变化。

## 代码入口

- 从 [`own16_gate.py`](srcfield/lpd/own16_gate.py) 开始。
- 相关实现见 [`sample.py`](srcfield/lpd/sample.py)、[`dit_carry.py`](srcfield/lpd/dit_carry.py)。

```sh
git switch method/carrier-gate
python3 methods.py
python3 methods.py --check
```

以上命令只显示[本分支配置](methods.json)并核对清单和 Python 语法。切换前请保存本地修改。仓库不附训练数据、缓存或权重。

## 如何使用

采样时设置 `LPD_OWN=mask16`，用 `LPD_OWN_FILE` 指向相同测试片段的掩码归属表，`LPD_DROP_FILE` 指向选定的门控表。

## 复现边界

本分支提供模型和研究代码。后期入口依赖原始的版本校验文件、缓存、父权重和集群环境，路径调整和脱敏改变了部分文件的哈希，原校验可能拒绝加载。请先阅读 [main 的依赖与缺件说明](https://github.com/lulinliu/Dynamic#readme)。
