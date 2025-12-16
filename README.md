# UNet 建筑分割（PyTorch）

基于 U-Net 的语义分割，用于建筑物提取（二值分割）。

## 目录结构

```
model/        # 模型结构定义
data/         # 数据集代码（data/dataset.py）与数据目录
util/         # 训练/验证/推理相关工具
train.py      # 训练入口
predict.py    # 推理入口
```

## 数据集格式

训练数据默认从以下目录读取：
- 图片：`data/image/`
- 掩膜：`data/label/`

约定：
- 图片与掩膜按“同名（不含扩展名）”配对（例如 `12.jpg` + `12.png`）
- 二值掩膜建议为单通道：背景=0，前景>0

仅用于推理的无标注图片可放在 `data/test/`。

## 训练

在 `train.py` 文件顶部修改配置项，然后运行：

```bash
python train.py
```

模型权重默认保存到 `checkpoints/`。

## 推理

在 `predict.py` 文件顶部修改配置项，然后运行：

```bash
python predict.py
```

预测结果默认输出到 `outputs/pred/`。

## TensorBoard（可选）

训练过程日志默认写入 `runs/`，可用以下命令查看：

```bash
tensorboard --logdir runs
```
