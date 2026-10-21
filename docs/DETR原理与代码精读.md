# DETR 原理与代码精读

本文对应 Carion 等人的 **End-to-End Object Detection with Transformers**（ECCV 2020），不是 Deformable DETR、DINO 或其他后续模型。用户指定目录和 Git 分支保留拼写 `dert`，模型名使用标准拼写 `DETR`。

原文：[论文 PDF](papers/detr-2005.12872.pdf)；可检索文本：[detr-paper.txt](papers/detr-paper.txt)。源码来自 [facebookresearch/detr](https://github.com/facebookresearch/detr)，固定提交 `29901c51d7fe8712168b8d0d64351170bc0f83e0`。根目录 `models/`、`datasets/`、`util/` 等是官方原始实现；本地实验入口单独放在 `scripts/`。

## 1. 先理解问题：目标检测的输出是集合

输入是一张图像，输出是若干个“类别＋边界框”。图中三辆车可以按任何顺序列出，结果没有先后次序。普通神经网络却往往输出有固定槽位的张量：第一个框、第二个框……如果把某个标注永远强行分配给第一个槽位，就人为引入了目标的顺序。

DETR 的关键是把检测看作**集合预测**。模型同时输出 100 个槽位，每个槽位都可以预测一个目标，也可以预测“没有目标”。训练时先求预测与真实目标的最优一对一匹配，再对匹配结果计算损失。测试时直接输出预测，不再依赖 anchor、候选框生成和 NMS 这套处理。

这里的“端到端”仍包含图像缩放、归一化、边界框坐标换算以及 COCO 评估；它不是指输入原始文件后完全无需预处理。训练还需要 Hungarian 算法，但该离散匹配本身不参与求导。

## 2. 整体数据流与张量形状

设 batch 大小为 B，padding 后输入高宽为 H、W，骨干输出高宽为 h、w，空间 token 数 L=h×w。

| 阶段 | 典型形状 | 含义 |
|---|---|---|
| 输入图片 | B×3×H×W | RGB，经 ImageNet 均值和方差归一化 |
| padding mask | B×H×W | True 表示 padding，不是真实图像区域 |
| ResNet-50 layer4 | B×2048×h×w | 标准 R50 的输出步长约为 32 |
| 1×1 卷积 | B×256×h×w | 把骨干通道投影到 Transformer 维度 |
| 展平后的 src | L×B×256 | 官方 MultiheadAttention 使用 sequence-first 布局 |
| Encoder memory | L×B×256 | 每个图像位置融合全局上下文 |
| object queries | 100×B×256 | 可学习的槽位位置向量 |
| Decoder 各层输出 | 6×B×100×256 | 默认 6 层 decoder，中间输出也用于训练 |
| 最后一层类别 logits | B×100×92 | COCO ID 最大为 90，加上空类别 |
| 最后一层框 | B×100×4 | sigmoid 后的归一化 cx、cy、w、h |

**为什么 COCO 有 80 类，却输出 92 维？** 官方实现保留原始 category_id，中间有空号，因此 `num_classes=91`，另加一个 no-object 类。不能随手改成 81 后继续加载官方权重，否则最后一层形状和标签映射都不一致。

推荐第一次读 `models/detr.py` 的 `DETR.forward`，沿着 `backbone → input_proj → transformer → class_embed/bbox_embed` 顺序走，而不是从分布式启动参数开始看。

## 3. Backbone 与 NestedTensor

`util/misc.py` 的 `nested_tensor_from_tensor_list` 把不同尺寸图片补成同一尺寸，并生成 mask。`NestedTensor` 在这个项目中是官方自定义的“tensor＋mask”容器，不能与现代 PyTorch 的同名 nested tensor API 混为一谈。

`models/backbone.py`：

- `BackboneBase` 选取 ResNet 中间层，检测默认只用 layer4。
- `FrozenBatchNorm2d` 固定统计量和仿射参数，不使用当前小 batch 重新估计均值方差。
- mask 被插值到特征图分辨率，随后阻止注意力把 padding 当作有效图像。
- `train_backbone=True` 也不等于整个 ResNet 都训练：官方实现主要放开 layer2、layer3、layer4，较早层被冻结。
- DC5 是另一配置，使用 dilation 把最后特征图分辨率提高，不能与本次标准 R50 结果混用。

## 4. 位置编码与 object queries

Transformer 注意力本身不知道图像的左右上下。`models/position_encoding.py` 的 `PositionEmbeddingSine` 根据非 padding 像素的位置累计坐标，对 x、y 分别构造 sin/cos 编码，再拼接成 256 维。它支持不同输入分辨率。

**图像位置编码**告诉模型某个特征来自哪里；**object query** 则用来区分 100 个预测槽位。query 是可学习向量，不是标注框，也不是手工 anchor。训练后槽位可能学到不同区域或尺度的偏好，但不能预先把某个 query 解释为固定类别。

阅读 `models/transformer.py` 的 `Transformer.forward` 可以看到：`query_embed` 被复制到 batch 维；decoder 的内容输入 `tgt` 最初是全零。可学习 query 作为 `query_pos` 注入注意力，而不是直接拿 query 向量当初始图像特征。

## 5. Encoder 和 Decoder 分别做什么

缩放点积注意力可写成：

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^T/\sqrt{d_k})V.
\]

Encoder 的自注意力在图像位置之间传播信息：某个局部位置不仅看到附近卷积响应，也能关联远处物体及场景。默认 6 层，每层包含多头自注意力、前馈网络、残差和 LayerNorm。官方默认 `pre_norm=False`，对应 post-norm 路径；不要只阅读另一条 pre-norm 分支。

Decoder 每层依次做：

1. query 之间的自注意力，使不同槽位交换信息；
2. query 对 encoder memory 的交叉注意力，从图像特征中取出目标信息；
3. 前馈网络更新每个 query 表示。

Decoder 不是语言生成中的逐 token 自回归解码：100 个槽位并行更新，没有依次生成第一个框、第二个框的过程。最后的分类头是一层线性层；框头是三层 MLP，输出经过 sigmoid。

细读 `TransformerDecoderLayer.forward_post` 中的 q、k、v：自注意力 q/k 加 query position；交叉注意力的 q 来自 decoder、k 来自 memory 加图像位置编码、v 来自 memory。位置编码并非无差别地加进所有张量。

## 6. 匈牙利匹配：先决定谁负责哪个目标

假设图中有 M 个真实目标，模型输出 N=100 个预测。对预测 i 和真实目标 j，官方默认匹配代价为：

\[
C_{ij}=-p_i(c_j)+5\|b_i-b_j\|_1-2\operatorname{GIoU}(b_i,b_j).
\]

求一个一对一分配，使被选配对的总代价最小。`models/matcher.py` 中先计算 batch 内全部候选的代价，再按照每张图片的目标数拆开，交给 SciPy `linear_sum_assignment`。

这里有几个容易看错的细节：

- 匹配分类代价是负概率 `-p`，不是 `-log(p)`；真正分类训练损失才用交叉熵。
- 匹配框代价用 `-GIoU`，损失用 `1-GIoU`；每个目标都被匹配一次时，这个常数差不改变最优分配。
- 匹配函数有 `@torch.no_grad()`。梯度来自匹配完成后选择出的预测值，不是穿过求解器。
- 实现只对 M 个真实目标求匹配，剩下 N−M 个预测统一作为 no-object 监督；不必显式建立 100 个包含空标签的目标。
- 空目标图片也应该能处理。原仓库测试中包含这种情况。

举例：两个真实目标、一车一人，三个预测槽位。最佳匹配可能是“槽位 2→车，槽位 0→人”，槽位 1→空。如果车与人标注在 JSON 中调换顺序，最佳配对集合和最终训练目标不应发生本质变化。这就是集合预测对顺序不敏感的含义。

## 7. SetCriterion：匹配之后如何算损失

`models/detr.py` 的 `SetCriterion.forward` 先匹配，然后分别调用类别、框和统计函数。

\[
\mathcal L=\mathcal L_{CE}+5\mathcal L_{L1}+2\mathcal L_{GIoU}.
\]

这是默认检测损失的主结构；训练时还有各 decoder 中间层的同类辅助损失。

**类别损失**：所有 100 个槽位都有分类监督。未匹配槽位标签为 no-object，权重 `eos_coef=0.1`，避免大量空槽位压倒真实目标。官方用带权交叉熵的 mean reduction，不能把它理解成对所有项无条件求和。

**框损失**：只对匹配的真实目标计算。L1 在归一化 cxcywh 坐标上计算；GIoU 之前转换为 xyxy。框损失按目标数量归一化；分布式时还需要跨进程归一化，否则不同卡上的目标密度会影响梯度尺度。

**辅助损失**：默认 6 层 decoder 都有监督，前 5 层输出在 `aux_outputs` 中。代码会为每层重新计算匹配。只用最后一层监督可以推理，但训练优化更困难。

**cardinality_error**：统计预测非空目标数量和真实数量的差，用于日志诊断；它并没有被加入可求导的训练损失。`class_error` 也不是 COCO AP。

## 8. COCO 数据处理：坐标一定要跟住

`datasets/coco.py` 的 `ConvertCocoPolysToMask`：读取 COCO 原始 xywh，转换为 xyxy，裁剪到图像边界；去掉 crowd 标注和无效框，保持类别与框同步。默认检测不要求读取分割 mask。

`datasets/transforms.py`：缩放、水平翻转和随机裁剪都同步修改框、面积等字段。`Normalize` 最后把 xyxy 转成 cxcywh，并除以当前变换后的宽高。

训练增强的短边尺度集合为 480、512……800，最长边上限 1333；其中一条增强分支经过随机裁剪后再缩放。验证不随机裁剪，使用短边 800、长边上限 1333。不要训练和验证都强行变成 224×224，也不要直接把 COCO 像素 xywh 送入匹配损失。

`orig_size` 是原图尺寸，`size` 是增强后的尺寸；最终评估必须恢复到原图坐标。`PostProcess` 先从非 no-object 类里取最高分，转换框为 xyxy，再乘原图宽高。官方评估不使用可视化阈值；本次图片展示用 0.7 阈值，只为易读，不影响 COCO AP。

## 9. 训练循环怎么读

按以下顺序串起来：

1. `main.py/get_args_parser`：确认配置默认值；
2. `main.py/main`：固定随机种子、构建模型、分组优化器、加载数据；
3. `engine.py/train_one_epoch`：前向→criterion→加权损失→清零梯度→反向→梯度裁剪→AdamW 更新；
4. `engine.py/evaluate`：推理、坐标后处理、COCO 结果汇总；
5. checkpoint：保存模型、优化器、学习率调度器和 epoch，恢复训练不能只恢复模型参数。

默认 Transformer 学习率 1e−4，骨干 1e−5，weight decay 1e−4，梯度裁剪范数 0.1，dropout 0.1。Transformer 随机初始化，骨干用 ImageNet 预训练；所以论文所谓训练 DETR 并不意味着 ResNet 也从随机参数开始。

| 配置来源 | 轮数 | 学习率下降 | 用途 |
|---|---:|---:|---|
| 公开代码默认 | 300 | 200 | 默认训练入口 |
| 论文较短 schedule | 300 | 200 | 消融实验 |
| 论文主表较长 schedule | 500 | 400 | R50 42.0 AP 对比 |

论文正文描述 16 张 V100、每卡 4 张，总 batch 64；公开 README 又给出 8 卡、默认每卡 2 张的启动示例。它们不是同一个 batch 配置。单卡照抄默认命令不能宣称完整重现论文训练设置。本次按用户选择：官方权重完整指标验证＋16 张真实训练图片/8 步训练闭环，不进行 500 轮训练。

## 10. 如何解释指标与局限

COCO AP 是类别、IoU 阈值及 recall 网格上按标准协议聚合的检测指标。主要 AP 使用 IoU 0.50:0.05:0.95；AP50 只用 IoU=0.5，AP75 只用 0.75。AP small/medium/large 按 COCO 面积分组。不能把 42.0 AP 解释成“42% 图片识别正确”。代码输出通常是 0.42，论文表格用 42.0。

DETR 原始模型优化较慢，小目标表现是主要弱点之一。高分辨率会增加 encoder 全局自注意力成本，DC5 能改善小目标但更耗算力。理解这些问题后，再读 Deformable DETR 的稀疏多尺度采样会更有针对性。

本次复现固定标准 R50，COCO val2017 全部 5000 张，batch size=2。官方权重评估验证模型和处理流程在当前环境中可复现参考指标；训练烟雾测试验证梯度和保存恢复流程。二者都不能证明本机从头训练 500 轮后必然达到相同分数。

## 11. 建议阅读路径与动手练习

第一遍：论文摘要、图 1/2、3.1 节匹配损失、3.2 节结构；同时看 `DETR.forward`，画出输入输出维度。

第二遍：逐行读 `HungarianMatcher.forward`、`SetCriterion.loss_labels/loss_boxes/forward`，用两个目标和三个槽位的小例子手算代价。说明为什么匹配用 -p，训练却用 CE。

第三遍：看 `Transformer.forward` 与 `TransformerDecoderLayer.forward_post`，区分图像位置编码、query position、decoder 内容张量。

第四遍：跟一张 COCO 图像走完数据增强、归一化、预测和坐标恢复。检查图像宽高顺序是否从 (H,W) 正确变为乘框所用的 (W,H,W,H)。

第五遍：执行本仓库的训练 smoke 与完整评估脚本，阅读 metrics 和可视化。再尝试改变 query 数量或去掉辅助损失时，先另建实验配置；不要覆盖此次基线证据，也不要把权重形状不匹配当作训练失败。

自测问题：为什么需要一对一匹配？为什么 100 个槽位不等于 100 个真实目标？为什么 mask 的 True 是无效位置？为什么 box loss 不作用于空槽位？为什么 `cardinality_error` 不产生训练梯度？为什么评估阈值不能直接沿用画图阈值？能回答这些问题，就基本连通了论文和实现。
