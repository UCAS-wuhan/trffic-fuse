# FastTracker 代码阅读与数据流详解

本文对应本仓库的 Python 本机复现路径：FastTrack-Benchmark → 九类 YOLOX-S 训练 → 逐帧检测 → 三种跟踪器 → MOT 文本 → TrackEval。它解释代码实际执行的操作；训练结果、环境版本和实验数字见 [复现报告](reproduction-report.md)。下文中的路径均相对于 FastTracker 项目根目录。

## 1. 先理解系统在解决什么问题

检测器每次只看一张图，给出“哪里有目标、是什么类别、分数是多少”。跟踪器接收按时间排列的检测框，结合上一帧保存的运动状态，决定“这个框是不是之前那个目标”，并维护 `track_id`。评测器最后才把预测轨迹与真实轨迹对应起来计算指标。

因此，检测类别和轨迹 ID 是两个概念。某辆车在很多帧中的类别都可以是 `car`，但每一辆车有自己的 ID。检测训练读取真实框和类别；正常跟踪阶段不把 GT 框、GT ID 或 GT 类别喂给跟踪器。

```mermaid
flowchart TD
    A[原始 img1 / gt.txt / seqinfo.ini] --> B[prepare_dataset 时间切分与类别映射]
    B --> C[train.json + 原图目录链接]
    B --> D[val.json + 原图目录链接]
    B --> E[val_gt 类无关轨迹真值]
    C --> F[MOTDataset / Mosaic / TrainTransform]
    F --> G[Trainer / YOLOX 检测损失]
    G --> H[检查点 model / optimizer / start_epoch]
    D --> I[ValTransform / 顺序 DataLoader]
    H --> J[YOLOX 推理 / postprocess]
    I --> J
    J --> K[七列检测框]
    K --> L[tracker.update / 轨迹池与卡尔曼状态]
    L --> M[十列 MOT 预测文件]
    M --> N[可选离线 GSI 入口]
    M --> O[TrackEval]
    N --> O
    E --> O
    O --> P[逐序列及总体 metrics.json]
```

## 2. 从哪里开始运行，入口怎样连接

### 2.1 环境与文件路径

宿主机项目路径是 `/data/projects/TrafficFuse/FastTracker`，容器内是 `/workspace/TrafficFuse/FastTracker`。原始数据位于宿主机 `/data/datasets/FastTracker-Benchmark`，运行器创建容器时以只读方式挂载到 `/datasets/FastTracker-Benchmark`。Python 使用项目 `.venv/bin/python`。

`scripts/fasttracker_container.sh` 的职责是提供 GPU、项目挂载、数据挂载和工作目录。它已经运行在容器中时会直接执行传入命令，因此该容器本身必须具备数据挂载。只创建项目路径、安装依赖，并不能让指向 `/datasets/...` 的符号链接自动有效。

当前学习说明只解释这一接口；该脚本与消融脚本在本次注释工作开始前已有本地修改，未纳入本次改动。当前本地副本为 CRLF 换行，运行器在 Bash 中会在 `set -euo pipefail` 处报 `invalid option name`；恢复为 Unix LF 并具备执行权限后，下面的脚本命令才可直接使用。这是此次测试中两项环境契约失败的原因；本次保留了已有脚本修改。

### 2.2 四个核心入口

| 用途 | 入口 | 调用链与产物 |
|---|---|---|
| 数据准备 | `tools/prepare_fasttrack.py` | `main → prepare_dataset`，输出 COCO JSON、验证 GT、清单与序列链接 |
| 训练检测器 | `scripts/train_fasttrack.sh` | 容器运行器 → `tools.train → get_exp → launch → Trainer.train`，输出检查点 |
| 检测并跟踪 | `tools/track.py` | `main → Exp.get_eval_loader → MOTEvaluator.evaluate → model → postprocess → tracker.update` |
| 统一评测 | `tools/evaluate_fasttrack.py` | `main → make_run_manifest → run_trackeval → summarize_trackeval_result` |

`scripts/run_fasttrack_ablations.sh` 依次运行 `byte`、`fast`、`fast-cls`，分别得到轨迹并执行 TrackEval；最后读取 `fast` 结果，调用 `tools.GSI`，再评测 `fast-gsi`。三个在线模式各自运行一次检测器，并非从一个共享检测文件读取。

在项目根目录的标准调用形式：

```bash
# 1. 准备数据：图像使用链接，不复制整份图片
scripts/fasttracker_container.sh .venv/bin/python tools/prepare_fasttrack.py \
  --source /datasets/FastTracker-Benchmark/train --output data/fasttrack

# 2. 从官方 COCO 预训练权重微调九类检测器
FASTTRACKER_CKPT=data/pretrained/yolox_s.pth scripts/train_fasttrack.sh

# 3. 单独理解 fast 模式：必须保持单帧、按视频顺序输入
scripts/fasttracker_container.sh .venv/bin/python -m tools.track \
  --exp_file exps/example/fasttrack/yolox_s.py \
  --experiment-name fasttrack_fast \
  --ckpt YOLOX_outputs/yolox_s/best_ckpt.pth.tar \
  --devices 1 --batch-size 1 --fp16 --tracker fast \
  --config configs/fasttrack/fast.json --gt-folder data/fasttrack/val_gt

# 4. 全部公开模式消融
scripts/run_fasttrack_ablations.sh YOLOX_outputs/yolox_s/best_ckpt.pth.tar
```

训练脚本默认批量 32；跟踪必须批量 1。`MOTEvaluator` 使用 `.item()` 读取当前帧元信息，并只对 `outputs[0]` 跟踪，因此不能把训练批量直接用于该跟踪入口。

## 3. 原始数据：图像、九列 GT 与序列元信息

单个序列结构：

```text
train/<sequence>/
├── img1/000001.jpg ...
├── gt/gt.txt
└── seqinfo.ini
```

图像经 OpenCV 读取后是 `uint8` NumPy 数组 `[原高,原宽,3]`，通道顺序为 BGR，像素通常为 0..255。`seqinfo.ini` 提供帧数、宽高、帧率和扩展名。

原始 `gt.txt` 每行九列，逗号分隔，无表头：

```text
frame,track_id,x,y,width,height,confidence,raw_class,visibility
```

`x,y` 为左上角，宽高为原图像素单位；frame 从 1 开始。示例 `1,42,100,200,80,40,1,6,1` 表示第 1 帧中 ID=42 的 car，框左上角 `(100,200)`、宽 80、高 40。

解析函数 `_parse_gt` 把每行变为不可变的 `GroundTruth` 数据类，校验列数、数值、帧范围、正宽高和已知类别。转换器读取 confidence/visibility，但生成检测 COCO 标注时不按这两个字段筛框；验证 MOT GT 的 confidence 与 class 均写为 1，visibility 保留原值。

### 3.1 三套类别编号不能混用

| 类别 | 原始 GT `raw_class` | COCO `category_id` | 网络 `class0` / DT_CLASS 键 |
|---|---:|---:|---:|
| person | 1 | 1 | 0 |
| bike | 7 | 2 | 1 |
| pm | 14 | 3 | 2 |
| motorbike | 8 | 4 | 3 |
| car | 6 | 5 | 4 |
| truck_small | 4 | 6 | 5 |
| truck_big | 5 | 7 | 6 |
| bus_small | 2 | 8 | 7 |
| bus_big | 3 | 9 | 8 |

`ignore_region=9` 和 `heavy_equipment=13` 被转换器排除。`CLASS_MAP` 决定原始类到 COCO 类的映射；`MOTDataset.class_ids.index(category_id)` 再生成连续零基网络类别。这里恰好是 `category_id - 1`，加载器本身使用的是查表而非硬编码相减。

## 4. 数据准备：同一份原始数据分成三条输出

`prepare_dataset(source, output, train_ratio=0.8)` 按名称排序处理视频，并对每个视频使用前 80% 帧训练、后 20% 验证。切分点为 `floor(T*0.8)`，限制在 `[1,T-1]`。

```text
data/fasttrack/
├── <sequence> -> /datasets/FastTracker-Benchmark/train/<sequence>
├── annotations/train.json
├── annotations/val.json
├── val_gt/
│   ├── seqmap.txt
│   └── <sequence>/gt/gt.txt 与 seqinfo.ini
└── manifest.json
```

### 4.1 COCO JSON 是磁盘格式，不是模型 Tensor

顶层是一个字典，包含 `info`、`images`、`annotations`、`videos` 和 `categories`。`info` 供 COCO 结果读取兼容；后两个视频相关字段及图像的 `frame_id/video_id` 是跟踪用途的扩展。

以下为字段示意，数值不对应某个真实样本：

```json
{
  "images": [{
    "id": 1601,
    "video_id": 1,
    "frame_id": 1,
    "file_name": "sequence_a/img1/001601.jpg",
    "width": 1920,
    "height": 1080
  }],
  "annotations": [{
    "id": 12000,
    "image_id": 1601,
    "category_id": 5,
    "track_id": 42,
    "bbox": [100, 200, 80, 40],
    "area": 3200,
    "iscrowd": 0
  }]
}
```

这里 `image_id` 是全数据唯一标识，与文件名、局部帧号是三件事。假设视频共 2,000 帧，验证起点为原第 1,601 帧，则文件名仍是 `001601.jpg`，验证 `frame_id` 改为 1。全局 `image_id` 由转换器递增分配，在验证 JSON 中不必连续。

`bbox` 保留原图像素 `xywh`，`track_id` 保留原始身份。训练增强可以把多个视频的图拼到一起，但检测器不学习这些轨迹 ID。

### 4.2 验证 MOT GT

`val_gt/<sequence>/gt/gt.txt` 同样是九列，但第八列已统一为 1：

```text
local_frame,track_id,x,y,w,h,1,1,visibility
```

它保留全部九类对象，统一交给 TrackEval 的 `person` 类入口做类无关轨迹评测。这里的 `person` 是评测器使用的类别槽位，不能据此理解为只评行人。

`manifest.json` 记录来源、分割比例、类别、每视频帧数、目标计数及排除数；它不包含每个框的完整内容。因此运行证据还另算实际 GT 文本的内容哈希。

## 5. 程序调用链   数据进入内存：Dataset 返回什么

### 5.1 

```
tools/track.py 的 __main__
└── launch(main, ..., args=(exp, args, num_gpu))
    └── tools/track.py：main(exp, args, num_gpu)
        ├── 创建 YOLOX 模型、加载权重
        ├── 创建验证集 DataLoader
        ├── 创建 MOTEvaluator
        └── evaluator.evaluate(...)
            ├── build_tracker("fast-cls", ...)
            │   └── 创建 fasttracker_cls.Fasttracker
            └── 逐帧循环
                ├── model(imgs)              ← 检测目标
                ├── postprocess(...)        ← 筛选检测框、NMS
                └── tracker.update(...)     ← 实际执行跟踪
```


### 5.1 `MOTDataset.load_anno_from_ids(image_id)`

该函数把 COCO 的 `xywh` 转成 `xyxy`，返回：

```text
res:      float64 [N,6]
          [x1,y1,x2,y2,class0,track_id]
img_info: (original_height, original_width, frame_id, video_id, file_name)
file_name: 相对于数据根目录的字符串
```

例如车框 `[100,200,80,40]` 变为 `[100,200,180,240,4,42]`。这里只转换格式和类别，没有按网络尺寸缩放。

### 5.2 `pull_item(index)` 与 `__getitem__(index)`

`index` 是数据集内部索引；`self.ids[index]` 才是 COCO image_id。

`pull_item` 读取原图并返回 `(img, res.copy(), img_info, np.array([image_id]))`。标签必须复制，因为后续增强会原地修改坐标。`__getitem__` 在此基础上调用 `preproc` 对象，训练时是 `TrainTransform`，验证时是 `ValTransform`。

训练主路径外面还有 `MosaicDetection` 包装，所以实际调用为：

```text
DataLoader
  → MosaicDetection.__getitem__
    → MOTDataset.pull_item（原图与六列 xyxy 标签）
    → 拼图/几何增强/可选 MixUp
    → TrainTransform.__call__
```

验证直接走 `MOTDataset.__getitem__ → ValTransform.__call__`。

## 6. 图像和框怎么同步变换

### 6.1 图像预处理 `preproc`

设原图为 `H0×W0`，网络目标为 `H×W`，缩放系数为：

```text
r = min(H/H0, W/W0)
```

图像保持长宽比缩放后放在目标画布左上角，其余区域填 114；随后 BGR→RGB、除 255、减 RGB 均值 `(0.485,0.456,0.406)`、除标准差 `(0.229,0.224,0.225)`，最后 HWC→CHW，得到连续 `float32 [3,H,W]` 数组。归一化后值不限制在 0..1。

这里 padding 在右侧和底部，不是居中 letterbox。恢复框坐标只需除 `r`，无需减左侧或上侧偏移。

### 6.2 训练标签的六列与像素单位

`TrainTransform` 在随机颜色处理、翻转及缩放后，把 `xyxy` 改为中心形式，返回：

```text
[class0, center_x, center_y, width, height, track_id]
```

四个框坐标是当前网络画布上的像素值，**没有归一化到 0..1**。空目标用全零行补齐，目标过多截断到 `max_labels`。本实验底层变换配置为 500，训练包装器最终输出最多 1,000 个目标，即 `[1000,6]`。

Mosaic 拼四图时先缩放原图、加拼接偏移，再同步更新前四列。仿射/透视、MixUp 也同步更新框；class0 和 track_id 随目标行保留。

### 6.3 验证标签是占位数组

`ValTransform` 返回 `(image, np.zeros((1,5)))`。评测 GT 由 COCO 对象或单独的 MOT GT 文件读取，验证标签占位不进入模型，也不参与跟踪关联。

默认批整理后，验证 batch 为：

| batch 字段 | batch=1 时结构 | 说明 |
|---|---|---|
| `imgs` | float32 Tensor `[1,3,H,W]` | 后续搬到 GPU，可转 float16 |
| 标签占位 | float64 Tensor `[1,1,5]` | 跟踪循环用 `_` 忽略 |
| `info_imgs[0..3]` | 四个整型 Tensor `[1]` | 原高、原宽、局部帧号、video_id |
| `info_imgs[4]` | 长度 1 的字符串序列 | 如 `sequence_a/img1/001601.jpg` |
| `ids` | 整型 Tensor `[1,1]` | 全局 image_id |

`img_info` 在单样本是元组，batch 整理后按字段聚合，因此跟踪器用 `info_imgs[0]` 取原高，而不是用 `info_imgs[0][0]` 取整个样本。

## 7. 检测训练如何运行

`exps/example/fasttrack/yolox_s.py` 的 `Exp` 覆盖九类、数据目录和 DataLoader，模型构建、优化器和学习率等继承 `yolox/exp/yolox_base.py`。

`tools.train` 解析参数、动态加载 `Exp`，通过 `launch` 建立执行环境并构造 `Trainer`。训练生命周期为：

```text
Trainer.train
  before_train：模型/SGD/预训练或断点/数据/预取器/EMA/评测器
  train_in_epoch：每轮 before_epoch → train_in_iter → after_epoch
    train_one_iter：预取 → 丢弃 ID 列 → 前向 loss → 反向 → SGD → EMA
  after_train：结束日志
```

`DataPrefetcher` 使用独立 CUDA 流预拷下一批，训练循环拿到 `[B,3,H,W]` 图像和 `[B,1000,6]` 标签。`train_one_iter` 先取出 `targets[:,:,5]` 的 track_id，然后仅保留 `targets[:,:,:5]` 传入网络。取出的 ID 在当前代码里没有用于额外 loss；这是纯目标检测训练，不是用 ID 训练外观重识别模型。

### 7.1 网络结构与输出

```text
YOLOX.forward
  → YOLOPAFPN：CSPDarknet + 自顶向下/自底向上特征融合
  → YOLOXHead：每尺度分别预测框、目标存在率和类别
```

在验证固定输入 `608×1088`、YOLOX-S 宽度 0.5 下：

| 步长 | 特征图形状 | 候选点数 |
|---|---|---:|
| 8 | `[B,128,76,136]` | 10,336 |
| 16 | `[B,256,38,68]` | 2,584 |
| 32 | `[B,512,19,34]` | 646 |
| 合计 | 三个尺度展平拼接 | 13,566 |

训练启用多尺度，尺寸会变化，不能把 13,566 当成所有批次的固定值。

训练分支 `YOLOXHead.get_losses` 从有效 GT 出发，用 `get_assignments → dynamic_k_matching`（SimOTA）给密集候选点分配监督，随后计算框 IoU、目标存在率、类别损失和可选 L1。`YOLOX.forward` 返回 loss 字典，`Trainer` 对 `outputs['total_loss']` 反向传播，使用混合精度梯度缩放器更新参数。

这里的 SimOTA 是“真值框与网络候选点”的训练分配；跟踪阶段的 LAPJV 是“历史轨迹与当前检测”的跨帧关联，二者并非同一个过程。

### 7.2 检查点与评测

检查点是 `torch.save` 保存的字典，主要键为：

```text
start_epoch: 下一轮起点
model:      参数名 -> Tensor 的 state_dict
optimizer:  SGD 状态字典
```

微调模式只通过 `load_ckpt` 读取形状兼容的模型参数，80 类预训练分类层与九类分类层不匹配的部分被跳过；`--resume` 恢复模型、优化器和轮次。它不是整个程序状态的逐位恢复，未保存数据加载器 RNG、AMP scaler 等全部状态。

训练期间用 `COCOEvaluator` 计算检测 AP；`evaluate_and_save_model` 按 **AP50** 选择 best。训练恢复训练模式后继续迭代。`best_ckpt.pth.tar` 不是“整个跟踪器”的权重：轨迹池与卡尔曼状态在每次视频跟踪时重新创建。

增强关闭的配置名也要与代码区分：本配置 `max_epoch=10/no_aug_epochs=2`，当前 `before_epoch` 用 `epoch+1 == max_epoch-no_aug_epochs` 判断，因此首次正常进入第 8 轮就关闭 Mosaic，且后面不重新开启。不能只凭参数名认定恰好最后两轮才关闭。

## 8. 推理结果如何变成七列检测

模型在 `eval()` 状态下不返回 loss，返回 `Tensor [B,A,14]`（九类时 `5+9=14`）：

```text
cx,cy,w,h,objectness,prob_person,...,prob_bus_big
```

`YOLOXHead.decode_outputs` 把中心偏移与网格相加再乘 stride，宽高使用 `exp` 再乘 stride。框仍是网络输入坐标。存在率和九类分数已过 sigmoid，类别不是 softmax 归一分布。

`postprocess` 做三件事：

1. 原地把中心框转成 `x1,y1,x2,y2`。
2. 每候选只取最高分类别，用 `objectness*class_probability` 做置信度筛选。
3. 用 `torchvision.ops.batched_nms` 按类别做 NMS，再返回每图 `[N,7]`；无检测时返回 `None`。

七列是：

```text
[x1,y1,x2,y2,objectness,class_probability,class0]
```

跟踪使用的分数是第 5、6 列相乘，并非单独的 objectness。`--conf` 决定哪些检测有资格进入后续流程，跟踪高低分阈值在此之后再分组。

检测 AP 的 `convert_to_coco_format` 会搬到 CPU，除缩放比、转回原图 xywh，并将 class0 映射回 COCO ID，产生预测字典列表。跟踪器也需要除缩放比。这里的转换包含原地数组操作，CPU Tensor/NumPy 可能共享存储；学习时不要随意改变转换和跟踪调用顺序，或默认中间数组彼此独立。当前消融使用 GPU FP16 路径。

## 9. 一帧检测如何进入 FastTracker

`MOTEvaluator.evaluate` 依次读取帧。遇到局部 `frame_id==1` 时，调用 `build_tracker` 重新创建当前视频状态机；上一视频的 `results` 写入自己的文本文件。它依赖视频连续、video_id 顺序及每视频从 1 开始的局部帧号。

`Fasttracker.update(output_results, img_info, img_size)` 首先将七列 GPU Tensor 变成 CPU NumPy，用前四列取得框，用两列概率相乘取得分数，再除缩放比恢复原图坐标。检测框包装为 `STrack`，之后各阶段都用原图像素坐标。

### 9.1 内存中的轨迹对象

| 属性 | 结构 / 含义 |
|---|---|
| `_tlwh` | 初始化检测框 `[x,y,w,h]` |
| `mean` | NumPy `[8]`：`cx,cy,a,h,vx,vy,va,vh` |
| `covariance` | `[8,8]` 状态协方差 |
| `tlwh` / `tlbr` | 动态属性，从 mean 转出当前框的新数组 |
| `track_id` | 预测身份编号，来自 `BaseTrack.next_id()` |
| `score` | 最近一次匹配检测的联合置信度 |
| `state` | `New=0 / Tracked=1 / Lost=2 / Removed=3` |
| `is_activated` | 是否通过确认，可以对外输出；不同于 state |
| `frame_id` / `start_frame` | 最近检测匹配帧 / 创建帧；`end_frame` 返回 frame_id |
| `mean_history` | fast 两版本保存的匹配状态副本列表，最多 100 项，并非所有视频帧 |
| `not_matched` | fast 的连续未匹配计数 |
| `is_occluded` / `occluded_len` | 遮挡标记与其计数 |
| `was_recently_occluded` / `last_occluded_frame` | 近期遮挡保留逻辑所用字段 |
| `class_id` / `dt` | 仅类感知版本；初次类别及其运动时间步 |

`tracked_stracks` 保存 Tracked 对象，也可能包含未确认对象；`lost_stracks` 保留暂时找不到、允许以后重激活的对象；`removed_stracks` 记录移除对象。名字叫 tracked 不保证每项都已确认，也不保证每项本帧都有检测匹配。

### 9.2 两轮关联与轨迹状态更新

1. **分组检测。** fast 高分为 `score > det_thresh`；低分为 `0.25 < score < det_thresh`，本机配置 det_thresh=0.6。恰好等于 0.6 的边界不在这两组。
2. **建立首轮轨迹池。** 已确认的 tracked 与 lost 合并，未确认轨迹单独处理。
3. **卡尔曼预测。** `STrack.multi_predict` 把历史状态推进一帧。普通 fast 为恒速默认 dt；非 Tracked 轨迹把高度速度置零。
4. **首轮高分关联。** `iou_distance` 生成 `[T,D]` 代价矩阵；非 mot20 分支再做 `fuse_score`。`linear_assignment` 用 LAPJV 返回配对以及两侧未匹配索引。tracked 配对调用 `update`，lost 配对调用 `re_activate`，沿用旧 ID。
5. **二轮低分关联。** 首轮未配对且仍 Tracked 的轨迹与低分检测做 IoU 匹配，代价阈值 0.5。Lost 不进入这一轮；低分检测也不会直接初始化新轨迹。
6. **遮挡处理。** 对二轮仍未匹配的活动轨迹，检查它是否被已更新轨迹覆盖；必要时回退历史位置/速度、放大框高度、减弱运动，延后 Lost。
7. **未确认轨迹处理。** 用剩余高分检测再匹配，匹配成功则确认；失败则进入 lost（ByteTrack 此处直接 removed）。
8. **新轨迹与过期回收。** 剩余足够高分检测若与现有活动轨迹不高度重叠则 `activate`；过期 Lost 轨迹进入 Removed，最后合并、差集和去重。

关联代价越小越好。第一轮通常为：

```text
IoU_cost = 1 - IoU
fused_cost = 1 - IoU * detection_score
```

所以 `match_thresh=0.9` 是允许的**代价上限**，不能读作“要求 IoU 大于 0.9”。

### 9.3 遮挡分支实际做什么

`is_occluded_by(A,B)` 使用的是 `intersection/area(A) > 0.7`，不是 `intersection/union`，因此“A 被 B 覆盖”和“B 被 A 覆盖”不对称。

触发时读取 `mean_history` 的偏移项覆盖速度/位置，首次扩大 `mean[3]` 的高度，再把速度乘 `dampen_motion_occ`。未遮挡而连续未匹配超过两次时可标 Lost；遮挡轨迹要再看 `occluded_len > active_occ_to_lost_thresh`。当前实现首次触发分支和后续统一计数分支都会递增遮挡计数，不能简单把该计数理解为精确的帧差。

近期遮挡标记还有硬编码的 40 帧判断，会影响 Lost 轨迹是否按常规 buffer 移除。应一起阅读判断条件，而不是只看 `track_buffer` 一个参数。

## 10. ByteTrack、普通 fast 与 fast-cls 的区别

| 项目 | byte | fast | fast-cls |
|---|---|---|---|
| 核心文件 | `byte_tracker.py` | `fasttracker.py` | `fasttracker_cls.py` |
| 低分下限 | 0.1 | 0.25 | 0.25 |
| 遮挡历史处理 | 无 fast 扩展 | 有 | 有 |
| 防止重复新建的活动框 IoU 抑制 | 无 fast 扩展 | 有 | 有 |
| 类别决定 dt | 否 | 否 | 是 |
| 匹配时类别硬门控 | 否 | 否 | 否 |
| 可选 ROI 分支 | 无 fast 扩展 | 有 | 有 |

`fast-cls` 根据初次 `class_id` 设置 `DT_CLASS`，如 person=0.20、car=1.00。`multi_predict` 按 dt 分组，先修改共享滤波器的运动矩阵，再批量预测。对于相同 `vx=5`，dt=0.2 的中心预测位移为 1，dt=1.0 时为 5。

该时间步是算法的类别系数，不是自动从摄像头 FPS 换算的秒数。当前 `set_dt` 只改运动矩阵的速度积分项，不同步缩放过程噪声。类别也不随每次匹配重新分类：`update/re_activate` 根据既有 `class_id` 更新 dt，并未用新检测的类别替换它。因为没有类别门控，仍可能跨类关联。

ROI 辅助函数解释的是已有分支：四点 `[E1,E2,O2,O1]` 决定方向锥，中心点历史可以被投影或修正。公共相机配置不能可靠映射到本机视频，因此当前消融未启用这些先验，ROI 代码不应当作为本机已验证能力。

## 11. 返回轨迹之后还有过滤与序列化

`update` 返回 `state==Tracked` 且 `is_activated` 的对象列表。`MOTEvaluator` 再检查：

```text
w*h > args.min_box_area
w/h <= 1.6
```

满足后才加入待写出的 `tlwhs/ids/scores`。变量名 `vertical` 容易误导：实际判断是 `w/h>1.6`，也就是过宽框。该上游过滤对车辆也生效，所以“跟踪器内部存在某条轨迹”不代表“该帧文本一定写出它”。

写出前的内存结构是：

```text
results = [
    (frame_id, [tlwh0,tlwh1,...], [id0,id1,...], [score0,score1,...]),
    ...
]
```

`write_results` 展开为每序列一个无表头十列文本：

```text
frame,id,x,y,w,h,score,-1,-1,-1
1,7,100.0,200.0,80.0,40.0,0.72,-1,-1,-1
```

坐标保留一位小数，分数两位。后三列是 MOT 占位字段，**不含类别**。一帧可以多行，也可以无行。预测 ID 不需要与 GT ID 数字相同，TrackEval 会根据时空匹配评估身份保持。

一个新视频创建跟踪器时会清空轨迹池，但 `BaseTrack._count` 是进程级计数，预测 ID 不一定从 1 重启；只要同一视频内身份一致，就不要求它等于局部帧号或 GT ID。

### 11.1 空检测帧与配置来源

当前上游循环只有 `outputs[0] is not None` 时才调用 `tracker.update`。因此完全没有检测的帧既不推进卡尔曼预测，也不增加跟踪器内部帧号，内部计数可能与数据的局部 `frame_id` 产生差异。文档记录这一执行限制，注释工作未改变算法。

还要区分三层阈值：检测入口 `--conf/--nms`；跟踪器配置 JSON；评测循环的 `args.min_box_area` 等。`load_or_init_config` 返回字典但不自动同步所有 args。fast 读取 JSON，byte 主要读取 args；当前消融恰好让公共阈值一致，后续手动改配置时需检查实际读取位置。

## 12. 离线 GSI 入口到底处理了什么

文件 `tools/GSI.py` 同时包含几种名字相近的函数，实际主调用链是：

```text
np.loadtxt(十列 MOT 文件)
  → LinearInterpolation(input_, interval=20)
  → GaussianSmooth_1D(li)
    → smooth_track_1d → PchipInterpolator(t,values)(t)
  → np.savetxt(十列结果)
```

线性补帧先按 ID、帧号排序，两个同 ID 端点帧差大于 1 且小于 20 才补中间行。随后每个 ID 至少要两行才保留，分别对 x/y/w/h 构建 PCHIP 并在已有时间点求值。因为求值就在插值节点上，一般保持节点值；不能把它描述成高斯过程平滑。输出分数统一置 1，后三列置 -1。

`GaussianSmooth` 才使用 sklearn 高斯过程，但当前入口不调用它，`tau` 参数也不参与实际 PCHIP 路径。命名为 `fast-gsi` 的实验应按这条实际调用链理解。

该后处理跨时间读取完整轨迹，属于离线流程。只有一行的轨迹被跳过；空文件、单行文件的 `loadtxt` 维度等问题可能由外层捕获并继续，后面的覆盖检查用于发现缺失序列，但不会保证每条轨迹保留。

## 13. TrackEval 读取什么，指标怎样输出

`tools/evaluate_fasttrack.py` 不再运行检测器或跟踪器，只消费文本与证据路径。

1. `make_run_manifest` 哈希检查点、划分清单以及实际 GT，保存配置。
2. `validate_sequence_coverage` 比较预测 `*.txt` 文件集合与 GT 序列集合，缺一或多一个都会报错；不要求每帧有检测。
3. `normalize_mot_results` 接受七列或十列，七列补三个 -1，校验并按帧号/ID 排序，写到 `input/<tracker>/data/`。
4. `run_trackeval` 使用仓库内置 TrackEval，设置 `DO_PREPROC=False`，评价槽位为 `person`，输出详细表与 `metrics.json`。
5. `summarize_trackeval_result` 展平逐序列和 `COMBINED_SEQ` 结果。

磁盘结构：

```text
YOLOX_outputs/fasttrack_ablations/<mode>/
├── run_manifest.json
├── metrics.json
├── input/<tracker>/data/<sequence>.txt
└── metrics/...
```

`metrics.json` 是行字典列表：

```json
[
  {"sequence":"sequence_a","HOTA":60.0,"MOTA":55.0,"IDF1":70.0,"FP":12,"FN":34,"IDSW":2},
  {"sequence":"COMBINED_SEQ","HOTA":60.0,"MOTA":55.0,"IDF1":70.0,"FP":12,"FN":34,"IDSW":2}
]
```

这里只是结构示例。HOTA/MOTA/IDF1 写为百分制并保留三位小数，FP/FN/IDSW 为计数。HOTA 对不同定位阈值的结果取平均；`COMBINED_SEQ` 使用 TrackEval 的正式聚合，不是手工平均每视频百分数。MOTA 可能为负，不能按 0..100 强行裁剪。

`run_manifest.json` 主要字段为 checkpoint、checkpoint_sha256、split_manifest、split_sha256、gt_root、gt_sha256、tracker 和 config。GT 哈希覆盖排序后的相对 `gt.txt` 路径和内容，不包含图片、seqinfo 或 seqmap。

`validate_comparable_manifests` 可以显式比较多个运行的模型、划分和 GT 哈希，但当前批处理没有自动调用该跨组检查；已有复现结果是在验证时显式核对的。改脚本时不要误以为“每组都记录哈希”就等于“自动强制全部相等”。

检测 COCO AP、`tools.track` 内置 motmetrics 和最终 TrackEval 是不同评测路径，可能存在匹配细节差异。学习和引用消融表时统一使用 `fasttrack_ablations/*/metrics.json`。

## 14. 用一辆车串起所有结构

设原图 1920×1080，GT 目标框为 `[100,200,80,40]`，raw_class=6、track_id=42。这里只演示字段，不代表真实检测器会精确输出 GT。

| 环节 | 该对象的表示 |
|---|---|
| 原始 GT | `frame,42,100,200,80,40,1,6,1` |
| COCO annotation | `category_id=5, bbox=[100,200,80,40], track_id=42` |
| Dataset 标签 | `[100,200,180,240,4,42]`，原图 xyxy |
| 训练变换（仅缩放示意） | `[4,140*r,220*r,80*r,40*r,42]`，r 为预处理比例 |
| Trainer 输入标签 | `[4,140*r,220*r,80*r,40*r]`，去掉 ID |
| 推理后处理（假设输出） | `[100*r,200*r,180*r,240*r,0.9,0.8,4]` |
| tracker 输入恢复 | 原图 xyxy `[100,200,180,240]`，score=0.72 |
| 新检测对象 | `STrack(tlwh=[100,200,80,40], score=0.72)` |
| 卡尔曼观测 | `[140,220,2,40]`，其中 a=80/40=2 |
| 初始状态 | `[140,220,2,40,0,0,0,0]`，分配预测 ID，例如 7 |
| 最终文本 | `frame,7,100.0,200.0,80.0,40.0,0.72,-1,-1,-1` |

本例 `r=min(608/1080,1088/1920)=608/1080`，原图比例与网络比例不完全相同，因此右侧会有少量 padding。下一帧匹配成功时，卡尔曼更新通常会使输出框与当前检测框略有差别，预测框不是每帧检测的简单原样复制。

## 15. 推荐阅读顺序与调试观察点

建议按下面顺序阅读每个函数新增的中文说明，再看内部实现：

1. `tools/prepare_fasttrack.py`：`GroundTruth → prepare_dataset`，先弄清类别、帧号与输出格式。
2. `yolox/data/datasets/mot.py`：`load_anno_from_ids → pull_item → __getitem__`。
3. `yolox/data/data_augment.py`：`preproc → TrainTransform/ValTransform`；对照 xywh/xyxy/cxcywh。
4. `exps/example/fasttrack/yolox_s.py` 和 `yolox/core/trainer.py`：训练如何组织，ID 在哪里去掉。
5. `yolox/models/yolox.py`、`yolo_pafpn.py`、`yolo_head.py` 与 `yolox/utils/boxes.py`：图像到 14 列密集预测，再到七列检测。
6. `yolox/evaluators/mot_evaluator.py`：按视频重置状态机、逐帧调用、过滤与写文件。
7. `yolox/tracker/fasttracker.py`：先 `update`，再 `STrack`；对照 `matching.py` 与 `kalman_filter.py`。
8. `fasttracker_cls.py`：重点看类别 dt 和分组预测，理解它与普通 fast 的差别。
9. `tools/GSI.py` 与 `tools/evaluate_fasttrack.py`：离线后处理和指标汇总。

主要文件的可点击入口：

| 阶段 | 代码 |
|---|---|
| 数据准备与配置 | [prepare_fasttrack.py](../tools/prepare_fasttrack.py)、[FastTrack Exp](../exps/example/fasttrack/yolox_s.py) |
| 取样与图像变换 | [MOTDataset](../yolox/data/datasets/mot.py)、[data_augment](../yolox/data/data_augment.py)、[MosaicDetection](../yolox/data/datasets/mosaicdetection.py) |
| 训练控制 | [训练入口](../tools/train.py)、[Trainer](../yolox/core/trainer.py)、[DataPrefetcher](../yolox/data/data_prefetcher.py)、[基础 Exp](../yolox/exp/yolox_base.py) |
| 检测网络 | [YOLOX](../yolox/models/yolox.py)、[YOLOPAFPN](../yolox/models/yolo_pafpn.py)、[YOLOXHead](../yolox/models/yolo_head.py) |
| 检测输出与验证 | [postprocess 与坐标转换](../yolox/utils/boxes.py)、[COCOEvaluator](../yolox/evaluators/coco_evaluator.py) |
| 顺序检测跟踪 | [track 入口](../tools/track.py)、[MOTEvaluator](../yolox/evaluators/mot_evaluator.py) |
| 跟踪算法 | [ByteTrack](../yolox/tracker/byte_tracker.py)、[FastTracker](../yolox/tracker/fasttracker.py)、[类感知 FastTracker](../yolox/tracker/fasttracker_cls.py) |
| 运动与关联 | [普通卡尔曼](../yolox/tracker/kalman_filter.py)、[类别卡尔曼](../yolox/tracker/kalman_filter_cls.py)、[matching](../yolox/tracker/matching.py)、[BaseTrack](../yolox/tracker/basetrack.py) |
| 离线处理与评测 | [GSI](../tools/GSI.py)、[TrackEval 适配](../tools/evaluate_fasttrack.py)、[最新轨迹目录解析](../tools/get_latest_run.py) |

适合设断点观察的数据：

| 断点位置 | 建议观察 |
|---|---|
| `MOTDataset.pull_item` 返回前 | `img.shape/dtype`、`res[:3]`、`img_info`、image_id |
| `TrainTransform.__call__` 返回前 | 训练标签前几行、零填充、像素范围 |
| `Trainer.train_one_iter` 传模型前 | `inps.shape`、`targets.shape`、ID 是否已去掉 |
| `YOLOXHead.forward` 推理返回前 | `[B,A,14]`、网格数量与 decode 开关 |
| `postprocess` 返回前 | 是否 None、检测数 N、七列分数和 class0 |
| `Fasttracker.update` 关联前 | `scale`、dets/dets_second、strack_pool 数量 |
| `matching.linear_assignment` 返回前 | 代价矩阵、matches、两侧未匹配索引 |
| `write_results` | 内存对象框与最终格式化文本是否一致 |
| `summarize_trackeval_result` | 逐序列结果与 COMBINED_SEQ 的聚合结构 |

调试优先使用单视频少量帧，并在观察 GPU Tensor 时使用 `.detach().cpu()`；不要为了打印而在中间变量上直接做原地坐标转换。当前标准跟踪入口按完整验证集运行，本文没有新增截帧参数或改变算法。

## 16. 本次注释覆盖范围

中文功能与输入输出说明覆盖数据转换、实验配置、训练入口和 Trainer 关键钩子、Dataset/变换/预取、YOLOX 主干与检测头关键函数、检测后处理、COCO/MOT 主评测路径、三种跟踪器的轨迹生命周期/关联/几何接口、两种卡尔曼滤波器、GSI 与 TrackEval 适配。代码中的原有形状说明若与当前实现矛盾，已在相应主要函数处改为准确说明。

未逐个注释仓库中的 C++ 部署、第三方 TrackEval/lap 源码、备用 DeepSORT 路径及其他数据集转换脚本；它们不在上述本机复现主调用链中。本次只补充注释和学习文档，运行行为的验证以去掉文档字符串后的 Python AST 对照为准。
