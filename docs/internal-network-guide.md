# 公司内网迁移、数据接入与复现手册

## 先明确目标与两种模式

本项目目标始终是**此前已被观测的车辆在长时消失期间保持位置和身份，重现后更新原目标**。
`network` 是原始端到端学习基线；此前没有通过两分钟恢复验收。
`long-gap` 是新增的明确混合策略：使用过去的停稳证据保护紧凑状态，雷达重现先关联旧槽位，再确认新出生。
不能把其成功称为神经网络已经学会两分钟遮挡；二者必须分别评估。
在公司首轮验证中建议同时运行两种模式，先核查数据、同步和标定，再讨论学习效果。

长期完全无观测时，“仍停着”和“已经移动离场”可能产生完全一样的输入，本实现不能解决不可观测性。
保护模式会记录不确定性和保留原因；超过保留预算是“失去可靠性后的停止输出”，不是确认车辆离场。

## 迁移哪些文件

源码：Git仓库或 `bash scripts/package_internal.sh` 生成的 `outputs/internal-transfer/trafficfuse-source.tar.gz`。
归档包含src/tests/configs/docs/scripts、README、pyproject和依赖清单，不包含数据、权重、环境、缓存或凭据。
归档取当前HEAD，所以必须在提交后运行；传输时同时记录命令打印的提交ID。

另行传输需要的实验权重，例如 `outputs/recurrent-tracker-smoke/stage2.pt`，放在内网自定 `checkpoints/`；
Git不携带训练权重。权重中的优化器状态用于续训；只用本项目自己生成且可信的checkpoint。
没有权重时先运行下面短训练命令生成；保护模式保持/关联主要由显式策略完成，不应把随机权重当学习成功。
V2X数据按公司许可通过内网存储迁移，保持原目录，不修改原始图像/雷达/标签。

## 环境准备（不替换现有GPU PyTorch）

已验证环境：Linux x86_64、Python3.10、PyTorch2.11.0+cu130、CUDA13.0、RTX5090。
完整关键依赖版本在 `requirements-internal.txt`，故意不包含torch。
选定公司已有GPU Python解释器后执行：

```bash
cd /your/path/trafficfuse
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=2
python scripts/check_internal_environment.py
python -m pytest -q
```

检查输出的python路径对应你希望的环境：`python -c 'import sys; print(sys.executable)'`。
`cuda_available=false` 时先检查容器GPU映射/驱动，不要盲目卸载torch。不同GPU/CUDA版本需重新跑测试和受限实验，
不能仅因为版本号相近就认为结果一致。

若缺少普通依赖，在联网且与内网**相同OS/CPU架构/Python版本**的准备机下载离线wheel：

```bash
python -m pip download --only-binary=:all: -r requirements-internal.txt -d wheelhouse
# 将wheelhouse与requirements文件转入内网，在项目专用环境安装普通依赖：
python -m pip install --no-index --find-links wheelhouse -r requirements-internal.txt
```

先检查版本再决定是否安装；不要对共享环境直接升级。以上命令不安装torch。
更稳妥的复现方式是由公司按内部流程导入现有容器镜像，并在运行时映射GPU、只读数据目录和可写项目目录；
镜像导出体积可能很大，本项目不自动打包环境或镜像。运行时网络可关闭，本代码不下载模型。

## 可直接复现的第一轮流程

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=2
# 受限训练，不依赖V2X或公司数据；只用单卡、20% allocator上限、180秒预算
python -m trafficfuse.tracking train --dim 64 --slots 8 --births 4 \
  --epochs 60 --wait 12 --max-seconds 180 --device cuda:0 \
  --birth-positive-weight 8 --checkpoint outputs/internal-smoke/model.pt
# 同一权重分别测纯网络与长时保护，勿混淆两者能力
python -m trafficfuse.tracking evaluate --checkpoint outputs/internal-smoke/model.pt \
  --wait 120 --device cuda:0 --mode network --output outputs/internal-smoke/network
python -m trafficfuse.tracking evaluate --checkpoint outputs/internal-smoke/model.pt \
  --wait 120 --device cuda:0 --mode long-gap --retention-seconds 180 \
  --output outputs/internal-smoke/long-gap
```

`--max-seconds` 每个作业单独计时；中途到预算不把半段状态保存成完整epoch，保留上一完整序列checkpoint。
正常模型默认D256；这里D64是快速验证配置，须在报告中保留差异。
纯网络出生正例权重8是新的训练设置，旧报告使用权重1；对照时记录该参数，不混合比较。
恢复训练使用 `--resume old.pt --checkpoint continued.pt`，从序列起点重新运行，不把旧活跃槽位接到新序列。

## V2X衍生模拟

```bash
python -m trafficfuse.tracking.v2x_simulation --source /data/V2X-Radar-I \
  --output outputs/v2x-short --wait 8
python -m trafficfuse.tracking.v2x_simulation --source /data/V2X-Radar-I \
  --output outputs/v2x-long --wait 120
python -m trafficfuse.tracking train --manifest outputs/v2x-short/sequence.json \
  --dim 64 --slots 16 --births 8 --epochs 60 --device cuda:0 --max-seconds 180 \
  --checkpoint outputs/v2x-short/model.pt
python -m trafficfuse.tracking evaluate --manifest outputs/v2x-long/sequence.json \
  --checkpoint outputs/v2x-short/model.pt --mode network --device cuda:0 \
  --output outputs/v2x-eval
```

输出目录必须尚不存在（避免覆盖模拟数据）。V2X模拟是重复真实单帧+人工时间轴/身份/遮挡，不能证明真实身份保持。
代理点迹区域可能有数百个，**不能直接把这些区域作为可信厂商车辆轨迹输入long-gap模式**；否则会确认大量假目标，
容量异常是预期保护。先在公司真实目标列表或受控合成列表上验证long-gap，再开发/验证可靠的点迹→车辆聚合器。

## 公司数据接入步骤

1. 明确相机时间戳、雷达时间戳时钟来源/单位、同步偏差和每帧残余年龄，映射到递增秒时间轴。
2. 将雷达位置转换到共同道路平面米制坐标；速度只有确认是同坐标系二维速度才填vx/vy，径向速度不能冒充vx/vy。
3. 明确矩形语义后填写区域宽/长；点数填写原始非负整数，reader负责log1p。缺失字段省略，不填假零。
4. 将图像与当前/过去的雷达目标配对，禁止用未来雷达补齐当前帧；age_seconds填写观测时间差。
5. GT使用独立稳定车辆ID与道路位置；停车期间仍存在的不可见车辆继续标注。未知帧complete=false，不把缺标签当离场。
6. 按完整路口/时间段划分train/val/test，调用 `validate_splits([manifest_paths...])` 检查场景交叉；不做相邻帧随机划分。
7. 首先画道路投影与实际接地点，验证轴方向/米制尺度/图像缩放；图像接地点不是车辆框中心。

完整JSON格式、张量结构和每个输出字段见 `network-and-io.md`。先用10–30帧检查字段，再跑短程过拟合，最后跑完整停车两分钟。
本版reader每个manifest一个序列；多个序列使用独立绑定器/StreamingTracker。现有训练CLI一次一个manifest，
公司多序列训练需在外层按完整序列迭代并重新建立binder，不能直接拼接不同ID空间的JSONL。

```bash
python -m trafficfuse.tracking train --manifest /company/sequences/train-a/sequence.json \
  --device cuda:0 --dim 256 --slots 64 --births 16 --epochs 10 --max-seconds 180 \
  --checkpoint outputs/company-a/model.pt
python -m trafficfuse.tracking infer --manifest /company/sequences/test-a/sequence.json \
  --checkpoint outputs/company-a/model.pt --mode long-gap --retention-seconds 180 \
  --device cuda:0 --output outputs/company-a/stream
```

## 长时保护的标定与验收

策略默认：连续2次观测确认出生；速度≤0.2m/s且累计1秒确认停稳；用于累计停稳的相邻可靠观测间隔≤1.5秒；
关联距离≤1.5m，候选距离差至少0.25m，否则拒绝歧义更新并抑制邻域出生；静止保留180秒，运动无观测仅外推3秒。
参数类构造器可调整，CLI暴露retention-seconds。高速、低帧率和拥挤近车必须重新标定关联门限，不能盲目放宽。
不确定性输出是0.5m+0.02m/s×缺失秒数的工程告警半径，不是统计置信区间；没有扩大关联门限来强行认邻车。

验收至少包含：先停稳后隐藏120秒、消失前仍运动、邻车先启动、恢复位置偏移、厂商ID改变、观测歧义、实际离场、
无效/过旧雷达、序列切换、超过容量、超过保留预算。指标同时看所有GT车辆召回与缺失前已观测子集恢复率。
长时保护输出保留状态不等于证明存在；存在分数低时不得直接让下游删除内部记忆。
必须报告漏检、重复、ID切换、隐藏/启动段误差、错误保留与退役原因；零输出的零ID切换没有意义。

当前不会假装处理：从未观测车辆、完全无观测的真实离场、超关联门限的恢复、视觉单独出生/可靠再识别、
多辆车同地点歧义。纯网络仍需公司数据训练验证；保护模式是可审计的研究基线，不是已经验证的生产算法。
