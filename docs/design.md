# 递归雷达—视觉融合实现

详细逐层结构、形状、JSONL和输出字段见 [network-and-io.md](network-and-io.md)。
新增可选长时保护策略见 [internal-network-guide.md](internal-network-guide.md)，实际验证见
[long-gap-validation.md](long-gap-validation.md)。以下为原始纯网络设计；保护模式使用额外的明确生命周期策略，
其成功不能解释为原网络已学会两分钟缺失。

实现：`src/trafficfuse/tracking`。这是首版可执行研究基线；实际实验结论见 validation-report.md。

## 数据流与接口

`FusionTracker(frame, state)` 不接收标签。frame：

| 字段 | 形状/含义 |
|---|---|
| images | B×3×H×W，RGB [0,1] |
| radar | B×M×8；x,y,vx,vy,矩形宽长,log1p点数,观测年龄；道路米制/秒 |
| radar_mask | B×M bool，padding=false；M=0 有效 |
| delta_t | B，有限非负秒 |
| homography | 可选 B×3×3，道路接地点→归一化图像坐标 |
| timestamp / sequence_id | 流式管理使用的元数据 |

雷达属性 NaN 表示缺失；编码前转为值+presence bits，除以固定 SI 尺度。厂商 ID 不进入网络。矩形不是车辆真框，点数不是置信度。CNN 两层步长卷积保留空间网格，映射为 B×L×D 并增加二维位置编码。

TrackState 保存 memory B×S×D、position/velocity B×S×2、existence/valid/age B×S。输出包含 S+K 个候选。历史查询为 memory + StateEncoder(p+v·dt,v,age,dt)，出生查询用独立可学习参考点和向量。

雷达交叉注意力使用相对位置、可用速度、时间差和字段有效性偏置；视觉使用空间位置编码，以及可用时道路投影软偏置。每路都有独立无匹配 token。投影要求正深度且归一化坐标在 [0,1] 内，非法投影降级全局读取。道路接地点不等于车辆框中心。这里的同维度 token 并不代表已完成真实空间标定。

FusionMLP 拼接 Q、两路 context 与支持特征。RelationAttention 为 N×N，使用相对道路几何；历史 valid 槽位即使无观测也参与。历史更新严格为 `(1-g)*old + g*candidate`，无后置整体变换；出生用独立初始化 MLP。位置为先验加残差，速度与存在使用独立预测头。

## 训练与流式管理

TrainingBinder 固定历史槽位→GT ID，只对未表示且有有效位置的新目标进行 Hungarian 一对一分配。标签完整时未匹配出生是负例；不完整标签未知项不负监督；显式离场即使在不完整帧也监督不存在。已离场训练槽位释放。不确定存在标签不会变成不存在。位置/速度分别有有效掩码。没有速度标签时跳过该损失，本版未实现自动派生速度，避免猜测时序或噪声模型。

损失：BCE 存在、Smooth L1 位置、0.5×可用速度；合成静止缺失帧权重 0.25，事件帧 1。没有图像框头。TBPTT 每 chunk 更新优化器并 detach 状态，后续 chunk 不清空记忆；序列开始新建绑定器。checkpoint 保存模型、优化器、已完成 epoch、历史与配置，恢复从序列边界开始；预算在中途耗尽时保留最近完整 epoch 的 checkpoint。

StreamingTracker.step(frame) 无 GT 参数，no_grad 下运行；sequence_id 改变自动 reset，同序列时间戳须递增。出生阈值 0.65、输出阈值 0.3；存在小于 0.15 累计 8 秒才退休，与雷达缺失次数无关。出生与已接受候选距离小于 1.5m 时抑制，是明确后处理；近距离不同车辆有被错误合并的风险。容量超限抛 OverflowError。

可靠观测时间采用有限道路位置、观测年龄≤0.5秒、距离<1.5m且互为最近的唯一雷达支持更新。这是保守几何证据规则，不代表真实可靠概率；不使用最高注意力权重直接更新可靠时间。视觉注意力支持目前不更新 last_support，导出 direct_radar_support=false 仅意味着无直接雷达支持，不能解释成视觉一定不可见。

## 数据适配与限制

标准 JSON manifest 声明 sequence_id、scene_id、split、coordinate_frame=road_metres、timestamp_unit=seconds、frames JSONL 路径；可选 road_to_normalized_image。每行 image 相对路径、timestamp、radar 对象列表和独立 labels。雷达字段为 position、velocity、rectangle_extent、point_count、age_seconds；缺项显式保留 NaN。必须由真实供应商适配明确完成轴、速度和矩形语义转换。

labels 为 targets 列表与 complete。target 包含 id、existence/existence_valid、position/position_valid、velocity/velocity_valid、可选 visible。未知不存在不能由对象缺席推断，除非 complete=true。`validate_splits` 可检查同场景跨 split 冲突；使用者应按完整场景/时段划分，本版不提供随机帧划分。

当前网络没有机制数学保证无限静止无漂移；短 TBPTT、出生样本稀少与训练/推理生命周期差异都会影响结果。合成图像为简单彩色块，等待秒数可配置，不能替代真实遮挡数据。长序列评估与静止、启动分段指标会揭示问题，而不会把低训练损失当作成功。

## V2X 真实帧衍生模拟

按用户后续确认，公司数据当前不存在，先用 V2X 模拟。`tracking.v2x_simulation` 从真实雷达点迹经已有外参变换到相机坐标，取 X/Z 后按 2m 网格聚合；质心、区域范围和点数都只由点迹计算，不读取标签。径向速度不转换成虚构二维速度，保留缺失。代理区域可能拆分一车或混合多车，不代表厂商目标列表质量。

真实单帧图像重复使用；隐藏时全图置黑并移除代理雷达列表，重现时更换 vendor_id，之后模拟所有目标离场。监督 ID 来自该帧标签加 simulation 前缀，零速度、时间戳、缺失长度和离场是人为设定。此实验只覆盖真实外观/点迹下的静止记忆与数据链路，不能覆盖真实减速/启动或跨帧标注一致性。纯合成场景另行覆盖运动过程。

Manifest 必须声明 `simulation=true` 才接受 `camera_xz_metres`；其他真实数据仍要求道路米制标定。模拟短/长序列来自同一帧，属于过拟合/压力测试，绝非独立泛化验证集。
