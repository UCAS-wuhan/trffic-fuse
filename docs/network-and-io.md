# 实现、网络结构与输入输出详解

## 文件导航

| 文件 | 职责 |
|---|---|
| model.py | TrackState、投影、注意力、完整神经网络 |
| runtime.py | GT绑定、损失、纯网络生命周期 |
| long_gap.py | 可选停车长时保护、观测关联、确认出生、不确定性与退役事件 |
| data.py | 标准manifest/JSONL、图像读取与数值缺失处理 |
| synthetic.py | 有运动/停车/邻车启动的确定性合成场景 |
| v2x_simulation.py | 独立点迹聚合与真实单帧衍生静态模拟 |
| pipeline.py | TBPTT、checkpoint、评估、基线、道路图 |
| __main__.py | train/infer/evaluate入口 |

## 网络结构

```mermaid
flowchart LR
 I[RGB图像] --> CNN[两层空间CNN + 2D位置编码]
 R[目标列表 + 字段presence] --> MLP[共享雷达MLP]
 S[上帧memory/位置/速度/年龄] --> Q[状态先验 + 历史查询]
 B[出生查询 + 可学习参考点] --> Q
 Q --> V[视觉交叉注意力 + 无匹配项]
 Q --> A[雷达交叉注意力 + 无匹配项]
 CNN --> V
 MLP --> A
 V --> F[目标级FusionMLP]
 A --> F
 Q --> F
 F --> REL[相对几何RelationAttention]
 REL --> G[历史门控 / 独立出生初始化]
 S --> G
 REL --> HEAD[位置残差/速度/存在头]
 G --> HEAD
 HEAD --> OUT[候选状态]
 OUT --> LIFE[network 或 long-gap 生命周期]
 LIFE --> S
```

默认D=256、模型类S=32持久槽位/K=8出生查询；训练CLI的容量默认S=8/K=4，必须显式设置与场景规模一致。
`N=S+K`，不同雷达数量M按batch补齐。当前注意力是**单头缩放点积**，不是多头Transformer。
所有MLP均Linear→GELU→Linear，未使用BatchNorm，因此不在批样本间共享统计。

| 模块 | 具体结构/形状 |
|---|---|
| 图像骨干 | Conv2d(3,D/2,k5,s4,p2)→GELU→Conv2d(D/2,D,k3,s2,p1)→GELU |
| 空间特征 | B×D×ceil(H/8)×ceil(W/8)，展开为B×L×D |
| 位置编码 | 网格中心归一化(x,y)→MLP(2,D,D)，与每个空间token相加 |
| 雷达编码 | 8归一化数值+8 presence bits→MLP(16,D,D) |
| 状态编码 | p_prior/40、v/10、age/120、dt组成6维→MLP(6,D,D) |
| 历史查询 | memory+状态编码；出生查询K×D参数、K×2参考点参数 |
| 雷达偏置 | Δp/40、可用Δv/10、目标年龄、位置/速度可用位，共7维→MLP(7,D/2,1) |
| 视觉偏置 | 有效投影的Δu、Δv及有效位3维→MLP(3,D/2,1)，另加−4×投影距离平方 |
| 注意力 | QWq(KWk)^T/√D + 几何偏置，padding置−∞，附加一个永不屏蔽的可学习null token |
| 融合 | concat(Q,Cv,Cr,3维支持特征)→MLP(3D+3,D,D) |
| 关系 | Δp/40、Δv/10共4维偏置；N×N相互读取，另有null项；只屏蔽无效历史槽位 |
| 历史记忆 | candidate=MLP(2D,D,D)，g=sigmoid(MLP(2D+3,D,D))；(1−g)old+g·candidate |
| 出生记忆 | MLP(D,D,D)，不按下标借用历史memory |
| 三个状态头 | concat(Z,memory_next)→MLP(2D,D,2/2/1)，分别位置残差/速度/存在logit |

position=p_prior+residual；velocity直接预测；存在概率sigmoid(logit)。仅最终生命周期产生track_id，网络不编码ID数值。
CNN随机初始化，没有联网下载或预训练保证；全部模块支持联合梯度。可通过将image_encoder参数requires_grad设false冻结，
但不应把冻结随机CNN称作预训练方案。

## 张量输入

所有浮点tensor应为float32且与模型同device；mask为bool。

| frame字段 | 形状 | 单位、语义 |
|---|---|---|
| images | B×3×H×W | RGB [0,1]；模型不自动resize/标准化到ImageNet |
| radar | B×M×8 | [x,y,vx,vy,region_width,region_length,log1p(point_count),age_seconds] |
| radar_mask | B×M | true表示实际目标行；false表示padding |
| delta_t | B | 距上一模型时刻秒，首帧可0 |
| homography | 可选B×3×3 | 道路平面→归一化图像坐标，缺失时全局视觉读取 |
| timestamp | 流式单样本标量 | 秒，严格递增；不能混用毫秒、纳秒 |
| sequence_id | 流式字符串 | 改变即重置，ID仅在该序列内唯一 |

8列雷达数值归一化尺度依次[20,40,10,10,4,8,5,2]，这是普通固定尺度，不是从GT拟合的统计。
缺失属性tensor使用NaN；编码时生成presence，缺失值安全填0且presence=0，所以不与测量零混淆。
padding中的NaN被屏蔽。M=0仍通过null项完成softmax，不强迫匹配邻车。
任意厂家ID仅可存于额外元数据，网络/长时保护均不以其判断真实身份。

二维位置必须与GT共坐标，区域宽长是点迹支持范围而非车辆框。速度缺失时不要填0；径向速度需保留缺失二维分量。
homography把[x,y,1]投影成[u·depth,v·depth,depth]，u/v在[0,1]。正深度、有限矩阵、坐标界内才使用空间偏置。
如果标定得到的是像素Hpx，输入H=diag(1/W,1/H,1)·Hpx；图像裁剪、resize、畸变矫正必须一致。
道路接地点与车辆图像框中心不是同一位置，不能拿框中心代替道路标定对应点。

## 递归状态与网络输出

TrackState：memory B×S×D、position/velocity B×S×2、existence/age B×S float、valid B×S bool。
age为槽位年龄秒；detach只截断图，不重置语义。生命周期的ID、上次可靠支持时间和保留预算由管理器保存，
不进入数字ID嵌入。网络forward本身不会分配ID或把birth自动写入空槽位。

ModelOutput字典：memory B×N×D；position/velocity B×N×2；logits B×N；support B×N×3；
valid B×N bool；gate B×S×D。前S行严格对应历史槽位，后K行是独立出生。
support三项为雷达非null注意力质量、视觉非null注意力质量、投影有效位；不是校准观测可靠率。
没有观测也能产生高注意力，故long-gap不拿注意力最大值确认停稳或可靠支持。

## 标准序列文件

一个目录一个manifest，例如 `sequence.json`：

```json
{
  "sequence_id": "junction-a-20261020-0900",
  "scene_id": "junction-a-day1",
  "split": "train",
  "coordinate_frame": "road_metres",
  "timestamp_unit": "seconds",
  "frames": "frames.jsonl"
}
```

可选 `road_to_normalized_image` 为3×3数组。没有可靠标定就省略。
frames.jsonl每行示例（这里展示一行格式，图片路径相对manifest目录）：

```json
{"timestamp": 0.0, "image": "images/000001.jpg", "radar": [{"position": [2.1, 18.4], "velocity": [0.0, 0.1], "rectangle_extent": [1.8, 3.5], "point_count": 12, "age_seconds": 0.04}], "labels": {"complete": true, "targets": [{"id": "vehicle-17", "existence": true, "existence_valid": true, "position": [2.0, 18.5], "position_valid": true, "velocity": [0.0, 0.0], "velocity_valid": true, "visible": true}]}}
```

无雷达写 `"radar": []`。没有速度字段就省略velocity；point_count传原始点数，不自行log两次。
推理不需要labels，reader默认返回未知空标注，模型和tracker只接收frame，不接收GT。
`complete=true` 表示当前ROI/类别的穷尽标注；否则未出现ID不能自动当离场。
明确离场用同一ID `existence=false, existence_valid=true`；未知存在用existence_valid=false；
不可见仍在场要保留existence=true和可用position，visible=false仅用于离线分组。
缺少位置监督填position_valid=false；没有可靠速度监督填velocity_valid=false。本版不自动用未来位置派生速度。
真实标签ID必须跨停车/完全遮挡连续，否则无法验证身份恢复。
仅V2X模拟允许 `simulation=true, coordinate_frame=camera_xz_metres`，该坐标不能冒充道路标定。

## 训练数据流

训练binder只将尚未绑定的新GT ID分配给出生查询，一对一Hungarian代价为位置距离；后续保留槽位对应，
不按每帧位置重排历史身份。模型状态始终采用预测位置/记忆，不每帧回填GT位置。
不完整/不确定标签使用掩码；新目标位置未知时不把无法分配的出生查询强作负例。
损失为存在BCE+位置SmoothL1+0.5×可用速度SmoothL1，出生正样本默认权重8，可用CLI修改。
静止隐藏段总loss权重0.25、事件帧1（依赖labels.phase；公司数据应明确填写phase或自行配置采样）。
每chunk累计loss/backward/梯度裁剪5/AdamW.step，再detach递归状态；默认chunk8。
checkpoint保存模型配置、参数、优化器、epoch、历史、数据来源与出生权重；重启从完整序列边界，不复用不相关活跃状态。

## 两种生命周期的区别

network：存在分数控制出生和退出，出生≥0.65，输出≥0.3，存在<0.15持续8秒退出；1.5m保守出生去重。
这是待训练基线，当前不保证长时缺失成功。

long-gap：以时间同步且年龄≤0.5秒的有限雷达位置作观测证据；一对一几何关联优先延续旧ID。
确认出生2帧，避免单次列表抖动直接产生永久ID；出生memory由该目标雷达编码经过独立birth_memory初始化。
可靠匹配时更新神经memory，并用观测位置/可用速度更新显式状态；没有二维速度时仅用过去两次匹配位置和时间估计。
确认停稳后无匹配期间**原样保留memory、位置、速度、存在值**，只有年龄/缺失时长/不确定性增长。
因此邻车运动或黑图像产生的网络残差不会移动被保护的车；它也不会利用视觉独自判断被保护车辆离场。
这是对原纯网络方案的明确工程补充，不是隐藏的GT辅助，也不宣称纯端到端。

protected输出每个有效槽位，即使存在分数低；existence不用于立即删记忆。
180秒预算到期释放槽位并记录未确认离场事件；运动目标只短暂外推3秒，不能把运动消失自动当停车。
歧义匹配拒绝更新，邻域不另生新ID；此时可能漏更新，需在公司密集队列数据中检查。
不通过厂商ID、点数或注意力权重作弊确认身份。容量不足抛异常，调用方应报警/扩容量或重置，不吞异常继续。

## 流式导出格式

每帧一行：timestamp、sequence_id、tracks列表；零目标帧也写空列表。
每track必有track_id、position[2]、velocity[2]、existence、direct_radar_support、last_support。
long-gap额外字段：

| 字段 | 含义 |
|---|---|
| status | observed / parked_unobserved / coasting |
| position_uncertainty_m | 工程不确定性半径；不是协方差/置信区间 |
| policy | long_gap_v1，明确声明混合策略 |
| existence_calibrated | false；存在值不应直接用于风险概率计算 |

track_id在sequence_id内唯一，序列切换会重新从1开始；业务唯一键用(sequence_id,track_id)。
retention-events.json保留最多最近256条退役事件，reason=retention_budget_exhausted、confirmed_exit=false。
事件deque有界；如需完整审计应在在线服务每帧消费/落库，不把全部历史留在模型状态中。
输出无GT字段；评估中使用GT的Hungarian匹配不参与流式推理。

## 验收解释

评估使用3m距离门限匹配，误差只统计匹配样本，因此必须同时看missed_objects。
恢复率分母只含缺失前成功匹配的GT；V2X没有真实连续ID时只能报告模拟指标。
同一张真实图像重复120秒不等于真实120秒交通视频。
内网实际使用步骤、离线依赖与验收场景见 `internal-network-guide.md`；实验结果见 `long-gap-validation.md`。
