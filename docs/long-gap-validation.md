# 长时消失补充验证（2026-10-20）

## 结论分层

代码可运行；显式停车保护通过受控合成两分钟保持/恢复；**纯网络仍未通过，真实公司效果尚未验证**。
本次没有公司标注/厂商列表，不把V2X静态帧模拟当真实连续身份验证。

## 实际环境与范围

沿用trafficfuse容器：Python3.10.21、torch2.11.0+cu130、CUDA13、RTX5090；没有重新安装torch。
`python scripts/check_internal_environment.py` 实际通过GPU backward。
单卡短训练，D64、8历史槽位、4出生查询、最多180秒、allocator上限20%；未启动全量训练。
新策略不改变网络权重结构，旧stage2.pt可加载。CNN仍非预训练。

## 新出生损失实验（不是任务成功）

将出生正例分类权重从1提高到8，其他负例权重仍为1。固定seed7，wait12，60epochs：
损失4.0322→0.5497。产物 `outputs/birth-weight-validation/model.pt`；
两分钟评估 `outputs/birth-weight-validation/eval/metrics.json`。

纯网络匹配224/281车辆帧，匹配位置均误差1.4543m，漏检57，重复263，ID切换5，恢复0/2。
这说明原来完全不出生的问题有所缓解，但重复和身份连续性仍失败；损失下降不是完成目标。
原无关系模型及V2X实验结果仍见原validation-report.md，本次没有冒称重新训练这两组。

## 显式保护模式的120秒验证

实际执行：

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2
python -m trafficfuse.tracking evaluate \
  --checkpoint outputs/recurrent-tracker-smoke/stage2.pt \
  --mode long-gap --wait 120 --device cuda:0 --output outputs/long-gap-validation
python -m trafficfuse.tracking infer \
  --checkpoint outputs/recurrent-tracker-smoke/stage2.pt \
  --mode long-gap --wait 120 --device cuda:0 --output outputs/long-gap-inference
```

144帧，1秒采样；进入、减速停稳、120秒遮挡、邻车先启动、原车重现、厂商ID变化及离场。
单次连续流式运行，中途不清空记忆，输入不含GT，GT只用于离线评分。

| 指标 | long-gap | 保持最后位置 |
|---|---:|---:|
| 匹配车辆帧/全部GT车辆帧 | 279/281 | 281/281 |
| 匹配位置均误差/m | 0.03459 | 0.03469 |
| 遮挡期位置均误差/m | 0.03490 | 0.03490 |
| ID切换 | 0 | 0 |
| 重复 | 0 | 0 |
| 漏检车辆帧 | 2 | 0 |
| 恢复/可评估恢复 | 2/2 | 2/2 |
| 错误保留/车辆秒 | 6 | 7 |

long-gap漏检来自两次观测出生确认；4.04ms/帧、峰值CUDA分配15,005,696bytes（此小图/D64配置，不代表公司分辨率）。
60–120秒缺失组120个匹配车辆帧，均误差0.03490m。详细分组在metrics.json。
结果与PNG：`outputs/long-gap-validation/`；流式144帧JSONL与退役事件：`outputs/long-gap-inference/`。
这些结果说明简单保持本身就很适合该合成条件，**不证明网络比保持基线更优**。
小误差来自合成观测噪声和真实静止假设，不能作为现实精度指标。

## 结构测试与已知边界

最终执行 `OMP_NUM_THREADS=2 python -m pytest -q`：161 passed，3.87秒。
`ruff check src/trafficfuse/tracking tests/tracking scripts/check_internal_environment.py`：通过。

新增测试覆盖120秒无观测精确记忆直通、原ID恢复、邻车启动、序列重置、保留预算退役、
歧义恢复不更新/不重复、容量显式报错、稀疏位置不误确认停稳、未来/过旧/未知年龄观测不确认出生。
既有测试覆盖空雷达、padding、排列、梯度、投影、绑定、detach及GT隔离。

保护模式依赖消失前的停稳证据及重现距离门限；没有可靠停稳证据时只能短时外推。
纯视觉恢复、遮挡期间偷偷移动/离场、同地点身份歧义没有解决；保护期间存在概率不是可靠校准概率。
固定槽位、有限pending与256条事件环形缓存避免历史无限增长；本次未重新执行长期RSS压力测试，原网络测量不能直接当作新策略测量。
训练/评估入口仍会预加载序列用于TBPTT或评分；应区分它们与逐帧infer的递归状态内存。
后续公司验收必须覆盖真实两分钟、启动误差、错误保留、密集车流、恢复门限外及视觉单独可见场景。
