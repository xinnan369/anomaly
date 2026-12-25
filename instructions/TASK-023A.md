# TASK-023A · Issue #74 原指令快照

来源：[Issue #74](https://github.com/xinnan369/anomaly/issues/74)；[PR #73 同步指令](https://github.com/xinnan369/anomaly/pull/73#issuecomment-8062618719)。

## TASK-023A · 已授权执行，独立事后研究

关联 #71、#73。依据负责人决定，在 #73 原分支 `research/task-023-backbones-baselines` 从 `d2227f3ebcc266bcbfd7f2fe990d2aeb84591877` 继续交付，独立编号、协议、入口、尝试记录和结果目录。目标是用**同一批封存 ViT-S 预测**，回答历史评价口径下的跨骨干一致性，以及掩膜缩放对方法相对效果的影响。仅此一项补充评分，条件满足后连续执行到交付，无需逐阶段再问。

原 TASK-023 维持 [PARTIAL / BLOCKED_MASK_SEMANTICS_MISMATCH](https://github.com/xinnan369/anomaly/blob/d2227f3ebcc266bcbfd7f2fe990d2aeb84591877/results/backbones_baselines/io-recovery-v1/native-gray-v2/latest-terminal-status.json)，labelprep 已用 1/1、原 score 0/1 且不重开。接受原停止记录及十类预测封存。此次只授权独立事后评价，保留 P，不追认原预登记通过。不得重跑原入口、训练、拟合、推理、读取原 RGB、改阈值、选方向、重启 ViT-B/E3 或追加基线。共享资源可用，不要求独占 GPU，不做速度结论。

### 1. 先冻结方案并核验输入

- 先读 AGENTS.md、#71、#73 最新终态。在真实补充评分前提交本指令快照、配置、代码、测试、输入锚点和统计方案，固定提交及 SHA-256。新建独立私有工作区，原状态和全部失败证据只读。纯合成回归应覆盖灰度、共享掩膜、错序、空掩膜、边界、连通域、同分 AP 和配对重抽。由独立复核方检查两套流程仅真值口径有别、权限隔离及评分器等价性。
- 沿用 [十类双来源审计](https://github.com/xinnan369/anomaly/blob/d2227f3ebcc266bcbfd7f2fe990d2aeb84591877/results/backbones_baselines/io-recovery-v1/ten-class-audit.json)，复验 699 件（200 正常、499 异常，Holder 69，其余各 70）、8,388 视角、六法 A/B/P/C20/R20/B40 的 60 个数组、10,101,038,592 字节及类封印、诊断和正常冻结。排除旧 Holder 残片，沿用已核验的只读完整索引。无新增模型调用。
- 原 labels.json 未生成。授权独立保管侧在本任务专用空间从已核实的 seen-only 官方元数据、原密钥及 5,080 个灰度原件生成一次双口径评价包。必须重新证明 120 个类/视角顺序绑定、原始身份与匿名 HMAC 逐行对应、真实物件标签、十灯同视角共享关系和显式 NoMask。不能由掩膜非空推断标签。禁止跨件/视角混用。评分端只见脱敏包、只读预测及必要冻结材料，不见原密钥和原身份。独立保管、核验、评分留存可归属回执。

### 2. 固定两套真值，禁止事后择优

两者均由同一原始 L8 灰度 PNG，非零转前景，逐灯从 1024² 到 224²，再按视角布尔 OR。记录 Pillow 版本和实际代码摘要。

| 口径 | 固定处理 | 必须匹配的正像素 / 八连通域 / tiny |
|---|---|---|
| H 历史对照 | [历史 pixels](https://github.com/xinnan369/anomaly/blob/d2227f3ebcc266bcbfd7f2fe990d2aeb84591877/tools/attribution/generalization_masks.py) 二值化为 0/255，Pillow BILINEAR 后只保留等于 255 | 88,383 / 5,681 / 5,645 |
| N 最近邻敏感性 | [灰度兼容实现](https://github.com/xinnan369/anomaly/blob/d2227f3ebcc266bcbfd7f2fe990d2aeb84591877/tools/task023_native_gray_v2/labelprep_shared_native_gray_v2.py) 二值化后 Pillow NEAREST，非零为前景 | 282,328 / 10,174 / 10,048 |

- H 逐类核对[历史像素摘要](https://github.com/xinnan369/anomaly/blob/d2227f3ebcc266bcbfd7f2fe990d2aeb84591877/results/backbones_baselines/io-recovery-v1/native-sharing-v1/historical_mask_pins.json)。N 优先复用已锁定的逐类数组，逐类核对[独立输出审计](https://github.com/xinnan369/anomaly/blob/d2227f3ebcc266bcbfd7f2fe990d2aeb84591877/results/backbones_baselines/io-recovery-v1/native-gray-v2/independent-output-audit.json)和逐视角摘要链。两者均按相同身份顺序的 bool C-order 原始像素比对，不以总数替代 SHA。独立核实原件至输出映射。记录逐类前景交并、差异像素、空视角变化及 tiny（面积 <196）变化，不删样。
- 共同身份、权限或预测绑定失败，全部停止。单套真值无法复现时封存差异，仅可报告另一套完整通过十类核验的独立结果，双口径比较标 NA。不得改插值、像素阈值、历史摘要或反复试版本凑数。

### 3. 一次配对评分及判读

- 两套材料先完成核验并锁定可用范围，再启动一次独立评分，每套每法只评一次。复用 #71 冻结指标和原正常校准阈值。按类合并所有像素，同分一组，非插值 Pixel AP，十类等权。同步报告 AUPRO@0.30/0.05、tiny、固定阈值召回、正常及异常背景 FPR、50/75/90% 召回时 7/14px 邻近 FPR。端点缺失按原规则留 NA，不为单项补跑。核对 P 与 A 逐件报警面积一致。
- seed 420232，10,000 次类内按正常/异常分层的整件配对 bootstrap，沿用原子流、线性分位，同一物件的全部视角、方法、H/N 共用同一重抽行。报告逐类、宏差、正向类数、留一类，以及普通 95% 和各两项对照族 Bonferroni 双侧 97.5% 区间。H 为历史对照，N 为敏感性，均标事后。沿用 C20−B 点差 ≥+0.20 pp、校正下界 >0、至少 7/10 类正向，以及 C20−B40 校正下界 >−0.20 pp 的工程尺度，逐项报告。C20−R20、C20−P、P−A 作描述性对照。
- 核心敏感性分析直接逐抽计算两项差中差 `(C20−B)N − (C20−B)H`、`(C20−B40)N − (C20−B40)H`，单列一族，报告相同两档区间。解释方向、量级、排名及门槛变化。区间跨零不能证明等价。ViT-B 仅引用已有 H 档案小表，核对样本及口径后与 ViT-S/H 并列。无同身份同重抽证据时不计算跨骨干交互区间，禁止区间端点相减或将 ViT-S/N 与 ViT-B/H 直接归因于骨干。

### 4. 验收与交付

在 #73 提交 `instructions/TASK-023A.md`、`reports/TASK-023A-MASK-SENSITIVITY.md`、`results/task023a_mask_sensitivity/`、独立代码和测试。含逐类与宏表、两套掩膜差异表、主差及差中差区间图、失败/缺失表、命令、版本、摘要、尝试计数及独立复算回执。私有身份、密钥、掩膜、预测、完整抽样不上传。同步 README、报告索引、CURRENT_TASK、研究进度、研究决策和验收日志，PR 正文区分原阻塞与新事后结论。结果无论正负均交付。真实过程失败保留现场，不另开目录重试。推送原分支后等待独立验收，不合并，不启动其他任务。
