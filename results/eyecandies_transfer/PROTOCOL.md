# TASK-022 · 冻结执行手册

[负责人原指令](../../instructions/TASK-022.md) · [精确配置](config.json) · [身份/权限契约](manifest-rules.json) · [逐类来源、预算与审批缺口](resources.json)。所有实验代码在 `tools/task022/`。正常拟合、预测与评分使用不同入口；不联网，不执行上游示例的私有测试命令。

## 先决条件

1. 在指定分支工作，锁定 TASK-020 验收基点。不访问兄弟任务数据或结果；不占用 TASK-021 实测设备/磁盘。Linux/WSL 离线 CUDA、PyTorch、torchvision、NumPy、SciPy、Pillow、PyYAML、与父线兼容的 ADEval CPU，以及核验过的 DINOv2 权重和上游源码。实际版本在正常探针记录；缺依赖绝不在线安装。使用独立、持久、仓外状态/账本。
2. 数据根、状态目录、仓库不得重叠。验证来源、版本、权利、尺寸、完整性及原始官方文件/提取清单。已有核验缓存优先；十类完整包/展开物所需空间不明，不接触私测成员。正常入口需要十类的来源元数据回执（结构见清单规则）。未经批准的境外或大小未知的下载不通过该入口获取。本次零传输预算。
3. 单测、独立审计、配置、清单、源代码、探针、评分及其冻结 SHA 在读取真实公开测试 RGB、标签、掩膜前提交。每个源必须保留可信权利/完整性凭据，不能仅将 JSON 字段设为 true。查明团队/供应方是否以公开测试标签调参；未知/曾暴露须明确降级。领域为 Eyecandies 合成单视角六观测，不是六个物件或六盏独立的物理灯。
4. 空间净载荷估计见资源表；正常阶段使用首个已登记类别的 18 个参考、第一件正常校准样本，对编码匹配、全部方向读出、显存/RSS、磁盘及统计后端做探针。另在同一正常图的复制和**人造掩膜**上测 256 次物件抽样以估 10,000 次成本；不当成缺陷证据或实测加速。真实正像素分数分布未知，耗时只作预估。超出可用时段/磁盘时停止。仓内不提交真实身份、单像素分数、图片或权重。

## 冻结算法

- 类别字典序；`SeedSequence(seed, spawn_key=(class_index, stream_index))` + PCG64。420220 的子流 0/1 对官方 train/val 数字 ID 升序独立置换；取唯一 18 个参考和 50 校准/50 开发。任何训练件不补选；18 件留一均只用其余 17 件。正常校准每件像素 P99 higher → 类别单件 P99 中 P95 higher；严格大于。P12 继承 A6。开发与校准实际报警面积分别报告。
- RGB 直接双线性 448；第八个 DINOv2 ViT-B/14 reg4 block 后 LayerNorm；去 CLS+4 registers；FP32 L2→FP16，读取后升 FP32 再 L2。距离 2−2q·b，截断非负，同灯同相，合法 5×5，追加 gamma×(dx²+dy²)/4。按类/相统计同灯同位置 18×17 非对角距离的 median，gamma=.05×max(median,1e−6)。O/H/V/D 分别半 patch 横/竖 0/7 px、右下反射后移、排除不完整 patch，原生 32×32、32×31、31×32、31×31。任务 019 几何逆对齐到 63²、019 的 224² 像素读出；B12/B24 保留 014 的 O 先以 FP32 六灯平均再 lift、移相 FP64 求和/插值、最后 FP32 的运算顺序。F24 另以 24 幅逆对齐图 FP64 数学平均保存。物件独立两行匹配（复制查询行，仅是一种矩阵布局，不额外编码）。P12 取 B12 像素秩、同分按 A6/索引稳定，重排 A6 单件像素值。
- 420221 子流 0/1/2 分别一次冻结 B12 灯号置换（二灯一组按 H/V/D），R12 均匀 3/3，C12 三个独立均匀方向。正常留一 W=(O−H−V+D)/4，d 为跨参考和节点的差平方均值；15 个三对匹配按和最小，其次字典序；8/20 方向逐一报告并固定首个登记抽样，不挑最佳/不平均多次推理。六种方法预算 6/12/12/12/12/24。敏感性实际每件缓存 24 个分数切片；不把缓存重读认作物理运行加速。三对均一正一负，正取 OD，负取 HV；误差比以类等权的分子均值/分母均值，不把配对期望误差、实测 MSE 和测试 AP 混同。
- 每类先封存 34 幅输出（6 主 + 8/20 方向）、24 个原生切片、O 的历史 FP32 平均、FP64 F24、身份绑定和哈希，再评分。十类入口确认所有类/所有物件输出完整后才读取任一官方标签。失败类原地留一份，不允许以另一个目录重跑。只有已完整封存且同版本断点可跳过。评分使用官方 `metadata.anomalous`；校对原像素四种掩膜并集、224 最近邻、原连通区域缩至零和异常件空掩膜；不从缩小掩膜倒推物件标签。
- 每类相同分值整组非插值 pooled Pixel AP；normal/abnormal 整件分层、所有方法与观测随件，420222 由类和官方标签分子流，10,000 次，线性分位。两主差分别以百分点报告 95% 与 97.5% 区间，C12−B12 ≥+0.20、校正下界>0 且至少 7 类正；C12−B24 校正下界>−0.20。零分母明示未定义，不以“未拒非劣”表示相等。另报 C12−R12、P12−A6、逐类/留一类、MSE/Q 比普通区间、固定风险的 TP/FP 和正常/异常背景分母；AUPRO 使用父线 CPU 50 strips，截断 .30/.05；8 连通 tiny <196，按区域报告平均覆盖。50/75/90% recall 查各类 pooled 首个达到目标的分数组（≥），报告实际召回和 7/14 px 环带(0,r]分母。全量不足时十类确认性结论缺失，另列已覆盖项。无须且禁止把测试用于调参。

## 可复跑命令

在仓库根执行。下列资源变量指向负责人已核准的仓外本地目录文件，不是下载地址：

```bash
python -B -m unittest discover -s tests/task022 -v
python -B -m tools.task022.audit --public
# 仅当所有资产/版本/权利与独占资源均已核实：
python -B -m tools.task022.normal --dataset "$DATA" --state "$STATE" --binding "$BINDING" --upstream "$UPSTREAM" --weights "$WEIGHTS" --max-seconds "$AVAILABLE_SECONDS"
# 人工核验外部正常回执后，将下列唯一去敏回执提交到本分支：
# $STATE/normal-freeze-for-commit.json -> results/eyecandies_transfer/normal-freeze.json
python -B -m tools.task022.predict --dataset "$DATA" --state "$STATE" --binding "$BINDING" --upstream "$UPSTREAM" --weights "$WEIGHTS"
python -B -m tools.task022.archive_audit --state "$STATE"
python -B -m tools.task022.score --dataset "$DATA" --state "$STATE" --binding "$BINDING"
python -B -m tools.task022.figures --summary "$STATE/score/summary.json" --out "$OUTSIDE_FIGURES"
```

目前无真实冻结回执，以上真实入口不应启动。重新具备资产时，沿原 PR 提交正常回执；不可自行重跑历史测试或以新的协议替换本冻结。归档所有失败；保留 P；提交后待负责人独立验收，不自合并。
