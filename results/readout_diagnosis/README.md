# TASK-010B 空间读出诊断

[冻结协议](../../instructions/TASK-010B.md) · [完整报告](../../reports/TASK-010B-READOUT-DIAGNOSIS-REPORT.md) · [研究决策](decision.json)

所有分数按 0–1 保存，差值乘 100 为百分点。空白表示无阳性、分母为空或不适用。类别等权，逐件行号从 0 开始，对应每类 ordering.json 的 objects 顺序。十类都是已见数据。

## 主比较

- [配对统计](paired.csv) 给出 H0−H1、H0−H2 的逐类、宏和去 Doll AP 差及双侧区间。A/B/C/D 列为粗化后减原图的损失增量，四项之和等于 AP 降幅。后缀表示半径像素数。
- [四组描述差](contrasts.csv) 所有列统一按比较名的左减右，**损失符号与 paired 相反**。[逐件表](objects.csv) 的 ap 仅在该物件内部池化，不能取均值替代类内 AP。
- [逐类](metrics.csv) 和 [宏平均](macro.csv) 含 H0–H5 和十灯。within 是非空视角内部 AP 的均值，angle 是按方位跨物件汇池后有效方位 AP 的均值，hit14 是首峰到掩膜不超过 14 像素的比例，ties 为峰值非唯一的视角比例。pro30 和 pro05 仅对六个读出计算。
- [匹配召回](operating.csv) 按目标召回首次到达的整组阈值取值，recall 可因并列超过 target。A 为正常件，B 为异常件空视角，C/D 为非空视角远端/邻近背景。FPR 分母各用自身背景数。

## 几何示例，仅供诊断

[逐类](ORACLE_NOT_MODEL.csv) · [宏平均](ORACLE_NOT_MODEL_macro.csv) · [按区域面积](ORACLE_NOT_MODEL_sizes.csv)

全部由 union mask 构造。面积 <196、196–784、>784 分层。area 为区域像素数，cells 为相交格数，single 为单格比例，多格比例为其补数。support、outside 和 within 分别为所在视角整图的正响应像素数、掩膜外响应质量占比及 AP，按区域重复计入。不能解释为隔离单个区域后的贡献。

## 逐灯

- [按类](native.csv) 和 [按物件](cell_objects.csv) 以相交 cell 等权。occupancy 为格内阳性占比。near/far/all 是相对同视角背景的半权排名，raw 表示原始十灯均值。n95 为严格超过各自全背景 P95 的平均灯数，raw95 为均值图超过其自身 P95 的比例，lost 为至少一灯超过而均值未超过的比例。rhoij 为灯 i 和 j 的平均秩相关，validij 为有效视角数。灯编号对应 diagnostics 最后十列的零基偏移。
- [逐灯计数分布](lamp_counts.csv) 列出各灯数对应正格数及其中均值仍超过 P95 的数量。[空掩膜视角](empty.csv) 分开记录 A/B 的峰值和整图均值分位数。逐灯使用共同掩膜。

## 审计

[冻结配置](frozen.json) · [输入绑定及阈值](assets.json) · [权重与直接复算](weights.csv) · [运行环境与资源](run.json) · [仓外文件 SHA-256](external.json) · [检查结果](verification.json)

仓外每类保存原顺序的 weights.npy，H0/H1/H2.npy 第 0 项是点估计，其余是抽样值。cells.csv 记录正格占比与排名，空格占比恒为零。ORACLE_NOT_MODEL_regions.csv 保存逐区域几何，三张对应明细含视角峰值行优先扁平位置。seal.json 绑定类别文件。原始图像、权重和大数组均不进入 Git。
