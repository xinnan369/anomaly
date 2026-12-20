# TASK-019 · E0 评价接口 v4

[授权](https://github.com/xinnan369/anomaly/issues/62#issuecomment-7883423546) · [第三次验收](https://github.com/xinnan369/anomaly/pull/63#pullrequestreview-6429024444) · [继承限制](TASK-019-E0-AUDIT.md)

起点 1871da9d0daf3b8e5953483f26e48d0702267868，先提交冻结配置与代码。只用合成输入，禁止读取私有数据和真实尝试目录，禁止下载、安装、训练和推断。保留 P、C20、20 张预算和停止顺序。所有真实阶段 NOT_RUN，release_authorized=false。

- 先复算 v3 的 16 条直方图。固定 50 箱及两端共 52 项，含所有项的总质量为分母。逆序累计至索引 1，索引 0 仅进分母。未知形状拒绝。零分母未定义，零宽段面积为零。截断点 .30/.05，容差 1e-10。
- 原始路径保留。修订路径 CPU 使用 ADEval 1.1.0 的 iterative，float64 输入与 uint8 掩码。CUDA 使用 iterative_cuda 和 float32 输入。另在屏蔽 CUDA 的进程核验 CPU。原始官方 .30 不得替换。按两条独立几何积分和历史积分的一致性单列数值候选，不能放行官方失败。
- 16²、224² × ramp、strong × CPU、CUDA。逐件、全量累计后先检查官方值与两档独立积分。通过格用同一合成预测封印送入 evaluate_class，按同一二件样本的原样与一次分层配对重抽复核十个方法槽位。每层只有一件，权重均为 [1,1]，仅检验接口。失败记录首错并继续其他格。
- 沿用种子 420190，4 小时，余盘至少 30 GiB，RSS、CUDA allocated 各不超过 8 GiB，输出不超过 20 GiB。干净生产提交运行 phase_collect，另存 e0-interface-v4。全部修订格通过且回归、资源和审计一致才允许技术通过。任何结果均停止等待独立验收，不重跑同配置，不合并。
