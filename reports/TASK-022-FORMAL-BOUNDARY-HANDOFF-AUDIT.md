# TASK-022｜正式评价前的区域积分边界与正常工件交接审计

**结论：合成边界刻画与既有正常工件静态复核通过；正式评价仍 BLOCKED。** 原 [Issue #70](https://github.com/xinnan369/anomaly/issues/70) 与[草稿 PR #72](https://github.com/xinnan369/anomaly/pull/72) 不变。本次检查 0 个真实样本、0 个测试标签/掩膜，不启动 CUDA，不预测、不正式评分、不新增下载，不创建正式 `normal.json` 或 `normal-freeze.json`。已完成的 180/500/500 [正常预备结果](TASK-022-PREPARATORY-NORMAL-RESULTS.md) 没有重跑；唯一公开队列仍 **0/500**。

冻结科学实现 `7bb7b45beeed80689a6a74751a0d9d2b4564d903`，本次源工作树 `f7585d3a03df7a3b3419c48c9f529b7f66b4941a`。原 `tools/attribution`、`tools/task022`、`tests`、评分及协议保护范围均未修改。新增审计位于结果目录，不是正式算法补丁。

## 1. ADEval：区分真实零积分、未定义及失败端点

在原 WSL CPU PyTorch 2.2.2 / ADEval 1.1.0 环境将 CUDA_VISIBLE_DEVICES 置空，仅以程序生成的 2×224² 数字梯度和二值人造掩膜调用原评分函数。 [合成运行证据](../results/eyecandies_transfer/formal-static-preflight/synthetic-regional-boundary.json) · [可复跑审计](../results/eyecandies_transfer/formal-static-preflight/synthetic_regional_boundary.py)。

| 纯合成场景 | 区域端点 | 像素 AP |
| --- | --- | --- |
| 16 正像素 + 100,336 背景；全部正像素分数低于 98.668474% 背景 | 独立 AUPRO@.30/.05 均**精确 0**；ADEval 官方 .30 返回非有限值，现有包装正确标 BLOCKED_METRIC | 0.000085051878，独立逐同分组 AP 完全相同 |
| 无正区域 | UNDEFINED；区域后端未调用 | 未定义（null） |
| 无背景 | UNDEFINED；区域后端未调用 | 1.0（AP 可定义，不意味区域 FPR 可定义） |
| 单个人造高分阳性 | AUPRO@.30=0.999966783257，@.05=0.999800699545，与独立直算一致 | 0.5 |
| 在上述有效阳性例中另注入非有限官方输出或非法直方图 | BLOCKED_METRIC；不把 NaN 改作零 | 0.5、全部 AP draws 保留，含 1 个本来就未定义的抽样 |

零面积例的实际 FPR 截断跨段是 `(0.280039068729, 0) → (0.300051825865, 0)`，PRO 两端均零。正、负质量均存在，截断处梯形公式的两个端点均 0，本应面积为 0；ADEval 内部 `_trapezoid_intep` 用的比例分母为 0，发生 0/0；冻结独立标量积分、向量积分及本次另写的截断梯形复算均为 0。故这是一种**有定义的真实零**的实现缺陷，不是缺失正区域或背景。无真实数据可由此推断其在公测出现频率。

注入非有限区指标/坏直方图时，`metrics` 保留原像素 AP，逐件重抽结果与有效区域路径一致。将这些纯合成返回构造十个虚构类别，九个区域端点可用、十个 AP 可用；原 `publishable_rows` 输出宏 AP=0.5（10/10），区域宏 AUPRO@.30/.05 均 null（9/10，要求 10）。冻结 `score.main` 在十类评分完整而任一可选区域项不 OK 时标 PARTIAL_REGIONAL_ENDPOINT；若主对照本身无结论，INCONCLUSIVE_PRIMARY 优先。不能以区域缺失否定一个仍有定义的 AP，也不能用剩余9类冒充十类区域主结果。

审计首轮比较两个包含同一未定义重抽样的 NumPy 向量时，直接 `array_equal` 将 NaN 对视为不相等而退出；保留首版审计脚本。这不是模型或正式评分错误。最终纯合成审计仅将此验证比较改为 `equal_nan=True`，仍明确记录那个未定义 draw，实际通过。另在 CUDA 隐藏的环境重跑原合成单测 **36/36** 通过。

### 仅供审查的最小修订建议（本次未实施）

如果负责人要求正式评价真实零面积区域端点，可单独审查如下最窄的数字边界处理：先验证 52-bin 正负直方图有限、非负、两种质量均正，检查官方 .30 截断确实跨分数段、该段两个 PRO 端点严格为 0、比例分母正好为 0、独立两种积分一致且 .30/.05 均严格为 0；**仅此证明充分的零面积特殊情形**应返回数学定义的 0，并保留原 ADEval 非有限回执及明确特殊状态；有效非零病例仍与官方逐项校验，其他任何非有限/坏形状/缺失质量不得借此分支置零。也可审查将 ADEval 截断梯形中 y1=y2=0 的面积直接定义为 0 的等价最小实现，但需要绑定版本及同样测试。无有效正/负质量仍 UNDEFINED，真失败仍 BLOCKED_METRIC；像素 AP 不被吞没。此为审查建议，不是已执行补丁或调整结果。

如审查选择完全保留原库，则正式端点遭知悉边界时只能依原规则明示 BLOCKED_METRIC，区域宏缺项，不得偷换估计、静默求均值或宣称区域指标完全验证。是否接受有缺项评价属正式任务的审查决策，不由本静态准备擅自批准。

## 2. 既有正常状态 → 正常正式回执，为什么不能直接改名

[现有状态只读复核](../results/eyecandies_transfer/formal-static-preflight/state-mapping-audit.json) · [可复跑核对脚本](../results/eyecandies_transfer/formal-static-preflight/verify_preparatory_state_mapping.py)。

实际只读核验 **73 项**已有封存工件 SHA、40 个四相位 FP16 银行头与形状、全部 11,000 个正常组六灯身份签名（不输出清单）、10 类真实 design/gamma/cuts、180/500/500 原分组、1,000 件 A6/P12 的报警面积逐件一致。正常数据目录只核对了类别和 train/val 角色目录名，没有枚举图像文件或读取样本。故银行及正常阈值已有完整可核验的数值材料，无需凭空重建；本审计没有打开 RGB、标签或掩膜。

正式冻结守门器实际调用结果为 **DENIED_MISSING_FORMAL_RECEIPT**。预备状态中没有正式 `normal.json`、`normal-freeze-for-commit.json`、预测或评分目录，也没有仓内正式 `normal-freeze.json`。这正是预设的安全隔离，不是待重命名的程序异常。

| 正式键/条件 | 当前证据 |
| --- | --- |
| protocol_commit | 原冻结 SHA 匹配，代码无漂移 |
| categories (design, gammas, cuts) | 10 类完整、与既有逐类正常统计精确一致 |
| artifacts, identity_fingerprints | 73 项散列、40 库、11,000 组六灯摘要已实读复核；应保留来源限制与原失败证据，需审查正式映射 |
| state_id, dataset_path_digest | 须在实际授权隔离正式状态及规范根处绑定，不能借用预备状态的报告 |
| release_digest, public_test_exposure | 八份固定第三方镜像和两份此前独立取得的官方来源副本；作者数据使用邀请已为本地正常研究记录，八包与作者原包字节等价的独立凭据未补齐；标签暴露未知 |
| max_seconds, remaining_seconds | 须为正式预测及整件重抽评分核定实际资源与时间窗口；不可复制预备研究的陈旧时间预算 |
| normal_sha256, 仓内提交冻结正常回执 | 缺失；当前不生成 |

`normal_guard` 检验固定协议、状态路径、实际 normal.json 摘要，`predict` 另检验规范数据根和相同 `release_digest`，核验全部正常工件。正式评分必须先检验十类、500 件所有对应已封存预测及摘要，再打开标签。预备研究的聚合 JSON 或其私下 SHA 不能满足这些要求。

**拟议正规复用方式（待审查，当前未生成正式文件）：** 来源和评分边界获正式独立验收后，复核既有40份银行、真实正常阈值/分组及原始失败记录，并审查一个纯正常工件适配器，把精确相同的已核验证据映射到正式字段、同版本的规范隔离根和真实资源批准；不得重新拟合/调整候选或伪造已运行正式 normal.py 的结果。获得明示可信来源记录（或负责人明确记录并审查接受的来源例外）及正式回执批准之后才可按原协议分开暂存同一固定队列的公开 RGB 供唯一预测，全部十类预测封存后才按身份暂存官方标签/掩膜供独立评分。不能在正式资产/冻结批准前先跑测试。

当前没有已连接、可核验的 Google Drive 文件元数据 API 会话，故未用匿名方式重复此前超时/拒绝请求、未登录、未接触凭据，未进行 GET 媒体传输。既有十档案不再重下。正式可信发布版本/等价摘要及研究范围说明应通过作者可信凭据或明确、书面、受审查的负责人科学例外处理。

## 3. 当前状态与复跑

纯合成审计（当前方法不访问 Kaggle/Drive、真实数据路径或任何测试样本）：

```bash
CUDA_VISIBLE_DEVICES="" python -B results/eyecandies_transfer/formal-static-preflight/synthetic_regional_boundary.py --repo "$PWD" --out "<new-synthetic-audit.json>"
```

现存正常工件静态复核（只需现有合法正常预备状态的汇总、散列及正常银行工件，不访问数据样本）：

```text
python -B results/eyecandies_transfer/formal-static-preflight/verify_preparatory_state_mapping.py --repo <checkout> --job <existing-preparatory-job> --out <new-state-audit.json>
```

本轮无正式冻结/公测授权、无真实定位性能、无 B12-C12 或 B24-C12 公测检验。已尽当前可核实的准备，待独立验收确认最小评分边界修订与可复用正常资产绑定，再严格执行唯一公开预测和评分。保留 P，原 PR 草稿、不合并。

2026-12-25 12:27负责人确认三项继续授权，见[授权](../instructions/TASK-022-FORMAL-AUTHORIZATION.md)；最小修订及42项合成测试通过，详情[预公开准备证据](../results/eyecandies_transfer/formal-run/pre-public-preparation.json)。此处静态审计历史结论保留。
