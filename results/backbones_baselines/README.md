# TASK-023 可复核交付

**状态：历史 B 档案 PASS；ViT-S 正式 probe/fit/cal/dev/seen 全部 NOT_RUN。** 没有独立数据集证据，没有新真实评价尝试、没有下载实验资产、没有结果表明实测加速。

- [Issue 快照](../../instructions/TASK-023.md) · [协议与预算](protocol.json) · [来源与可比性](sources.md) · [冻结资产清单](asset-plan.json) · [最新官方 HEAD 与签批状态](asset-metadata-update.json)
- [结论报告](../../reports/TASK-023-BACKBONES-BASELINES.md) · [源/输出 SHA](archive/manifest.json) · [历史独立核查](archive/checks.json)
- [类×方法覆盖](archive/coverage.csv) · [同覆盖交集](archive/common_support.csv) · [历史效应与区间](archive/ap_effect_macro.csv) · [删一类](archive/ap_leave_one.csv) · [误报](archive/risk_macro.csv) · [7/14 px 风险](archive/near_class.csv)
- [运行及隔离说明](runbook.md)。所有文件位置均相对仓库；离线私有角色/原图/掩膜、机密清单与完整预测留在仓外。

## TASK-023 正常冻结补记（2026-12-23）

[版本化锚点](normal-freeze.json)、[四阶段及 480 个库核验](normal-gate-audit.json)、[逐类风险](normal-development-class.csv)、[仅用正常数据估算的容量](seen-capacity-forecast-normal-only.json)。原 `stage-status.json` 保留为最初交付快照；以本补记更新 S 的正常状态。已见预测、标签和评分均未开启。

冻结前的独立复核只读，需经授权的本地四阶段正常封印；绝不把私有角色清单、身份或原图上传。示例：

```bash
python -B results/backbones_baselines/audit-normal-freeze.py --repo . --job "$JOB" --job-sha256 "$JOB_SHA" --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA"
```

## TASK-023 已见隔离阻塞补记（2026-12-23）

[最新机器可读状态](post-freeze-status.json) · [保管方公开的原样回执](seen-rgb-isolation-and-capacity.json) · [两项基线的固定源码和独立验收清单](baseline-remediation.md)。S 已完成正常链；已见角色容量通过但隔离阻塞，0 次真实已见预测或评分。旧阶段文件保留。

## TASK-023 终态索引（2026-12-25）

**PARTIAL / BLOCKED_LABEL_AUTHORITY_NATIVE_NONBINARY。** 之前 `stage-status.json` 和 `post-freeze-status.json` 保留为对应阶段快照，以下是执行终态：
- [当前终态机器可读状态](terminal-stage-status.json)、[新方法×类别预测/评分覆盖](io-recovery-v1/terminal-method-class-coverage.csv)、[两主对照及其他对照状态](io-recovery-v1/terminal-contrast-status.csv)。
- [旧失败及唯一恢复](io-recovery-v1/README.md)、[十类预测保管审计](io-recovery-v1/ten-class-audit.json)、[实际评分角色完整只读核验](io-recovery-v1/native-sharing-v1/real-dual-projection-audit.json)。
- [外部原生共享兼容与65原回归](io-recovery-v1/native-sharing-v1/README.md)、[独立源元数据及真实首件格式停止](io-recovery-v1/native-label-authority-v1/README.md)、[源独立停止回执](io-recovery-v1/native-label-authority-v1/independent-source-stop.json)、[AUPRO固定摘要缺项](io-recovery-v1/native-sharing-v1/aupro-capability-static.json)。
- 复核：在既有固定公共小表仓可离线运行原历史回归，合成兼容测试见外置代码及命令；真实一次性操作器和来源准备不得为复核重启。保留所有私有证据，不上传标签/身份/模型/预测。原 [共同口径历史档案](archive/common_support.csv) 原样保留，正式标签准备及评分均未发生，保留 P。


## TASK-023 最新终态（2026-12-25）

**BLOCKED_MASK_SEMANTICS_MISMATCH**。原 `terminal-stage-status.json` 保持上一次二值来源阻塞的历史快照；当前以[最新机器可读状态](io-recovery-v1/native-gray-v2/latest-terminal-status.json)为准。灰度原字节角色、最小派生和独立权限验证均通过；唯一正式 labelprep 1/1 停止在历史总体量门，十类掩膜只读留存，独立见证结果见最新状态。原冻结 B 及两基线历史表不变；S 评分0/1、0/60 类×方法有新指标，所有跨骨干/新增基线 NA。需保存全部私有数据和失败记录，禁止重启正式入口。原 [正式开始/claim](io-recovery-v1/native-gray-v2/labelprep-started.json)、[正式终态](io-recovery-v1/native-gray-v2/labelprep-terminal.json)、[正式proof](io-recovery-v1/native-gray-v2/labelprep-proof.json)。
