# TASK-019-ENV · 跨环境指纹、可比性与 E3 前置审计

[Issue #64](https://github.com/xinnan369/anomaly/issues/64) · [预登记协议](../instructions/TASK-019-ENV.md)

## 历史证据分级

| 已归档现象 | 证据与边界 |
|---|---|
| 初期 CPU/CUDA 官方合成输出有类型冲突、非有限斜坡；后续官方路径和稳定路径表现不同 | [PR #63 v5 回执](https://github.com/xinnan369/anomaly/blob/e83b0775b8967cce63bf4713d082701ba32279e9/results/complementary_phases/e0-stable-v5/receipt.json)记录官方各 2/4、稳定各 4/4。原官方兼容性仍 BLOCKED_IMPLEMENTATION。历史对照不能隔离设备、精度、库及路径差异，不宣称已确定环境根因。 |
| Python 3.11.11 与 Windows 3.13 存在浮点求和位差，配对和并列数未变 | [原归档报告](https://github.com/xinnan369/anomaly/blob/15b77e3a0da0b5a30eec709ed30aa4f74a0e1d07/reports/TASK-019-COMPLEMENTARY-PHASES-REPORT.md)的已知观察；没有环境冻结和预登记 bridge，不能视为所有指标数值等价。 |
| E1–E2 正常开发 PASS，E3 NOT_RUN | #64 并未改动历史回执与判定。历史环境跨组 **SEPARATE**，不是撤销历史结果。P 保留，不产生 C20 缺陷结论。 |

## 产物

- [JSON Schema](../tools/environment/environment.schema.json)、[采集/验证/分级/封装入口](../tools/environment/fingerprint.py)、[冻结策略](../tools/environment/compatibility-v1.json)、[合成评分测试](../tools/environment/score_compat.py)、[回归测试](../tests/environment/test_fingerprint.py)。
- 后续 attempt 的指纹通过标准 manifest 在创建 attempt 前写入。仅约束新流程，不修改旧 runner 或 sealed 信息。
- 本工具仅负责环境证据，预先划定可比较指标，不得据此启动 E3。

## 复现命令

从生产提交建立干净工作树。所有输出写在仓库外，示例以 CPU NumPy/Scipy 评分探针为限：

```sh
D=$(mktemp -d)
python -B -m tools.environment.fingerprint capture --root . --volume . \
  --executor Dot --kind cloud --device cpu --dtype float32 --seed 420190 \
  --determinism on --output "$D/environment.json"
python -B -m tools.environment.fingerprint validate "$D/environment.json"
python -B -m tools.environment.score_compat "$D/environment.json" "$D/compat.json"
python -B -m tools.environment.fingerprint manifest "$D/environment.json" \
  synthetic-demo synthetic --output "$D/manifest.json"
python -B -m unittest discover -s tests/environment -v
```

分级：`python -B -m tools.environment.fingerprint compare A.json B.json --receipt A-compat.json B-compat.json`。
前置核对：`python -B -m tools.environment.fingerprint pre-e3 stage-manifest-paths.json --receipt-index stage-receipt-paths.json`；
两个索引是阶段名到本地 JSON 文件路径的映射。阶段清单必须有 fit、calibration、development、e3。
退出 0 仅表示本策略内 DIRECT 或 CONDITIONAL；1 表示 SEPARATE，2 表示无效输入。
任何输出都不能授权真实阶段。
