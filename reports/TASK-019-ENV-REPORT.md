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
  --executor Dot --kind cloud --device cpu --dtype float64 --seed 420190 \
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

## 实跑记录 · 仅合成

- 默认使用 Dot 云端，未切换执行环境。基线 `15b77e3a0da0b5a30eec709ed30aa4f74a0e1d07`；
  预登记 `dfa21fa468cbf1cadacd8eb51e4d8bf2a58f5730`；干净生产提交
  `ce3ae1c39bf2b80eddc68f8202eae1c8ec6d5eb7`。归档提交和草稿链接见 PR。
- Linux 6.18.64 / x86_64，9 逻辑 CPU，系统 RAM 9.73 GiB，所选卷余量 18.50 GiB。
  Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0；此 Python 环境未安装 torch 或 ADEval。
  NVIDIA inventory UNKNOWN，未请求或运行 CUDA，显存峰值 NA。没有输入真实资产、安装/下载
  依赖或数据；只获取授权 Git 仓库源码。测试约 0.77 秒、峰值 RSS 48.3 MiB；
  两次评分各约 0.55 秒、峰值约 47.4 MiB。RSS 为进程实测，非任务内存上限。
- 初版单测错误地预期两个 dtype 都通过（21 通过，1 失败）。保留 [初始日志](../results/environment/t019-env/initial-tests.log)；
  只修正单测预期并让审计拒绝已提供的失败回执，未放宽阈值或改变固定输入。最终
  [23/23 测试通过](../results/environment/t019-env/tests.log)，包含外部 Draft 2020-12 校验。
- FP64 收据退出 0；FP32 收据退出 1，两档绝对误差约 3.52e-9 / 2.79e-9，超过 1e-10。
  两项 AP、前缀和非有限拒绝满足阈值。FP64 同指纹对照 DIRECT；同云端 FP32/FP64 比较
  **SEPARATE**。这是合成 CPU 归约结果，不能归因于历史 CPU/CUDA 或官方 ADEval。
- 两份 **模拟** Dot/CPU 与 Codex/CUDA 指纹通过 schema 校验。模拟前置审计只有带
  绑定证据才是 CONDITIONAL；缺证据时 SEPARATE。拟用 E3 也是模拟记录，始终不放行。
- [证据目录](../results/environment/t019-env/) · [文件 SHA-256 索引](../results/environment/t019-env/sha256.txt)。
  仓库根目录执行 `PYTHONPATH=. python -B results/environment/t019-env/verify.py`
  复核逐文件摘要、生产配置绑定和各等级；不读取任何历史输入。
