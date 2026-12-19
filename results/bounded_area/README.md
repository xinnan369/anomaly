# TASK-015 结果索引

[协议](../../instructions/TASK-015.md) · [结果报告](../../reports/TASK-015-BOUNDED-AREA-REPORT.md) · [Issue #54](https://github.com/xinnan369/anomaly/issues/54)

- `freeze.json` 为父版、方法、参数和预算的绑定。各 `*-seal.json` 记录开跑 head、输出哈希与计量；`*-inputs.csv` 为分阶段父资产核对，`*-cost.csv` 为类别级计量。
- `calibration-source.csv` 含每件阈值来源、B 峰、历史报警数及份额。 `calibration-thresholds.csv` / `thresholds.json` 是完整六件的正式阈值，另存留一阈值和开发诊断，不进 test。
- `development-area.csv` 与 `test-area-<类别>.csv` 保存每件/方法报警计数、非净新增与解除、各视角计数、外沿、八连通域和覆盖总和。测试另有 TP/FP、理论缺口和空掩膜视角报警数。身份为不可读的摘要标识；不含原图或掩膜。
- `*-effects-{macro,类别}.csv` 的点值、效应和区间为小数（乘 100 得百分比或百分点）。low/high 为 95%，lower975/upper975 为双侧 97.5%。test-decision 同时保留所有诊断门槛，按协议顺序裁决。
- `test-population.csv`、`test-leave-class.csv`、`test-operating.csv`、`test-near.csv` 为总体计数、留类、诊断工作点、邻近背景结果。仓外完整重抽由 test-seal 字节数和 SHA-256 定位。

实际运行曾在阶段之间独立封印。以下记录命令，**不授权重跑**，其中 E3 已消费唯一一次机会：

```bash
# 原实验机 WSL，从专用 worktree 根执行；固定现有 Python 与离线环境
PY=/home/xinnan/.local/venvs/vicad-task-002-stage2/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -B -m unittest discover -s tests/attribution -p test_bounded_area.py
# 仅记录历史运行的阶段名，不能连续执行或对现有封印重跑：
# "$PY" -B -m tools.attribution.bounded_area <freeze|probe|fit|calibration|development|test>

# 下列只读 CPU 核验不访问原始测试数据、GPU 或仓外重抽
"$PY" -B -m tools.attribution.verify_bounded_area development
"$PY" -B -m tools.attribution.verify_bounded_area test
"$PY" -B -m tools.attribution.verify_bounded_area_archive
```
