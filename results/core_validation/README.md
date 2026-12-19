# VICAD-Syn 核心算法验证材料

[补充报告](../../reports/TASK-018-CORE-VALIDATION.md) · [原 PR #61](https://github.com/xinnan369/anomaly/pull/61) · [输入版本](https://github.com/xinnan369/anomaly/commit/4b1bd3934df687d4b572c901d9ca4737b1d7765a) · [验证日志](checks.txt)

本目录只含离线复算结果。保留 P。TASK-018 恢复尝试的停止状态、封印、证据及冻结配置不变。X 未进入 E3。十类历史分析均为已见数据。

## 如何复核

在仓库根目录运行。只需现有 Python 3.11 以上及 NumPy 即可核对 10 份回执。默认只读。离线环境没有相应依赖时请勿自动安装。

```bash
python -B -m tools.attribution.verify_core
```

[复核程序](../../tools/attribution/verify_core.py)对比 9 张 CSV 和 [inputs.json](inputs.json)。其中 283 个文件来自 7 个阶段的封印、输出和开发退出记录，另有 8 个早期输入，合计 291 个 LF 规范化 SHA-256。可选参数 `--emit` 只接受尚不存在的输出目录，生成独立副本。摘要用于检测变化。固定版本可用 Git 对象交叉核对，不能凭摘要推断实验曾经访问过哪些仓外文件。

### 本次执行

WSL2 Ubuntu 22.04 的既有 Python 3.11.11、NumPy 1.26.4、PyTorch 2.2.2+cu121、SciPy 1.13.0、scikit-learn 1.5.2。下列命令中 `python` 指该环境的解释器。测试仅使用 CPU，合成输入种子 420180，既有单测使用各自的固定设置。未运行 CUDA 专用测试或任何训练阶段。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
python -B -m tools.attribution.verify_core
PYTHONPATH=.:tests/attribution python -B -m unittest -v \
  test_verify_core test_resolution test_miispr test_fixed_area \
  test_bounded_area test_paired_local test_connected_reconstruction \
  test_context_matching.Checks.test_oracle test_context_matching.Checks.test_properties \
  test_context_matching.Checks.test_binding test_context_matching.Checks.test_mapping
python -B results/context_matching/audit.py
python -B -m tools.attribution.audit018
```

[新增测试](../../tests/attribution/test_verify_core.py) 10 项，合计 63 项通过。后两条命令分别验证首次阻塞与恢复版停止记录。预期输出含 `BLOCKED_BASELINE_REGRESSION` 和 `STOP_DEV_FRAGMENTATION`，本轮两个审核进程均正常退出。

Windows Python 3.13.2、NumPy 2.3.5 对比同一批回执，结果一致。[制图程序](../../tools/attribution/plot_core.py)用本机 Pillow 12.2.0 和已安装的微软雅黑字体，运行时需选择新的 PNG 路径。可用 `--font` 和 `--bold` 指定已有中文字体。字体差异可能影响图中文字排布。

```powershell
py -3.13 -B -m tools.attribution.verify_core
py -3.13 -B -m tools.attribution.plot_core --output results/core_validation/paired-effects.png
```

## 回执与单位

|文件|核验内容|
|---|---|
|[synergy.csv](synergy.csv)|TASK-005 种子 42 的 100 行消融和同覆盖本机基线。另核对 80 项 O/I-AUROC 点差、配对范围及区间元数据，没有重建早期重抽分布。|
|[ap-percent.csv](ap-percent.csv)|各类别像素池化 AP 和十类等权均值，单位为百分比。R17 指 TASK-017 的 R。|
|[ap-effects.csv](ap-effects.csv)|类内配对后平均，正负方向、逐次去掉一类后的范围及原表已有的区间。空白表示本表未引入该区间。去掉一类后的范围不代表置信区间。|
|[objects.csv](objects.csv)|按类汇总物件、视角、正像素、区域、报警面积 K、真阳性 TP 和独立门控。新增和丢失均为 P 相对 A。|
|[paired-objects.csv](paired-objects.csv)|每个对照、每个类别的逐件 AP 方向与固定工作点 TP 方向交叉表。空掩膜无 AP，差的绝对值在原比例 1e−12 以内记为持平。|
|[operating-effects.csv](operating-effects.csv)|工作点召回、正常像素报警率、PRO 与极小区域覆盖率的百分点差。基于逐件计数重新计算 10,000 次配对区间，种子 420123。|
|[loss-accounting.csv](loss-accounting.csv)|按 7、14、28 像素半径分解背景在全排序中的 AP 损失。各项为右方法损失减左方法损失，合计等于左方法 AP 减右方法 AP。|
|[development-domains.csv](development-domains.csv)|59 个正常开发物件上 X 对 P 的连通域增减，按视角是否同时报警拆分。|
|[development-controls.csv](development-controls.csv)|X 与 P、同批 Pn、L、Z、U、H 的域数变化。此处 U 指 TASK-018 的对照，与 TASK-014 的插值对照 U 分属两个协议。|

[逐类图](paired-effects.png)来自上述 AP、物件计数与工作点差表。核心核验不依赖绘图库。各项旧材料的适用范围见 [TASK-005](../../instructions/TASK-005.md)、[TASK-014](../../instructions/TASK-014.md) 和 [TASK-018 恢复协议](../../instructions/TASK-018-RECOVERY.md)。未取用私有数组，不能从这些小表独立重建像素排序或检验冻结编码器对原图的数值输出。
