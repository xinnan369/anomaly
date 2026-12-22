# TASK-020 · 冻结、执行与结果

- [授权 #66](https://github.com/xinnan369/anomaly/issues/66) · [协议](../../instructions/TASK-020.md) ·
  [执行报告](../../reports/TASK-020-PAIRING-ATTRIBUTION.md)。
- [冻结输入与代码摘要](freeze.json)：父 `ec782275edfc92e64a13e619aecb1ea378333828`；
  清洁生产提交 `841dc42261089bf28c988ed520f43aaa4ce92537`。
  Windows 本机预检通过、网络与授权传输失败（[记录](windows-local-attempt.txt)），
  **未启动本机正式复算**。后按 #66 的原始安排在 Dot 云端 CPU 运行上述同一冻结提交。
- [执行日志](execution.log)、[独立审计回执](audit.json)：生产、审计、35 项测试退出均为 0。
  冻结平台无 CUDA 需求；Matplotlib 的系统字体缓存警告不影响生成或审计。
- [实际读取与封印](run-v1/inputs.json) · [环境和资源](run-v1/receipt.json) ·
  [定值与区间](run-v1/analysis.json) · [输出 SHA-256](run-v1/outputs.json)。
  120 项父提交 blob 经字节数和 SHA-256 核验；审计 26 个输出，不含索引自身。
  只复算去敏表；不打开仓外数组、权重或标签/掩膜，无本轮 E0–E3。
- 图表为 [设计分布](run-v1/figure-1-design-distributions.svg) ·
  [十类逼近误差和 AP](run-v1/figure-2-transfer-and-ap.svg) ·
  [FP/TP 分解](figure-3-fp-tp-publication.svg)（第三张仅将六个 FP 轴刻度缩写为 k，
  [原始 SVG](run-v1/figure-3-fp-tp-decomposition.svg) 与 [排版脚本](style_figure.py) 保留，数值不变）。
  [方向原子](run-v1/design-distributions.csv.gz) 是 gzip 压缩 CSV，保留全部 34,080 行。

在仓库根目录，生产运行先切固定提交，并使用全新仓外 OUT；最后一条审计命令可在归档提交运行：

    python -B -m unittest discover -s tests/attribution -p "test_pairing020*.py" -v
    python -B -m tools.attribution.pairing020 run OUT --executor Dot-cloud
    python -B -m tools.attribution.pairing020 audit results/pairing_attribution/run-v1

本轮是已见数据上的事后机制研究，保持 P；不合并、不开 TASK-021，等待独立验收。

归档首检发现冻结绘图器在 SVG path 属性的行尾留有空格；仅在此目录的原始 SVG 上用 Git 属性允许该格式，保留 run-v1 的逐字节摘要。正式稿第三张的改动只限轴刻度文字与行尾空白，不重做统计。

排版版第三幅图 SHA-256: 5e268299ce8ed7e03865da1698f0deeec7cfb22db9859b542c78c2679111b8f9。
