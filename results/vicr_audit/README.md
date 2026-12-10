# VICR-AD v2 可行性证据

TASK-008B 读取元数据和既有证据。物理灯态逐工况映射、严格像素配准及独立确认均有阻塞。[协议](../../instructions/TASK-008B.md) · [执行报告](../../reports/TASK-008B-FEASIBILITY-REPORT.md)

- [十工况光源状态](light-source-matrix.csv) · [相机及采集字段](camera-capture-metadata.csv) · [空间对应与旧位移证据](alignment-evidence.csv)
- [缓存头、数据顺序及历史指纹](feature-cache-inventory.csv) · [正常物件身份及历史用法](history-usage.csv)
- [资产可用性及独立性](dataset-availability.csv) · [风险与待验证控制](risk-register.csv)
- [本地证据源哈希和审计范围](inventory-receipt.json) · [交付文件 SHA-256](published-hashes.json) · [元数据单测](tests.log)

完整物件身份账本复用已验收的 [TASK-007A3 P0 账本](../generalization_audit/object-history.csv)。本轮生成的本地输出放在 E:/date/task-008b-vicr-audit，未复制原图、掩膜、模型权重或特征张量。
