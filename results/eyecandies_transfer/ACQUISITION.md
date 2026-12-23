# TASK-022 · 获取前核验与签名交接

**状态：不可执行。** [十包草案](download-plan.draft.json)将十个已知文件及其原始字节上限放在 `prospective_files`，有效 `files=[]`、有效预算 0 B，**不要签署或执行草案**。未测结果仍是 0/500；没有重新运行实验。已获负责人对任务和官方来源的实质同意，不重复索取同一同意，亦不替负责人产生签名或证明。

## 所查权利、版本、散列与稳定来源

| 可核实证据 | 能说明什么 | 不能说明什么 |
| --- | --- | --- |
| [作者项目](https://eyecan-ai.github.io/eyecandies/)及[公开论文](https://openaccess.thecvf.com/content/ACCV2022/papers/Bonfiglioli_The_Eyecandies_Dataset_for_Unsupervised_Multimodal_Anomaly_Detection_and_Localization_ACCV_2022_paper.pdf) | 作者提供数据作研究并请引用论文，官方提供十个类别 | 未找到数据 TAR 的独立许可证、散列或不可变版本 |
| [Springer 元数据](https://link.springer.com/chapter/10.1007/978-3-031-26348-4_27)及[arXiv 记录](https://arxiv.org/abs/2210.04570) | 对应作者与论文 DOI 可核实 | 章版权/论文版本不是数据授权/修订。上述页面未列能够核验这批 TAR 的补充文件，不据此声称任何未公开补充材料不存在 |
| [软件许可以及项目声明](https://github.com/eyecan-ai/eyecandies/blob/adacefe264cb538c08ccb714dacf33f293e0ad93/LICENSE)、[包配置](https://github.com/eyecan-ai/eyecandies/blob/adacefe264cb538c08ccb714dacf33f293e0ad93/pyproject.toml)、[docs/LICENSE](https://github.com/eyecan-ai/eyecandies/blob/adacefe264cb538c08ccb714dacf33f293e0ad93/docs/LICENSE) | 根许可写的是 GPLv3-or-later 的程序；站点源码目录另有 GPLv2 文本 | 均未明确把独立 Drive 数据包纳入授权；不可把示例代码或站点主题许可用作数据许可 |
| [两个公开软件 Release](https://github.com/eyecan-ai/eyecandies/releases)、[作者下载实现](https://github.com/eyecan-ai/eyecandies/blob/adacefe264cb538c08ccb714dacf33f293e0ad93/eyecandies/commands/download.py) | v1.0.2/v1.0.3 均无附属数据归档；v1.0.3 更新示例代码。代码给出十个 Drive ID | 没有发布可用于十个 TAR 的 SHA-256 清单；代码包版号不是数据版号 |
| [下载问题的作者回复](https://github.com/eyecan-ai/eyecandies/issues/1#issuecomment-1355098136) | 联合第一作者明确官方手动入口每类一个 Drive TAR | 有关公开 issue/讨论的核查没有发现作者发布的额外镜像或逐包 SHA。不是“任何地方都没有” |

所需的是可信发布方的归档版本/修订、数据研究使用条件（本项目只公布汇总，不重发原图）、十个 TAR 的 SHA-256 或可认证的校验清单，以及可供受控下载器访问的来源。如需作者澄清，公开问询联系人可由 Springer 的 Corresponding author 与项目官网双重核对。**没有对外发送邮件或提交私测。**

## 为什么不能先下载再自算

冻结版本的 [file_matrix/approval](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/tools/download_policy.py#L88-L152) 和 [execute](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/tools/download_policy.py#L295-L307) 在传输前要求签名及**预先固定的**每文件 64 位小写十六进制 SHA-256，且不接受尚未核实的路由。完成后还要以同一个预期值校验成品。**初次取得文件后自算、倒填不能通过这一流程**；已合法取得的缓存可计算摘要用于记录，但它不能独立证明与发布方原件一致。ZIP/wheel 另验 CRC；此处十个对象是 TAR，不套用 ZIP CRC 替代 SHA。

持久计划中的 `mirror` 和每一跳必须是无用户名/密码、无查询参数、无片段的 HTTPS 主机和路径。跳转运行时可以带临时查询，但收到的主机及路径必须与已签跳表一致。Drive 的 `/uc?...id=…` 不能作为持久入口；详情页返回 HTML 也不能作源。受控入口还要求 [精确 206、Content-Range、Content-Length 和无内容编码](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/tools/download_policy.py#L221-L243)。没有可信真实端点就停，不用通用 ID/确认页拼凑、不改下载器、不换第三方重打包。

## 磁盘修正

官方 viewer 归档量约 25.32 GiB（27,185,786,880 B）。[组装代码](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/tools/download_policy.py#L246-L292) 在组装和校验每个 TAR 后**保留分块**。默认受控下载且不清理的合理容量预算是：保留分块 25.32 + 成品归档 25.32 + 选择性展开最多 25.32 + 实验输出与预留 13.71 = **89.67 GiB（96,281,862,688 B）**。建议独立盘先保证 **100 GiB 空闲**并核实额外占用。70 GiB 只可能用于已有完整核验的单份输入、无需额外留存下载分块的情形（含实验预留约 64.35 GiB），不是默认路径的建议。未测量目标盘实时空间；若非压缩 TAR 假设、成员大小或展开上限不符则停止，不放宽限额/删除文件。权重和兼容环境优先本地复用，不计入本数据下载额度；若需新文件重新逐项绑定。

## 从草案到已签可执行计划（仅限条件满足后）

1. 对十个逐项绑定**发布方证据**、文件名/版本/字节/SHA、用途、可验证数据使用许可。拼出新的**仓外**正式 JSON，不修改本公共草案。检查本机已有缓存、不可变原件及匹配签章；有合规缓存优先走离线验证。不得以人为编出的 SHA、问询草稿或聊天代替原始凭据。
2. 确认 Windows 上的规范绝对 `destination` 不在仓库；确定 `mirror`、完整 `redirect_chain` 与最终二进制路径，符合条件才标 `route_status: verified`。确认实际 Windows 物理网卡 `direct_interface_index`；程序会对每跳 DNS 候选地址核实路由。每个 `file_budget_bytes` 最高为其单份字节数，`task_budget_bytes` 最高 27,185,786,880 B。不计任何升额重试。将真实的 `owner_approval_record` 及各境外文件**不同于总批准**的 `owner_foreign_exception_record` 写进最终计划；记录不得由代理伪造。原始预算与此前累计预留均保留。
3. 在原生 Windows（不是 WSL）先运行下列**离线审阅**：`python -B -m tools.download_policy .\TASK-022.final.json`。核对十个路径、现有缓存/分块、原始/剩余字节、累计账本与网卡。此一步不是下载批准或执行，不对公开草案运行。
4. 负责人使用其独立配置的 OpenSSH allowed-signers（身份 `vicad-project-owner`）及自持密钥，对**最终文件原始字节**签名。示例 PowerShell（环境变量为负责人自管的密钥引用，不填入仓库）：
   ```powershell
   ssh-keygen -Y sign -f "$env:VICAD_OWNER_SIGNING_KEY" -n vicad-download-v1 ".\TASK-022.final.json"
   ```
   名称空间须完全一致；签名后不改 JSON、编码或换行。信任记录、私钥和签名均留在本机，勿进仓库，不由代理代签。
5. 只有上述条件均满足，使用仓库规定的原生 Windows 入口：`python -B -m tools.download_policy .\TASK-022.final.json --execute --signature .\TASK-022.final.json.sig`。保留累计账本、分块与失败；SHA/字节/206/物理路由任一不符即停，不自动重试。仅处理授权成员并限制提取总量，排除私测访问。随后才能由独立正常入口执行数据审计和实机资源探针，正常冻结提交前不打开公开测试。

本项为资源审计与交接，不改变科学协议、实验实现或一次性测试状态。
