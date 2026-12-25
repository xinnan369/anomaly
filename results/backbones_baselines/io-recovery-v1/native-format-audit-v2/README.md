# TASK-023 独立原生编码/格式审计预注册（真实未读）

[Dot 独立验收后续](https://github.com/xinnan369/anomaly/pull/73#issuecomment-8057988240)和[原作者编码依据](https://github.com/xinnan369/anomaly/pull/73#issuecomment-8057992021)仅批准完成真实输入前的预注册及独立审核之后的单次限定格式读审计。原失败 checkpoint、共享关系、十类预测和科学尝试计数保留。

## 唯一候选先固定，不从灰度值域/性能反选

固定 M²AD upstream `a606aa0e1614f23dad70da26430dd66095192141` 的 [目标载入](https://github.com/hustCYQ/M2AD/blob/a606aa0e1614f23dad70da26430dd66095192141/data/ad_dataset.py#L99-L105)、[元数据生成](https://github.com/hustCYQ/M2AD/blob/a606aa0e1614f23dad70da26430dd66095192141/data/gen_metadata/m2ad.py#L40-L53)、[目标配置](https://github.com/hustCYQ/M2AD/blob/a606aa0e1614f23dad70da26430dd66095192141/configs/__base__/cfg_dataset_default.py#L37-L39)及[灰度读图](https://github.com/hustCYQ/M2AD/blob/a606aa0e1614f23dad70da26430dd66095192141/util/data.py#L53-L61)共同指明灰度原图零背景、正值前景。前景定义由作者代码确定，不从本次数据反推。不执行该转换或生成任何实际标签图。本次不动冻结 NEAREST/OR/总体量/逐类像素门；固定历史 BILINEAR 不等同冻结 NEAREST，实际数学一致性尚未验证。

## 严格限额与一次记录

- 复用上次已独立逐槽签认的原件账/单角色源账/共享声明/计划回执；不重新选择样本、不由标签或灰度判断组成。全部 SHA 固定见 [预注册JSON](pre-registration.json)。至多 5,080 个原始唯一文件，历史预定 16,969,333 逻辑字节，共 50,800 同视角共享引用、33,080 显式 NoMask。此次不物化。
- Python 3.11.11 / Pillow 10.4.0 / NumPy 1.26.4，实际本机可执行文件 SHA 固定。每条原件相对路径经白名单、原发布类别归属、规范路径/无 symlink、同一件/视角/单原件唯一性和原字节上限检查。
- 在实际同一独立角色环境设新的根、每原件 individually read-only bind（不是开放 E 原混合源目录），只读根/脚本/原件账；独立 PID、network、mount、user namespace、chroot、无能力、NoNewPrivs、无 GPU、无其他可见源/评分/密钥、无多余 FD 或继承环境。仅独立证据输出目录可写。任何 real namespace 建立不成即停，不以普通全权限进程兜底。
- 正式格式审计只接受独立审核人固定位置的只读 gate 及外部精确 SHA，绑定本次代码、旧 source 账、独立签认、限额、唯一编码和本机合成回执；单独原子建立诊断 lane/claim，内部入口还要检查固定配置与 claim 并另建一次性 entry，拒绝复用。前后核对八处原正式 labelprep/score claim/output 仍无，且既有 projection metadata/独立双源审计/旧停止回执等摘要未变，不重读预测数组。旧物化失败原物保留。
- 唯一真正读入环节：对已限制角色的每个 regular file 打开一次 readonly O_NOFOLLOW，核此前绑定的物理设备/inode/大小/时间及单链接、每文件不超过旧 size、累计不超过 16,969,333B；文件描述符前后 fstat 稳定，完整字节 SHA 对历史旧 pin。仅以已读内存字节解析 PNG，不再磁盘打开。要求单帧原 1024²、`1/L/RGB/RGBA`，灰度通道一致且 alpha 全不透明，mode 1 原始 bool，其余 uint8，核原始值域。旧严格 `{0,1,255}` 通过/失败是**仅格式统计**，非通过不是此次读审计的失败。任何实际来源、物理身份、权限、格式不成立或中断立即停止，不绕过、不重试。
- 只在全 5,080 原件及累计字节完整通过后报告全队列聚合：mode 个数、旧精确二值通过/失败个数、原灰度最小/最大/不同值个数。途中失败只报告 attempted/verified 汇总数、读字节、抽象失败码，值域 aggregate=null，防止前缀泄露。所有个件数据、图像、值域明细、路径、身份、密钥不公开。读取真实像素在本次登记为真实标注访问，和首次原件物化失败分开计数。此次不生成掩膜、不 resize、不试阈值、不正式 labelprep/score，不推理。
 
## 已通过的纯合成

同实际 WSL 根隔离，v1 成功/错误 SHA 测试均保留；独立预审要求加强固定外部门禁及一次内部入口/前后状态，第2版另锁精确脚本 SHA（私有完整代码供独立审核，无本机敏感路径入仓）。v2 合成 3 件共 4,447 B，mode 1/L/RGB各一，旧严格二值通过2失败1，实际值域0..255且4个不同值；写、换、删三拒，4个确实存在于环境外的禁止源、标签、密钥等合成文件在隔离内按其实际路径不可访问，先后字节未变。测试故意第二件错SHA后停，2 件尝试、1件格式通过、1,311B，aggregate=null，第三件未访问。两轮都保存终态和输出 SHA。实际真实 DrvFS per-file bind及物理身份仍须在唯一准入的正式诊断中逐一验证。
 
**状态：** 本次脚本真实读计数0，两个版本真实 lane 均不存在，正式 labelprep/score 仍0。独立审核人已经独立复核 v2 原源码、两份真实合成终态、八处既有正式尝试/输出不存在，并签发一次有限格式诊断准入 SHA `ed51ac4504aede0e8d7f7586081df4e06bdceee7814056a5c501a7178b4c13a7`。生成者不自证；必须先将本预注册固定在原 PR，再作唯一真实诊断。没有实际数值结果、没有性能，也未批准任何新 labelprep、评分或 AUPRO。

[去敏完整源码展示](native-format-audit-redacted.py.txt) 仅置换本机私有位置常量和来源组名称，不是可运行入口或签认依据；独立审核人已读取实际代码原字节并签定 SHA。四份合成接收端原字节另归档，均不含真实文件信息。
