# TASK-023：原始掩膜归属与单角色物化审查（静态／纯合成）

**结论：原生路径直接送入冻结入口不能通过；合法的只读角色投影有无改生产代码的条件方案，但真实标签来源尚未认定，真实评分仍 BLOCKED。** 本次没有打开真实发布元数据、原身份、任务密钥、图像、掩膜、标签、预测数组或任何双来源私有数据；没有在本机计时窗口做 I/O、跑合成或用 GPU。没有生成真实源清单、角色文件、标签包；没有正式运行 labelprep、score 或 predict。真实物化与启动不是本提交的授权。

## 已有证据与它们能证明什么

- [#71](https://github.com/xinnan369/anomaly/issues/71) 和 [原负责人 review §3](https://github.com/xinnan369/anomaly/pull/73#pullrequestreview-6477809199) 要求在十类预测完整封印后，独立保管侧按原 labelprep / score 对应身份。常规训练 299 件与 699 件 seen 严格分离。不得向预测侧开放真实角色清单、原身份、密钥或标签；不得用 70 件模板代替实际类别数（Holder 是 69，其他九类各 70；每类 20 正常）。
- [固定历史元数据与归档回执](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/results/comprehensive_evaluation/evidence/resource-audit.json)：官方发布版 `05abc5d03167354a7ef98541236b5c0bd00abadf`，原元数据 SHA-256 `7ac578bf7bef5148edccd318a55a73694eb9d216c87b7f9186a45e112ea27e43`；十类历史包字节／SHA、CRC 回执已有封印。[历史逐文件索引注册表](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/results/generalization_audit/external-hashes.json) 绑定十个每类文件索引（合计 19,354,321 B）、十个角色/物件索引及库存回执。按[库存实现](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/tools/attribution/generalization_inventory.py)，每条非 RGB 原件有完整 SHA-256、字节数和 `full_sha256` 类型；不接受 RGB 的抽样指纹充当掩膜指纹。摘录出的整表锚点见 [historical-authority-pins.json](historical-authority-pins.json)。本次核对的是**公开登记值**，不是重验私人库或签发新评分权威。
- [历史覆盖表](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/results/generalization_audit/coverage.csv) 十类合计：699 件＝200 正常＋499 异常；8,388 视角，83,880 槽。**5,080 个注释视角、5,080 个不同原始 mask 路径、50,800 个有注释灯位**，单视角多原 mask 数为零，灯位元数据／注释路径不一致为零。每视角恰十灯，故每个有注释视角的十槽均引用同一原标注；其余 3,308 视角共 33,080 个显式 `NoMask`。这些是来源的一对十关系，不是 50,800 个独立标注。逐槽真实对账仍须完成，不可按统计数字反推具体槽。
- [历史逐灯/融合绑定](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/results/generalization_audit/mask-binding.json) 比对了 83,880 个 raw 记录和 8,388 个融合视角；[历史 assets](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/results/st_nrc_real_defect/assets.json) 给出 699/8,388 及类级融合指纹。它们不是源 PNG 按槽全哈希清单。历史 [generalization_masks.pixels](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/tools/attribution/generalization_masks.py) 先二值化、缩放用 BILINEAR、再只留 255；历史元数据与非空判定相差 1,820 个视角，不能从非空像素反推物件标签。**历史 old-mask SHA、数目或旧融合图均不得代替新冻结真值。**

## 原始源、角色目录和独立签认可分，但不可混同

[冻结入口](https://github.com/xinnan369/anomaly/blob/37173f5525f5bb9803bf1966cf1b1c9630539337/tools/task023/labelprep.py) 对每个 mask 的 `rec['path']` 检查安全相对路径，且全局不得重复，再从评分专用 `source_root` 读取相同字节、SHA 和几何；不要求不同内容指纹。唯一性是**角色根相对路径**，不等于发布者的原路径。直接在十灯重复同一角色路径必拒；把同一件图片随便改十个名再自哈希，也**不能**成为原始权威。

| 预注册步骤 | 私有可复核证据 | 失败条件 |
|---|---|---|
| 0. 先验门禁 | 结束其他正式计时；按已独立审计的来源重建单个只读 canonical 预测索引，核 10 类、60 项预测、诊断、冻结、唯一中断及后缀；把 SHA/资源／同权限实测封存。不要把五类恢复后缀索引当全索引。 | 未取得独立进入权限、资源冲突、双来源投影或任一封印不成立：不打开角色源与密钥。 |
| 1. 锁原始事实账 A | 独立保管仅读预固定的发布元数据与历史十类索引，先逐文件核大小/全哈希和历史 receipt、发布版本。不扫描数据目录，不读 RGB、分割 seg 或旧融合图。按已有 699 件逐类顺序与 120 个类/视角绑定过滤官方 test；排序/别名不能替代历史身份。依[历史 groups](https://github.com/xinnan369/anomaly/blob/b8913c5bb90ddf9ed7316e0b21284f7ec98eebe9/vicad_syn/data/manifest.py) 用规范化发布 RGB 目录 SHA 表示实例（只读字符串，不读 RGB）；核类/物件/原路径元数据、000..330° 每 30°、灯 01..10。一件 120 行一致的二元 object_anomaly；image_anomaly / 显式 mask_path 配对。每个非空槽保留原始发布版、角色、原件路径、原件唯一键、真实所属类/件/视角/灯、原件完整 SHA/长度；非掩膜槽必须有官方明确空标记。 | 训练/跨角色交集非零、键多义、同槽重入、跨视角/件共享原路径、灯/图像状态冲突、任何占位、缺行/错组、`sample_sha256`、文件缺失、不能对照历史来源，均阻断；禁止默认为 NoMask。 |
| 2. 锁角色物化描述 B | 另建 `seen-eval-scoring-only` 角色根；同源十灯只代表原件的十个官方引用。确定性例：`slots/<class-ordinal>/<object-ordinal>/vXX/lXX.png`。B 只含冻结 schema；私有交叉账 C 单独绑定每个槽→A 中唯一原件或显式 NoMask→角色相对名→期望 SHA/字节/1024²。原路径留在 A/C，不把 role 名冒称 publisher 原名；相同字节不抹掉不同原件身份。 | 原件路径的语义不能分离、交叉账双向不唯一、50,800 槽与 5,080 真原件非十对一、33,080 空槽不精确则停止。 |
| 3. 事前独立签认 | **在正式 labelprep 和任何按结果选择之前，最好在物化前**：另一授权的来源复核角色，用另一实现从原先已有的发布/索引/顺序锚独立重建 A 与 B/C，逐槽核对类、原身份顺位、视角、灯、角色、原来源标识及 SHA／字节，不只比哈希多重集；盖章／可归属的独立不可变批准记录须绑定 A、B、C、生成脚本、版本与绝对只读权限配置。锁 B 的原字节（固定 UTF-8、规范 JSON、LF、无浮点，外部 SHA），同时发布可独立取得的先验摘要，不外发原行。 | 自己声称“独立”、自签、只给现场输出的 SHA、合成通过，均不足。若协议只接受已存在的 publisher 原路径角色清单，或无人能独立接受这种保管投影，记 `BLOCKED_LABEL_AUTHORITY`，不送入原入口。新投影未获认定时不得以本报告替代批准。 |
| 4. 只物化、不编辑 | 仅在前项获审且角色权限一致后：用原件账白名单打开 5,080 个原件；核 5,080 个完整文件 SHA/长度、安全路径、原几何和格式。独立甄别每个 `(件,视角,灯)` 对应的真实角色文件副本（byte-for-byte，不重编码、无链接/别名、无发布者库改动）。排除跨根点、重解析、链接、未列出文件。写单独私有只读 50,800 个正规文件，再从目的根重读全部大小/完整 SHA，与事前 B/C 校验；保护对应原件/清单与角色根自身不可替换。原始私库 bytes 绝不从新副本导出。 | 磁盘估计＝10×历史唯一 5,080 个原生 PNG 的总字节＋50,800 个条目分配/FS 余量＋独立打包/科学输出预算（布尔 8,388×224² 数组原始内容 420,876,288 B，未计头部）。先实际统计并留下共享实验与冻结资源最低余量。任何槽查错、SHA/大小/几何不合、磁盘或权限不足，保留失败并停。 |
| 5. 一次冻结入口 | predictor 不见密钥、A/B/C、任一评分素材或 label pack；可信 labelprep 只见验真的预测投影、预钉单角色 B/role-root、同一 32 B 私密任务密钥和专用输出；**不挂载**原始混合库。逐类历史 `order_hash('seen-rgb', class)` 与逐行同密钥 HMAC 次序都必须与全索引完全相同，不用 `set` 忽略顺序。单独 score 只在合法 PASS 后得到只读去身份 pack＋原冻结和全预测，不见原始来源、B/C 或密钥。验证侧不见标签。 | 保管端隔离或独立签认不过，不读/不跑；入口检查失败保留证据、无重试/覆盖/新目录；不打分，不推导性能。 |

## 最近邻的独立验证与不可调判据

- 正式实现是**逐灯**读取受校验的单帧 1024² PNG，只接受 `1/L/RGB/RGBA`、二元值 `0/1/255`、相等的 R/G/B、全不透明 alpha；用冻结历史 Python/Pillow 的 `Image.Resampling.NEAREST` 逐灯缩到 224²，然后布尔 OR。不要仅由 commutativity 反推执行顺序：在同一最近邻格上，先 OR 再采样数值可相等；因此本合成检查同时记录原入口每个灯的真实访问次序。历史 Pillow 版本与二值通道适配尚待本机验明。
- 纯合成检验：先用 X、Y 各十个坐标位平面逐一核对全部 448 个实际源坐标，再以独立标量中心步进和 NumPy 整数索引，不用 Pillow resize，实现逐灯采样及 OR 对照；独立八连通 flood-fill 核实面积 195 算 tiny、196 不算。另测全空、非对称边缘、交叠/不相交，错误灰值和分辨率。公开云端 Pillow 13.0.0 的实际坐标与标量浮点步进一致，但理想一次性有理数中心式在**每轴 25 个位置**相差一源像素。冻结标准是实际 Pillow，不是理想公式；须用同一历史机器/版本在不占计时的获准窗口复测这套非敏感夹具；不一致则停止，不自动更换 backend。**单原前景像素**的几何夹具，冻结最近邻得到 1，历史 BILINEAR 后等于 255 得到 0；实例说明定义确实不同，不构成真实数据失配的预判。
- 如允许受控的独立逐像素复核，必须在唯一正式 labelprep 同一评审事务内，以受保护的真实原标注与已生成只读包做审计，无指标/阈值反馈、不得再跑生产，不修改先验计算。原入口 `EXPECTED_POPULATION` 固定 699、200/499、8,388、88,383 个正像素、5,681 个八连通域、5,645 个 tiny（面积 <196）；**任一不等严格封存 `BLOCKED_MASK_SEMANTICS_MISMATCH`，不得改插值、改期望、回退旧融合或按结果筛件**。总数相等也不能代替逐槽/逐像素核对。

## 本次合成结果，及与评分侧报告的边界

[测试脚本](../../../../tools/task023_score_custody_v1/synthetic_slot_authority.py) 和 [完整回执](synthetic-test-receipt.json)。原 producer `37173f5525f5bb9803bf1966cf1b1c9630539337`；原 labelprep blob `9fda8f2aa300a399dedf20b178624d32c2cfe911`，原文件 SHA-256 `9382f9cda38e6d42882b052752efb87d0b3faf3e18edcdbd309e89d478025e12`。云端仅用原生产源和仓库自带两个假对象的测试夹具（模型/真实预测从未执行，冻结/队列大小等上游 gate 是 mock，不等同真实核验）。先锁合成源/角色/交叉账，再写十个互不共享 inode 的实体副本；保留原件不动。1 源、10 个 mask 实体、30 个显式 NoMask、40 次按序灯访问，原 labelprep 合成成功。直接重复同一路径则被原门禁拒绝。错件来源（同字节）、重复/缺槽、错误显式状态、错误副本字节及多余文件均被拒。另以纯合成索引核 83,880 个逻辑槽的规模关系，未把算术测试误报为 50,800 次实际写盘。回执 SHA-256 `14ffb1042c30faca7bff41e30efdb05a37374640813c536e39fdea7dd067869a`。

复验命令（独立公共代码环境，先验明只读 producer checkout，结果写入不存在的新文件；不指向真实 STATE 或数据目录）：

```sh
python -B tools/task023_score_custody_v1/synthetic_slot_authority.py \
  --checkout "$READONLY_PUBLIC_PRODUCER_CHECKOUT" --out "$FRESH_SYNTHETIC_RECEIPT"
```

与[双来源及三角色评分侧资料](../score-static-v1/README.md)的**共识**：父库原路径不能直接重复，临时副本自证/伪原名、补假 NoMask、旧融合替代一概不可；现无已批准的真实标签角色清单，*严格 BLOCKED*。**差别只在待审的实现路径**：评分侧提出另行审批共享原件显式声明并改唯一性 schema；这里提出先有独立来源事实账、逐槽双向证明和正式预钉，再在有不同角色命名空间的专用根中以真实只读实体表达同源引用；其**合成兼容性**已证，**权威资格**未证。若独立负责方认为此做法改变原门禁意图，保留原冻结、停止，不把技术通过写成协议批准。本提交不授权采用任一提案，也未修改冻结文件、预测／恢复、评分方法、尝试记录或科学结果。
