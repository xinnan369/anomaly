# 离线复核与解阻顺序

## 已执行（不使用 GPU、真实 RGB、掩膜或网络）

在完整仓库根目录，Python ≥3.11。审计只用固定 Git 提交的小表，不读取旧实验仓外预测或新评价图。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest discover -s tests/task023 -v
python -B -m tools.task023.audit_history
python -B -m tools.task023.normal capability
PRODUCER=$(python -B -c "import json; print(json.load(open('results/backbones_baselines/producer.json'))['producer_commit_sha'])")
python -B -m tools.task023.bind "$PRODUCER" --verify
git diff --check
```

为重新生成已公开档案，可在独立干净检出运行 `python -B -m tools.task023.history` 后再运行 `audit_history`；生产器只绑定固定父 Git 对象。审计验 SHA、宏/逐类/共同交集、近邻风险、交叉口径、SVG 的数值来源以及 NA。资源检查输出为实际所在环境，**不是**私有资源或实际正常 probe。

## 正式 S 流程（当前全部未执行）

不能仅靠下载权重放行，更不能把上面通过的合成用例当作正常数据封印。以下顺序供**满足全部前置条件后**在独享、本地离线实验机使用；路径变量均为执行者本地、不可提交的私有路径。不得用本轮已见测试结果修订算法。公共冻结只追加本任务分支；不得改历史文件或 sibling。当前已得到指定官方境外来源的负责人许可。[正式 HEAD 证据](asset-metadata-update.json)已确认三项文件大小；签批信任文件和签名计划未就绪，且 WR50 的完整校验值未核成，实际未下载。

1. 先核 [冻结来源与合规采购表](asset-plan.json) 及 [最新追加核验](asset-metadata-update.json)，通过项目的独立签批、缓存与路由规则；无安装器自动回退。核实 S-reg4 权重实际大小/完整 SHA、clean 作者 Git checkout、原生 CUDA 环境。为保持同一发布口径，准备**权威角色分离**的正常 fit/cal/dev 清单，而非打开混合 train/test JSON。整理私有任务密钥，三个角色与后续评分使用同一承诺。当前缺少 S 权重及可独立绑定的角色清单，没有生成下述任何真实回执。
2. 准备独立外部状态目录 `task023-s-reg4-seen-v1`，bank、临时、log、cache 均按本任务隔离。只在设备/存储获得独占窗口后进行；与 021 正式计时错峰。不要运行旧阶段的 main。按 `tools/task023/roles.py:prepare_role` 从已授权的**单角色** source manifest 创建一次性 `catalog.json` 和仓外 proof。准备器分别核对原始角色身份顺序（与 013 Git digest）、10灯×12视角的带坐标槽、RGB 哈希/长度；输出仅含共同密钥的 HMAC 标识和内容寻址 PNG。013 的历史特征哈希不是原图文件 SHA，独立可信的单角色 RGB 清单缺失则 BLOCKED，不以自写清单自证真实；新角色的私有原始路径、身份和探测数据均不可提交。
3. 私有 `$JOB` schema=`task023-normal-job-v1`。字段：`model_source,weight,private_root,normal_catalogs,exclusive_resource_window,asset_approval_scope`；`normal_catalogs` **只**有 fit/calibration/development，每项为 `{root,sha256,proof,proof_sha256}`。资源窗口值 `dedicated-or-formal-timing-released` 仅在实际排期和进程核验都满足时填写；资产值 `existing-reviewed-local-only`。运行器绑定 job 哈希、私有角色证明、密钥承诺与独立身份，验证 pinned producer、历史纯函数树及下游核验链。GPU 探针、磁盘/内存、分阶段时间上限、非有限值或身份错配阻断。另以合成数据先试 `python -B -c "from tools.task023.scoring import verify_adeval; print(verify_adeval())"` 验证是否真实具备官方 AUPRO 环境；GPU/运行时无真实验证时，.30/.05 不得冒充官方结果。
4. 正常阶段**依次**创建独立不可覆盖的结果。如开发风险或资源门失败，保存现场并停止，不打开评价输入。正常探针用 Bird 视角0真实 18 个 fit 的 RGB/四相位/模型和 LOO 匹配，并用前2个 fit 的显式排自身匹配估计查询耗时；记录 RSS、CUDA分配和磁盘。倍率预估是容量规划，不是实际计时。运行时每视角监测封顶，不能只靠理论编码数放行。

```bash
python -B -m tools.task023.normal probe --job "$JOB"
python -B -m tools.task023.normal fit --job "$JOB"
python -B -m tools.task023.normal calibration --job "$JOB"
python -B -m tools.task023.normal development --job "$JOB"
```

   Fit 输出按类别/视角封存 4 个 S 银行、正常自身 gamma、灯配对表、历史 B 配对变化、方向分布；阈值只由本类6件正常校准产生。正常开发严格对 C20/P 检查连通域≤1.10×、报警面积差 95% 上界≤+0.10 pp、报警件率差上界≤+5 pp。通过才能把 `$STATE/normal-freeze.public.json` 中的**去敏回执**作为本分支的 `results/backbones_baselines/normal-freeze.json` 提交；记录真实 SHA，并核对独立资源与正常预测。仓外 `freeze.json` 本身不公开、不能自证放行。正常未通过，本路径不存在即为正确状态。
5. 只有通过受版本控制的正常冻结、模型与资源窗口都未变，才以同一密钥准备独立 `seen-rgb` role，**不能**带 label/mask。执行 `tools.task023.predict` 只看白名单 RGB 与 frozen bank，物理上对每个真实视角 40 张相位输入一次，随后按每算法不同的访问白名单回放。按类落盘封存六项预测、机制/方向统计和 SHA；所有十类封印齐备后，再走评分侧独立入口。中途不允许从部分生成的类重推；硬中断仅可验证同一 producer/job/目录/角色/封印的完整类边界后 `--resume`，记录失败不覆盖。

```bash
python -B -m tools.task023.predict --job "$JOB" --rgb-root "$SEEN_RGB" --catalog-sha256 "$RGB_SHA" --proof "$RGB_PROOF" --proof-sha256 "$RGB_PROOF_SHA" --freeze-sha256 "$FREEZE_SHA"
python -B -m tools.task023.labelprep --freeze "$STATE/freeze.json" --freeze-sha256 "$FREEZE_SHA" --index "$STATE/prediction/prediction-index.json" --index-sha256 "$INDEX_SHA" --source-root "$SCORE_ONLY_ROOT" --source-manifest "$SCORE_ONLY_MANIFEST" --source-manifest-sha256 "$SCORE_ONLY_SHA" --task-secret-path "$TASK_SECRET" --out "$STATE/labels-pack"
python -B -m tools.task023.score --freeze "$STATE/freeze.json" --freeze-sha256 "$FREEZE_SHA" --index "$STATE/prediction/prediction-index.json" --index-sha256 "$INDEX_SHA" --labels "$STATE/labels-pack/labels.json" --labels-sha256 "$LABELS_SHA" --out "$STATE/score" --official-aupro
```

6. 评分侧也先验证真实 normal-freeze、全类预测/诊断与 class/index SHA，再碰评分专用清单；私有角色中 `NoMask` 是显式声明，不等于缺文件。原始二值掩膜以最近邻 1024→224 逐灯缩放再 OR；若与历史正像素/8连通域/tiny封印不一致，报告掩膜口径冲突，**不改插值、不补掩膜、不重跑**。新样本只评价一次，统计重复用同一封印。只将去身份汇总、版本、资源与 SHA 按任务范围提交原 PR。官方 AUPRO 路径要求真实 ADEval 1.1.0 源码和 CUDA fixture；如官方 raw 发生已知不可定义，必须保留 NA 原值，严格区分经轨迹鉴别的修正量、独立 .05 积分与普通指标。不能静默换软件。
7. PatchCore、AnomalyDINO 另见 [可比性表](sources.md)。只锁定注册、版本和受控适配；合同验证可在无数据下测试，**未获得可运行的作者原生桥接/一致性测试**。该入口当前明确拒绝真实运行，不接受第三方近似替代，也不占用评价次数。找到资产不能自动把这一点改为已完成。

**隐私与停止。** 持久化的私有目录、秘密、完整推理、掩膜、模型、标签和样本标识不入库。比较中不给 #70 的任何数据入口；本报告没有访问其样本、预测或未公开结果。本轮不读取或估计 TASK-021（#68）的正式计时。
