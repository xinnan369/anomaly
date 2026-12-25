# TASK-023｜两项主流基线的可执行性审查

**判定：PatchCore 0/10，AnomalyDINO 0/10；均为“未评估”，不是零分。** 本次只核对冻结代码、既有合成回执、作者提交/依赖清单和本机包元数据。没有下载源码、权重或 wheel，没有运行集成测试、作者算法或 GPU。六个已有的适配测试证明的是登记、引用、几何、融合和拒绝未桥接执行，**不是**原作者数值一致性证明。见[本次机器可读状态](post-freeze-status.json)、[此前的权重回执](local-s-weights-preflight.json)和[原测试日志](tests.log)。

## 1. 两套版本和可执行缺口

|方法|作者版本（固定，不跟随 main）|当前证据|缺口|
|---|---|---|---|
|PatchCore|[作者提交 `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`](https://github.com/amazon-science/patchcore-inspection/commit/fcaa92f124fb1ad74a7acf56726decd4b27cbcad) · [该版本官方源码 ZIP](https://github.com/amazon-science/patchcore-inspection/archive/fcaa92f124fb1ad74a7acf56726decd4b27cbcad.zip) · [作者依赖](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/requirements.txt)|负责人提供的 WR50×2 ImageNet V1 权重长 138,223,492 B，实测完整 SHA-256 见回执，符合官方文件名 8 位前缀 `95faca4d`；不声称官方发布了完整哈希。|作者清单列 `faiss-cpu`、`pretrainedmodels>=0.7.4` 等；本机未发现 FAISS 及 pretrainedmodels 分发包，本机包检查详见状态 JSON。尚无同时绑定作者源码与权重的真实注册包、真正调用作者模块的适配器和独立核对输出。源码和权重许可分开，不把 TorchVision 代码许可当作权重许可证明。|
|AnomalyDINO|[作者提交 `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`](https://github.com/dammsi/AnomalyDINO/commit/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0) · [该版本官方源码 ZIP](https://github.com/dammsi/AnomalyDINO/archive/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0.zip) · [作者依赖](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/requirements.txt)|负责人提供的**无寄存器** ViT-S/14 权重长 88,283,115 B，完整 SHA-256 与预注册候选指针一致；它不是主分支的 S-reg4。|原作者要求 `opencv-python==4.11.0.86`，本机是 `4.9.0.80`；作者说明图像旋转依赖版本。FAISS 原生后端也缺失（作者列 CUDA12 版或显式选 CPU 版）；无相应的作者桥接及数值核对。作者清单的较新 timm 只为 DINOv3，并不是本次 DINOv2 的新门槛。|

链接用于定位；有 Git 提交/下载地址不代表本机已有完整匹配的源码包，也不代表已下载、已授权其传输、已核验字节/条款或已实现桥接。对任务代码区、指定下载/模型缓存的有限核查未建立这两份源码的本地独立登记；不是全盘断言。
本机运行时的 PyTorch 2.2.2+cu121、TorchVision 0.17.2、NumPy 1.26.4、SciPy 1.13.0、scikit-learn 1.5.2 等也不等于所有依赖、原生二进制 ABI 和作者输出已验证。

## 2. 下一轮独立验收的可操作条件（不是本轮重跑许可）

1. **锁资产。** 对相应作者提交固定来源和实际 checkout/tree；若使用 ZIP，要登记实际收到的字节数、完整 SHA-256 和许可/批准依据，不能用 40 位 Git commit 替代归档文件 SHA-256。权重分别保持上述 WR50 V1 与无寄存器 ViT-S，不用 V2、DEFAULT 或主实验的 S-reg4 代替。按仓库规则先查现有合规副本；若需下载，先核逐项、传输路线及累计预算，不在线加载模型。隔离依赖环境，锁实际 FAISS 后端、CPU/GPU 路线、OpenCV 和其他必要版本；仅有包名不是兼容性证明。
2. **接作者原生模块。** [冻结代码](../../tools/task023/baseline_adapter.py)的 `real_author_bridge` 即使完成注册验证，也无条件抛出 `NotImplementedError`。目前唯一能生成数值的演示回调只用于合成输入。需要单独经审阅的、离线且不读取混合数据集/标签的作者模块入口；不得以演示回调、临近方法、另一个 DINO block 或旧 M²AD 分数冒充。应将未来实现、资产、角色规则及独立验收回执预先冻结到**新核准的版本**，不回改现有 producer。
3. **证明作者等价，再证明受控适配。** 预先固定小型非研究样本夹具、身份/顺序、随机种子、比较量及容差。独立调用作者原生函数与桥接，先比较**单灯原生图、原生整图标量和完整坐标支持**。
   - **PatchCore：** WR50 V1 的 layer2+layer3、3×3 patch、1024→1024 嵌入、seed 0、10% approximate-greedy、1-NN。核特征/采样及邻近距离、原生图与标量。将作者原设置的 resize/中心裁剪与本研究全帧 224 的差异明示，另测坐标映射；不以补零“还原”裁掉的边缘。每类×视角×灯位仅用同灯同视角的冻结 18 个正常身份一次建库。
   - **AnomalyDINO：** 448 全帧、无寄存器 S/14 尾块、agnostic、作者原生参考旋转/PCA 处理及 L2-normalized 1-NN。核参考选择、旋转和 PCA 处理、patch 距离、原生图与标量。每类固定 18 个 fit 身份的原序，以 PCG64(0) 一次选一件；该身份在 12 视角、10 灯中保持一致。不准多 shot/多 seed 筛选。
   - **共同适配：** 逐灯完整支持；每视角十张全帧图按固定双线性投影至 224² 后等权融合。图像标量单独取十个作者原生标量的均值，不取融合后最大值。同件带齐所有视角灯位，不把该多灯受控流程冒充作者原生任务设置。
4. **分开授权与解释。** 预登记方法与输入，证明预测端只能访问该角色的只读 RGB 和允许的输入、不能访问源区或评分材料。只在全部预定类别预测封存后解锁单独评分入口。各方法只允许预定的一次真实评价，不用已见标签选依赖、参考或参数。以同类别、同评价口径成表；核实复现过程、正常库和成本，禁止由回放推导速度或以公开论文数字填入缺失项。

现有可比较的**历史**原版：INP-Former 10/10，Dinomaly 9/10（Doll 原版失败；稳定版另列），均不重训、不重评。2/4 个锁定主流方法有可复核原版分数，不等于四方法已齐。M²AD 是数据/协议；官方论文其他设置仅作来源对照。本轮 ViT-S 的已见缺陷指标及跨骨干交互为空；请将[正常风险门](normal-gate-audit.json)与[已见角色隔离阻塞](seen-rgb-isolation-and-capacity.json)分别解释。
