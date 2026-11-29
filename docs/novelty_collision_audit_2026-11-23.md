# 撞车排查与差异化审计（2024–2026 顶会 + arXiv cs.RO / cs.CV）

- 对象：`D:\ObjectCentric\research.md`（Proposal v2026-11-23，以 Hong & Zhang AAAI-26 Oral `arXiv:2611.05979` 为出发点）
- 检索截止：**2026-11-23**
- 证据等级：全部结论落在 arXiv 一手元数据（标题 / 摘要 / comment 中的会期）与 **PDF 逐页原文**上；凡引英文原句均标注 `[arXiv:ID p.N]`
- 判定口径：`√` 是 / `×` 否 / `?` 摘要未明示

---

## 0. 结论先行

1. **直接撞车：低。** 严格按六项条件求交集（人类 HOI → 部署侧无 MANO 预测 / 无重定向 → 预测未来物体 6D → 物体侧软接触区域 + 法向 → 作为通用 RL 奖励 → 五指 + 四指统一），**0 篇命中**。
2. **但两条子 claim 已经被占，不能再当主卖点：**
   - 「**物体表面法向对齐 + 接触持续**作为 RL 奖励、且推理侧不需要手/物位姿轨迹」→ **DemoMimic**（Stanford / Bohg 组，`arXiv:2609.01938`）已经做了，并且是**真机 16 物体 × 4 任务 × 两种五指手 71%**。风险：**高**。
   - 「**一套接口跨五指 + 四指**」→ **GOTT**（Amazon FAR / UCSD，`arXiv:2610.03861`）已经做了，XHand + Sharpa + Allegro 统一策略 78.7%（重定向基线 51.7%），并零样本落到 Allegro 变体 4333/4324 达 72.1%。风险：**高**。
3. **还没人占的三块地（按可抢性排序）：**
   - **接触表征粒度**：同协议下「MANO 姿态跟踪 vs 精确接触点 vs 软接触区域+法向 vs 无接触」的物理可执行边界与抗噪边界 —— 全网 **0 篇**做这个四臂对照（见 §5）。
   - **欠驱动五指（Inspire）+ 四指（Allegro）在同一策略、零重定向、无手姿参考**：GOTT 的三种手全是高自由度（XHand / Sharpa / Allegro），**不含 Inspire**；DemoMimic 两种手全是 22/15 DoF 五指。
   - **上游预测器「输出端不含 MANO」**：唯一做未来预测的 AAAI-26 输入含手姿历史、输出含 MANO 全手姿态。
4. **必须重写的贡献声明**（见 §7.3）：把「去掉 MANO 也能学会抓取」降级为动机，「软区域 vs 精确点的物理/抗噪边界」升级为主线。
5. **related work 必须点名划界的 6 篇**：GOTT、DemoMimic、CHORD、ReContact、X-Reset、AAAI-26。

---

## 1. 检索方法与覆盖范围

| 项 | 内容 |
|---|---|
| 数据源 | arXiv API（`export.arxiv.org`），`cat:cs.RO`、`cat:cs.CV`，时间窗 2024-01 → 2026-11-23 |
| 查询规模 | 约 40 组布尔式（标题精确检索 + 摘要合取检索 + 会期 comment 检索），命中后逐篇读摘要 |
| 全文核对 | 10 篇下载 PDF 并用 `pdftotext -layout` 逐页取证：PiHand、ConTrack、EgoCPT、FlowHOI、C2Dex、GOTT、X-Reset、ReContact、CHORD、DemoMimic |
| 会期覆盖 | AAAI-26 Oral、NeurIPS-26、RSS-26、CoRL-26（含 CoRL-25/24）、IROS-26、RA-L、ICRA-25/26 |
| 缓存位置 | `%LOCALAPPDATA%\Temp\paperpdf\`（10 篇 PDF，152 MB），**非工作区产物** |

**覆盖缺口（诚实声明）：**

- 未挂 arXiv 的会议短文（ICRA/IROS/CVPR 4–8 页类）无法用本方法检索到；
- 本机 Google / DuckDuckGo 不可用（只有 `arxiv.org`、`openreview.net`、`semanticscholar.org` 通），故未做网页级 grep 与 scholar 引用网络回溯；
- 已解决两处名字歧义：**Obj-Dex = `arXiv:2411.04005`《Object-Centric Dexterous Manipulation from Human Motion Data》(CoRL 2024)**（由 DemoMimic 参考文献 [42] 定位）；**CHORD = `arXiv:2607.00033`《Learning Dexterous Manipulation Using Contact Wrench Guidance From Human Demonstration》**（由 ReContact 参考文献 [5] 定位）。

---

## 2. 表 A｜Proposal 点名的近邻：真实边界核实

> 探针定义：① 起点是否为人类 HOI；② 测试时是否仍需已知物体轨迹；③ 是否仍需 MANO 或运动学重定向/手姿参考；④ 物体侧接触表征的粒度；⑤ 是否作为通用 RL 奖励；⑥ 手型覆盖；⑦ 是否有真机。

| 工作（会期） | ① 人类 HOI | ② 需已知物体轨迹 | ③ 需 MANO/重定向 | ④ 物体侧接触表征 | ⑤ 通用 RL 奖励 | ⑥ 手型 | ⑦ 真机 | 判语 |
|---|---|---|---|---|---|---|---|---|
| **AAAI-26** `2611.05979` Oral | √ DexYCB+ARCTIC | √（自预测，单次开环） | **√ FrankMocap 拟合回 MANO + AnyTeleop 重定向** | × 二值（拇指 + 任一手指碰） | √ $R_o$ + $R_{contact}$ | 3 种**五指**拟人手 | √ | 直接前作；所有 claim 的对照组 |
| **ConTrack** `2606.03177` | √ | **√ 物体跟踪作为约束** | √ 跟踪示例关节运动与接触时序 | × | √ 约束式权衡（对偶变量在线调） | 未明示（跟踪型） | √ | 跟踪范式，非表征替换 |
| **EgoCPT** `2610.17572` | √ 单目 ego 视频 | √ | **√ 输入即 "reference hand pose trajectory"** | √ 接触点（迭代优化） | ×（优化器，非 RL 奖励） | 未明示 | √ | 更稳健的重定向器 |
| **PiHand** `2610.31299` | √ GRAB/DexYCB | **√ 目标轨迹必须被满足** | ×（不涉及机器人重定向） | 隐式（物理仿真接触） | √ 单奖励 + 潜空间残余探索 | **单一 MANO 手模型，纯仿真** | × | 人类手合成，非机器人策略 |
| **CHORD** `2607.00033` | √ 动捕 + 自采视频 | **√ reference hand-object trajectories** | **√ "retargeting the hand motion by solving inverse kinematics from human keypoints"** | **√ object-centric contact wrench space** | √ 跟踪 + 物体误差 + wrench 引导 | 人形 + articulated hands（高自由度） | √ 开环/闭环 | **接触表征作 RL 奖励的最强先行者**，但需重定向 |
| **FoLD** `2609.33551` | √ | √（重定向后轨迹） | **√ residual 修正重定向运动** | × 力场补偿 | √ 力先验 + residual | 多手型 | √ | 承认重定向失效但未弃用 |
| **SurgFlow** `2609.33237` | √ 立体手术视频 | **×（自预测逐点未来 3D 轨迹）** | ×（embodiment-agnostic） | **√ 逐点 contact scores** | ×（触发抓/放 + 末端优化） | 器械 / laparoscopic | √ dVRK（37/39） | 「物体点轨迹 + 接触分数」最近的先行者，非多指灵巧手 |
| **FlowHOI** `2602.13444` NeurIPS-26 | √ ego + 语言 + 3DGS | ×（生成 HOI 序列） | **√ 生成手姿，落地需重定向（DexTrack + Allegro）** | √ 手物 contact states（离散） | ×（生成，非奖励） | 生成式 → Allegro | √ 开环 | 输出含手姿与物体位姿，**开环执行** |
| **C2Dex** `2608.07045` | √ 单目视频 | √（轨迹级约束） | **√ 重定向 + 残余 RL** | **√ 物体规范系稳定接触区域** | ×（约束与迁移目标） | 多手型 | √ 回放 | 我们标签管线的来源，不构成竞争 |
| **Obj-Dex** `2411.04005` CoRL-24 | √ 人手动捕 | √（目标物体状态） | √ 高层生成腕部动作 → 低层 RL 指控制 | × **"ObjDex does not explicitly reward contact"**（DemoMimic 评述） | ×（分层，接触非显式奖励） | 多指 | √ 双臂 | 显式不奖励接触，正好是我们的动机靶子 |
| **HOP** `2409.08273` | √ 网络视频 | √ | **√ 重定向人到机器人** | × | ×（生成式 base policy + RL 微调） | 多指 | 定性 | 2024 基线 |
| **ManipTrans** `2503.21860` CVPR-25 | √ 人手动捕 | √ | **√ 轨迹模仿 + 残余模块** | √ 接触力（reward 接触力） | √ 残余 RL | 双手 | ×（仿真为主） | 迁移工具 |
| **ViViDex** `2404.15709` | √ 人手视频 | √ | **√ 轨迹精化** | × | √ RL 精化 | 多指 | × | 2024 基线（后继 DexPolicy `2610.00360` 指出其 PPO 5M 步不收敛） |
| **AdaDexGrasp** | **名字冲突**：`2503.20208`（单演示 + VLM 选技能）与 `2608.07600`（视触觉融合抓取）是两个不同工作；另有 `2610.28628` AdaDex | √ | √ 轨迹跟随奖励 | × | √ | 单/多手 | √ | 字面撞名，实质不冲突 |
| **ReContact** `2611.02968` | √ 人类视频 | √（contact plan） | **√ 重建 + 重定向（残差作用于冻结全身跟踪器）** | **√ anchors + pressing directions + stick/slide** | **√ 锚点接触 + 力沿指定方向才给奖励** | **humanoid 全身** | √ Unitree G1 | **我们 2-DoF 法向对齐奖励的先行版本** |
| **OmniContact** `2606.26201` CoRL-26 | √ 自建 MoCap | √ | √ | 二值 contact flow（身体 + 时序） | √ 分层 | humanoid | × | 另一领域 |

---

## 3. 表 B｜新扫出的高危工作（不在 Proposal 清单内）

| 工作（会期 / 时间） | 关键机制（原文口径） | ② 物体轨迹 | ③ 重定向 | ④ 接触粒度 | ⑥ 手型 | 与我们重合的 claim | 风险 |
|---|---|---|---|---|---|---|---|
| **DemoMimic** `2609.01938` Stanford | 单条人类演示 → 接触中心奖励（法向对齐 AR + 接触持续 SCR）→ sim-to-real；推理仅 egocentric RGB-D | √（训练期参考） | ×（推理侧无需手/物位姿轨迹） | **接触点 + 物体表面法向** | **两种五指手**（Tesollo DG-5F 15 DoF / Sharpa 22 DoF） | 「法向对齐作奖励」「部署侧无位姿」「双手型真机消融」 | **高** |
| **GOTT** `2610.03861` Amazon FAR | Reach–Acquire–Move；给定 robot-agnostic 物体轨迹 + 接触区域规约 → 统一接触采集原语 → 位姿条件跟踪 | **√ 给定** | 部分（approach 段 kinematic retarget） | 接触区域（reach 目标）+ 二值 per-finger 接触 logits | **XHand/Sharpa（五指）+ Allegro（四指）**；零样本 4333/4324 | 「一套接口跨五指 + 四指」「接触区域作接口」 | **高** |
| **CHORD** `2607.00033` NVIDIA | object-centric contact wrench space 引导 RL；4,739 双臂任务基准，1,831 任务评估 82.12% | √ | √ IK 重定向 | wrench（力/力矩）空间 | 人形 + articulated hands | 「接触表征作奖励 + 可迁移真机」 | 中高 |
| **X-Reset** `2609.35715` Applied Intuition | 人类手物状态 → 重定向 + 稳定性过滤 → **只作 reset 分布**；策略仅依赖 object state + goal | √（goal） | 训练期有，**部署侧无** | × | 22-DoF 手 × 2 臂 + 平行夹爪 | 「demo 只当先验、策略脱离手姿表示」 | 中 |
| **ContactExplorer** `2603.10971` | 接触 = 物体表面点 ∩ 手关键点；接触覆盖计数奖励 + 能量到达奖励 | √ | × | 手关键点 × 物表点 | **5 种手型** | 「接触表示作奖励 + 跨手型」 | 中 |
| **One Hand to Rule Them All** `2602.16712` RSS-26 | 参数化规范表示 + 规范 URDF，跨手型零样本；**3 指 LEAP 81.9%** | × | × | × | 多手型含三指 | 「三指手也能跑」 | 中 |
| **OATH** `2610.14379` | 物理重定向重构为 residual；观测含 **per-link 局部接触误差**指向物表目标坐标；DexYCB 58%/54% | √（kinematic ref） | √（本体即重定向器） | 接触误差信号 | 未明示 | 「指腹到物表的逐 link 目标」 | 中低 |
| **DexTaG** `2609.33882` | 手套触觉引导 RL；**学生控制器以目标物体轨迹为条件** | √ | √ | 触觉接触模式 | 未明示 | 「用人类接触监督替代精确参考几何」 | 中低 |
| **EaDex** `2606.03268` CoRL-26 预印本 | 单 RGB-D + MANO + 重定向；contact-reward 动态退火；3 手 9 设置 | √ | √ | 二值接触奖励 | 3 手 | 「接触奖励 + 跨本体」 | 中低 |
| **Morphometric Imitation** `2609.28660` | 形态学重定向保接触 → 残差 RL → 视触觉策略；Sharpa 真机 89.3% / 300 trials | √ | √ | 接触 F1 | 3 手 | 「保接触的跨形态迁移」 | 中低 |
| **Dex4D** `2602.15828` CoRL-26 | Anypose-to-anypose 点轨迹策略；测试时被「生成视频抽出的物体点轨迹」提示；在线点跟踪闭环 | ×（点轨迹提示） | × | × | 未明示 | 「物体轨迹 + 在线闭环」 | 中低 |
| **DexMachina** `2505.24853` | functional retargeting：以物体状态跟踪为目标做双臂铰接物体课程学习 | √ | √ | 接触区域（相似性偏置） | 多手 | 与 CHORD/GOTT 同族的迁移范式 | 低中 |
| **HandsOn** `2610.26765` | 基准：5 臂 + **6 手** + 200 资产 + 18,000 人类演示 + 66 任务；最强策略 29.1% | √ 演示 | — | — | 6 手 | 阶段 4 的评测环境可能被它先占标准 | 低（基准） |
| **AAAI-26 hand-agnostic transfer** `2511.10987` | 渐进运动学-动态对齐，unified rewards，73% 迁移成功率 | √ | √ | 接触交互 | hand-agnostic | 「hand-agnostic + 统一奖励」 | 低中 |

---

## 4. Q1：直接撞车 —— 六项条件交集矩阵

行 = 六项条件；列 = 我们 + 5 篇最危险的工作。`√` 完全满足，`△` 部分满足，`×` 不满足。

| 条件 | **本课题** | AAAI-26 | **GOTT** | **DemoMimic** | **CHORD** | **ReContact** |
|---|---|---|---|---|---|---|
| 1 人类 HOI 数据出发 | √ | √ | △（可接人类示范，也接规划/视频） | √ 单条人类演示 | √ 动捕+视频 | √ 人类视频 |
| 2 部署侧无 MANO 预测、无重定向 | √ 设计目标 | **×** | **△ 仅 approach 段重定向** | **√ 推理仅 RGB-D** | **× IK 重定向** | **×** |
| 3 预测未来物体 6D 轨迹 | √ | **√** | ×（给定） | ×（回放单条） | ×（参考轨迹） | × |
| 4 物体侧**软接触区域 + 法向** | √ $R$=10 mm patch + 2-DoF 法向 | ×（二值） | △ 接触区域（无法向） | △ **接触点 + 物体法向** | △ wrench 空间（非几何） | △ **anchor + pressing direction** |
| 5 作为通用 RL 奖励 | √ | √ | √ | √ | √ | √ |
| 6 五指 + 四指统一 | √ Inspire + Allegro | × 仅五指 | **√ XHand/Sharpa/Allegro（+4333）** | × 两种五指 | △ 人形 articulated | × 全身 |

**判定：**

- 六项全 √ 的只有我们自己 → **直接撞车 = 低**。
- 但条件 5 与条件 4 的组合已被 **DemoMimic** 抢先（接触点 + 物表法向 + 接触窗口，真机 71% / 16 物体 / 4 任务 / 2 手）。这意味着：**命题一里「彻底去掉 $R_f$、只靠物体 + 接触也能学出物理抓取」这句话，不再是新意**，而是 DemoMimic 已经证明的事实。
- 条件 6 已被 **GOTT** 抢先 → **「跨异构手型」不能单独当差异化卖点**。

**我们仍然独占的三点（可直接写进 intro）：**

1. **接触表征的粒度是变量**（区域 vs 点），而不是给定常量 —— DemoMimic 固定接触点，GOTT 固定到达点，CHORD 固定 wrench，**没有人把粒度本身当自变量**。
2. **上游是预测出来的**（未来物体轨迹 + 未来接触区域），而不是回放一条人类演示（DemoMimic / CHORD / GOTT 全是后者）。
3. **欠驱动手（Inspire）与四指手（Allegro）共用一套零重定向先验** —— GOTT 三手皆高自由度，Inspire 的耦合关节使「逐关节拟合 MANO」在物理上不可行，这是「零重定向」最硬的检验。

---

## 5. Q2：表征粒度消融 —— 有没有人在同协议里系统比过

**结论：没有。0 篇。**

我把「做过消融」的工作全部列出，看它们到底在比什么：

| 工作 | 消融内容（原文口径） | 是否比「表征粒度」 |
|---|---|---|
| **GOTT** | "ablations on the primitive's observation and reward design and the system's planning modules" `[2610.03861 p2]`；奖励四项 = link-object proximity / opposing contact / lift / object stability `[p4]` | × 比的是观测与奖励项，不是粒度 |
| **DemoMimic** | OURS-AR（去掉法向对齐）、OURS-SCR（去掉接触持续）、OURS-AR,-SCR（只留任务奖励）`[2609.01938 p6]` | × 比的是**有无**某一项奖励，不是区域 vs 点 |
| **CHORD** | 与 ManipTrans（奖励接触力）、DexMachina / SPIDER（奖励接触位置）、HERMES（接触点数阈值）对照 `[2607.00033 p2]` | × 是跨方法对照，不是同方法内粒度阶梯 |
| **ReContact** | 把 CHORD 的 contact-wrench-space 目标插进自己的残差框架做对照 `[2611.02968 p1]` | × |
| **ContactExplorer** | 与「状态新颖度 / 距离新颖度 / 任务先验」三类探索信号对照，5 种手型 `[2603.10971]` | × 比的是探索信号，非接触粒度 |
| **MOTION PRIOR 系（ManipTrans / DexMachina / HERMES / Obj-Dex）** | 各自只固定一种接触奖励形式 | × |

**这给我们两条可直接写进论文的事实性论断：**

1. 现有工作把「接触表征」当作**超参固定的设计选择**，没有任何一篇把它当**自变量**做同协议四臂对照（MANO 跟踪 / 精确点 / 软区域 / 无接触）。
2. 现有工作都在**真值或单条演示**下评估接触奖励，**没有一篇把上游预测噪声作为独立变量**扫过（DemoMimic 只在推理侧噪声下评估 RGB-D 策略，不是接触标签噪声）。

⚠ 需要提醒的风险：这条论断只有在**同物理、同评测、同 seed 数**的前提下成立。我们的四组必须共享同一套环境与判据（当前 `docs/WORK_LOG.md` 里 Allegro 150k v3 四组评估成功 0/3，尚未构成证据，见 §7.2）。

---

## 6. Q3：五篇核心近邻的逐篇深挖（页码 + 英文原句）

### 6.1 PiHand `arXiv:2610.31299`

- **测试时是否需要目标物体轨迹：是。** `[p7]` "The target trajectory is, with equal probability, an original training trajectory or a procedurally generated lift-and-move trajectory."
- **是否依赖 MANO / 是否跑通机器人：都不是，且原文自认。** `[p10]` "all experiments are conducted in simulation with a **single MANO-based hand model**. Transferring PiHand to real robotic hands would be an exciting direction, but it **requires retargeting the prior to a different embodiment** and bridging the gap between simulated and real sensing and actuation."
- **判语**：PiHand 是人类手部**运动合成**（physics-based animation），不是机器人策略；它把「跨本体」明确留作 future work。与我们的关系是**动机引用**，不是竞争。

### 6.2 ConTrack `arXiv:2606.03177`

- **范式：参考跟踪 + 对象约束。** `[p1]` "a reference-tracking policy must **keep objects on their target trajectories** while **preserving demonstrated joint motion and contact timing**."
- **贡献点**：把物体跟踪写成约束、用对偶变量在线调「任务 vs 风格」权衡，并以 adaptive mid-trajectory reset 稳定长程训练。
- **判语**：它优化的是**参考不可同时满足时如何取舍**，前提仍是「重定向参考 + 目标物体轨迹」存在。**不覆盖**：接触表征粒度、非五指手、预测。

### 6.3 EgoCPT `arXiv:2610.17572`

- **输入硬依赖手姿参考。** `[p1]` "**The only inputs to our method are an ego-centric RGB video and a reference hand pose trajectory**, which can be easily obtained through off-the-shelf software or specialized cameras during recording."
- **参考来自 vanilla retargeting。** `[p3]` "$x_t$ can either be the **reference hand poses $x_r$ returned by the vanilla retargeting algorithm**, which may not be physically grounded, or a valid solution obtained from the physics-based optimization."
- **降噪对象是手姿噪声，不是接触标签噪声。** 指标：EgoDex 噪声重建 67.3%，TACO 动捕 92.0%。
- **判语**：它是「更抗噪的**重定向器**」，接触点只是优化变量。**不覆盖**：无手姿参考、接触区域语义、异构手型。

### 6.4 FlowHOI `arXiv:2602.13444`（NeurIPS-26）

- **输出三元组含手姿。** `[p2]` "generates temporally coherent and physically plausible HOI sequences comprising **hand poses, object poses, and hand-object contact states** … can be **retargeted to downstream robotic dexterous hands**."
- **真机是开环、无物体反馈、用 Allegro。** `[p26]` "The refined joint trajectories are executed in an **open-loop** fashion via a standard joint impedance controller on both the Franka arms and the **Allegro Hands** at 1 kHz. Since the execution is open-loop, **no real-time object state feedback** is …"
- **判语**：这是「一个 shared interface 能否跨本体」的**生成式**回答，但落地仍靠重定向 + 开环。我们的差异是**奖励 + 闭环 + 无手姿**。

### 6.5 C2Dex `arXiv:2608.07045`

- **问题陈述与我们同源。** `[p1]` "even given an accurate human trajectory, the morphological and kinematic gap between human and dexterous hands makes it **difficult to preserve task-relevant contacts and local interaction geometry during retargeting**."
- **它给出的共享表示正是我们要借的。** `[p1]` "**stable object-side contacts recovered by aggregating noisy frame-wise observations in the canonical object space**" —— 同时充当轨迹级约束与跨本体迁移目标。
- **判语**：**标签来源级先行工作**（Proposal §3.1.1 已声明借鉴）。差异：C2Dex 的接触是**约束/迁移目标**且测试需要视频；我们是**奖励 + 预测**，测试不需要手工视频。

### 6.6 另外四篇必须引的（补 §3）

- **DemoMimic `2609.01938`**：`[p3]` "focuses on **local interaction geometry, without requiring hand- or object-pose trajectories at inference**"；`[p4]` "This reward encourages contacting hand links to **align their surface normals with the corresponding object surface normals**"；真机 `[p5]` "two types of robotic **five-fingered** hands: Tesollo DF-5F or Sharpa"。
- **GOTT `2610.03861`**：`[p2]` "The primitive uses only local hand-object geometry and proprioceptive history, while a **canonical per-link representation allows the same policy to be shared across hands**"；`[A.7]` "We set is_grasping to true when the **thumb and at least one non-thumb finger** are predicted to be in contact"。
- **CHORD `2607.00033`**：`[p3]` "We begin by **retargeting the hand motion by solving inverse kinematics from human keypoints** to robot configurations"；奖励目标 "rollout object poses track the **reference trajectory**"。
- **ReContact `2611.02968`**：`[p1]` "a residual policy over a frozen whole-body tracker is **rewarded for making contact at planned anchors with forces aligned to the specified directions**"。

---

## 7. Q4：差异化建议

### 7.1 两个硬切入点（都落在 DexYCB/ARCTIC + Inspire/Allegro，工程量可控）

**切入点 1（主线）——「接触表征粒度 × 上游噪声」的同协议二维标定曲面**

- 横轴：表示粒度 4 档（MANO 姿态跟踪 / 精确接触点 / 软区域 $R$=10 mm + 法向 / 无接触）。
- 纵轴：预测噪声 3 档（真值 / 中位数误差 / 上分位误差，从我们自己的预测器实测分布里取，不拍脑袋）。
- 因变量：同协议下的抬升成功率（≥10 cm 持续）、接触保持率、法向误差、切向自由度使用率。
- 为什么难被抢：需要**同一环境、同一判据、同一 seed** 跑满 12 格；GOTT / DemoMimic / CHORD 的实验矩阵里没有这一维，他们要做等于重做整套协议。
- 为什么有价值：直接回答「软区域的切向自由度到底买到多少抗噪」，这是**可证伪的定量结论**，而 DemoMimic 只能给「有 AR 比没 AR 好」。

**切入点 2（防守）——欠驱动 Inspire 与四指 Allegro 的零重定向共用**

- GOTT 三种手全是高自由度；Inspire 的耦合/欠驱动关节让「逐关节拟合 MANO」物理上不可行，这正是「零重定向」最强的证明场景。
- 落地只需：同一套 $p_{pad}/n_{pad}$ + 同一接触奖励，两个 hand 配置各跑一遍，报「不改一行奖励代码」。
- 若这条成立，`GOTT` 的 78.7% 与我们的对比就不是同一命题：**他们证明「高自由度手之间可共享」，我们证明「欠驱动手不需要先被拟合成人手」**。

### 7.2 现在最该修的事（不改就会被审稿人抓）

- `docs/WORK_LOG.md` 2026-11-23 的 Allegro 150k v3：四组评估成功 **0/3**，训练期成功事件 0～2 次。**目前没有任何一组的物理成功证据**，所以「命题一」在数据上还站不住。在拿到 ≥60% 持续抬升 ≥10 cm 之前，不要写 related work 的对比结论。
- soft-region 组 v2→v3 的 `mean(abs(a))` 从 0.3870 涨到 **0.5219**，no-contact-control 从 0.6777 涨到 **0.9082** —— 动作幅度反而变大，与「软区域释放切向自由度、动作更平滑」的假设方向相反，需要先查清是被奖励项拉动还是评估 seed 差异。

### 7.3 改写后的贡献声明（建议直接用）

> 我们把「跨本体接触先验」的**表征粒度**当作自变量，而不是设计常量：在同一物理引擎、同一评测协议、同一随机种子下，系统比较**人手姿态跟踪、精确接触点、软接触区域（patch + 法向）、无接触**四种接口在**真值与预测噪声两档输入**下的物理可执行边界；并证明一套完全不含 MANO 的物体轨迹 + 软接触先验可以在**欠驱动五指手（Inspire）与四指手（Allegro）之间零重定向共用**。

配套的「不宣称」清单（继续沿用 Proposal §3.2，并新增两条）：

- 不宣称首次用接触奖励替代手姿跟踪 —— DemoMimic（`2609.01938`）已做；
- 不宣称首次跨异构手型共享策略 —— GOTT（`2610.03861`）与 One Hand to Rule Them All（`2602.16712`）已做。

---

## 8. 风险登记表

| 风险 | 触发条件 | 等级 | 应对动作 |
|---|---|---|---|
| DemoMimic 被判为「已解决命题一」 | 审稿人指出 AR+SCR 接触奖励 + 无位姿推理 | **高** | related work 首段点名；把差异锁死在「粒度是自变量」+「上游含预测」+「欠驱动四指」 |
| GOTT 抢占「跨异构」 | 审稿人指出 XHand/Sharpa/Allegro 已统一 | **高** | 差异锁死在 「Inspire 欠驱动 + 零重定向 + 无手姿参考」；引用其 78.7% vs 51.7% 数字说明其依赖 canonical per-link 表示 |
| CHORD 抢占「接触空间作奖励」 | wrench 空间引导 + 82.12% 基准 | 中高 | 差异：wrench 是不可见几何量、需 IK 重定向；我们是物体表面几何 patch |
| ReContact 抢占「锚点 + 方向奖励」 | 全身接触先例 | 中 | 差异：手指 vs 全身、区域 vs 锚点、软 patch 切向自由 |
| X-Reset 抢占「demo 只当先例、策略无手姿」 | reset 分布先例 | 中 | 差异：接触表征缺失、单一 22-DoF 手 + 夹爪 |
| 提案四臂消融被评「工程堆砌」 | 无预测噪声维度 | 中 | 噪声档位必须来自我们预测器实测分布，并给每条曲线标注「这个点证明什么」 |
| Inspire 上跑不通 | 欠驱动耦合导致接触奖励梯度失效 | 中 | 先做 $p_{pad}/n_{pad}$ 可达性核查，再上 PPO；保留阶段 0 的纯运动学结论作为对照 |

---

## 9. 参考文献（本次核对过的）

| # | 工作 | ID | 会期 |
|---|---|---|---|
| 1 | Learning Object-Centric Motion Priors from Human for Robotic Dexterous Manipulation | `2611.05979` | AAAI-26 **Oral** |
| 2 | DemoMimic: One Demonstration, Many Objects | `2609.01938` | arXiv (Stanford) |
| 3 | GOTT: Object-centric Dexterous Manipulation with a Reusable Cross-Embodiment Primitive | `2610.03861` | arXiv (Amazon FAR/UCSD) |
| 4 | CHORD: Learning Dexterous Manipulation Using Contact Wrench Guidance | `2607.00033` | arXiv (NVIDIA) |
| 5 | ReContact | `2611.02968` | arXiv |
| 6 | X-Reset | `2609.35715` | arXiv (Applied Intuition) |
| 7 | PiHand | `2610.31299` | arXiv (MPI) |
| 8 | ConTrack | `2606.03177` | arXiv |
| 9 | EgoCPT | `2610.17572` | arXiv |
| 10 | FlowHOI | `2602.13444` | **NeurIPS-26** |
| 11 | C2Dex | `2608.07045` | RA-L 投稿 |
| 12 | Obj-Dex: Object-Centric Dexterous Manipulation from Human Motion Data | `2411.04005` | **CoRL-24** |
| 13 | ContactExplorer | `2603.10971` | arXiv |
| 14 | One Hand to Rule Them All (OHRA) | `2602.16712` | **RSS-26** |
| 15 | Dex4D | `2602.15828` | **CoRL-26** |
| 16 | DexFormer 2.0 | `2611.20273` | arXiv |
| 17 | OATH | `2610.14379` | arXiv |
| 18 | EaDex | `2606.03268` | CoRL-26 预印本 |
| 19 | Morphometric Imitation | `2609.28660` | arXiv |
| 20 | DexTaG | `2609.33882` | arXiv |
| 21 | FoLD | `2609.33551` | arXiv |
| 22 | SurgFlow | `2609.33237` | arXiv |
| 23 | OmniContact | `2606.26201` | **CoRL-26** |
| 24 | HandsOn | `2610.26765` | arXiv |
| 25 | ManipTrans | `2503.21860` | **CVPR-25** |
| 26 | ViViDex / DexPolicy | `2404.15709` / `2610.00360` | 2024 / 2026 |
| 27 | HOP | `2409.08273` | 2024 |
| 28 | DexMachina | `2505.24853` | 2025 |
| 29 | HERMES | `2508.20085` | 2025 |
| 30 | Dexterous Manipulation Transfer via Progressive Kinematic-Dynamic Alignment | `2511.10987` | **AAAI-26** |

---

## 10. 未决项（需你拍板或补料）

1. **GOTT 的 reach specification 是否可以来自我们的预测器**：GOTT 明确接受 "VLM-guided, future-aware planning, external models, or demonstrations" 作为接触区域来源。若我们的预测器只做「未来物体轨迹 + 接触区域」，**GOTT 可以直接当我们的下游执行器**。这是我们最需要主动表态的边界：要么引用它并声明差异，要么把它作为 baseline 之一。
2. **Stage 1 的 1M × 3 seeds 终审什么时候能出数**：在拿到 ≥60% 之前，§7 的所有差异化论证都只有文献侧证据，没有我方实测支撑。
3. **ARCTIC 的铰接任务是否进 Stage 2**：GOTT 无 ARCTIC，CHORD 有铰接；若我们做 ARCTIC（开盒/笔记本），这是第三条独占线，但工作量翻倍。