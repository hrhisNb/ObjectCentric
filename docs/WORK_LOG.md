# ObjectCentric 工作日志

> 记录实际发生的数据处理、实测数字与产物路径。倒序，新在上。

> **最新实验状态（2026-12-06）**
> - **M1.8.1（6D 位姿门控 + 平滑超调衰减 `HOLD_OVERSHOOT_DECAY_RATE = 12.0` + `500k` 步预算）已完成全部两级闭环闯关，在 20 种子 SE(2) 随机初态下首次实现 `soft-region` 全面领先 `exact-point`、`paper-Rf` 与 `no-contact-control` 的干净无穿模、正立不翻碗、不冲顶完整闭环**：
>   - **微调与 4 道预检全绿**：在 M1.8 基础上将持续保持超调衰减斜率由 `8.0` 收紧为处处光滑的 `12.0`（原 `16.0` 与 `>0.12 m` 硬截断因误伤 Inspire 开环加速段被预检门拦截，改用 `12.0` 后三组反事实景观 100% PASS）；`.venv-ppo` **55/55 OK**、`.venv-spider` **14/14 OK**、`preflight_ppo_contact.py` **`pass=true`**（吞吐 `2023 / 2382 sps`）。
>   - **第一关（Allegro + `contact-prior` 固定初态 500k，3 局）双组 `GO=True` 全面通关**：
>     - **`exact-point`**：**3/3 (100.0%)** 零掉落，最大离地抬升 **`308.7 mm`**，离地姿态误差 **`11.8°`**，终态/峰值倾角 **`28.3° / 39.4°`**，手-碗穿透 **`1.25 / 0.00 mm`**，力闭合 **`87.0` 步 (`cos=0.984`)**，局均 **`476.9 分`**；
>     - **`soft-region`**：**3/3 (100.0%)** 零掉落，最大离地抬升 **`345.0 mm`**，离地姿态误差 **`12.8°`**，终态/峰值倾角 **`18.5° / 22.4°`**，手-碗穿透 **`0.00 / 0.00 mm`**，力闭合 **`87.0` 步 (`cos=0.984`)**，局均 **`479.4 分`**（关键帧目视 5 组中最稳整正立）。
>   - **第二关（Allegro + `contact-prior` 标准随机初态 SE(2) 500k，四组 × 20 种子）**：
>     - **`soft-region`（全面领跑）**：**20/20 (100.0%)** `[83.9%, 100.0%]`，零掉落，最大离地抬升 **`340.1 mm`**（极窄区间 **`[330.5, 357.7]`**，无冲顶），离地姿态误差 **`16.2°`**（20 局最大仅 `18.4°`），终态/峰值倾角 **`43.3° / 44.6°`**（20 局最大仅 `50.5° <= 60°`），手-碗穿透 **`1.04 / 0.00 mm`**，力闭合 **`86.0` 步 (`cos=0.999`, `82.7 N`)**，局均 **`421.5 分`**，`train_succ = 1,091` 次；
>     - **`exact-point`**：**20/20 (100.0%)** `[83.9%, 100.0%]`，但 SE(2) 随机化下缺乏 `R=10 mm` 切向柔顺容错，收敛较慢（`train_succ = 273` 次，仅 `soft-region` 的 `1/4`），出现明显冲顶与侧翻（`max_air_lift = 617.7 mm`、`max_tilt = 90.4°`、`rot_err = 32.5°`、`ep_rew = 243.4`）；
>     - **`paper-Rf`**：**0/20 (0.0%)** `[0.0%, 16.1%]`，离地仅 `17.0` 步、`31.4 mm`；
>     - **`no-contact-control`**：**0/20 (0.0%)** `[0.0%, 16.1%]`，离地仅 `7.5` 步、`31.7 mm`，`opp_steps = 0.0`。

---

## 2026-12-06 星期日 · M1.8.1：平滑超调衰减（`k=12.0`）+ 500k 步 Allegro 两级闭环全通关（`soft-region` 20/20 全面领跑）

### 做了什么

1. **平滑超调衰减标定（`D:\ObjectCentric\sim\ppo_contact_env.py`、`tools/test_ppo_contact_env.py`）**：
   - 预检门实测表明 `k=16.0` 及 `>0.12 m` 硬截断会因 Inspire 开环加速段短暂超前（`max_over = 158.8 mm`）破坏 `inspire/contact-prior` 的 `lift30 > lift15` 严格单调性；改用处处光滑、无魔数阶跃的 `HOLD_OVERSHOOT_DECAY_RATE = 12.0`（保留 `HOLD_OVERSHOOT_DEADBAND_M = 0.06`），全部 4 道预检门 100% PASS（`.venv-ppo` 55/55 OK、`.venv-spider` 14/14 OK、`preflight_ppo_contact.py` `pass=true`、三组 6 轨迹反事实景观全通过）。
2. **两级闭环 500k 训练与 20 种子评估**：
   - 第一关固定初态 500k（`exact-point` / `soft-region`）双双大比分通过抬升+防翻转双硬门禁（`GO=True`），随后推进第二关标准随机初态 SE(2) 四组 × 500k × 20 种子完整同协议消融。

### 第一关（固定初态 500k，3 局）与第二关（标准随机初态 SE(2) 500k，20 局）实测全表

> 统计口径：成功率括号内为 95% Wilson CI（%）；离地步数为评估回合中位数（步）；最大离地抬升为离地步内质心最大抬升中位数及 `[min, max]`（mm）；离地参考姿态误差为离地步相对参考 $\hat{R}_t$ 测地角均值在回合上的中位数 / 最大值（deg）；终态倾角 / 回合峰值倾角为世界 $+Z$ 倾角中位数（deg）；手-碗穿透为全评估最大单步穿透 / 单回合 p95 中位数（mm）；跨指/手-地穿透与峰值力矩为全评估最大值（mm / N·m）；只读力闭合为步数中位数 / 离地反向余弦中位数 / 离地最小侧对捏力中位数（N）；奖励分项为全评估步均值（分/步）与占 `R_total` 占比（%）。

| 关卡 / 奖励组（500k 步） | 成功率 (%) `[95% Wilson CI]` | 掉落 (局) | 离地步数 (步) | 最大离地抬升中位 `[min, max]` (mm) | 离地参考姿态误差中位 / 最大 (deg) | 终态 / 峰值倾角中位 (deg) | 手-碗穿透 最大 / p95 (mm) | 跨指 / 手-地穿透最大 (mm) | 峰值力矩 (N·m) | 力闭合步数 / 余弦 / 对捏力 (N) | `R_o` / `R_f` / `R_geom` / `R_bin` / `R_succ` / `R_total` (分/步；括号为占比%) | `train_succ` (次) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| **第一关 `exact-point`** (固定, 3局) | **3/3 (100.0%)** `[43.9%, 100.0%]` | 0 | 81.0 | **308.7** `[308.7, 308.7]` | **11.8 / 11.8** | **28.3 / 39.4** | **1.25 / 0.00** | 1.40 / 0.00 | 3.00 | **87.0 / 0.984 / 93.2** | `0.876(18.4) / 0.0(0.0) / 0.878(18.4) / 0.777(16.3) / 2.238(46.9) / 4.769` | 2,659 |
| **第一关 `soft-region`** (固定, 3局) | **3/3 (100.0%)** `[43.9%, 100.0%]` | 0 | 83.0 | **345.0** `[345.0, 345.0]` | **12.8 / 12.8** | **18.5 / 22.4** | **0.00 / 0.00** | 2.46 / 0.00 | 3.00 | **87.0 / 0.984 / 79.9** | `0.799(16.7) / 0.0(0.0) / 1.052(21.9) / 0.738(15.4) / 2.205(46.0) / 4.794` | 1,972 |
| **第二关 `paper-Rf`** (随机, 20局) | **0/20 (0.0%)** `[0.0%, 16.1%]` | 0 | 17.0 | 31.4 `[27.9, 33.3]` | 24.2 / 28.5 | 58.4 / 60.4 | 5.08 / 1.45 | 1.55 / 0.00 | 3.00 | 22.0 / 0.699 / 17.4 | `0.155(10.5) / 0.944(64.0) / 0.0(0.0) / 0.376(25.5) / 0.0(0.0) / 1.475` | 0 |
| **第二关 `exact-point`** (随机, 20局) | **20/20 (100.0%)** `[83.9%, 100.0%]` | 0 | 81.0 | 617.7 `[557.6, 638.1]` | 32.5 / 35.6 | 90.2 / 90.4 | 1.26 / 0.00 | 2.25 / 0.00 | 3.00 | 83.5 / 0.956 / 89.2 | `0.357(14.7) / 0.0(0.0) / 0.627(25.8) / 0.485(19.9) / 0.966(39.7) / 2.434` | 273 |
| **第二关 `soft-region`** (随机, 20局) | **20/20 (100.0%)** `[83.9%, 100.0%]` | 0 | 82.0 | **340.1** `[330.5, 357.7]` | **16.2 / 18.4** | **43.3 / 44.6** | **1.04 / 0.00** | **1.03 / 0.00** | 3.00 | **86.0 / 0.999 / 82.7** | `0.652(15.5) / 0.0(0.0) / 0.941(22.3) / 0.662(15.7) / 1.961(46.5) / 4.215` | 1,091 |
| **第二关 `no-contact-control`** (随机, 20局) | **0/20 (0.0%)** `[0.0%, 16.1%]` | 0 | 7.5 | 31.7 `[28.7, 32.5]` | 25.8 / 33.7 | 58.6 / 61.4 | 3.72 / 0.47 | 0.00 / 3.13 | 3.00 | 0.0 / 0.000 / 0.0 | `0.177(100.0) / 0.0(0.0) / 0.0(0.0) / 0.0(0.0) / 0.0(0.0) / 0.177` | 0 |

### 双视角 MP4 四步自检与关键帧实地目视核验（全部 101 帧、`1280×480`、H.264、非静帧）

- 第一关 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m181_overshoot12_prior_fixedreset_s0_steps500k\exact-point\policy_rollout.mp4`（349.6 KB，帧差均值 `2.29`；目视确认 `t=75, 100` 稳定高悬回正至 `20°–25°`、碗口朝上、无扣翻无穿模）
- 第一关 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m181_overshoot12_prior_fixedreset_s0_steps500k\soft-region\policy_rollout.mp4`（309.2 KB，帧差均值 `1.89`；目视确认 `t=75, 100` 稳定高悬仅 `15°–20°` 轻倾，拇指入腔+外侧三指整齐扣合，5 组中形态最稳整）
- 第二关 `paper-Rf`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m181_overshoot12_prior_randreset_s0_steps500k\paper-Rf\policy_rollout.mp4`（384.2 KB，帧差均值 `2.77`；目视确认全程未离地且推翻碗身卧倒桌面）
- 第二关 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m181_overshoot12_prior_randreset_s0_steps500k\exact-point\policy_rollout.mp4`（328.7 KB，帧差均值 `2.42`；目视确认 `t=50..100` 冲顶且发生严重侧翻/近扣翻，无夹飞穿模）
- 第二关 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m181_overshoot12_prior_randreset_s0_steps500k\soft-region\policy_rollout.mp4`（306.2 KB，帧差均值 `1.80`；目视确认 `t=50, 75, 100` 稳步悬空、碗口斜朝右上方 `45°–55°` 未扣翻、无冲顶无肉眼穿模）
- 第二关 `no-contact-control`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m181_overshoot12_prior_randreset_s0_steps500k\no-contact-control\policy_rollout.mp4`（395.5 KB，帧差均值 `3.65`）

---

## 2026-12-06 星期日 · M1.8：6D 参考位姿门控与持续保持调制（第一关验证与 No-Go 精确诊断）

### 做了什么

1. **6D `contact_track_gate` 与姿态强化 $R_o$（`D:\ObjectCentric\sim\ppo_contact_rewards.py`）**：
   - 删除 `contact_track_gate` 在 `ref_displacement_m <= 0.02` 时的无条件 `1.0` 豁免，升级为 6D 位姿门控 `exp(-8 * max(0, pos_err - 0.03)) * exp(-1.5 * max(0, rot_err - 0.50))`（默认 `rot_error_rad=0.0` 向后兼容）；
   - 将 `object_follow_reward` 乘性核姿态配比由 `(1.5 + 0.5 * s_rot)` 升级为 `(0.6 + 1.4 * s_rot)`（满分仍 `2.0`，90° 侧翻上限压至 `0.6`）。
2. **去缓冲期抢跑与 6D 持续保持调制（`D:\ObjectCentric\sim\ppo_contact_env.py`）**：
   - 新增模块常量 `MIN_LIFT_PHASE_REF_DISP_M = 0.02`、`MAX_SUCCESS_ROT_ERROR_RAD = 0.5 * np.pi`、`HOLD_OVERSHOOT_DEADBAND_M = 0.06`；
   - `step()` 中要求 `ref_disp > 0.02` 且 `rot_err <= pi/2` 才允许计入悬空成功保持，持续保持奖调制为 `4.0 * max(0, cos(rot_err)) * exp(-8 * max(0, overshoot_m - 0.06))`（完全基于 $SE(3)$ 参考位姿，零世界 $+Z$ 硬编码），向 `info` 新增只读 `rot_error_deg`。
3. **姿态评估遥测补齐与视频选种修复（`D:\ObjectCentric\tools\train_ppo_contact.py`）**：
   - 单局与汇总新增 `max_tilt_deg` 与 `mean_airborne_rot_error_deg`（mean/median/max）；新增 `select_video_episode_index()` 按 `(success, not dropped, episode_reward, final_lift_m)` 选代表性视频局，并兼容 `--fixed-reset` 与 `--no-randomize-reset` 别名。
4. **TDD 单元测试（`tools/test_ppo_contact_rewards.py`、`tools/test_ppo_contact_env.py`）**：
   - 先红后绿新增 6D 门控衰减、缓冲期禁抢跑、>90° 翻转禁成功、120° 倾斜参考位姿通用性回归及高回报视频选种单元测试。

### 开训前 4 道强制预检门（100% PASS）

- `.venv-ppo` 全量单元测试：**55 / 55 OK**（20.45 s）；
- `.venv-spider` 接触几何单测（`tools.test_object_contact`）：**14 / 14 OK**（0.58 s）；
- `tools.preflight_ppo_contact`（`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`，**`"pass": true`**）：双手 3 s 静置漂移 `4.66e-14 / 3.58e-14 mm`（0 接触）；20 种子 SE(2) `pad_err = 2.51e-13 / 1.62e-13 mm`、`rf_t0 = 2.10`、`rf_spread < 2e-15`；奖励耗时 `37.66 / 37.93 µs`；8-env 吞吐 **`2611.3 / 2703.6 sps`**；
- 三组 6 轨迹反事实奖励景观（`--landscape-only`）：`allegro/spider`（`lift15 - floor_pin = +111.7 ~ +117.5`）、`allegro/contact-prior`（`+271.7 ~ +279.0`）、`inspire/contact-prior`（`+152.6 ~ +153.2`），均通过 `pen <= 4.0 mm` 与严格单调性硬断言。

### 第一关实测（Allegro + `contact-prior` 固定初态 300k，3 局）与 M1.7 同口径对比

> 统计口径：成功率括号内为 95% Wilson CI（%）；离地步数为评估回合中位数（步）；最大离地抬升为离地步内质心最大抬升中位数及 `[min, max]`（mm）；离地参考姿态误差为离地步内相对参考 $\hat{R}_t$ 测地角均值在回合上的中位数 / 最大值（deg）；终态倾角与回合峰值倾角为世界 $+Z$ 倾角中位数（deg）；穿透为全评估最大单步穿透 / 单回合 p95 中位数（mm）；力矩为峰值手指力矩最大值（N·m）；只读力闭合为整回合步数中位数 / 离地步反向余弦中位数 / 离地步最小侧对捏力中位数（N）。

| 阶段 / 奖励组（固定初态, 3局） | 成功率 (%) `[95% Wilson CI]` | 掉落 (局) | 离地步数 (步) | 最大离地抬升中位 `[min, max]` (mm) | 离地参考姿态误差中位 / 最大 (deg) | 终态倾角 / 回合峰值倾角中位 (deg) | 手-碗穿透 最大 / p95 (mm) | 跨指 / 手-地穿透最大 (mm) | 峰值力矩 (N·m) | 力闭合步数 / 余弦 / 对捏力 (N) | `R_o` / `R_geom` / `R_bin` / `R_succ` / `R_total` (分/步；括号为占比%) | `train_succ` (次) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| M1.7 `exact-point` (对照) | 3/3 (100.0%) `[43.9%, 100.0%]` | 0 | 86.0 | 325.4 `[325.4, 325.4]` | 121.4 (回放) | 90.2 / 120.6 (回放) | 1.36 / 0.00 | 0.45 / 0.00 | 3.00 | 87.0 / 0.962 / 71.1 | `0.632(12.4) / 0.906(17.8) / 0.767(15.0) / 2.790(54.8) / 5.095` | 1,763 |
| M1.7 `soft-region` (对照) | 3/3 (100.0%) `[43.9%, 100.0%]` | 0 | 87.0 | 383.3 `[383.3, 383.3]` | 169.8 (回放) | 116.8 / 176.9 (回放) | 0.82 / 0.00 | 2.11 / 0.00 | 3.00 | 87.0 / 0.974 / 64.8 | `0.553(11.5) / 0.793(16.6) / 0.656(13.7) / 2.790(58.2) / 4.793` | 1,907 |
| **M1.8 `exact-point`** | **3/3 (100.0%)** `[43.9%, 100.0%]` | 0 | 83.0 | 484.6 `[484.6, 484.6]` | **17.4 / 17.4** | **33.0 / 39.9** | **0.00 / 0.00** | 1.09 / 0.00 | 3.00 | **86.0 / 0.999 / 89.2** | `0.474(14.4) / 0.616(18.7) / 0.506(15.4) / 1.692(51.5) / 3.288` | 668 |
| **M1.8 `soft-region`** | **3/3 (100.0%)** `[43.9%, 100.0%]` | 0 | 72.0 | **311.3** `[311.3, 311.3]` | 47.1 / 47.1 | 73.4 / 98.3 | **1.50 / 0.00** | 2.82 / 0.00 | 3.00 | 72.0 / 0.789 / 55.2 | `0.465(17.0) / 0.848(31.1) / 0.530(19.4) / 0.883(32.4) / 2.726` | 19 |

### 第一关 No-Go 逐 10 步遥测与关键帧目视诊断（未跑第二关）

- **`exact-point`（姿态彻底正立，仅末段未刹停超调）**：
  - `t=1..100` 全程 `rot_err = 11.0°–29.7°`、`tilt = 12.3°–39.9°`，关键帧（`t=0, 25, 50, 75, 100`）目视确认拇指内壁 + 食/中指外壁对捏稳固、碗口全程朝上无扣翻、无肉眼可见穿模；
  - 唯一不达 Go 门禁项：`t=70` 到达 `349.9 mm`（`Rs=3.88, Ro=1.23` 峰值）后，`t=80..100` 仍保持 `lagZ = +17.2 -> +13.9 mm` 缓慢上行至 `484.6 mm`（`over = 175.1 mm`，此时 `Rs` 仍有 `+1.38/步`），300k 步内未把末段 `action_z` 刹停归零。
- **`soft-region`（高度精准停在 311 mm，但训练成功样本少导致后段未稳姿）**：
  - `t=60..100` 稳稳停在 `211.6 -> 307.2 -> 303.8 -> 278.8 mm`（`over = 0.0 mm`），但 300k 内 `train_succ` 仅 `19` 次，策略在 `t=70..90` 仍发生侧倾（`rot_err = 48.9° -> 96.1°`、`tilt = 68.1° -> 100.9°`，`t=90` 触发 `Rs = 0.00` 后 `t=100` 回调至 `54.7°`），关键帧确认 `t=75, 100` 明显侧挂失去正立姿态。

### 双视角 MP4 四步自检与关键帧核验（全部 101 帧、`1280×480`、H.264、非静帧）

- 第一关 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m18_6dpose_antiwindup_prior_fixedreset_s0_steps300k\exact-point\policy_rollout.mp4`（337.4 KB，帧差均值 `2.41`）
- 第一关 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m18_6dpose_antiwindup_prior_fixedreset_s0_steps300k\soft-region\policy_rollout.mp4`（398.9 KB，帧差均值 `3.10`）

---

> **历史实验状态（2026-12-02）**
> - **M1.7（归一化乘性 $R_o$ + 全自由度手腕/手指抗积分饱和 + 伺服滞后本体观测补齐）已完成两级闭环闯关，Allegro 在干净无穿模物理下首次跑通四组完整同协议消融闭环**：
>   - **机制修复与开训前 4 道门禁全绿**：`sim/ppo_contact_rewards.py` 升级 `object_follow_reward` 为位移推进度 $\eta_{\text{pos}} \times (1.5 + 0.5 s_{\text{rot}})$ 归一化乘性核并扩展 `build_observation` 至 `3*nu + 28` 维（纳入归一化 `ctrl_target - qpos`）；`sim/ppo_contact_env.py` 统一对全自由度执行前后双夹紧抗积分饱和（手腕位置 `±0.035 m`、手腕旋转 `±0.25 rad`、手指 `±0.10 rad`）并暴露只读 `wrist_lag_z_mm`。`.venv-ppo` 单测 **52/52 OK**、`.venv-spider` **14/14 OK**、`preflight_ppo_contact.py` **`pass=true`**（吞吐 `2584 / 3139 sps`）、三组 6 轨迹反事实景观 100% PASS。
>   - **第一关（Allegro + `contact-prior` 固定初态 300k，3 局）**：`exact-point` 与 `soft-region` 双双 **3/3 (100.0%)** 零掉落通关（离地 `86–87` 步、最大离地抬升 `325.4 / 383.3 mm`、手-碗穿透 `p95 = 0.00 mm / max = 0.82–1.36 mm`、力闭合 `87` 步、`opp_cos = 0.962–0.974`），大比分通过 Go 门禁。
>   - **第二关（Allegro + `contact-prior` 标准随机初态 300k，四组 × 20 种子）**：
>     - **`exact-point`**：**20/20 (100.0%)** (`[83.9%, 100.0%]`)，零掉落，离地 `87.0` 步，最大离地抬升中位数 **`457.7 mm`**（`[411.9, 497.9]`），全 20 局手-碗穿透 **`max = 0.00 mm / p95 = 0.00 mm`**，力闭合 `85.5` 步、`opp_cos = 0.976`、`pinch = 101.2 N`；
>     - **`soft-region`**：**20/20 (100.0%)** (`[83.9%, 100.0%]`)，零掉落，离地 `87.0` 步，最大离地抬升中位数 **`267.0 mm`**（`[254.4, 285.0]`），手-碗穿透 **`max = 2.36 mm / p95 = 0.00 mm`**，力闭合 `85.0` 步、`opp_cos = 0.893`、`pinch = 70.6 N`；
>     - **`paper-Rf`**：**0/20 (0.0%)** (`[0.0%, 16.1%]`)，离地仅 `16.0` 步、`34.4 mm`；
>     - **`no-contact-control`**：**0/20 (0.0%)** (`[0.0%, 16.1%]`)，离地仅 `8.0` 步、`30.7 mm`，`opp_steps = 0.0`。
>     - 全部 6 段双视角 `1280×480` 101 帧 H.264 MP4 已通过四步自检与关键帧目视核验，待用户最终目视验收视频。

---

## 2026-12-02 星期三 · M1.7：归一化乘性 $R_o$ + 手腕抗积分饱和 + 伺服滞后观测补齐与 Allegro 两级闭环闯关

### 做了什么

1. **归一化位移门控 $R_o$ 与本体伺服滞后观测（`D:\ObjectCentric\sim\ppo_contact_rewards.py`）**：
   - 重写 `object_follow_reward(..., origin_position, origin_rotation)` 为 $R_o = \eta_{\text{pos}} \cdot (1.5 + 0.5 s_{\text{rot}})$，其中 $\eta_{\text{pos}} = \operatorname{clip}((d_0 - d)/\max(d_0, 0.05), 0, 1)$、$s_{\text{rot}} = \operatorname{clip}(1 - \theta/(\pi/2), 0, 1)$，彻底消除原地歪碗套利与空中倾斜倒扣位移分，同时保持无 `origin` 时的局部基础核向后兼容。
   - 扩充 `build_observation(...)` 新增 `ctrl_targets` 与 `ctrl_lag_scale` 参数，在 `joint_vel_norm` 紧后方拼接归一化伺服滞后 `ctrl_lag_norm`（切片 `[2*nu:3*nu]`），总观测维度升级为 `3*nu + 28`（Inspire `82` 维 / Allegro `94` 维），保持末尾 `obs[-15:]` SE(2) 不变块位置不变。
2. **全自由度（手腕 + 手指）抗积分饱和与观测接线（`D:\ObjectCentric\sim\ppo_contact_env.py`）**：
   - 新增模块常量 `MAX_WRIST_POS_LAG_M = 0.035`、`MAX_WRIST_ROT_LAG_RAD = 0.25`，在 `BowlContactEnv.__init__` 构造 `self.max_ctrl_lag` 并将 `self._obs_dim` 更新为 `3 * self.model.nu + 28`。
   - 在 `step()` 的 `mj_step` 循环前后统一对全自由度 `self._ctrl_target` 执行抗积分饱和夹紧并写入 `self.data.ctrl[:]`，向 `info` 新增只读诊断字段 `wrist_lag_z_mm`（不参与奖励或成功门）；`_observation()` 传入 `self._ctrl_target` 与 `self.max_ctrl_lag`。
3. **TDD 单元测试更新（`tools/test_ppo_contact_rewards.py`、`tools/test_ppo_contact_env.py`）**：
   - 先红后绿新增防原地歪碗套利、平举零旋转兼容、94 维滞后观测、reset 滞后归零及全自由度抗积分饱和（含压桌 30 步反转 4 步内抬升回弹）测试。

### 开训前 4 道强制预检门（100% PASS）

- `.venv-ppo` 全量单测：**52 / 52 OK**（17.07 s）；
- `.venv-spider` 接触几何单测（`tools.test_object_contact`）：**14 / 14 OK**（0.48 s）；
- `tools.preflight_ppo_contact`（`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`，**`pass = true`**）：双手 3 s 静置漂移 `4.66e-14 / 3.58e-14 mm`（0 接触）；20 种子 SE(2) `pad_err = 2.51e-13 / 1.62e-13 mm`、`rf_t0 = 2.10`、`rf_spread < 2e-15`；奖励耗时 `36.12 / 36.27 µs`；8-env 吞吐 **`2583.5 / 3139.4 sps`**；
- 三组 6 轨迹反事实奖励景观（`--landscape-only`）：`allegro/spider`（`lift15 - floor_pin = +213.6 ~ +219.2`）、`allegro/contact-prior`（`+290.5 ~ +298.0`，`floor_pin` 的 `R_o_sum = 0.79`）、`inspire/contact-prior`（`+257.8 ~ +258.5`）全部通过 `pen <= 4.0 mm` 与单调性硬断言。

### 第一关（固定初态 300k，3 局）与第二关（标准随机初态 300k，20 局）实测全表

> 统计口径：成功率括号内为 95% Wilson 置信区间（%）；离地步数为评估回合中位数（步）；最大离地抬升为完全离地步内质心最大抬升中位数及 `[min, max]` 区间（mm）；终态倾角为末帧中位数（deg）；手-碗穿透为全评估最大单步穿透与单回合 p95 中位数（mm）；跨指/手-地穿透与峰值力矩为全评估最大值（mm / N·m）；只读力闭合三项为整回合 `opposed_closure` 步数中位数（步）、离地步内 `opposition_cos` 中位数与离地步内最小侧对捏力 `min(f_thumb, f_other)` 中位数（N）；奖励分项为全评估步均值（分/步）与占 `R_total` 百分比（%）。

| 关卡 / 奖励组 | 成功率 (%)（95% Wilson CI） | 掉落 (局) | 离地步数 (步) | 最大离地抬升中位 `[min, max]` (mm) | 终态倾角 (deg) | 手-碗穿透 最大 / p95 (mm) | 跨指 / 手-地穿透最大 (mm) | 峰值力矩 (N·m) | 力闭合步数 / 余弦 / 对捏力 (N) | `R_o` / `R_f` / `R_geom` / `R_bin` / `R_succ` / `R_total` (分/步；括号为占比%) | `train_succ` (次) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| **第一关 `exact-point`** (固定, 3局) | **3/3 (100.0%)** `[43.9%, 100.0%]` | 0 | 86.0 | **325.4** `[325.4, 325.4]` | 90.2 | **1.36 / 0.00** | 0.45 / 0.00 | 3.00 | 87.0 / 0.962 / 71.1 | `0.632(12.4) / 0.000(0.0) / 0.906(17.8) / 0.767(15.0) / 2.790(54.8) / 5.095` | 1,763 |
| **第一关 `soft-region`** (固定, 3局) | **3/3 (100.0%)** `[43.9%, 100.0%]` | 0 | 87.0 | **383.3** `[383.3, 383.3]` | 116.8 | **0.82 / 0.00** | 2.11 / 0.00 | 3.00 | 87.0 / 0.974 / 64.8 | `0.553(11.5) / 0.000(0.0) / 0.793(16.6) / 0.656(13.7) / 2.790(58.2) / 4.793` | 1,907 |
| **第二关 `paper-Rf`** (随机, 20局) | **0/20 (0.0%)** `[0.0%, 16.1%]` | 0 | 16.0 | 34.4 `[24.8, 40.8]` | 65.2 | 5.85 / 2.00 | 0.80 / 1.30 | 3.00 | 46.0 / 0.795 / 24.7 | `0.112(7.9) / 0.925(64.8) / 0.000(0.0) / 0.390(27.3) / 0.000(0.0) / 1.428` | 0 |
| **第二关 `exact-point`** (随机, 20局) | **20/20 (100.0%)** `[83.9%, 100.0%]` | 0 | 87.0 | **457.7** `[411.9, 497.9]` | 72.2 | **0.00 / 0.00** | 2.02 / 1.06 | 3.00 | **85.5 / 0.976 / 101.2** | `0.699(14.0) / 0.000(0.0) / 0.728(14.6) / 0.663(13.3) / 2.896(58.1) / 4.986` | 1,774 |
| **第二关 `soft-region`** (随机, 20局) | **20/20 (100.0%)** `[83.9%, 100.0%]` | 0 | 87.0 | **267.0** `[254.4, 285.0]` | 87.3 | **2.36 / 0.00** | 1.95 / 0.00 | 3.00 | **85.0 / 0.893 / 70.6** | `0.626(12.7) / 0.000(0.0) / 0.703(14.2) / 0.662(13.4) / 2.948(59.7) / 4.938` | 1,636 |
| **第二关 `no-contact-control`** (随机, 20局) | **0/20 (0.0%)** `[0.0%, 16.1%]` | 0 | 8.0 | 30.7 `[28.4, 33.8]` | 60.1 | 1.90 / 0.00 | 1.80 / 3.21 | 3.00 | 0.0 / 0.000 / 0.0 | `0.169(100.0) / 0.000(0.0) / 0.000(0.0) / 0.000(0.0) / 0.000(0.0) / 0.169` | 0 |

### 双视角 MP4 四步自检与关键帧核验（全部 101 帧、`1280×480`、H.264、像素帧差均值 > 0.5）

- 第一关 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m17_normro_antiwindup_prior_fixedreset_s0_steps300k\exact-point\policy_rollout.mp4`（407.9 KB，帧差均值 `3.36`）
- 第一关 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m17_normro_antiwindup_prior_fixedreset_s0_steps300k\soft-region\policy_rollout.mp4`（325.3 KB，帧差均值 `2.98`）
- 第二关 `paper-Rf`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m17_normro_antiwindup_prior_randreset_s0_steps300k\paper-Rf\policy_rollout.mp4`（415.9 KB，帧差均值 `3.17`）
- 第二关 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m17_normro_antiwindup_prior_randreset_s0_steps300k\exact-point\policy_rollout.mp4`（367.2 KB，帧差均值 `2.79`，关键帧确认真实内外对捏悬空举起、零穿模）
- 第二关 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m17_normro_antiwindup_prior_randreset_s0_steps300k\soft-region\policy_rollout.mp4`（397.7 KB，帧差均值 `3.30`，关键帧确认真实内外对捏悬空举起、零穿模）
- 第二关 `no-contact-control`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m17_normro_antiwindup_prior_randreset_s0_steps300k\no-contact-control\policy_rollout.mp4`（279.5 KB，帧差均值 `2.14`）

---

> **历史实验状态（2026-12-01）**
> - **M1.6（路线 C：纯接触协同核 + 远/中节过滤 + `--pregrasp-mode {spider, contact-prior}` 串行对照）已完成 C-1 与 C-2 第一关，触发 Go/No-Go 门禁（未进 C-2 第二关）**：
>   - **接口提纯与物理验证全绿**：`sim/ppo_contact_rewards.py` 升级为纯几何内外协同核（`broad 0.35 + near 0.65 * align`，`0.5*(r_in+r_out) + r_in*r_out`）；`sim/ppo_contact_env.py` 修复 `_hand_object_contacts()` 排除手掌/基座/基节误判，新增独立只读力闭合遥测（不进奖励/成功门），手腕旋转步长放宽至 `0.10 rad`，新增零 IK/零 MANO 闭式 `--pregrasp-mode contact-prior` 并升级 `_robot_follow_reward()` 线性+Slerp 插值。单测 **49/49**（`.venv-ppo`）+ **14/14**（`.venv-spider`）、`preflight_ppo_contact.py`（`pass=true`）及三组 6 轨迹反事实景观（`allegro/spider`, `allegro/contact-prior`, `inspire/contact-prior`）**100% PASS**。
>   - **Step C-1（`spider` 原初态，Allegro 固定初态 300k，3 局）**：协同核显著促成真实力闭合（`opposed_closure_steps = 79 / 85`、`mean_opp_cos = 0.620 / 0.852`、`pinch = 24.7 / 68.7 N`、`ho_pen <= 2.91 mm`），但两组成功率均为 **0/3**（`max_air_lift = 20.2 / 47.1 mm`、`train_succ = 0`），按路线 C 触发**分支 2（C-1 证伪）**。
>   - **Step C-2 第一关（`contact-prior` 预抓取，Allegro 固定初态 300k，3 局）**：`soft-region` 以几乎零穿透（`max_ho_pen = 0.57 mm, p95 = 0.00 mm, self_pen = 0.14 mm`）实现 **`88/100` 步稳定力闭合**（`cos = 0.85–1.00`, `103–213 N` 对捏），`exact-point` 实现 **`89/100` 步力闭合**（`cos = 0.973`, `pinch = 105 N`），但两组成功率仍为 **0/3**（`train_succ = 0`），按门禁停止未进第二关。逐 10 步诊断定位新瓶颈：**策略已完全学会下探与无穿模力闭合捏碗，但 `t=30..100` 停在 `pdz = -95 ~ -118 mm` 侧倾碗 `24°` 蹭 `R_o ≈ 0.58–0.66 / 步`（总分 `129–139`），增量位置控制在纯随机探索下未跨过“从下探反转为连续向上抬升 100 mm”的动作切换门槛**。

---

## 2026-12-01 星期二 · M1.6（路线 C）：纯接触接口提纯 + C-1（原初态证伪）/ C-2（接触法向预抓取）串行对照

### 做了什么

1. **纯接触奖励协同核（`D:\ObjectCentric\sim\ppo_contact_rewards.py`）**：
   - 将 `contact_reward` 单指核收紧近场并保留远场梯度（`broad = 0.35*(1-tanh(3d))`, `near = 0.65*(1-tanh(25d))`），内外侧聚合升级为协同核 `0.5*(r_inner + r_outer) + r_inner * r_outer`（满分仍 `2.0`），不引入任何力或任务先验；`object_follow_reward`、`contact_track_gate` 与 `+15/+4` 成功门保持 100% 不变。
2. **远/中节接触过滤、只读力闭合遥测与双模式预抓取（`D:\ObjectCentric\sim\ppo_contact_env.py`）**：
   - `_hand_object_contacts()` 中 `thumb_and_other` 仅统计手指远/中节（排除 `palm`、`*_base`、`_2`、`_thumb_3`），保持原二值语义不加力/余弦门槛；`hand_object` 仍覆盖全部手部几何体。
   - 新增独立只读 `_grasp_closure_telemetry()`（经 `mj_contactForce` 汇总世界系 `thumb_force_n` / `other_finger_force_n` / `opposition_cos` / `opposed_closure` 写入 `info`，绝不参与奖励或成功门）。
   - 手腕旋转步长 `action_scale[3:6]` 从 `0.05` 放宽至 `0.10 rad`；新增 `pregrasp_mode`（`spider` / `contact-prior`）与零 IK/零 MANO 闭式 `_compute_analytic_pregrasp_q()`；`_robot_follow_reward()` 缓冲期对 `q_ref`、`palm_pos` 线性插值并对 `palm_rot` 做 Slerp 插值。
3. **测试、诊断与训练脚本同步升级**：
   - `tools/test_ppo_contact_rewards.py` 与 `tools/test_ppo_contact_env.py` 按 TDD 先红后绿新增协同核、远/中节过滤、只读力闭合遥测及 `contact-prior` 双手静置/SE(2)/四模式同观测测试；
   - `tools/train_ppo_contact.py` 与 `tools/diagnose_ppo_grasp.py` 接入 `--pregrasp-mode` 与只读力闭合诊断汇总字段。

### 验证闸门实测（全部 PASS）

- 单元测试：`.venv-ppo` **49/49 OK**；`.venv-spider` `tools.test_object_contact` **14/14 OK**。
- 预检门（`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`，`pass=true`）：3 s 静置漂移 `4.66e-14 / 3.58e-14 mm`（0 接触）；20 种子 SE(2) `pad_err = 2.51e-13 / 1.62e-13 mm`、`rf_t0 = 2.10`、`rf_spread = 1.33e-15 / 8.88e-16`；奖励耗时 `40.61 / 40.24 µs`；8-env 吞吐 **`2217.7 / 2285.0 sps`**。
- 三组 6 轨迹反事实景观（`--landscape-only`）全部满足单调性、`lift15 - floor_pin > 100` 与 `pen <= 4.0 mm` 硬断言：
  - `allegro / spider`：`real_lift_30cm` 离地 `78` 步、`341.7 mm`、`ho_pen=0.51 mm`、`opp_steps=71`、`opp_cos=0.837`、`lift15 - floor_pin = +232.0 ~ +242.6`；
  - `allegro / contact-prior`：`real_lift_30cm` 离地 `81` 步、`333.2 mm`、`ho_pen=0.14 mm`、`opp_steps=71`、`opp_cos=0.874`、`lift15 - floor_pin = +280.3 ~ +288.1`；
  - `inspire / contact-prior`：`real_lift_30cm` 离地 `76` 步、`308.9 mm`、`ho_pen=0.00 mm`、`opp_steps=77`、`opp_cos=0.973`、`lift15 - floor_pin = +246.5 ~ +247.2`。

### Step C-1 与 Step C-2 第一关实测对比（Allegro 固定初态 `--no-randomize-reset`，300k 步，`eval_episodes=3`）

> 统计量定义：成功率括号内为 95% Wilson CI；离地步数为评估回合中位数（步）；最大离地抬升为完全离地步内质心抬升中位数（mm）；倾角为末帧中位数（deg）；穿透为全评估最大单步穿透（mm）与单回合 p95 中位数（mm）；力矩为峰值手指力矩最大值（N·m）；力闭合诊断三项分别为整回合 `opposed_closure` 步数中位数、离地步内 `opposition_cos` 中位数与离地步内最小侧夹持力 `min(f_thumb, f_other)` 中位数（N，无离地步记 `0.0`）。

| 阶段 / 预抓模式 / 奖励组 | 成功率（95% Wilson CI） | 离地步数（步） | 最大离地抬升（mm） | 终态倾角（deg） | 手-碗穿透 最大 / p95（mm） | 跨指 / 手-地穿透最大（mm） | 峰值力矩（N·m） | 力闭合步数 / `opp_cos` / 对捏力（N） | `R_o` / `R_geom` / `R_bin` / `R_succ` / `R_total` | `train_succ` |
|---|---|---:|---:|---:|---|---:|---:|---|---|---:|
| **C-1 `spider` · `exact-point`** | **0/3** (`0%`, `[0%, 56.1%]`) | 5.0 | 20.2 | 32.2 | `2.85 / 0.21` | `1.25 / 0.00` | 3.00 | `79.0` / `0.620` / `24.7` | `0.234 / 0.500 / 0.476 / 0.000 / 1.209` | 0 |
| **C-1 `spider` · `soft-region`** | **0/3** (`0%`, `[0%, 56.1%]`) | 17.0 | 47.1 | 72.3 | `2.91 / 1.47` | `0.00 / 0.00` | 3.00 | `85.0` / `0.852` / `68.7` | `0.001 / 0.646 / 0.493 / 0.000 / 1.140` | 0 |
| **C-2 `contact-prior` · `exact-point`** | **0/3** (`0%`, `[0%, 56.1%]`) | 4.0 | 18.5 | 24.9 | `4.26 / 0.00` | `0.00 / 0.00` | 3.00 | `89.0` / `0.973` / `105.0` | `0.368 / 0.456 / 0.465 / 0.000 / 1.289` | 0 |
| **C-2 `contact-prior` · `soft-region`** | **0/3** (`0%`, `[0%, 56.1%]`) | 0.0 | 0.0（总抬升 `16.6`） | 24.1 | `0.57 / 0.00` | `0.14 / 0.00` | 3.00 | `88.0` / `0.000`（离地0步；触地期 `0.85–1.00`） / `0.0` | `0.406 / 0.540 / 0.446 / 0.000 / 1.392` | 0 |

### Go/No-Go 逐 10 步物理日志诊断（未进 C-2 第二关）

- **C-1 证伪**：协同核在 `spider` 原初态下已将力闭合从 M1.5 的未闭合提升至 `79–85` 步，但因未达 `>= 2/3` 成功与 `>= 100 mm` 离地抬升，按路线 C 进入 C-2。
- **C-2 第一关关键发现**（`seed=10000` 逐 10 步回放）：
  - `soft-region` 在 `t=10` 已下探至 `pdz = -79.4 mm`，`t=20..100` 持续保持 **`88/100` 步真实对捏力闭合**（`ft = 138–213 N`, `fo = 103–159 N`, `cos = 0.85–1.00`, `ho_pen = 0.00 mm`），`exact-point` 亦保持 **`89/100` 步力闭合**（`cos = 0.73–0.96`）；
  - 然而 `t=30..100` 手腕始终停在 `pdz = -95 ~ -118 mm` 未向上抬升，仅靠把碗倾斜 `24°`（质心抬升 `15 mm`）即每步拿到 `R_o = 0.51–0.66`，叠加 `t=1..20` 学到的强烈向下增量控制与 `train_succ = 0`，纯随机探索未越过“从下探反转为连续上提 100 mm”的动作切换门槛。

### 双视角 MP4 视频产物（均已校验 `1280×480`、101 帧、H.264、非静帧）

- C-1 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m16_c1_spider_fixedreset_s0_steps300k\exact-point\policy_rollout.mp4`（386.1 KB，帧差均值 `2.75`）
- C-1 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m16_c1_spider_fixedreset_s0_steps300k\soft-region\policy_rollout.mp4`（332.7 KB，帧差均值 `2.21`）
- C-2 `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m16_c2_prior_fixedreset_s0_steps300k\exact-point\policy_rollout.mp4`（307.6 KB，帧差均值 `1.69`）
- C-2 `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m16_c2_prior_fixedreset_s0_steps300k\soft-region\policy_rollout.mp4`（266.6 KB，帧差均值 `1.43`）

---

> **历史实验状态（2026-11-30）**
> - **M1.5 内存层物理去穿模重构已完成，穿透彻底清零，但第一关触发 Go/No-Go 门禁（未进第二关）**：
>   - 内存编译层（`sim/pad_contact.py`）完成 18 片 FPS-Voronoi 视觉凸分解、补齐基座碰撞盒、启用手-物/手-地/物-地原生广相与跨指自碰撞、手指伺服限幅 `3.0 N·m` / `gain=40` / `armature=0.02`；`sim/ppo_contact_env.py` 新增手指抗积分饱和（`±0.10 rad`）、`<= 4.0 mm` 穿透硬门禁与 `1280×480` 左右双视角渲染；密集奖励公式 100% 冻结未改。
>   - **验证闸门全绿**：单测 **46/46**（`.venv-ppo`）+ **14/14**（`.venv-spider` `test_object_contact`）全过；`preflight_ppo_contact.py` 双手四道门禁全绿（8-env 吞吐 `2755 / 3118 sps`）；6 条真物理轨迹（含 `adversarial_crush`）全部通过 `<= 4.0 mm` 穿透与单调性硬断言（`real_lift_30cm` 实测离地 `341.7 mm`、手-碗穿透仅 `0.51 mm`）。
>   - **第一关（固定初态 300k，3 局）**：穿透从 `23.9–28.5 mm` 暴降至 **`p95 = 0.00 mm`、最大 `1.47–3.29 mm`**（自穿透 `0.89–1.17 mm`、穿地 `0.00 mm`、峰值力矩 `3.00 N·m`），但两组成功率均为 **0/3**（训练期成功事件均 `0` 次），严格按 Go/No-Go 门禁停在第一关未跑第二关，待人工查验双视角 MP4 并决策下一步探索破局方案。

---

## 2026-11-30 星期一 · M1.5：内存层物理去穿模重构、穿透硬门禁与第一关闭环验证

### 做了什么

1. **内存编译层物理契约重构（`D:\ObjectCentric\sim\pad_contact.py`）**：
   - 新增 `@lru_cache(maxsize=8)` 的 `_build_visual_convex_tiles(..., n_tiles=18)`，对 `right_visual` 网格执行 3D FPS-Voronoi 薄片凸分解并按原总质量换算等效密度，在 `MjSpec` 内存副本中替换 SPIDER 虚胖 `convex/0..8.obj`（第三方原始文件零修改）。
   - 补齐 Allegro 5 个掌指/拇指基座碰撞盒与 Inspire 1 个拇指中节碰撞盒；清空旧 `<pair>`，统一启用手-物/手-地/物-地原生广相掩码（`margin=1.2 mm`、`solref=[0.02,1.0]`、`solimp=[0.98,0.999,0.0005,0.5,2.0]`）与跨指自碰撞显式 `<pair>`，`iterations=20, impratio=2.0`。
   - 手腕 6 轴限幅 `±150 N`，手指执行器设 `gainprm=40, biasprm=-40/-4, forcerange=±3.0 N·m`，手指关节 `armature=0.02`。
2. **环境抗积分饱和、穿透门禁与双视角渲染（`D:\ObjectCentric\sim\ppo_contact_env.py`）**：
   - 修复 `_object_geom` 掩码排除 `right_object_visual`；手指伺服增加 `MAX_FINGER_CTRL_LAG_RAD = 0.10 rad` 前后双夹紧抗积分饱和；因 `margin=1.2 mm` 使接触激活界增至 `2.4 mm`，将 `PREGRASP_CLEARANCE_BY_HAND["allegro"]` 从 `0.070` 微调至 `0.075 m` 以保证 3 s 静置零接触。
   - 新增 `_contact_penetrations_mm()` 单次遍历提取手-碗/手-手/手-地穿透深度（mm）与峰值手指力矩（N·m）；将成功与持续保持门禁收紧为 `thumb_and_other and floor_contacts==0 and ho_pen<=4.0 and self_pen<=4.0`（密集奖励公式 100% 冻结未改）。
   - `render()` 升级为 `1280×480` 左右双视角同步拼接（左外侧 `az=140°, el=-22°` + 右内腔 `az=-40°, el=-35°`）。
3. **测试、诊断与评估升级**：
   - `tools/test_ppo_contact_env.py` 新增 4 项回归测试（执行器限幅/惯量/20 种子零自穿透、抗积分饱和 `<=0.10 rad`、穿透 `>4 mm` 禁成功、双视角 `1280×480` 渲染）；`tools/diagnose_ppo_grasp.py` 新增第 6 条 `adversarial_crush` 对抗死攥轨迹与 `<=4.0 mm` 穿透硬断言；`tools/train_ppo_contact.py` 新增全套穿透与力矩统计字段。

### 验证闸门实测（全部 PASS）

- 单元测试：`.venv-ppo` **46/46 OK**；`.venv-spider` `tools.test_object_contact` **14/14 OK**。
- 预检门（`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`，`pass=true`）：双手 3 s 静置漂移 `4.66e-14 / 3.58e-14 mm`（零接触）；20 种子 SE(2) `p_pad` 偏移 `2.51e-13 / 1.53e-13 mm`、`R_f` 极差 `2.28e-8 / 1.65e-9`；奖励耗时 `39.4 / 39.8 µs`；8-env 吞吐 **`2754.5 / 3118.3 sps`**。
- 6 条真物理轨迹（Allegro）：`real_lift_15cm` 离地 `193.5 mm`（`max_ho_pen=0.51 mm`）、`real_lift_30cm` 离地 `341.7 mm`（`max_ho_pen=0.51 mm`）、`adversarial_crush` 全力死攥 `max_ho_pen=1.10 mm, max_self_pen=1.57 mm, max_torque=3.0 N·m`；三组 `lift15 - floor_pin = +234.3 ~ +241.1`，全部过硬断言。

### 第一关实测（固定初态 `--no-randomize-reset`，Allegro 300k，`eval_episodes=3`）与穿透前后对比

| 阶段 / 奖励组 | 成功率（95% Wilson CI） | 离地步数中位（步） | 最大离地抬升（mm）中位 / 最大 | 末帧倾角（deg） | 手-碗穿透（mm）中位 / p95 / 最大 | 跨指自穿透最大（mm） | 手-地穿透最大（mm） | 峰值手指力矩（N·m） | `R_o` / `R_geom` / `R_bin` / `R_succ` / `R_total` |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| M1-Fix 历史参考（旧物理） | 3/3 (100%) | 87–89 | 357.9–492.2 | 136.7–155.5 | 最大 **23.9–28.5**（严重穿模） | **15.7–17.6** | **14.5** | **34–66** | 含穿模锁死借力 |
| **M1.5 `exact-point`** | **0/3** (`0%`, `[0%, 56.1%]`) | 0.0 | 0.0 / 0.0（总抬升 `21.5`） | 26.0 | `3.29` / **`0.00`** / **`3.29`** | **0.89** | **0.00** | **3.00** | `0.286 / 0.763 / 0.505 / 0.000 / 1.554` |
| **M1.5 `soft-region`** | **0/3** (`0%`, `[0%, 56.1%]`) | 2.0 | 16.3 / 16.3（总抬升 `16.8`） | 26.2 | `1.47` / **`0.00`** / **`1.47`** | **1.17** | **0.00** | **3.00** | `0.313 / 0.814 / 0.513 / 0.000 / 1.639` |

### Go/No-Go 阻塞诊断（未跑第二关）

- 穿透与力矩问题已 100% 根除，且开环 `real_lift_30cm` 证明新物理下可无穿模离地举起 `341.7 mm`；但去掉 500 N 穿模粘连借力后，从 `+75 mm` 高空靠随机探索完成「掌部降足 `-70 mm` + 拇指入碗内壁 + 对捏上提」的难度上升，两组在 300k 内 **`train_success_events = 0`**，未见过 `+15/+4` 成功信号，停在掌部仅降 `-35 mm`、拇指距目标 `33–43 mm` 撬歪碗 `26°` 蹭 `155–164` 分的次优盆地。

### 产物（绝对路径，两段均为 `1280×480`、101 帧、H.264 非静帧）

- `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m15_cleanphys_fixedreset_s0_steps300k\exact-point\policy_rollout.mp4`（`378.8 KB`，帧均差 `2.40`）
- `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m15_cleanphys_fixedreset_s0_steps300k\soft-region\policy_rollout.mp4`（`362.5 KB`，帧均差 `2.18`）

---

## 2026-11-30 星期一 · M1-Fix 与 Allegro 两级闯关（固定初态 3/3 + 随机初态三组 20/20 满贯）

### 做了什么

1. **奖励与环境修正（`sim/ppo_contact_rewards.py`、`sim/ppo_contact_env.py`）**：
   - `contact_reward` 改为内外对握平衡加权 `[0.50, 0.25, 0.25]`（`thumb / index / middle`，满分仍 `2.0`）。
   - `object_follow_reward` 升级为相对初态静止的净增量得分：`min(2.0, max(0.0, 2.0 * (active - passive)))`，基础核 $b = 1.5\exp(-4\|p-\hat{p}\|) + 0.5\exp(-2\|\log(\hat{R}^\top R)\|)$（躺地不动恒为 `0.0`）。
   - `contact_track_gate` 升级为三维无特化门控：`ref_disp <= 0.02` 时为 `1.0`，否则 `exp(-8 * max(0, pos_err - 0.03))`（去除 Z 轴特化与 0.3 高保底），并同时门控 `geometry_term`、`binary_term` 与 `paper-Rf` 的 `follow_term`。
   - 接近+合拢缓冲期 `approach_control_steps` 从 `15` 增至 `30`（`0.90 s`）；成功保持奖励对齐至首次 `+15.0`、后续每步 `+4.0`（维持 `thumb_and_other and floor_contacts == 0` 严苛判据）。
2. **训练与诊断工具（`tools/train_ppo_contact.py`、`tools/diagnose_ppo_grasp.py`）**：
   - 新增 `--no-randomize-reset` 开关；PPO 调整为 `lr=2e-4, n_steps=256, batch_size=256, n_epochs=8, gamma=0.98, gae_lambda=0.95, target_kl=0.03`，并在 `evaluation.json` 记录 `n_updates` 与 `final_policy_std`。
   - 重写 `reward_landscape()` 为 5 条真实物理前滚序列（`untouched / air_guitar_rf / floor_pin / real_lift_15cm / real_lift_30cm`）并加严格单调与 `+100` 边际硬断言。
3. **验证闸门**：单测 **42/42 OK**；`preflight_ppo_contact.py` 全绿（奖励耗时 `38.3 µs`，8-env 吞吐 `2476 / 2494 sps`）；5 条真物理轨迹全过硬断言（`real_lift_15cm` 实测离地 `195.0 mm`，`real_lift_30cm` 离地 `345.0 mm`，三组总分差 `lift15 - floor_pin = +251.0 ~ +259.6`）。

### 第一关实测（固定初态 `--no-randomize-reset`，Allegro 300k，`eval_episodes=3`）

| 奖励组 | 成功率（95% Wilson CI） | 离地步数中位 | 最大离地抬升（mm）中位 / 最大 | 末帧倾角（deg） | `R_o` | `R_geom` | `R_bin` | `R_succ` | `R_total` | `n_updates` (梯度步) | `final_std` | 曲线前/中/后斜率（分/100k） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `exact-point` | **3/3** (`100%`, `[43.9%, 100%]`) | 87.0 | 492.2 / 492.2 | 155.5 | 0.303 | 0.661 | 0.611 | 3.070 | 4.644 | 1176 (`9408`) | 0.966 | `+58.6 / +260.2 / +154.5` |
| `soft-region` | **3/3** (`100%`, `[43.9%, 100%]`) | 89.0 | 357.9 / 357.9 | 136.7 | 0.563 | 0.986 | 0.797 | 3.070 | 5.417 | 1176 (`9408`) | 0.968 | `+101.8 / +188.0 / +118.1` |

### 第二关实测（标准随机初态 `randomize_reset=True`，Allegro 300k，`eval_episodes=20`）

| 奖励组 | 成功率（95% Wilson CI） | 掉碗 | 离地步数中位 | 最大离地抬升（mm）中位 / 最大 | 末帧倾角（deg）中位 / 最大 | `R_o` | `R_f` | `R_geom` | `R_bin` | `R_succ` | `R_total` | `n_updates` (梯度步) | `final_std` | 曲线前/中/后斜率（分/100k） |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `paper-Rf` | **20/20** (`100%`, `[83.9%, 100%]`) | 0 | 83.0 | 350.9 / 426.7 | 34.5 / 76.7 | 0.345 | 0.874 | 0.000 | 0.580 | 2.768 | 4.566 | 1174 (`9392`) | 0.972 | `+43.0 / +233.1 / +100.4` |
| `exact-point` | **20/20** (`100%`, `[83.9%, 100%]`) | 0 | 88.0 | 326.7 / 332.5 | 48.0 / 60.9 | 0.638 | 0.000 | 0.821 | 0.780 | 3.048 | 5.288 | 1176 (`9408`) | 0.978 | `+69.1 / +168.7 / +155.5` |
| `soft-region` | **20/20** (`100%`, `[83.9%, 100%]`) | 0 | 87.0 | 388.8 / 395.1 | 40.0 / 62.2 | 0.554 | 0.000 | 0.985 | 0.781 | 2.950 | 5.270 | 1176 (`9408`) | 0.971 | `+59.4 / +283.7 / +141.3` |
| `no-contact-control` | **0/20** (`0%`, `[0.0%, 16.1%]`) | 0 | 0.0 | 0.0 / 0.0 | 22.8 / 22.9 | 0.407 | 0.000 | 0.000 | 0.000 | 0.000 | 0.407 | 1145 (`9160`) | 0.907 | `+20.5 / +12.1 / +3.6` |

### 产物（绝对路径，6 段 MP4 均已验为 101 帧 H.264 非静帧）

- 第一关总目录：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1fix_fixedreset_s0_steps300k`
  - `exact-point/policy_rollout.mp4`（seed `10000`，101 帧，`h264`，`165.4 KB`）
  - `soft-region/policy_rollout.mp4`（seed `10000`，101 帧，`h264`，`156.0 KB`）
- 第二关总目录：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1fix_randreset_s0_steps300k`
  - `paper-Rf/policy_rollout.mp4`（seed `10019`，101 帧，`h264`，`142.6 KB`）
  - `exact-point/policy_rollout.mp4`（seed `10015`，101 帧，`h264`，`138.2 KB`）
  - `soft-region/policy_rollout.mp4`（seed `10006`，101 帧，`h264`，`139.5 KB`）
  - `no-contact-control/policy_rollout.mp4`（seed `10012`，101 帧，`h264`，`120.6 KB`）

---

## 2026-11-30 星期一 · M0 基建补账 + M1（方案 1A）Allegro 300k 闭环验证与断点诊断

### 做了什么

1. **M0.1–M0.3**：初始化本地 Git 仓库（`.gitignore` + 基线 commit `84c4e12`）；补录 `ppo_contact_allegro_geomfix_s0_steps300k` 伪抬升复核；修订 `research.md` §3.1.4 / §3.2 / §4；收紧 `sim/ppo_contact_env.py` 成功判据为 `thumb_and_other and floor_contacts == 0`；在 `tools/train_ppo_contact.py` 评估中新增 `airborne_steps`、`max_airborne_lift_mm`、`final_tilt_deg`。
2. **M1.1–M1.3**：新增 `approach_control_steps = 15`（0.45 s）参考时钟缓冲与 `paper-Rf` 掌部位置线性插值；升级 `object_follow_reward` 为双尺度 $R_o = (0.5e^{-2d}+0.5e^{-12d})(1+e^{-2\theta})$；新增无任务特化门控 `contact_track_gate`（`ref_lift > 0.02 m` 时 `0.3 + 0.7*exp(-5*z_lag)`）；统一 PPO 超参为 `n_steps=512, batch_size=512, n_epochs=5, gamma=0.98, gae_lambda=0.95, target_kl=0.02`。
3. **验证闸门**：单测 **41/41 OK**；`tools/preflight_ppo_contact.py` 四道门禁全绿（Inspire / Allegro 20 种子 `p_pad` 偏移 `1.79e-13 / 1.58e-13 mm`、`R_f` 极差 `3.19e-7 / 1.65e-9`、奖励耗时 `42.3 / 43.2 µs`、8-env 吞吐 `3150 / 3421 sps`）；反事实 100 步总分（档位 1→2→3）：`paper-Rf` `336.1→433.7→549.0`、`exact/soft` `272.4→381.7→539.0`、`no-contact` `81.4→162.6→239.0`。
4. **M1.4 训练与评估**：在 Allegro 上运行四组 × `300,000` 步（`n_envs=8, seed=0, eval_episodes=20`），输出至 `D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1_buffer_gate_s0_steps300k\<reward-mode>\`。

### 实测结果（20 种子评估，`n_envs=8, seed=0`）

| 奖励组 | 成功率（95% Wilson CI） | 离地步数中位（步） | 最大离地抬升（mm）中位 / 最大 | 末帧倾角（deg）中位 / 最大 | `R_o` | `R_f` | `R_geom` | `R_bin` | `R_succ` | `R_total` | `approx_kl`（均/末） | `clip_frac`（均/末） | 训练成功事件 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paper-Rf` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 0.0 | 0.00 / 0.00 | 2.22 / 2.23 | 0.814 | 1.864 | 0.000 | 0.000 | 0.000 | 2.677 | 0.020 / 0.017 | 0.188 / 0.190 | 0 |
| `exact-point` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 0.0 | 0.00 / 2.84 | 18.80 / 29.31 | 0.835 | 0.000 | 0.785 | 0.567 | 0.000 | 2.188 | 0.023 / 0.028 | 0.217 / 0.284 | 3 |
| `soft-region` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 0.5 | 2.10 / 4.50 | 17.08 / 30.74 | 0.824 | 0.000 | 0.810 | 0.557 | 0.000 | 2.191 | 0.022 / 0.027 | 0.215 / 0.272 | 1 |
| `no-contact-control` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 0.0 | 0.00 / 0.00 | 2.22 / 2.23 | 0.814 | 0.000 | 0.000 | 0.000 | 0.000 | 0.814 | 0.021 / 0.029 | 0.204 / 0.262 | 0 |

### Go/No-Go 断点诊断（`seed=10000` 逐 10 步物理轨迹）

- **PPO 优化已正常**：四组 `approx_kl ≈ 0.020–0.023`、`clip_fraction ≈ 0.19–0.22`、`explained_variance = 0.977–0.994`，排除了过更新与价值拟合问题。
- **接触组新断点（未形成真实对捏即提前吃满 `R_bin`，且门控下限 `0.45` + 双尺度静止 `R_o=0.814` 仍留有贴地套利空间）**：
  - `exact-point` / `soft-region` 在第 10 步成功下降 `-64 mm` 触碗，但第 20–50 步仅中指近目标（`d_middle = 0.3–21.7 mm`），**拇指与食指指腹距真实对捏目标仍差 `44–82 mm`**（`soft-region` 拇指法向对齐仅 `0.36–0.47`），却因 `thumb_and_other` 不检查接触位置/方向而全程拿满 `R_bin`；未形成对捏力闭合，上提时仅将碗掀歪（`exact-point` 第 30–40 步 `tilt=55°`、`fCon=5`）随即复压桌面（末帧 `palm_dZ = -71.1 / -115.1 mm`）。
  - `paper-Rf` 放弃前 15 步下探，第 10 步即上抬 `palm_dZ = +29.5 mm`、全程 `hCon=0` 凌空跟踪参考手掌，靠 `R_f (1.864) + 静止 R_o (0.814) = 2.677/步` 躺赢。

### 产物（绝对路径，四段 MP4 均已验为 101 帧 H.264 非静帧）

- 实验总目录：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1_buffer_gate_s0_steps300k`
- `paper-Rf`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1_buffer_gate_s0_steps300k\paper-Rf\policy_rollout.mp4`（seed `10010`，101 帧，`h264`，`78.0 KB`，帧均差 `0.67`）
- `exact-point`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1_buffer_gate_s0_steps300k\exact-point\policy_rollout.mp4`（seed `10010`，101 帧，`h264`，`153.4 KB`，帧均差 `1.47`）
- `soft-region`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1_buffer_gate_s0_steps300k\soft-region\policy_rollout.mp4`（seed `10016`，101 帧，`h264`，`131.4 KB`，帧均差 `1.20`）
- `no-contact-control`：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_m1_buffer_gate_s0_steps300k\no-contact-control\policy_rollout.mp4`（seed `10010`，101 帧，`h264`，`71.2 KB`，帧均差 `0.99`）
- 预检门报告：`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`

---

## 2026-11-29 星期日 · 阶段 3（补录）：Allegro 300k × 20 种子四组闭环验证与伪抬升复核

### 做了什么

1. 锁定阶段 3 干净奖励协议：关闭 `R_smooth`（`0.0`），保持固定 100 控制步不早终止，成功奖励改为首次达成 `+10.0` + 持续保持 `+0.5/步`。
2. 扩充 `tools/train_ppo_contact.py` 评估集至 `20` 个留出随机种子（`10000..10019`），新增 95% Wilson CI、抬升分布与分项每步奖励汇总，并单次重放导出完整 101 帧 H.264 MP4。
3. 仅在 Allegro 上运行四组 × `300,000` 步（`n_envs=8, seed=0`），输出至独立目录 `D:\ObjectCentric\data\experiments\ppo_contact_allegro_geomfix_s0_steps300k\<reward-mode>\`。

### 实测结果（20 种子评估，`n_envs=8, seed=0`）

| 奖励组 | 成功率（95% Wilson CI） | 最大抬升（mm）均值 / 中位 `[min, max]` | 末帧抬升（mm）均值 / 中位 `[min, max]` | `R_o` | `R_f` | `R_geom` | `R_bin` | `R_succ` | `R_total`（/步） | 训练期成功事件 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `paper-Rf` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 5.23 / 5.25 `[4.26, 7.07]` | -2.90 / -2.81 `[-3.62, -2.49]` | 0.279 | 1.739 | 0.000 | 0.967 | 0.000 | 2.985 | 6 |
| `exact-point` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 30.19 / 30.21 `[25.97, 32.51]` | 29.88 / 30.21 `[25.37, 32.51]` | 0.263 | 0.000 | 1.571 | 0.947 | 0.000 | 2.781 | 21 |
| `soft-region` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 13.63 / 12.84 `[10.98, 20.40]` | -0.66 / -1.93 `[-3.17, 15.29]` | 0.266 | 0.000 | 1.621 | 0.949 | 0.000 | 2.835 | 6 |
| `no-contact-control` | **0/20** (`0.0%`, `[0.0%, 16.1%]`) | 0.01 / 0.01 `[0.01, 0.01]` | -0.00 / -0.00 `[-0.00, 0.01]` | 0.280 | 0.000 | 0.000 | 0.000 | 0.000 | 0.280 | 0 |

### 复核发现与根因诊断

- **伪抬升假象核实**：`exact-point` 看似 `30.2 mm` 的中位质心抬升并非真正离地抓取，复核确认实为碗体侧翻 **`71.7°`** 立在地面（`airborne_steps = 0/100`、`final_floor_con = 3`、`palm_dz = -133.9 mm`）。
- **四组集体锁死“按碗贴地”根因**：
  1. Allegro 初始掌部额外抬高 `+70 mm`（下探合拢需 `10–15` 步），而参考时钟从 `t=0` 立刻起算，手未抓稳参考碗已飞升至 `+124–313 mm`；
  2. $R_o = \exp(-10 d)$ 落入指数尾部（多抬 1 cm 仅增 `+0.0068/步`），而贴地按碗可无风险拿 `R_geom + R_bin ≈ 2.6/步`，使贴地局部最优严格压倒抬升；
  3. PPO `n_steps=128`（1024 buffer）配 `n_epochs=10` 引发过更新（`approx_kl=0.055–0.071`、`clip_fraction=0.40–0.50`），且 `gamma=0.95` 视野偏短。

### 产物（绝对路径）

- 实验总目录：`D:\ObjectCentric\data\experiments\ppo_contact_allegro_geomfix_s0_steps300k`
- 四段 101 帧 H.264 视频：`paper-Rf/policy_rollout.mp4`、`exact-point/policy_rollout.mp4`、`soft-region/policy_rollout.mp4`、`no-contact-control/policy_rollout.mp4`（均位于上述目录下）

---

## 2026-11-29 星期日 · 阶段 2（Task 2）：SE(2) 等变重置修复、闭环观测补齐与预检门升级

### 做了什么

1. 修改 `D:\ObjectCentric\sim\ppo_contact_env.py`：重写 `_apply_planar_hand` 为绕 `_rest_object_position` 的世界系精确刚体 SE(2) 变换 + 基于根 body 固定旋转 `R_B0` 的 `qpos[:6]` 解析反求（`XYZ` 内旋欧拉角在关节限位内就近 `2π` unwrap 防跳变），统一用于 `reset()`、`_ref_q_episode` 与 `_robot_follow_reward()`；扩充观测输入 `qvel`、当前掌部世界位姿与三指 `p_pad` 碗局部系坐标。
2. 修改 `D:\ObjectCentric\sim\ppo_contact_rewards.py`：升级 `build_observation`，四组模式共享 `2*nu + 28` 维观测（Inspire `64` 维 / Allegro `72` 维），新增归一化关节速度（`nu` 维）、当前掌部碗局部系 6D 位姿（6 维）与三指 `p_pad` 碗局部系实时坐标（9 维），零手部/接触目标泄漏。
3. 修改 `D:\ObjectCentric\tools\test_ppo_contact_rewards.py` 与 `D:\ObjectCentric\tools\test_ppo_contact_env.py`：按 TDD 先红后绿新增观测 SE(2) 不变性测试、Inspire + Allegro 双手 × 20 种子等变性测试（`p_pad < 0.1 mm`、`R_f spread < 1e-5`）与四模式重置观测一致测试。
4. 修改 `D:\ObjectCentric\tools\preflight_ppo_contact.py`：升级 `reset_geometry` 门禁加入双手 20 种子 `p_pad` 偏移与 `R_f` 极差强校验。

### 实测结果（Fresh Verification，新版预检门 `pass = true`）

| 门禁项 | 手型 | 核心实测值 | 阈值 | 状态 |
|---|---|---|---|---|
| 单元测试 | 双手 | **33 / 33 OK**（`6.824 s`） | 0 失败 | PASS |
| 静态稳定（3.0 s） | `inspire` / `allegro` | 漂移 **0.040 / 0.056 mm**；手物接触 **0 / 0** | `< 10 mm` 且 `0` | PASS |
| SE(2) 等变重置（20 种子） | `inspire` | `p_pad` 最大偏移 **1.79e-13 mm**；`R_f` 极差 **3.19e-7**（`[2.099350, 2.099350]`）；失败 **0/20** | `< 0.1 mm`；`< 1e-5` | PASS |
| SE(2) 等变重置（20 种子） | `allegro` | `p_pad` 最大偏移 **1.58e-13 mm**；`R_f` 极差 **1.65e-9**（`[2.026227, 2.026227]`）；失败 **0/20** | `< 0.1 mm`；`< 1e-5` | PASS |
| 奖励耗时（5×2000 次中位数） | `inspire` / `allegro` | **43.56 / 42.90 µs** | `< 50.0 µs` | PASS |
| 8-env 吞吐（200 步） | `inspire` / `allegro` | **2648.3 / 3283.7 sps** | `≥ 2000.0 sps` | PASS |

### 产物（绝对路径）

- 新版预检门完整报告：`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`

---

## 2026-11-29 星期日 · 阶段 1（Task 1）：凹面碗法向与薄壁单侧软区域采样修复

### 做了什么

1. 修改 `D:\ObjectCentric\sim\contact_geometry.py`：移除 `SurfaceRegion.from_points` 凸体质心翻转启发式；在 $R=10\text{ mm}$ 球内面片截取中增加同侧法向过滤（`dot(face_normal, raw_center_normal) > 0.3`）与基于 `mesh.face_adjacency` 的中心面片连通分量 BFS 过滤；若 `normal_hint` 翻转中心法向则同步翻转 `patch` 面片缠绕以维持法向一致。
2. 修改 `D:\ObjectCentric\sim\ppo_contact_env.py`：在 `BowlContactEnv._build_patch_cache` 中读取帧 32 的 `hand_normals_cam` 与 `object_pose_cam[:3, :3]`，以单位化平均手部法向的反向作为 `normal_hint` 传入 `SurfaceRegion.from_points`，并断言 `-dot(mean_hand_normal_unit, region.normal_local) > 0.5`。
3. 修改 `D:\ObjectCentric\sim\ppo_contact_rewards.py`：删除 `sample_patch` 中静默翻转反向法向的逻辑，改为显式校验全部采样点法向与 `region.normal_local` 点积严格 `> 0.0`。
4. 修改 `D:\ObjectCentric\tools\test_ppo_contact_rewards.py`：按 TDD 先红后绿新增 `ThinWallAndBowlPatchGeometryTest`（4 个回归用例，覆盖凹面不翻转、4 mm 薄壁双面网格单侧连通采样、拒绝混入反侧壁 patch、`024_bowl` 实测反侧壁占比 `== 0%` 与拇指法向朝内/食中指朝外）。

### 实测结果（Fresh Verification）

- 单元测试：
  - `D:\ObjectCentric\.venv-ppo\Scripts\python.exe -m unittest -v tools.test_ppo_contact_rewards tools.test_ppo_contact_env`：**30/30 OK**
  - `D:\ObjectCentric\.venv-spider\Scripts\python.exe -m unittest -v tools.test_object_contact`：**14/14 OK**
- `024_bowl` 帧 32 三指 Patch 几何指标（$R=10\text{ mm}$，$N=96$ 采样点/指）：

| 手指 | 保留面片数（个） | 反侧壁面片占比（%） | 最小面片法向点积（无量纲） | `-dot(hand_mean_unit, n_center)`（无量纲） | 最小采样点法向点积（无量纲） | 最大采样半径（mm） | XY 径向点积（无量纲） | 实测壁面 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `thumb` | 64 | 0.0% | 0.3536 | 0.9627 | 0.3536 | 9.68 | -0.9841 | 内壁（inner） |
| `index` | 55 | 0.0% | 0.9898 | 0.7307 | 0.9898 | 9.83 | +0.9003 | 外壁（outer） |
| `middle` | 48 | 0.0% | 0.9858 | 0.9374 | 0.9858 | 9.58 | +0.8949 | 外壁（outer） |

### 产物（绝对路径）

- 静态几何检查图（已人工目视通过）：`D:\ObjectCentric\data\experiments\patch_geometry_fix\bowl_three_finger_patches_inspection.png`
- 几何对账指标 JSON：`D:\ObjectCentric\data\experiments\patch_geometry_fix\patch_geometry_metrics.json`

---

## 2026-11-23 星期一 · 近邻撞车排查与差异化审计（文献侧，只读检索）

### 做了什么

- 对 2024-01 → 2026-11-23 的顶会 + arXiv cs.RO/cs.CV 做约 40 组布尔检索，逐篇核实 16 篇 Proposal 点名近邻 + 12 篇新扫出高危工作。
- 10 篇 PDF 逐页取证（`pdftotext -layout`），PDF 缓存在 `%LOCALAPPDATA%\Temp\paperpdf\`（152 MB，非工作区产物）。
- 解决两个名字歧义：**Obj-Dex = `2411.04005`（CoRL-24）**、**CHORD = `2607.00033`（NVIDIA）**。

### 关键结论（数字均来自原文或 arXiv 元数据）

| 结论 | 依据 |
|---|---|
| 六项条件（人类HOI/无MANO/预测物体6D/软接触区域+法向/通用奖励/五指+四指）交集 **0 篇命中** → 直接撞车低 | 审计 §4 交集矩阵 |
| 「接触法向对齐作奖励 + 推理无位姿轨迹」已被 **DemoMimic `2609.01938`** 占（真机 71%，16 物体 / 4 任务 / 2 种五指手） | 风险 **高** |
| 「一套接口跨五指 + 四指」已被 **GOTT `2610.03861`** 占（XHand/Sharpa/Allegro 统一 78.7% vs 重定向基线 51.7%；Allegro 变体零样本 72.1% vs oracle 72.2%） | 风险 **高** |
| 「接触表征粒度同协议四臂消融」**0 篇** | 审计 §5 消融清单 |
| 仍独占：粒度作自变量、上游预测、欠驱动 Inspire × 四指 Allegro 零重定向 | 审计 §7.1 |

### Q1 直接撞车：六项条件交集 = 0 篇

| 条件 | 命中的工作 | 说明 |
|---|---|---|
| ① 人类 HOI 出发 | 几乎全部 | 不构成区分 |
| ② 部署侧无 MANO 预测 / 无重定向 | 本课题；**DemoMimic**（推理仅 egocentric RGB-D） | X-Reset 仅**训练期** retarget，策略只看 object state + goal；GOTT 仅 approach 段 retarget |
| ③ 预测未来物体 6D 轨迹 | **仅 AAAI-26**（输入含手姿历史、输出含 MANO 全手） | SurgFlow 为逐物体点轨迹但非多指灵巧手 |
| ④ 物体侧软接触区域 + 法向 | 本课题（$R$=10 mm patch + 2-DoF 法向） | DemoMimic 为「接触点 + 物表法向 + 接触窗口」；GOTT 为接触区域但**无法向**；ReContact 为 anchor + pressing direction（全身）；CHORD 为 wrench 空间（非几何） |
| ⑤ 作为通用 RL 奖励 | AAAI-26 / GOTT / DemoMimic / CHORD / ReContact / X-Reset | 不构成区分 |
| ⑥ 五指 + 四指统一 | **GOTT**（XHand/Sharpa/Allegro，零样本退化为 4333/4324） | 本课题独家含**欠驱动 Inspire** |

### Q2 表征粒度消融：0 篇

已做过消融的 5 篇，实际比的都不是「粒度」：

| 工作 | 实比内容 | 是否比粒度 |
|---|---|---|
| GOTT | 观测设计 / 奖励项（proximity / opposing contact / lift / object stability）/ 规划模块 | × |
| DemoMimic | 有无法向对齐（AR）、有无接触持续（SCR） | × |
| CHORD | 跨方法对照（ManipTrans 接触力 / DexMachina、SPIDER 接触位置 / HERMES 接触点阈值） | × |
| ReContact | 把 CHORD 的 CWS 目标插进自己残差框架 | × |
| ContactExplorer | 探索信号（状态新颖 / 距离新颖 / 任务先验），5 种手型 | × |

⇒ 现有工作把接触表征当**固定设计选择**，没有人把「MANO 跟踪 / 精确点 / 软区域 / 无接触」当**自变量**做同协议对照；也没有人把**上游接触标签噪声**作为独立变量扫过。

### Q3 五篇核心近邻的测试时输入依赖（页码级）

| 工作 | 测试/部署侧的真实输入 | 原句 |
|---|---|---|
| PiHand `2610.31299` | 目标物体轨迹；**纯仿真、单一 MANO 手模型** | `p7` "The target trajectory is … an original training trajectory or a procedurally generated lift-and-move trajectory"；`p10` "all experiments are conducted in simulation with a single MANO-based hand model" |
| ConTrack `2606.03177` | 重定向参考 + 目标物体轨迹（作约束） | `p1` "a reference-tracking policy must keep objects on their target trajectories while preserving demonstrated joint motion and contact timing" |
| EgoCPT `2610.17572` | **ego RGB + reference hand pose trajectory** | `p1` "The only inputs to our method are an ego-centric RGB video and a reference hand pose trajectory"；`p3` "reference hand poses $x_r$ returned by the vanilla retargeting algorithm" |
| FlowHOI `2602.13444` | 生成 hand pose + object pose + contact state，再重定向；**真机开环、Allegro、无物体反馈** | `p26` "executed in an open-loop fashion … on both the Franka arms and the Allegro Hands … no real-time object state feedback" |
| C2Dex `2608.07045` | 单目视频 + 重定向 + 残余 RL | `p1` "even given an accurate human trajectory … difficult to preserve task-relevant contacts and local interaction geometry during retargeting" |

### Q4 差异化：两个硬切入点（写进论文的实验设计）

- **切入点 1（主线）**：粒度 × 噪声二维标定。横轴 4 档（MANO 跟踪 / 精确点 / 软区域 $R$=10 mm+法向 / 无接触），纵轴 3 档（真值 / 预测器中位误差 / 预测器上分位误差，**取自我们自己预测器的实测分布，不拍脑袋**），共 **12 格**；因变量 = ¥≥10 cm 持续抬升成功率、接触保持率、法向误差、切向自由度使用率。GOTT / DemoMimic / CHORD 的实验矩阵都没有这一维，要补等于重做协议。
- **切入点 2（防守）**：欠驱动 Inspire × 四指 Allegro，同一套 $p_{pad}/n_{pad}$ + 同一接触奖励，**奖励代码不改一行**。GOTT 三手全高自由度，Inspire 耦合关节使「逐关节拟合 MANO」物理不可行 —— 这是「零重定向」最硬的证明。
- **claim 改写**：从「用接触替代手姿跟踪」（已被 DemoMimic 占）改为「**把接触先验的表征粒度当自变量，标定物理/抗噪边界**」，并把「跨异构」限定为「**欠驱动 + 四指零重定向**」。

### 对本课题的三条直接影响

1. `research.md` §3.1.4 的「核心差异化」两条里有两条已被占位：**跨异构跨本体不能单独当卖点**（GOTT），**接触法向奖励不能当新意**（DemoMimic）。必须按上面改写。
2. `research.md` §3.2「不宣称」清单需增两条：不宣称首次用接触奖励替代手姿跟踪；不宣称首次跨异构手型共享策略。
3. Stage 1 必须先拿到 ≥60% 持续抬升数据，否则 Q4 的两条论证只有文献侧证据，无我方实测支撑。

### 产物

- `docs/novelty_collision_audit_2026-11-23.md`（新建，270 行）：表 A（16 篇点名近邻边界核实）、表 B（12 篇新扫高危）、六条件交集矩阵、消融清单、页码级英文引证、风险登记表、改写后的贡献声明、30 篇参考文献。

### 需要警惕的实测缺口

- Allegro 150k v3 四组评估成功 **0/3**，「命题一」在数据上尚无支撑。
- soft-region 组 `mean(abs(a))` 0.3870→0.5219、no-contact-control 0.6777→0.9082，动作幅度反而变大，与「软区域更平滑」假设方向相反，需先定位原因。

---

## 2026-11-23 星期一 · 取消成功早终止 + 动作平滑（Allegro 150k v3）

### 修改

- 成功门触发后只发一次 `R_success=15`，**不再 terminated**；episode 固定跑满 100 控制步。
- 新增四组共享动作平滑项：

$$
R_{\mathrm{smooth}}=-0.05\cdot mean(a_t^2)-0.05\cdot mean((a_t-a_{t-1})^2)
$$

- `a_{t-1}` 在 reset 清零；`success_event` 单独标记首次成功。
- 评估新增 `final_lift_m`、`success_event_step`、`success_then_dropped`、`post_success_min_lift_m`；每个评估视频强制 101 帧。
- 单测 **26/26** 通过；成功奖励只发一次且不终止的回归测试已加入。

### Allegro 150k v3（seed 0，8 env，GPU，新目录）

| 奖励组 | 训练末 reward | 训练成功事件 | 训练最大 rollout 抬升 | R_o | R_f | R_geometry | R_binary | R_smooth | R_total | 评估成功 | 评估最大/末帧抬升 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paper-Rf | 159.79 | 0 | 20.3 mm | 0.2723 | 1.4451 | 0 | 0.0033 | -0.0120 | 1.7087 | 0/3 | 20.0 / 0 / 0 mm |
| exact-point | 163.35 | 1 | 23.8 mm | 0.2790 | 0 | 0.9232 | 0.8800 | -0.0158 | 2.0664 | 0/3 | 89.3；末帧 48.5 / 13.2 / -2.2 mm |
| soft-region | 154.78 | 0 | 20.1 mm | 0.2457 | 0 | 1.1187 | 0.6700 | -0.0194 | 2.0150 | 0/3 | 43.5；末帧 -4.6 / 43.5 / 2.7 mm |
| no-contact-control | 22.62 | 2 | 15.2 mm | 0.2798 | 0 | 0 | 0 | -0.0438 | 0.2360 | 0/3 | 0.0 / 0 / 0 mm |

- 四组评估成功均为 **0/3**；没有任何成功 episode，故 `success_then_dropped` 全为 false。
- 四段视频均为 H.264 720×480、**101 帧**、30 fps。
- v2→v3 动作粗糙度（同一 3 个评估 seed，deterministic）：

| 组别 | v2 mean(abs(a)) | v3 mean(abs(a)) | v2 mean((Δa)^2) | v3 mean((Δa)^2) |
|---|---:|---:|---:|---:|
| paper-Rf | 0.4579 | 0.3705 | 0.0041 | 0.0065 |
| exact-point | 0.5147 | 0.4619 | 0.0069 | 0.0066 |
| soft-region | 0.3870 | **0.5219** | 0.0068 | 0.0068 |
| no-contact-control | 0.6777 | **0.9082** | 0.0279 | **0.0063** |

- 动作幅度只有 paper/exact 下降；soft/no-contact 反而上升。时间差分仅 no-contact 明显变平滑，paper 还变差。**没有获得“四组动作普遍变稳”的证据。**
- 取消早终止、加平滑后，本次 seed 0 的成功事件从 v2 的 paper 37 / exact 26 降到 0 / 1；不能据此断言修改无效，但 v3 的 150k 没有复现 v2 的成功，不能进入 1M。

### 产物

- 根目录：`data/experiments/ppo_contact_150k_v3/allegro/<reward-mode>/`
- 分项与动作粗糙度：`data/experiments/ppo_contact_150k_v3/allegro/reward_audit.json`
- 四组 101 帧视频：各组 `policy_rollout.mp4`
- 汇总曲线：`data/experiments/ppo_contact_150k_v3/allegro/training_curves_comparison.png`
- 训练日志：`docs/logs/ppo_contact_150k_v3_allegro_<reward-mode>.log`
- 未覆盖 v2；未跑 Inspire；未启动 1M。

---

## 2026-11-23 星期一 · 近距 pre-grasp + 锐化 R_o（Allegro 150k v2）

### 环境修正

- 默认无接触 pre-grasp 改为已验证帧：Inspire **frame 29**、Allegro **frame 46**；参考时间轴也从该帧起算。
- Inspire clearance 0 mm，pad 平均 **56.8 mm**；Allegro frame46 在碗回稳时需要额外世界竖直 **70 mm**，pad 平均 **83.2 mm**，否则 3 s 内会出现 90–100 个控制步的手–物接触。
- canonical 保存的是静置后的实际手 qpos（不是初始 ctrl 目标）；否则 Allegro 中指会在 reset 重放时碰到回稳后的碗。
- `R_o` 改为位置主导乘法式，四组一致：

$$
R_o = exp(-10 * norm(p_o - p_hat_o)) * (1 + exp(-2 * norm(log(q_hat_o^-1 ⊗ q_o))))
$$

- 单测 **22/22** 通过，新增 reset 近距/时间原点与 R_o 乘法式测试。

### Gate（全部通过）

| Gate | Inspire | Allegro |
|---|---:|---:|
| 3 s 静置漂移 (mm) | 0.0395 | 0.0561 |
| 静置手–物接触步数 | 0 | 0 |
| reset 20 seeds 失败 | 0 | 0 |
| reset 最小软奖励 | 0.7825 | 0.6733 |
| 接触奖励单步中位 (µs) | 42.34 | 43.16 |
| 8 进程 SPS | 4057 | 4430 |

### R_o 重算（100 控制步）

| 指标 | 旧 | 新 |
|---|---:|---:|
| 静止物体 R_o 均值/步 | 1.5698 | **0.4093** |
| 静止物体 R_o 整回合 | 156.98 | **40.93** |
| 与 Oracle 差/步 | 0.4302 | **1.5907** |
| R_o 占接触组总分差 | 26–28% | **57–60%** |
| 静止贴碗总分（接触组） | 352–371 | **238–255** |

- 新 R_o 下，不抬碗已无法白拿高分；Oracle 满分仍为 2.0/步，λ4=15 不变。

### Allegro 150k 四组（seed 0，8 env，GPU，新目录）

| 奖励组 | 训练末 reward | 训练成功步数 | R_o | R_f | R_geometry | R_binary | R_total | 评估成功 | 评估最大抬升 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paper-Rf | 156.26 | 37 | 0.3453 | 1.5723 | 0 | 0.1381 | 2.1184 | **1/3** | 5.7 / **229.2** / 4.8 mm |
| exact-point | 158.11 | 26 | 0.2512 | 0 | 0.9217 | 0.6723 | 1.8959 | **1/3** | 28.1 / **159.3** / 32.1 mm |
| soft-region | 170.51 | 0 | 0.2545 | 0 | 1.0556 | 0.7767 | 2.0868 | 0/3 | 16.8 / 22.6 / 12.5 mm |
| no-contact-control | 27.74 | 1 | 0.2746 | 0 | 0 | 0 | 0.2746 | 0/3 | 44.7 / 20.3 / 42.8 mm |

- 训练成功步数：paper 37、exact 26、soft 0、no-contact 1（跨 rollout 累计，不等于成功 episode 数）。
- 评估集仅 3 episodes、单训练 seed，不作统计显著性结论；但 paper/exact 已出现 **>10 cm 且持续接触** 的成功 episode，Allegro 的物理可执行性已接通。
- soft-region 仍停在 12–23 mm，说明“区域几何奖励 + binary”并未自动学会闭合到可抬状态；后续可单独查其闭合动作与接触位置。
- no-contact 的 45 mm 最大抬升由偶然碰撞造成，其总奖励仅 0.27/step，未形成奖励驱动的抬升。

### 产物

- 根目录：`data/experiments/ppo_contact_150k_v2/allegro/<reward-mode>/`
- 分项审计：`data/experiments/ppo_contact_150k_v2/allegro/reward_audit.json`
- 汇总曲线：`data/experiments/ppo_contact_150k_v2/allegro/training_curves_comparison.png`
- 最优评估视频：各组 `best_eval_episode.mp4`；映射见 `data/experiments/ppo_contact_150k_v2/allegro/best_episode_summary.json`（paper seed10001 成功 229.2 mm、exact seed10001 成功 159.3 mm）。
- R_o 重算：`data/experiments/ppo_contact_diagnostics/reward_landscape_fixed.json`
- 训练日志：`docs/logs/ppo_contact_150k_v2_allegro_<reward-mode>.log`
- Gate 日志：`docs/logs/ppo_contact_preflight_v2_stdout.log`、`docs/logs/ppo_contact_preflight.json`
- 未覆盖 50k / 旧 150k 目录；未启动 1M。

---

## 2026-11-21 星期六 · PPO 抓取失败：物理 + 奖励双线诊断（停训练，不改训练代码）

### 物理属性与接触维度

- 024_bowl 物体 `body_mass = 0.389909 kg`，转动惯量 `[1.2367e-3, 7.323e-4, 7.141e-4] kg·m²`。
- 手–物显式 pair：Inspire **99 对**、Allegro **117 对**；`pair_dim` 为 **3/4**，不是 condim=1。
- 所有手–物 pair 摩擦为 `[1.0, 1.0, 0.1, 0, 0]`；`solref=[0.02,1]`、`solimp=[0.9,0.95,0.001,0.5,2]`。
- 结论：接触维度与摩擦系数正常，不能把“抬不起来”归因于无摩擦。

### 官方轨迹纯物理前滚（直接用 `trajectory_mjwp.npz` 的 qpos 初始化 + ctrl 跟踪）

| 手 | 初始 z (m) | 最大抬升 (mm) | 最终抬升 (mm) | 最终手–物接触 | 成功 ≥10 cm |
|---|---:|---:|---:|---:|---|
| Inspire | 0.032467 | **6.23** | **−6.15** | 0 | 否 |
| Allegro | 0.029906 | **313.57** | **313.57** | 10 | **是** |

- 这不是“两套手都无夹持能力”：Allegro 的官方轨迹在 MuJoCo 中物理上可完整抬升 31.4 cm。
- Inspire 官方轨迹全程未形成有效手–物接触，官方参考本身在 Inspire 上不构成可执行抓取。

### 开环捏持抬升（数值雅可比把掌部抬高 15 cm；闭合量扫 20–100%）

**从干净、无接触 pre-grasp 出发**

| 手/起点帧 | 闭合量 | 最大抬升 (mm) | 最终抬升 (mm) | 最大手–物接触数 |
|---|---:|---:|---:|---:|
| Inspire frame29（垫距约 57 mm） | 20/40/60/80/100% | 2.21 / 16.83 / **36.36** / 35.72 / 32.45 | ≈0 | 3–4 |
| Allegro frame46（垫距约 70 mm） | 20/40/60/80/100% | 7.91 / 156.91 / 172.08 / **172.44** / 158.38 | 同最大 | 3–16 |

**从已有接触帧出发**

| 手/起点帧 | 闭合量 | 最大抬升 (mm) | 最终抬升 (mm) | 最大手–物接触数 |
|---|---:|---:|---:|---:|
| Inspire frame79 | 20/40/60/80/100% | 131.16 / 129.62 / 137.63 / **138.36** / 130.15 | 同最大 | 6–11 |
| Allegro frame68 | 20/40/60/80/100% | 140.66 / 154.63 / 143.24 / 135.00 / 151.09 | 同最大 | 13–15 |

- **Inspire 并非完全没有夹持力**：从已有接触状态出发、闭手 80% 可抬 **138.36 mm** 并保持。
- **真正断点是接触建立**：从干净 pre-grasp 出发，Inspire 最高 36.36 mm 后滑落；Allegro 从同一条件可稳定抬 156–172 mm。
- 当前 `ppo_contact_env` 的 canonical pre-grasp 更远：三指 p_pad 到目标 **124.6–130.6 mm**，比诊断所用 frame29 还远约 7 cm。策略先要“够到碗”，再闭手，难度和失败模式都被放大。

### 奖励景观

参考轨迹 100 个控制步：

- 起始 z = **0.026315 m**
- 最高 z = **0.339334 m**
- 关键点：step 0 `0.0263`，step 10 `0.0198`，step 25 `0.0288`，step 50 `0.2733`，step 75 `0.3393`。

“碗纹丝不动、仅手指贴碗” 与 “Oracle 完全跟随参考” 对照（100 步/回合）：

| 奖励组 | 静止贴碗总分 | Oracle 总分 | 总分差 | 其中 R_o 差 | R_o 占总差 |
|---|---:|---:|---:|---:|---:|
| paper-Rf | 371.28 | 525.0 | 153.72 | **43.02** | 28.0% |
| exact-point | 352.16 | 515.0 | 162.84 | **43.02** | 26.4% |
| soft-region | 359.92 | 515.0 | 155.08 | **43.02** | 27.7% |
| no-contact-control | 156.46 | 215.0 | 58.54 | 43.02 | 73.5% |

- 静止物体 \(R_o=1.5698/step\)，Oracle \(R_o=2.0/step\)，每步仅差 **0.4302**，整回合 43.02 分。
- 对三组接触奖励，**按死在地上已经能拿到 352–371/回合**；成功奖励 15 分只占总差 9% 左右。
- 因此 R_o 不是唯一主因：接触几何 + binary 接触项在“贴住但不抬”时就已饱和到接近 Oracle；成功奖励与真实抬升增量太小，形成强局部最优。

### 结论

1. 物理层面：碰撞维度/摩擦正常；Allegro 可抬 31.4 cm；Inspire 从已有接触可抬 13.8 cm，但从干净 pre-grasp 无法建立有效抓取。
2. 环境层面：当前 canonical pre-grasp 离碗 12–13 cm，且 Inspire 官方轨迹本身无有效接触。
3. 奖励层面：R_o 的米制系数 1 让“不抬”仅损失 0.43/step；更重要的是接触项饱和和成功奖励过小。
4. 未修改训练代码、未启动新训练、未推 4090。

### 产物

- 诊断脚本：`D:\ObjectCentric\tools\diagnose_ppo_grasp.py`
- 结构化数据：`D:\ObjectCentric\data\experiments\ppo_contact_diagnostics\diagnostics.json`
- 曲线图：`data/experiments/ppo_contact_diagnostics/reward_landscape.png`
- 日志：`D:\ObjectCentric\docs\logs\ppo_contact_diagnostics.log`
- 视频：`official_inspire.mp4`、`official_allegro.mp4`、`open_loop_inspire_clean_pregrasp_close60.mp4`、`open_loop_allegro_clean_pregrasp_close80.mp4`、`open_loop_inspire_contact_start_close80.mp4`。

---

## 2026-11-21 星期六 · 接触奖励量级修正与 Inspire 150k smoke

### 只读分项核查（修正前 50k）

- reset 三指到真实 patch 初始距离：Inspire 20 seeds **36.94–241.74 mm**，Allegro **49.81–274.22 mm**；法向点积最低 **−0.9688**。
- Inspire seed0：exact 距离 `[94.56, 44.35, 57.71] mm`、dot `[0.634, −0.2649, −0.3735]`；soft 距离 `[85.24, 36.94, 49.99] mm`、align `[0.7314, 0.4192, 0.3819]`。
- 旧 50k 评估每步均值：paper-Rf `R_o=1.4095, R_f=1.1138, R_contact_binary=0.49`；exact `R_o=1.4932, R_contact=0.155`；soft `R_o=1.5449, R_contact=0.2821`；no-contact `R_o=1.5646, total=1.5646`。
- 根因成立：旧 `1−tanh(10d)` 在 3.7–27 cm 已饱和，再乘低法向对齐形成双重衰减；同时 exact/soft 缺失 binary 接触项，导致量级与变量均不可比。

### 修正

- 每指几何奖励改为 `0.5*(1−tanh(2d)) + 0.5*(1−tanh(15d))*align`，三指均值乘 **2.0**；最大 2.0，与 paper-Rf 的 R_f 最大 2.1 同量级。
- exact-point 与 soft-region 均加入与 paper-Rf 相同的 `R_contact_binary`（拇指 + 至少另一手指真实物理接触）；no-contact-control 仍完全无接触项。
- 前三组成为单一变量对照：`R_f` vs `2*R_exact` vs `2*R_soft`；R_o、R_binary、R_success 完全相同。
- 单测更新为 **18/18**，新增 50 mm/100 mm 无死区、错误法向保留宽带距离分、四组接触项装配测试。

### 修正后 Gate

| Gate | Inspire | Allegro |
|---|---:|---:|
| 3 s 静置漂移 (mm) | 0.0051 | 0.0357 |
| reset 20 seeds 失败 | 0 | 0 |
| reset 最小软奖励 | 0.5858 | 0.6421 |
| 接触奖励单步中位 (µs) | 43.34 | 45.05 |
| 8 进程向量环境 SPS | 3651 | 4866 |

- 修正后 seed0 reset 软奖励：Inspire **0.7753**、Allegro **0.7362**。
- 原始记录：`docs\logs\ppo_contact_preflight.json`、`docs\logs\ppo_contact_preflight_150k_stdout.log`。

### Inspire 150k 四组结果（seed 0，8 env，GPU）

| 奖励组 | 训练末 ep_reward | 训练成功步数 | R_o 均值 | R_f 均值 | R_geometry 均值 | R_binary 均值 | R_total 均值 | 评估成功 | 评估最大抬升 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paper-Rf | 343.59 | 3 | 1.5705 | 1.2157 | 0 | 0.9267 | 3.7128 | 0/3 | 7.06 / 1.21 / 5.84 |
| exact-point | 330.18 | 3 | 1.5494 | 0 | 1.0322 | 0.9400 | 3.5216 | 0/3 | 20.80 / 14.56 / 21.02 |
| soft-region | 335.24 | 15 | 1.5258 | 0 | 1.1500 | 0.9233 | 3.5992 | 0/3 | 4.31 / 5.78 / 11.91 |
| no-contact-control | 155.97 | 0 | 1.5646 | 0 | 0 | 0 | 1.5646 | 0/3 | 0.01 / 0.01 / 0.01 |

- 三组接触项每步均值和已与 paper-Rf 对齐；no-contact 被清晰分离。
- 三组接触手–物接触步数均为 **93–96 / 100**，但最大抬升仅 **21.02 mm**，四组评估成功仍为 **0/3**。
- exact-point 抬升最稳定（14.56–21.02 mm）；50k→150k 没有出现接近 10 cm 的持续抬升趋势。
- 结论：**奖励量级/饱和问题已修好，但“接触存在”尚未转化为“夹紧并抬升”**；暂不推 4090 跑 1M，先查闭手/抬升阶段的物理夹持能力。

### 产物

- 根目录：`D:\ObjectCentric\data\experiments\ppo_contact_150k\inspire\<reward-mode>\`
- 每组含 `policy.zip`、`training_history.json`、`training_curve.png`、`policy_rollout.mp4`、`evaluation.json`。
- 分项审计：`data/experiments/ppo_contact_150k/inspire/reward_audit.json`。
- 汇总曲线：`data\experiments\ppo_contact_150k\inspire\training_curves_comparison.png`。
- 四段视频均 H.264 720×480、101 帧、30 fps；首末帧平均绝对差 4.04–9.91，非静帧。

---

## 2026-11-21 星期六 · PPO 物理接触实验：环境、四 Gate、Inspire 50k smoke

### 环境

- 新建独立 `D:\ObjectCentric\.venv-ppo`，未污染 `.venv-spider`。
- 实际兼容组合：Python 3.11.15、**torch 2.6.0+cu126**、Gymnasium **1.2.1**、stable-baselines3 **2.8.0**、MuJoCo 3.7.0、NumPy 1.26.4、SciPy 1.17.1、trimesh 5.2.1、rtree 1.4.1、imageio 2.38.2。
- SB3 2.9.2 要求 torch>=2.8，Gymnasium 1.4 又超出 SB3 2.8 的 `<1.3` 上限；因此采用上述可行组合。
- 依赖清单：`D:\ObjectCentric\requirements-ppo.txt`。新 PPO 路径不使用任何 `D:\` 硬编码；数据、输出和场景路径均由模块位置或相对路径解析。

### 算法修订（已实现）

- 软接触距离改为 p_pad 到 **10 mm 真实物表 patch** 的三维最近距离，不再用“投影在盘内即 d=0”。
- 每指 patch 初始化为 96 个物表点与真实法向；区域中心固定纳入，再做 farthest-point 均匀覆盖。运行时仅用 NumPy 最近距离。
- 成功条件：抬升 ≥0.10 m 且连续 0.3 s、且每个控制步都有手–物物理接触；不再瞬间越过 10 cm 就结束。
- 观测 = 归一化执行关节 + 物体相对初始位姿 (6) + `t/T` + 目标相对当前位姿 (6)，共 Inspire **31 维** / Allegro **35 维**；不含任何手部参考。
- 动作 = 6 维腕目标增量 + 12/16 维手指目标增量；30 Hz（3 × 0.01 s），腕平移 0.01 m、腕旋转 0.05 rad、手指 0.08 rad/控制步。
- 四组：`paper-Rf`、`exact-point`、`soft-region`、`no-contact-control`。

### 四个 Gate（全部通过）

| Gate | Inspire | Allegro | 判据 |
|---|---:|---:|---|
| 3 s 静置物体漂移 (mm) | 0.0051 | 0.0357 | <10 mm |
| 静置手–物接触步数 | 0 | 0 | =0 |
| reset 20 seeds 失败数 | 0 | 0 | =0 |
| reset 最小软奖励 | 0.0136 | 0.0249 | >1e-4 |
| 接触奖励单步中位 (µs) | 43.19 | 42.86 | <50 |
| 8 进程向量环境 SPS | 3148 | 4972 | >2000 |

- 单测：`python -m unittest tools.test_ppo_contact_rewards tools.test_ppo_contact_env`，**14/14 通过**。
- reset 若随机 SE(2) 候选导致初始手–物接触，会在同样 ±5 cm/±30° 范围内拒绝重采样（最多 50 次）；200 seeds 实测 Inspire 最大尝试 2 次、Allegro 1 次，失败 0。
- 预检原始记录：`D:\ObjectCentric\docs\logs\ppo_contact_preflight.json`。

### Inspire 50k smoke（四组，seed 0，8 env，GPU 策略）

| 奖励组 | 训练末 ep_rew_mean | 最大 rollout 平均抬升 (mm) | 训练成功步数 | 评估成功 | 评估最大抬升 (mm/3 ep) |
|---|---:|---:|---:|---:|---:|
| paper-Rf | 296.18 | 19.25 | 0 | 0/3 | 15.41 / 11.12 / 14.89 |
| exact-point | 156.16 | 14.84 | 2 | 0/3 | 8.49 / 20.54 / 11.03 |
| soft-region | 157.86 | 18.69 | 0 | 0/3 | 6.57 / 6.79 / 5.97 |
| no-contact-control | 155.05 | 10.84 | 0 | 0/3 | 0.01 / 0.01 / 0.01 |

- 50k 仅用于验证环境/奖励/训练/视频链路，**不能作为方法优劣结论**；四组都没有完成任务（10 cm 持续抬升）。
- 每段视频 101 帧、720×480、30 fps，首末帧像素平均绝对差 4.45–10.46，确认不是静帧。
- 训练曲线：四组各自 `training_curve.png`；汇总 `training_curves_comparison.png`。
- 产物根：`D:\ObjectCentric\data\experiments\ppo_contact_smoke\inspire\<reward-mode>\`，含 `policy.zip`、`training_history.json`、`training_curve.png`、`policy_rollout.mp4`、`evaluation.json`。
- **当前停在人工视频验收前，未启动任何 1M 正式训练。**

### 代码与文件

- 新建 `sim/contact_geometry.py`：将无 mink 依赖的 `SurfaceRegion/object_pose` 从运动学脚本抽出，供 PPO 复用。
- 修改 `sim/solve_object_contact.py`：改为从 `contact_geometry` 导入，几何算法不变。
- 新建 `sim/ppo_contact_rewards.py`：patch 预采样、三维最近距离奖励、稳定成功门、观测构造。
- 新建 `sim/ppo_contact_env.py`：MuJoCo 环境、动作映射、SE(2) reset、参考轨迹重锚定、四组奖励。
- 新建 `tools/test_ppo_contact_rewards.py`、`tools/test_ppo_contact_env.py`。
- 新建 `tools/preflight_ppo_contact.py`：四 Gate 自动化。
- 新建 `tools/train_ppo_contact.py`：PPO 训练、策略评估、MP4、曲线。
- 新建 `requirements-ppo.txt`。
- 新增日志：`docs\logs\ppo_contact_preflight*.log/json`、`docs\logs\ppo_contact_smoke_<reward-mode>.log`。

---

## 2026-11-21 星期六 · 多碰撞对法向隔离与 Phase A normal-fixed 四组

### 多对法向隔离修复

- 原 `CollisionStepLimit._last_normal` 是单一 `(3,)`；全手 72/90 个非目标 pair 顺序更新时，前一对会覆盖后一对。改为 `(len(self.geom_pairs), 3)`，第 `index` 对只读写自己的上一拍分离外法向。
- `solve_object_contact.py` 在每个参考帧开头重新创建 `CollisionStepLimit`，不跨帧复用状态。
- 新增 2-pair 单测：两对 z 向/x 向不同朝向；初始两对正距离建立各自法向后，只把第二对手掌平移至穿透。旧单一数组时第二对与自身原法向点积 **−0.0004**；按 pair 存储后两对都与自身原法向点积 **>0.99**。
- 全量测试：**21/21 通过**。

### Phase A normal-fixed（21 帧，step 50–70，120 iterations，dt 0.001，other margin 1 mm，detection 100 mm）

统计口径：目标误差/偏心距/法向角/gap 为 21 帧 × 3 指 = 63 个指腹-帧；穿透为 21 个帧级最大值。目标接受规则：`pad_surface_gap_mm <= 2.0` 且 `normal_angle_deg <= 20.0`。

| 组别 | 目标误差 中位/p95 (mm) | 偏心距 中位/p95 (mm) | 法向角 中位/p90 (deg) | pad gap 中位/p95 (mm) | 非目标穿透 中位/p95/max (mm) | 整体穿透 中位/p95/max (mm) | 目标接受 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inspire exact | 24.597 / 30.677 | 25.082 / 31.173 | 0.696 / 0.854 | 24.250 / 30.967 | 0.000 / 0.000 / 0.000 | 8.231 / 8.653 / 8.804 | 21/63 |
| Inspire soft | 15.854 / 32.048 | 24.539 / 33.282 | 2.402 / 20.272 | 4.232 / 32.548 | 0.000 / 0.026 / 0.571 | 8.566 / 11.602 / 12.802 | 10/63 |
| Allegro exact | 0.554 / 19.167 | 0.820 / 19.666 | 0.034 / 0.109 | 0.636 / 19.616 | 0.000 / 0.000 / 0.000 | 0.104 / 0.152 / 0.165 | 42/63 |
| Allegro soft | 2.099 / 25.704 | 9.507 / 33.892 | 0.243 / 7.847 | 1.464 / 25.117 | 0.000 / 0.000 / 2.398 | 3.354 / 12.773 / 12.863 | 33/63 |

### 判断

- 非目标穿透旧版中位 22.935/22.523/46.504/16.851 mm 全部降到 **0 mm**，说明按 pair 隔离后的碰撞约束确实在全手生效。
- 但目标接受从旧版 42/42/63/63 降到 **21/10/42/33**；Inspire exact 的 pad gap 中位 24.25 mm，Allegro exact 的目标误差 p95 19.17 mm。**这是“避开碰撞但够不到目标”的失败模式，Phase A 仍未通过。**
- Inspire 两组整体穿透仍有 8.2–8.6 mm，来自目标指腹碰撞体；其视觉 pad gap 却为 4–24 mm，继续证明目标视觉表面与碰撞 proxy 不一致。Allegro exact 整体穿透虽只有 0.1 mm，但目标误差 p95 19.2 mm，不能当成功。
- 未进入 Phase B，未训练。

### 产物

- `D:\ObjectCentric\data\experiments\contact_phase_a_normal_fixed\inspire_exact-point\`
- `D:\ObjectCentric\data\experiments\contact_phase_a_normal_fixed\inspire_soft-region\`
- `D:\ObjectCentric\data\experiments\contact_phase_a_normal_fixed\allegro_exact-point\`
- `D:\ObjectCentric\data\experiments\contact_phase_a_normal_fixed\allegro_soft-region\`
- 每目录含 `metrics.json`、`trajectory_contact.npz`、对应 `*_pad_contact.mp4`（H.264，720×480，21 帧）。
- 日志：`D:\ObjectCentric\docs\logs\contact_phase_a_normal_fixed_<hand>_<reference>.log`。

---

## 2026-11-21 星期六 · 单对碰撞法向符号修复与 60 mm sanity 复跑

### 根因（实测，不是推测）

- `mj_geomDistance` 在穿透后返回的 `fromto` 方向会反过来；旧 `CollisionStepLimit` 直接把方向当分离法向，导致 `G` 允许手掌继续向物体内运动。
- 更隐蔽的一层：距离恰好为 **0.000 mm** 时，`fromto` 可能返回切向见证方向。本次第 7 步法向为 **[-0.010, +1.000, +0.017]**，与分离方向点积仅 **0.126**；该步 `h=-1.700 mm`，下一步直接穿到 **−4.249 mm**。
- 修复：`CollisionStepLimit` 保存最近一次由正距离得到的真实外法向；距离 `<=0`（含切触奇异点）时沿用该法向构造 `G`。首次即为负距离时用反向见证法向，首次即恰为零时用两 geom 中心差作方向兜底。未改 margin、gain、dt 和积分方式。

### 60 mm palm 单对 sanity（同脚本、同初态，20 步）

| 组别 | 最终有符号距离 (mm) | 最终穿透 (mm) | 全程最大穿透 (mm) | 最大 object qvel (m/s) |
|---|---:|---:|---:|---:|
| no_collision | −16.818 | 16.818 | 16.818 | 0.000000 |
| native raw | −16.818 | 16.818 | 16.818 | 0.118720 |
| native + object locked | −16.693 | 16.693 | 16.693 | 0.000000 |
| CollisionStepLimit（旧） | −26.821 | 26.821 | 28.607 | 0.000000 |
| CollisionStepLimit（修复） | **+2.000** | **0.000** | **3.317** | 0.000000 |

- 修复版前 5 步：30.543 → −3.317 → 0.000 → +2.893 → +2.134 → +2.020 mm；第 7–20 步稳定在 **+2.000 mm**。
- 按“最终穿透约 0”的判据通过；但第 1 步仍有 **3.317 mm** 瞬态穿透，不能宣称全程零穿透。该残差来自单点最近法向线性化下 60 mm 大位移的一步穿越，不是本次符号 bug。
- 未重跑 Phase A 四组，未进入 Phase B。

### 文件与验证

- 修改 `D:\ObjectCentric\sim\solve_object_contact.py`：法向连续性修复。
- 修改 `D:\ObjectCentric\tools\test_object_contact.py`：新增穿透回归与恰切触回归，旧代码分别以 **−1.0** 点积和 **0.126** 点积跑红。
- 修改 `D:\ObjectCentric\tools\check_collision_limit_palm.py`：打印前 5 步 `distance_mm/normal/g_dot/h`，开短时 MuJoCo 可视窗，最终同时打印有符号距离。
- 新增 `D:\ObjectCentric\docs\logs\check_collision_limit_palm_normal_fixed.log`。
- 单测：`python -m unittest tools.test_object_contact tools.test_pad_contact -v`，**20/20 通过**。

---

## 2026-11-20 星期五 · 交接快照：接触求解器当前状态（新对话从这里继续）

### 当前目标与边界

验证“物体局部接触区域 + 接触方向”作为跨手型接触表示，是否比精确点/MANO 更容易解出合理接触姿态。当前只在 **SPIDER + MuJoCo/mink 运动学层**做对照；不训练接触预测器、不上 RL、不搭第二套仿真、不做多起点/预接触，除非用户明确批准。

### 当前代码状态

`D:\ObjectCentric\sim\solve_object_contact.py`：

- 目标三指碰撞对 `collision_hand_right_{thumb,index,middle}_0` 从 QP 限制中豁免（27 对）；
- 非目标 link 使用原始 MuJoCo 碰撞体，不新增/替换 geom，不建小球 proxy；
- 已删除碰撞线搜索的 −4 mm / −9 mm 硬回滚，改为直接积分 QP 解；
- `CollisionStepLimit`：`G Δq <= h`，其中
  - `G` 已把 `right_object_joint` 的 6 个 freejoint 列清零；
  - `h = max(-0.005, 0.85*(distance - margin))`；
  - 积分前执行 `velocity[object_dofs] = 0.0`；
- 当前参数：非目标 `collision_margin_other=0.001 m`（正值）、`collision_detection=0.1 m`、`iterations=120`、`dt=0.001`、帧范围 step 50–70（21 帧）。

`D:\ObjectCentric\tools\check_collision_limit_palm.py`：

- 只保留 `palm_0` 与一个碗碰撞 geom；
- 初始距离 30.543 mm；手腕目标 60 mm 指向碗内；margin 2 mm；20 步；orientation 锁住；
- 四组：no collision / mink native raw / mink native + object locked / `CollisionStepLimit`。

### 当前实测（60 mm palm 穿墙 sanity，h=-0.005 版本）

| 组别 | 最终穿透 (mm) | max abs object qvel (m/s) |
|---|---:|---:|
| no collision | 16.818 | 0.000000 |
| mink native raw | 16.818 | **0.118720** |
| mink native + object locked | 16.693 | 0.000000 |
| CollisionStepLimit | **26.821** | 0.000000 |

日志：`D:\ObjectCentric\docs\logs\check_collision_limit_palm.log`

结论：

- 对象 freejoint 作弊已被证实：native raw 的 object qvel 最大 0.1187 m/s；
- 但锁死 object 后 native 仍穿透 16.693 mm，因此 freejoint 不是唯一原因；
- 单对最近点法向约束无法约束 palm 的大幅切向/旋转运动；`h` 负下界（温和推出）反而使 custom 从 16.818 mm 恶化到 26.821 mm；
- **sanity gate 未通过，因此没有用最终 h=-0.005 代码正式重跑 Phase A 四组**。

### 中间旁证（object locked，h 下界仍为 0，不是最终结果）

目录：`D:\ObjectCentric\data\experiments\contact_phase_a_locked\`

- Inspire exact：目标误差 10.719/21.877 mm，接受 26/63，非目标 13.862/16.293 mm，整体 16.412/16.812 mm；
- Inspire soft：目标误差 6.281/9.222 mm，接受 35/63，非目标 **0.000/0.000 mm**，整体 10.479/12.359 mm（目标碰撞体仍穿 10.48 mm）；
- Allegro exact：目标误差 1.891/5.394 mm，接受 57/63，非目标 49.282/52.145 mm，整体 49.282/52.145 mm；
- Allegro soft：目标误差 45.628/80.931 mm，接受 2/63，非目标 **0.000/0.000 mm**，pad 表面 gap 中位 45.5 mm（目标不可达）。
- 视频：
  - `...\inspire_exact-point\inspire_exact-point_pad_contact.mp4`
  - `...\inspire_soft-region\inspire_soft-region_pad_contact.mp4`
  - `...\allegro_exact-point\allegro_exact-point_pad_contact.mp4`
  - `...\allegro_soft-region\allegro_soft-region_pad_contact.mp4`

**不要把这些中间结果当作最终 Phase A 结论**；当前代码的 `h` 已改为 −0.005，尚未跑对应四组。

### 未完成/下一步

1. 先解决单对 palm 的约束失效：当前单点最近点法向 + 大目标位移会绕过碰撞；需要在**不改原始碰撞体、不加 proxy**的前提下，考虑多个原始碰撞几何采样点/接触流形，或对 QP 步长做受控约束。
2. 在 60 mm sanity 真正达到“palm 挡在碗外、最终穿透≈0”后，再用最终代码重跑 Inspire/Allegro × exact/soft 四组。
3. 不要进入 Phase B（自由空间回拉、20→10→5→0.5 mm 分层逼近、腕部多起点）。

### 环境与复现

- Python：`D:\ObjectCentric\.venv-spider`（Python 3.11，mujoco 3.7.0，mink 1.1.0）；
- 工作目录：`D:\ObjectCentric`；
- 测试：`D:\ObjectCentric\.venv-spider\Scripts\python.exe -m unittest tools.test_object_contact tools.test_pad_contact`（当前 18/18 通过）；
- 最近测试日志：`D:\ObjectCentric\docs\logs\contact_phase_a_locked_tests.log`；
- 无后台仿真进程在运行。

---

## 2026-11-20 星期五 · 对象 freejoint 锁死与 palm 挡墙 Sanity（仍未通过）

### 修复

- `CollisionStepLimit` 将碗 `right_object_joint` 的 6 个 freejoint 列从 `G` 中置零；
- `solve_object_contact.py` 在积分前执行 `velocity[object_dofs] = 0`，禁止 QP 通过移动碗来满足碰撞约束；
- `collision_margin_other` 使用正 margin（1 mm）；`h` 下界按用户要求设为 `max(-0.005, gain*(dist-margin))`。

### 60 mm palm 穿墙 sanity

`tools/check_collision_limit_palm.py`：只保留 `palm_0` 与一个碗碰撞 geom，初始距离 30.543 mm，手腕目标 60 mm（指向碗内），margin 2 mm，20 步，orientation 锁住。

| 组别 | 最终穿透 (mm) | max abs object qvel (m/s) |
|---|---:|---:|
| no_collision | 16.818 | 0.000000 |
| native raw | 16.818 | **0.118720** |
| native + object locked | 16.693 | 0.000000 |
| CollisionStepLimit | **26.821** | 0.000000 |

结论：

- “QP 推开碗作弊”被实测证实：native raw 的 object qvel 最大 0.1187 m/s；
- 但把 object qvel 锁死后，native 仍穿透 16.693 mm，说明 **object freejoint 不是唯一原因**；
- `CollisionStepLimit` 在 60 mm 压力下仍穿透 26.821 mm；单对最近点法向约束不能约束 palm 的大幅切向/旋转运动。
- 因此 **没有达到“palm 死死挡在碗外”的 sanity gate**，没有用最终代码重跑 Phase A 四组。

### 旁证（非最终）

此前 object locked、`h` 下界为 0 的一版 Phase A 输出在 `data/experiments/contact_phase_a_locked/`：

- Inspire soft：非目标穿透中位 0.000 mm，但目标碰撞体仍有 10.479 mm，整体 10.479 mm；
- Allegro soft：非目标 0.000 mm，但 pad surface gap 中位 45.5 mm，目标接受仅 2/63；
- Inspire exact 非目标 13.862 mm，Allegro exact 49.282 mm。

这一版不能作为最终结果，因为当前代码已改为 `h` 下界 −0.005；它只说明“锁 object 后软区域可以消掉部分非目标穿透，但目标接触/可达性同时崩掉”。

产物：
- `D:\ObjectCentric\tools\check_collision_limit_palm.py`
- `D:\ObjectCentric\docs\logs\check_collision_limit_palm.log`
- `D:\ObjectCentric\data\experiments\contact_phase_a_locked\`（旁证）
- `D:\ObjectCentric\docs\logs\contact_phase_a_locked_*.log`

---

## 2026-11-20 星期五 · Phase A：目标豁免 + QP 非目标约束（未通过）

### 改动

- `sim/solve_object_contact.py` 删除碰撞线搜索的 −4 mm/−9 mm 硬回滚，改为每步直接积分 QP 解。
- 目标三指 `collision_hand_right_{thumb,index,middle}_0` 的 27 个碰撞对从 QP 限制中豁免；其余非目标 link 对继续使用原始 MuJoCo 碰撞体，不新增/替换任何碰撞 geom。
- 发现 mink 1.1.0 `CollisionAvoidanceLimit` 的 `h=gain*(dist-min)/dt` 与 QP 的 Δq 差一个 dt；改用本地 `CollisionStepLimit`，构造 `G Δq <= gain*(dist-min)`，接近 margin 后将上界钳为 0。
- 参数：step 50–70（21 帧）、`iterations=120`、`dt=0.001`、非目标 margin 1 mm、检测窗 100 mm。

### 四组结果（目标误差/偏心/法向/表面 gap；穿透为原始碰撞体）

| 组别 | 目标误差中位/p95 (mm) | 指腹-区域中心中位/p95 (mm) | 法向角中位/p90 (deg) | pad 表面 gap 中位/p95 (mm) | 目标接受 | 非目标穿透中位/p95/max (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Inspire exact | 7.196 / 23.506 | 7.053 / 23.987 | 0.176 / 0.224 | 0.482 / 23.272 | 42/63 | 22.935 / 22.978 / 23.013 |
| Inspire soft | 5.305 / 5.368 | 14.019 / 14.251 | 0.126 / 0.132 | 0.781 / 3.813 | 42/63 | 22.523 / 22.680 / 28.672 |
| Allegro exact | 0.042 / 0.048 | 0.512 / 0.528 | 0.001 / 0.001 | 0.484 / 0.528 | 63/63 | 46.504 / 47.012 / 47.039 |
| Allegro soft | 0.037 / 0.562 | 8.980 / 10.034 | 0.001 / 0.078 | 0.519 / 0.794 | 63/63 | 16.851 / 21.166 / 21.319 |

同段（step 50–70）官方 `trajectory_mjwp` 原始碰撞体穿透：

| 手 | 中位 (mm) | p95 (mm) | max (mm) |
|---|---:|---:|---:|
| Inspire | 0.29 | 1.69 | 3.11 |
| Allegro | 12.19 | 15.72 | 15.78 |

### 判断

- 软区域的目标误差显著优于精确点（Inspire p95 23.506→5.368 mm；Allegro 0.048→0.562 mm），且偏心距不再是 0（Inspire 14.0 mm、Allegro 9.0 mm），说明表示层确实生效。
- 但 QP 非目标约束没有把穿透压到官方同段基线：Inspire 22.9 mm（官方 0.29 mm），Allegro exact 46.5 mm / soft 16.9 mm（官方 12.19 mm）。**Phase A 未达到解锁条件。**
- 目标接受 42/63 的 Inspire 是 `middle` 目标不可达（gap 23 mm）；Allegro 63/63 也只是视觉 pad gap 通过，目标碰撞体仍有 18–20 mm 穿透，不能用“目标接受”掩盖。

最终帧最坏原始碰撞对：

- Inspire exact：`palm_0/right_object_5` **−23.01 mm**；`thumb_0/right_object_5` −14.96 mm。
- Inspire soft：`palm_0/right_object_4` **−22.67 mm**；`index_1/right_object_5` −20.79 mm；`ring_1/right_object_4` −14.41 mm。
- Allegro exact：`palm_0/right_object_7` **−46.90 mm**；`palm_0/right_object_3` −30.94 mm。
- Allegro soft：`thumb_0/right_object_5` **−18.58 mm**；`thumb_1/right_object_5` −16.41 mm。
- 这证明不是“目标指腹到达”问题，而是整手/近端 link 的路径与 QP 约束被穿透；当前实现不能进入 Phase B。

产物：
- `D:\ObjectCentric\data\experiments\contact_phase_a_qp\{inspire,allegro}_{exact-point,soft-region}\metrics.json`
- 同目录 `*_pad_contact.mp4`（720×480、21 帧、2.625 s）
- `D:\ObjectCentric\docs\logs\contact_phase_a_qp_*.log`

---

## 2026-11-20 星期五 · 接触优化实现与碰撞路径阻断

### 已实现

- `sim/pad_contact.py`：固定远节掌侧 `p_pad/n_pad` site，静态图人工确认 Inspire 末端位置正确。
- `sim/solve_object_contact.py`：远端视觉 mesh 选点、真实曲面软区域、2 DoF `PadNormalTask`、显式碰撞限制、碰撞线搜索、官方基线读取、视频叠加目标点/区域/法向箭头。
- `tools/test_object_contact.py`、`tools/test_pad_contact.py`：17/17 通过。法向任务雅可比秩为 2，绕法向轴零约束；软区域投影到真实 mesh patch 并记录指腹到区域中心距离。

### 单帧诊断（官方 `trajectory_mjwp` step 50，同对象/标签/初态）

| 条件 | 目标误差 thumb/index/middle (mm) | 指腹-区域中心 (mm) | pad 表面间距 (mm) | 全对象穿透 (mm) | 阻断 |
|---|---|---|---:|---:|---:|---:|
| Inspire 无碰撞 exact | 0.02 / 7.23 / 23.55 | 0.48 / 7.08 / 24.03 | 0.48 / 0.31 / 23.32 | 22.94 | 0 |
| Inspire 无碰撞 soft | 4.28 / 6.59 / 3.49 | 13.89 / 15.38 / 12.29 | 2.19 / 1.65 / 2.79 | 20.80 | 0 |
| Allegro 无碰撞 exact | 0.04 / 0.03 / 0.05 | 0.51 / 0.53 / 0.48 | 0.47 / 0.53 / 0.48 | 46.45 | 0 |
| Allegro 无碰撞 soft | 0.04 / 0.02 / 0.03 | 10.04 / 6.53 / 8.98 | 0.54 / 0.52 / 0.52 | 19.00 | 0 |

这些无碰撞结果是“几何可达性诊断”，不是物理可行结果；穿透数说明目标姿态会穿过碗。

### 碰撞感知结果

同帧加显式碰撞约束、线搜索后，实际阻断发生在下列迭代，不是“第 1 次迭代”：

- Inspire exact：第 **83** 次迭代被拒；拒绝候选的目标 pair `collision_hand_right_index_0/right_object_5` 为 **−9.026 mm**，当前目标硬下限 `−9.000 mm`；其他 pair 最小 0 mm。最终目标误差 23.2/19.2/29.9 mm，全对象穿透 8.98 mm。
- Inspire soft：第 **7** 次迭代被拒；拒绝候选的非目标 pair `collision_hand_right_thumb_1/right_object_5` 为 **−4.027 mm**，硬下限 `−4.000 mm`。最终目标误差 41.0/18.2/68.4 mm，穿透 4.00 mm。
- Allegro exact：第 **46** 次迭代被拒；拒绝候选的非目标 pair `collision_hand_right_palm_0/right_object_7` 为 **−4.010 mm**，硬下限 `−4.000 mm`。最终目标误差 20.9/21.5/1.99 mm，穿透 3.98 mm。
- Allegro soft：第 **34** 次迭代被拒；拒绝候选的非目标 pair `collision_hand_right_palm_0/right_object_7` 为 **−4.060 mm**，硬下限 `−4.000 mm`。最终目标误差 43.4/43.6/37.5 mm，穿透 4.00 mm。

### 阈值与初态核对

- 没有字面量 `4.0 mm` 常量；4 mm 来自 `required_other = min(baseline_other, collision_margin_other + collision_search_buffer)`，本次参数为 `−0.005 + 0.001 = −0.004 m`，即 **4 mm 硬验收上限**。
- 目标侧为 `−0.010 + 0.001 = −0.009 m`，即 **9 mm**；Inspire exact 实际触发的是这条目标上限，不是 4 mm。
- 官方基线穿透中位 Inspire **4.93 mm**、Allegro **4.41 mm**；4 mm 上限比官方中位还严，不能作为公平判据。
- step 50 初态：Inspire 全对象穿透 0.086 mm（target_min −0.086 mm，other_min 7.496 mm）；Allegro 0.444 mm（target_min 2.468 mm，other_min −0.444 mm）。初态没有接近 4 mm 上限。

### 当前判断

- 软区域实现有效：无碰撞诊断中它确实不再退化为中心点，Inspire/Allegro 的指腹-中心距离都出现独立分布。
- 碰撞感知的阻断主要是**4 mm 非目标硬上限**和**9 mm 目标硬上限**，不是软区域公式；但这个硬上限是为了本地线搜索安全引入的，当前确实比官方基线更严。
- 在完成图像确认前，不开始多起点/预接触改造；下一步按用户修正版合同执行。

---

## 2026-11-20 星期五 · SPIDER 接触区域运动学对照：点可解不等于真实接触

### 研究边界与实际完成范围

- 按 Zirui 批准，使用 SPIDER 的 Inspire、Allegro 与同一碗 `20200709_150906` 做最小对照。安装独立环境 `D:\ObjectCentric\.venv-spider`，MuJoCo 3.7.0、mink 1.1.0；没有安装 Warp、没有训练 RL 或接触预测器。
- 原始 SPIDER MANO `ik_fast.py` 已实际运行并保存两种手的 `trajectory_kinematic.npz` 和 `trajectory_ikrollout.npz`。官方发布 NPZ 也已开窗回放并导出 MP4。**发布记录回放不等于本机复现官方 MPC/控制。**
- SPIDER 发布文档明确：25 帧 human keypoints 在 IK 裁剪/滤波前，不与 21 帧机器人参考逐帧对齐；因此本轮只评价稳定持握几何，不评价接触建立/释放时序。
- 官方碗 mesh 与 SPIDER 发布 mesh 的局部坐标约定相容：顶点中位最近距离 **0.0024 mm**，平移约 **[-0.091, 1.707, -1.442] mm**。原始相机系不能直接当 SPIDER 世界系使用。

### 同协议对照（21 帧，720×480，1.75 s）

- 条件：相同物体参考轨迹、相同初始 MANO 姿态、相同 mink/DAQP 后端、每帧 32 次迭代；固定拇指/食指/中指语义分配。接触目标来自已验收的 DexYCB 稳定段第 32 帧局部物表点；软区域半径 10 mm。
- **穿透不是任务成功指标；这里指 MuJoCo 手–物碰撞几何的最大互穿深度，单位 mm。指尖误差是 site 到物表目标中心的欧氏距离，单位 mm。**

| 手型与参考 | 末帧拇指/食指/中指指尖误差（mm） | 全段最大手–物穿透（mm） | 可得结论 |
|---|---|---:|---|
| Inspire MANO | 22.537 / 18.891 / 20.646 | 15.668 | 原始重定向未给出可靠接触 |
| Inspire 精确物表点 | 0.0156 / 0.0225 / 0.0370 | 9.915 | 位置点能跟踪，但接触几何不成立 |
| Inspire 软接触区域 | 0.0156 / 0.0225 / 0.0370 | 9.915 | 与精确点几乎同一解，未证明独立价值 |
| Allegro 精确物表点 | 0.0039 / 0.0011 / 0.0054 | 20.123 | 跨手型都能到点，但都穿模 |

- **官方成功轨迹的穿透基线（同资产实测）**：Inspire 最大 **11.60 mm**、平均 **3.70 mm**、中位 **4.93 mm**、p95 **9.77 mm**，136/175 帧有穿透；Allegro 最大 **15.78 mm**、平均 **5.45 mm**、中位 **4.41 mm**、p95 **14.09 mm**，134/175 帧有穿透。**因此不能再用“IK 必须 0 mm 穿透”作为判据。**
- 按基线重新判断：Inspire 精确点最大 9.92 mm 虽低于官方最大，但平均 9.81 mm、100% 帧 >5 mm，明显劣于官方平均 3.70 mm/41.1% 帧 >5 mm；Allegro 精确点平均 18.94 mm、最大 20.12 mm，也明显劣于官方。**这支持“IK 目标定义仍有问题”，不支持“接触表示更稳定”。**
- 软区域与精确点轨迹基本重合：当前切向松弛没有促使求解器选择不同的实际接触点，不构成“软区域更稳”的证据。其目标函数仍需真正实现“圆盘内切向梯度为零”。
- 指尖 site 与胶囊表面实测：Inspire site 位于指腹表面内 **5 mm**；Allegro 位于表面内 **2 mm**。旧版把 site 送到物面会等价于把指腹压进物体约 2–5 mm，必须改用真正的 pad surface point。

### 根因与失败过程

- 初期多组结果因 `mink.Configuration.q` 返回副本、状态更新与目标投影实现错误而无效；已改为 `Configuration(model, q=...)` 初始化、直接写 `data.qpos`，固定物面目标不再随当前指尖移动。相关单元测试已补齐。
- SPIDER 使用显式 `<pair>` 且 `contype=conaffinity=0`；mink 默认过滤后得到 **0** 条有效手–物碰撞约束。实验模型副本开启对应位掩码后实测 **99** 条生效，但这不等于能自动修复穿透初始状态或几何不相容目标。
- Inspire 指尖 site 与指腹碰撞几何中心相差约 **18–24 mm**；Allegro 约 **10–16 mm**。因此“指尖 site 到物面”与“指腹表面不穿透”不是同一约束。接触区域若不带接近方向和机器人接触几何，单纯点跟踪可能把指腹压入物体。
- 后续几何接口应直接约束机器人接触表面与物体局部区域，而不是换一种 MANO 指尖重定向；这是当前需要验证的最小研究点，不是再叠 RL 或新网络。

### 文件与验证

- 新建 `D:\ObjectCentric\sim\replay_spider_reference.py`：读取发布 NPZ、时间轴检查、窗口回放、FFmpeg 视频和诊断指标。
- 新建 `D:\ObjectCentric\sim\solve_object_contact.py`：固定物表点/软区域参考的 mink 对照、显式碰撞对适配与运动学视频；包含实验性指腹接触任务，**尚未证明消除穿透**。
- 新建 `D:\ObjectCentric\tools\test_replay_spider_reference.py`、`D:\ObjectCentric\tools\test_object_contact.py`；合并运行 **12/12 通过**。
- 修改 `D:\ObjectCentric\repos\spider\spider\io.py`：将 torch/插值依赖延迟到 `load_data()`，使纯 IK 路径工具不依赖 torch；原文件保留 `io.py.bak`，未改算法。
- 新增官方必要源码与资产于 `D:\ObjectCentric\repos\spider\`、`D:\ObjectCentric\data\external\spider\`；原始 DexYCB 与已验收标签未覆盖。
- 同协议视频与指标：`D:\ObjectCentric\data\experiments\contact_kinematics\inspire_mano_from_free\`、`inspire_exact_point_from_free\`、`inspire_soft_region_from_free\`、`allegro_exact_point_from_free\`；每目录含 `trajectory_contact.npz`、`metrics.json` 和对应 MP4。
- 日志位于 `D:\ObjectCentric\docs\logs\`；失败视频和错误中间实验不作为方法结果。
- **下一步只做一个最小接口验证：物体局部接触区域 → 机器人自身接触表面点与接近方向 → 非目标 link 无穿透；在该接口成立前，不训练接触预测器、不扩展到 RL。**

---

## 2026-11-20 星期五 · DexYCB 跨物体接触标签与纯几何候选扩充

### 研究定位（本轮与 Zirui 对齐）

- **C2Dex**：从单目视频重建手物交互，DexYCB 用于评估；本轮只借鉴其 **§III-A-b 时序稳定化**：局部稳定段、物体规范坐标、逐手顶点 DBSCAN 主导簇、medoid 与回投。
- **Object-Centric Motion Priors（Hong & Zhang, AAAI-26）**：直接把 DexYCB/ARCTIC 的 MANO 与物体位姿作为训练数据，用历史手物状态自回归预测未来手物状态；不依赖 RGB 训练预测器。论文中的接触奖励来自 **SAPIEN 仿真碰撞检查**，不是物体侧接触区域预测。
- **当前任务边界**：本轮只负责在 DexYCB 上派生接触标签，不展开网络设计。后续在其预测范式上增加接触区域/手指/事件监督；部署输入和未来网络结构另行确定。
- 已确认：标签生成可直接使用 DexYCB 已有 MANO、物体位姿与物体 mesh，不需要把 RGB 作为几何标签计算输入；RGB 用于完整视频人工质检。几何标签不等于力/触觉真值。

### 官方物体模型与数据资产

- DexYCB 官方工具包实际使用 `models/<物体>/textured_simple.obj`，不是所有物体都可直接用 YCB `google_16k/textured.obj`。马克笔使用后者时模型投影中心与官方 mask 相差约 **26 px**；换成官方 `textured_simple.obj` 后相差约 **(0.69, 4.17) px**。此前“马克笔零候选是细长遮挡导致”的归因被推翻，根因是物体模型坐标约定不一致。
- 从 YCB-Video 官方模型包取得全部 **21 件** `textured_simple.obj`，保存在 `D:\ObjectCentric\data\raw\models\<物体名>\textured_simple.obj`。默认碗模型已切换到官方版本。
- 本地 `20200709-subject-01.tar.gz` 共 **100 条序列**；每种 YCB 物体 5 次抓取，每条 8 个相机。碗、马克杯、马克笔共 **15 条、单相机 1094 帧**；已提取这 15 条的主相机 RGB、逐帧标签和 `meta.yml`，完整性校验通过。

### 跨物体轮廓/射线版本：人工验收结论

- Zirui 已目视确认 **碗 `20200709_150906`、马克杯 `20200709_150949`、马克笔 `20200709_152541`** 的接触位置较正确且稳定。这里的碗验收指后续官方 `textured_simple.obj` 复核版。
- 另外产出水罐 `20200709_145837` 与漂白剂 `20200709_150326`，但轮廓/射线版本全观测到 medoid 的最大偏移中位分别 **19.24/17.95 mm**，不能直接按“顶点固定”视为高质量标签；电钻 `20200709_151502` 为零候选。

### 纯几何候选：实现与全量结果

- 在 `build_contact_c2dex.py` 新增 `candidate_contacts_geometric`：将 MANO 手顶点和法向变换到物体规范系，调用已有 `closest_points_on_mesh` 求最近物表点；保留 **绝对距离 ≤4 mm + 法向一致性 score>0** 的候选条件。候选生成不再使用轮廓、相机 mask 或射线。
- **后续局部稳定段、规范坐标聚合、DBSCAN（5 mm/min_samples=3）、medoid 与逐帧回投均保留**。用户确认的稳定性来自这套 C2Dex 后处理，不是滑动平均或强制 ON。
- `load_records(..., use_geometric_candidates=True)` 默认启用纯几何候选，旧轮廓/射线函数仍保留；命令行目前没有暴露候选方法开关。
- 纯几何版已跑 16 条序列（含零候选诊断），其中 **9 条有效、5 种物体、485 个稳定帧、49,581 个稳定顶点–帧**：

| 序列 | 物体 | 稳定帧 | 唯一手顶点 | 稳定顶点–帧 | 全观测到 medoid 最大偏移中位（mm） |
|---|---|---:|---:|---:|---:|
| `20200709_145837` | 水罐 | 63 | 265 | 8333 | 6.24 |
| `20200709_150326` | 漂白剂罐 | 53 | 177 | 9381 | 8.58 |
| `20200709_150613` | 碗 | 60 | 86 | 5160 | 10.49 |
| `20200709_150654` | 碗 | 49 | 141 | 4794 | 7.28 |
| `20200709_150906` | 碗 | 42 | 91 | 3822 | 11.68 |
| `20200709_150949` | 马克杯 | 59 | 103 | 6077 | 5.25 |
| `20200709_151032` | 马克杯 | 55 | 165 | 7299 | 3.46 |
| `20200709_152506` | 马克笔 | 55 | 56 | 2482 | 4.01 |
| `20200709_152541` | 马克笔 | 49 | 58 | 2233 | 2.23 |

- 注：上述散布统计包含被 DBSCAN 丢弃的离群观测，不是“保留簇内误差”或接触正确率。顶点增多不自动等于物理正确，必须逐条视频审查。
- Zirui 已对纯几何版 **碗 `150906`、马克杯 `150949`、马克笔 `152541`** 给出“接触点稳定，且较为合理”的人工验收。**其余 6 条尚未得到用户视频验收，不能直接进入训练。** `150654` 旧版曾出现明显滑动，也不能因纯几何顶点增多就自动翻案。
- 若暂按历史 10 帧 + 未来 5 帧、stride=1 估算，9 条约 **534 个窗口**；这是窗口数估算，尚未真正切窗、划分数据集或训练。最终历史/预测长度和输入接口待下一轮锁定。

### 零候选诊断：不能都归因于相机

- `150735` 只有 **25/72** 帧手部有效标注，30–71 帧手缺失。
- `150830`、`151110`、`151148`、`152624`、`152716`、`152757` 手部标注大多完整，但第 40 帧 MANO 手顶点到目标物体的最近距离最小值仍为 **230.8–261.1 mm**，4/10/20 mm 内均无手顶点；纯几何与轮廓/射线都为零候选。
- 例如 `150830` RGB 中手确实接近碗，但 MANO 平移与碗 `pose_y` 平移的 x 分量相差约 **247 mm**。当前证据指向这些序列的手物位姿/目标物体对应关系异常，尚未完成系统根因修复；**不能简单声称“数据标注错误”并全部丢弃，也不能用放宽距离阈值伪造接触。** 下一轮应投影物体 mesh、核对 `pose_y` 与相机系/物体 slot，并与其他相机及官方工具交叉验证。
- 曾尝试给 `152624` 换相机 `932122062010`，只有 2 个候选帧、0 个稳定顶点，未解决问题。后续不再把“换相机”当纯几何零候选的通用修复。

### 测试、产物与下一轮入口

- 当前 `tools.test_contact_c2dex` **16/16 通过**；包含默认 mesh 路径契约测试。未训练任何模型，未生成正式训练集。
- 修改 `D:\ObjectCentric\tools\build_contact_c2dex.py`：默认官方碗 mesh；新增纯几何候选及默认启用开关。修改 `D:\ObjectCentric\tools\test_contact_c2dex.py`：新增官方模型契约测试。
- 新建/覆盖对应序列的 `D:\ObjectCentric\data\processed\dexycb_<序列>_geometric\labels_contact_c2dex_geometric.npz` 与 `summary_contact_c2dex_geometric.json`，以及 `D:\ObjectCentric\docs\videos\dexycb_<序列>_geometric.mp4`；旧 SDF 与历史轮廓/射线对照未因本轮研究定位改变而删除。
- **待修正的元数据问题**：当前纯几何 summary 的 `method`/`data_adaptation` 仍沿用“silhouette/ray/normal”旧描述，与真实候选算法不一致；下一轮先修正并明确候选方法写入标签/summary，避免误读。
- 临时统计/诊断脚本位于 `D:\ObjectCentric\data\_tmp\compare_candidates.py`、`summary_geometric.py`、`diagnose_zero.py`，仅用于本轮只读核对，不是训练管线。
- 下一轮优先事项：①修正产物元数据与候选方法记录；②审查剩余 6 条有效序列视频；③系统定位 6 条手物位姿不匹配序列；④在确定输入输出、坐标系、历史/预测长度、按完整序列防泄漏划分后，再切窗并做小规模训练。数据量不足时可扩其他 DexYCB subject/setup 包，但不以单纯堆帧数替代有效性验证。

---

## 2026-11-19 星期四 · C2Dex 清理与同物体新序列验证

### 清理与验收状态

- 经 Zirui 明确同意，删除首版错误 C2Dex 视频/标签、旧手指折线演示及其脚本/测试、一次性 MANO 检查产物、可重生成 PNG 帧缓存和失效下载/网页缓存，约 **108 MB**。
- 原始 DexYCB 数据、MANO 模型/依赖源码、当前 C2Dex 代码和已验收产物、SDF 对照均保留。
- `20200709_150906` 的 `dexycb_20200709_150906_contact_c2dex_geometric.mp4` 经用户目视确认“非常稳定且一致，看起来也比较合理”：**该序列的几何位置与时序一致性通过人工审查**。不扩大为力/触觉真值。
- 共用相机/文件读取、手指名称和投影函数迁入 `build_contact_sdf_video.py`；删除旧演示入口后 SDF **2/2**、C2Dex **15/15** 测试仍通过。

### 数据获取与第二序列实测

- 用户下载完整官方包 `D:\ObjectCentric\data\20200709-subject-01.tar.gz`，实测大小 **12,412,314,463 字节**。
- 从本地包只提取 `20200709_150654` 的 `meta.yml`、相机 `932122060861` 的 **72 帧 RGB + 72 帧标签**，不解开整包。
- 新序列同为 `024_bowl`，但抓取实例不同；使用与已验收序列完全相同的算法参数：局部关节 20°、手物相对平移 20 mm/帧、相对旋转 15°/帧、DBSCAN 5 mm/min_samples=3、三维候选支撑 4 mm。**没有针对新序列调参。**
- 前 5 帧缺失手，67 帧有效手；稳定段为 **49–71 帧（23 帧）**，25 个稳定顶点，共 575 顶点–帧，段内继承 64.0%。
- 表示一致性仍成立：段内规范坐标范围/相邻变化均 **0 mm**。但观测到 medoid 的最大偏移中位数 **72.72 mm**、最大 **89.04 mm**，远高于已验收序列的 **5.87/26.14 mm**。
- 视频显示碗在持握段发生明显转动，部分黄色稳定点偏离可见手指接触区域。结论：**这条新序列不支持“固定物表接触”假设，不能作为已验收标签。**固定点不等于正确接触；当前局部段判据不能保证同一手顶点不沿物面滑动。
- 新物体 `20200709_152541` 的 RGB/标签已提取，目标为 `040_large_marker`；因对应 mesh 下载网络超时，未生成跨物体结果。不得用碗或其他物体模型替代。

### 文件改动

- 修改 `D:\ObjectCentric\tools\build_contact_sdf_video.py`：收拢仍使用的 DexYCB 基础函数，旧演示依赖已移除。
- 修改 `D:\ObjectCentric\tools\build_contact_c2dex.py`：数据来源（序列/相机/mesh/内参/betas/goal/输出）改为参数；默认参数不变；PNG 缓存移至 `data\_tmp\frames`。
- 新建 `D:\ObjectCentric\data\raw\dexycb_20200709_150654\20200709_150654\`：本地官方包提取的 72 帧 RGB/标签和元数据。
- 新建 `D:\ObjectCentric\data\processed\dexycb_20200709_150654\labels_contact_c2dex_geometric.npz`、`summary_contact_c2dex_geometric.json`：新序列诊断结果，**未验收，不用于训练**。
- 新建 `D:\ObjectCentric\docs\videos\dexycb_20200709_150654_contact_c2dex_geometric.mp4`：72 帧、10 fps 审查视频，保留用于识别滑动边界。
- 新建 `D:\ObjectCentric\data\raw\dexycb_20200709_152541\20200709_152541\`：74 帧 RGB/标签与元数据；缺目标 mesh，未产出标签。
- 旧演示脚本 `build_dexycb_sample_video.py`、一次性检查脚本和错误 C2Dex 首版已删除，不再保留作可用输入。

### 当前结论与下一步

- C2Dex 模块机制复现和单序列人工验收已完成，但**跨序列固定接触成立性未通过**。
- 先由 Zirui 看新视频确认这是否为真实滑动/转碗；不擅自增加平滑或调阈值抹掉它。
- 当前代码需把“接触证据散布/支持率”作为输出验收条件，而不是只看规范坐标恒定；是否改局部段定义属于后续方法问题，先不扩大战线。

---

## 2026-11-18 星期三 · C2Dex 物体侧接触一致性模块工程复现

### 已实现与实测

- 按 C2Dex §III-A-b 实现：手/物轮廓候选、相机射线物表交点、法向一致性、物体规范坐标、局部稳定段、逐手顶点 DBSCAN 主导簇与 medoid 回投。未实现 §III-A-c 手部轨迹优化和 §III-B 重定向。
- 局部段使用 MANO 原生局部关节旋转变化，以及 MANO 根旋转与已验证解码腕点定义的全局手–物相对位姿；不再用关节点方向/手掌基向量近似。
- 当前序列的主要稳定段为 **32–73 帧（42 帧）**；32 帧局部关节最大变化 **20.78°**，超过暂定 20° 阈值而切段。局部段阈值不是论文公布值。
- 稳定手顶点 **18 个**，拇指/中指各 9 个；稳定目标共 **756 顶点–帧**，当帧独立候选 **149 顶点–帧**，段内继承 **617（81.6%）**。
- 同一手顶点在同一局部段内，规范物表坐标最大范围/最大相邻帧变化均为 **0 mm**；这是 C2Dex 表示的一致性验收，不是接触物理真值。
- 所有稳定点到最近物表点的最大几何残差 **0.050 mm**。第 0 帧缺失手保持无候选/无稳定目标；74 帧输出形状与 NaN 约定已检查。
- 观测到 medoid 的最大偏移（全部观测，包括被 DBSCAN 排除的次要簇）为：最小 **1.83 mm**、中位 **5.87 mm**、90 分位 **17.51 mm**、最大 **26.14 mm**。其中拇指顶点 759 的 10 次观测只有 3 次属于 5 mm 主导簇，证据较弱，不能把固定点直接当正确标签。
- 单元测试 **15/15** 通过；两个 Python 文件 `py_compile` 通过；视频 ffprobe：H.264，640×480，74 帧，10 fps，7.4 s。

### 修复过程

- 首轮仅用轮廓/法向时混入大量遮挡候选，手到射线物表点间距曾达 256–382 mm；加入手顶点到物体三角面的 **4 mm 三维近邻约束**，但保留射线物表点作为 C2Dex 候选表示。这个近邻约束是本地数据适配，不冒充论文原步骤。
- 删除 MANO 法向“按质心方向翻转”的错误启发式，保留原生面绕序。
- 修复 `stable_finger_id` 字段名、裁剪/保存时遗漏证据数组、可视化宽高顺序，以及 MANO 全局平移误除 1000 的错误。全局变换已通过解码腕点对齐测试。

### 文件

- 修改 `D:\ObjectCentric\tools\build_contact_c2dex.py`：上述候选、局部段、规范坐标聚合、证据统计和视频输出。
- 修改 `D:\ObjectCentric\tools\test_contact_c2dex.py`：新增/修正局部旋转、全局变换、三维候选支撑、证据统计等验收测试。
- 覆盖中间试验产物 `D:\ObjectCentric\data\processed\dexycb_20200709_150906\labels_contact_c2dex_geometric.npz`：候选、稳定物表目标、观测数与散布、局部段；不覆盖原 SDF 标签。
- 覆盖 `D:\ObjectCentric\data\processed\dexycb_20200709_150906\summary_contact_c2dex_geometric.json`：实测统计、参数和适配声明。
- 覆盖 `D:\ObjectCentric\docs\videos\dexycb_20200709_150906_contact_c2dex_geometric.mp4`：全段审查视频，显示局部段、关节/相对位姿变化、观测与继承数量。
- PNG 帧缓存使用 `data\_tmp\frames\<序列名>\`，不作为正式产物保留。首版错误 C2Dex 的视频、标签和统计已按用户授权删除；禁止重新使用无 `geometric` 后缀的旧结果。

### 未验收边界

- 只完成一条序列上模块定义和数值一致性验证；视频位置正确性仍须 Zirui 审核，未获准用于训练。
- 本模块输出的是**物体侧接触目标点**，不是已验证的接触面积、接触力或触觉真值。
- 只在一个主要稳定持握段验证，不能据此宣称跨物体、跨序列或频繁手内重抓有效。

---

## 2026-11-18 星期三 · 阶段总结：核心方向、文献边界与当前进展

> 综合 2026-11-16/17 的实际产物；不是新的模型实验结论。

### 1. 目前确定的核心方向

一句话：

> **从人类手物交互数据学习“物体应该如何运动，以及实现该运动所需的接触区域/事件”，由同一宿主手型实现；部署时用最新观测在线更新物体任务先验；跨手型后置。**

拆成四个可检验部分：

1. **任务语义**：一句话任务定义，例如 `pick up the bowl`；不是动作类别或阶段分类。输入不能使用未来精确目标位姿，否则是答案泄漏。
2. **物体任务轨**：`历史 RGB + 物体历史状态 + 手部交互历史 → 未来物体轨迹/位姿`。它回答“为了完成这个 goal，物体应该怎么动”。
3. **接触轨**：在物体局部坐标系表示接触区域、接触手指和建立/保持/释放事件；当前先只保证“接触位置正确”，接触方向暂时不做。它回答“实现这种物体运动需要哪些接触”。
4. **部署更新**：只使用当前/历史观测滚动更新，不偷看未来；先在同一手型上验证，跨手型作为后续泛化，不作为当前前置条件。

同时确定：

- **MANO 只作为离线标签生成工具**，不作为部署时的手部输入接口；部署侧手部历史应由接触区域、物体局部点、接触事件等表示，而不是要求机器人拥有 MANO。
- 当前先做“单序列/单物体/单相机”的标签与数据契约，再扩展数据规模；未训练任何模型。
- 任何新标签或视频先给人看并确认，再进入训练。

### 2. 明确不做什么

- 不做“更准确地复现人类手”的关节/网格跟踪；
- 不把“物体轨迹＋接触事件”这个宽泛表示本身当作创新；
- 不把 20 mm 或 4 mm 的几何阈值写成真实接触力/触觉真值；
- 不先用阶段识别器拆任务，再从阶段反推 goal；
- 不把跨手型当作当前主线的成立前提；
- 不声称“首次”“完全空白”。

### 3. 调研结果与近邻工作关系

结论先说：**“物体轨迹＋接触事件/接触区域＋在线更新/重规划”这条宽泛主线，已经被多篇工作分别覆盖。当前不能把表示本身当创新，只能验证一个更窄的假设。**

| 工作 | 已覆盖的内容 | 可借鉴 | 与当前方向的冲突/风险 |
|---|---|---|---|
| 原始 AAAI 工作（2611.05979） | 联合预测 MANO 手物状态；用预测参考训练 RL；部署时不在线预测 | 两阶段参考轨迹、接触标签生成 | 不能把“手物联合预测”当差异；其部署边界与在线更新不同 |
| ConTrack | 物体轨迹作为任务约束；接触事件/物体局部接触点作为风格先验 | **当前接触标注直接借鉴其手表面 SDF → 物体局部接触点流程** | 接触点/接触事件表示已被覆盖；我们的接触标注本身不能声明创新 |
| EgoCPT | 物体运动作为任务不变量，机器人接触作为隐变量 | 物体侧/接触实现分离 | 已有“物体运动 + 接触实现”分解；不能把该分解当新贡献 |
| PiHand | 目标物体轨迹 → 接触感知手物先验 → 接触进入 RL | 两阶段接口、接触图/接触条件化 | 与“先物体轨迹、再接触”高度接近；必须做对照，不能只说概念不同 |
| CHORD / FoLD | 物体中心接触 wrench/补偿力场，支持在线残差修正 | 作为最强在线修正基线；比较“重预测任务先验”与“局部力补偿” | “在线修正”本身不新；要证明修的是任务先验，而非只加力控 |
| SurgFlow | 物体查询点未来位移 + 接触分数；更新观测后重规划 | 物体点轨迹/接触分数的接口 | 已覆盖“物体轨迹 + 接触分数 + replanning” |
| FlowHOI | 语言 + 第一人称观测生成手、物体和接触状态，再重定向到灵巧手 | 语言条件、手物接触状态生成 | 语言到接触的生成已有工作；我们只能在任务语义/表示边界上做窄差异 |
| C2Dex / Obj-Dex / HOP | 接触重定向、接触先验、物体中心策略 | 接触区域/重定向的工程实现 | 单纯“用接触点替代 MANO”不成立为创新 |
| ReContact / ReTouch / CIMI / N0-TWAM / CTP / OmniContact | 接触计划、触觉修正、接触面轨迹、在线接触/重规划 | 接触事件、接触区域、在线反馈的具体机制 | 接触事件与在线反馈均已有覆盖；不能把“加入接触/在线”本身当新点 |
| Learning Dynamic Grasping | 从初始手物状态预测接触图和手部姿态 | 初始状态到接触图的监督形式 | 与“接触图预测”存在直接冲突 |

**目前可写的差异只能是一个待验证假设，不是已证结论：**

> 在同一宿主手型上，用一句话任务语义条件化的“物体轨迹 + 物体局部接触区域”两段式先验，是否优于仅物体轨迹、完整手部跟踪和现有接触先验；部署时更新物体任务先验是否带来额外适应性。

即使这个假设成立，也必须用同协议、同手型、配对基线证明；不能靠“我们有接触轨”宣称创新。

### 4. 当前进展

#### 数据与物体

- DexYCB 单序列 `20200709_150906`，相机 `932122060861`，74 帧；
- 目标物体 `024_bowl`（YCB ID 13）；`ycb_grasp_ind=1` 是下标，不是 YCB ID；
- 第 0 帧无手部标注；手部有效帧 73。

#### MANO 手部重建

- 使用官方 `manopth.ManoLayer(use_pca=True, ncomps=45)`；
- 输入 `pose_m[:48]` + subject 10 维 `betas` + `pose_m[48:51]`；
- 第 35 帧：778 顶点、1538 面；21 个关节与官方 `joint_3d` 平均/最大误差 **0.0001 mm**；手腕重投影 **0.0 px**；
- 已生成并通过单帧手网格投影验收图。

#### 接触标注（ConTrack 流程）

- 手网格在物体局部系计算每个手部顶点到 `024_bowl` 三角面的最近点/有符号距离；
- `signed distance <= 4 mm` 判定为接触手部顶点；
- 最近点转回物体局部坐标，作为物体侧接触点；
- 结果：接触帧 **30–73，共 44 帧**；接触顶点 **2209**；
- 分指：拇指 1579、食指 27、中指 603、无名指 0、小指 0；
- SDF：最小 **−1.06 mm**、中位 **46.93 mm**、最大 **632.31 mm**；负值顶点 235；
- 接触区域中心相邻帧位移中位数约 **2–3 mm**；视觉抽查未见跑到背景/碗背面；
- 4 mm 是候选阈值，不是真实接触力；阈值敏感性尚未做。

#### 旧版区域标签

- 之前用“手指关节中心线 + 20/25 mm 区域 + 连通面片”得到的黄色 patch 仍保留，但已不作为最终接触标签；
- 该版本的缺陷：没有手部表面、区域会随阈值/连通块变化、黄色中心不是接触中心。

#### 产物

- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\labels_contact_sdf.npz`：74 帧手网格、SDF、接触掩码、物体局部接触点、分指计数；
- `D:\ObjectCentric\docs\videos\dexycb_20200709_150906_contact_sdf.mp4`：74 帧、10 fps、7.4 s；
- `D:\ObjectCentric\tools\build_contact_sdf_video.py`：ConTrack SDF 标注/视频；
- `D:\ObjectCentric\tools\mano_single_frame_check.py`：MANO 单帧验收；
- `D:\ObjectCentric\tools\test_contact_sdf.py`：SDF 符号/最近点测试，2/2 通过；
- 旧版标签/视频仍保留，未覆盖。

### 5. 尚未证明 / 下一步

1. **4 mm 阈值敏感性**：至少对照 2/4/6 mm，确认接触区域不是阈值运气；
2. **接触点归属**：当前按最近手指折线分配，需换/对照 MANO 顶点分区；
3. **数据规模**：当前只有单序列、单物体、单相机，不能说明泛化；
4. **核心假设未验证**：物体轨迹先验是否有增量、接触区域是否有增量、在线更新是否有增量，全部尚未训练/实验；
5. **文献冲突未消解**：PiHand/ConTrack/EgoCPT/CHORD 等已有相近表示，必须设计配对基线，不能用“概念不同”代替证据。

---


## 2026-11-17 星期二 · ConTrack 全段 MANO–物体 SDF 接触标注

### 结果

- 序列 `20200709_150906`，74 帧；第 0 帧无手，其余 73 帧用 MANO 手网格。
- 方法：官方 `manopth.ManoLayer(use_pca=True, ncomps=45)` → 778 顶点手网格 → 物体局部系 → 点到三角面最近点/有符号距离 → `sdf <= 4 mm` → 物体表面最近点。
- 接触阈值：**4 mm**（ConTrack 式候选阈值，不是物理真值）。
- 有接触的帧：**30–73，共 44 帧**；接触手部顶点总数 **2209**。
- 分指接触顶点数：拇指 **1579**、食指 **27**、中指 **603**、无名指 **0**、小指 **0**。
- SDF：最小 **-1.06 mm**、中位 **46.93 mm**、最大 **632.31 mm**；负距离顶点 **235** 个（穿透/拟合内嵌，未出现超过 2 cm 的深穿透）。
- 接触点物体局部坐标已保存；每根手指最多 51 个接触点。
- 接触区域中心相邻帧位移中位数：拇指 **2.92 mm**、中指 **2.05 mm**、食指 **2.22 mm**；不是逐帧随机跳动。
- 视觉检查第 25/35/50/73 帧：蓝色 MANO 手网格贴合真实手；红色手部接触点与黄色物体接触点集中在手–碗交界，没有跑到背景或碗背面。

### 产物

- `D:\ObjectCentric\tools\build_contact_sdf_video.py`：ConTrack SDF 标注与视频。
- `D:\ObjectCentric\tools\test_contact_sdf.py`：SDF 符号、最近点、表面区域测试（2/2 通过）。
- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\labels_contact_sdf.npz`：74 帧手网格、SDF、接触掩码、物体局部接触点、分指计数。
- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\summary_contact_sdf.json`：本次统计。
- `D:\ObjectCentric\docs\videos\dexycb_20200709_150906_contact_sdf.mp4`：74 帧、10 fps、7.4 s、640×480。

### 限制

- 4 mm 阈值会直接影响接触顶点数；尚未做 2/4/6 mm 敏感性对照。
- 接触顶点到手指的归属使用最近手指折线，不是 MANO 的解剖学顶点分区。
- 当前只处理单相机、单序列、单物体；没有训练。

---

## 2026-11-17 星期二 · MANO 单帧重建验收（ConTrack 前置）

### 结果

- 序列：`20200709_150906`，相机 `932122060861`，帧 `35`。
- MANO：官方 `manopth.ManoLayer(use_pca=True, ncomps=45)`；输入 `pose_m[:48]`、subject `betas`（10 维）、`pose_m[48:51]`。
- 输出：778 顶点、1538 面，手网格在相机系、米制。
- 与官方 `joint_3d` 对比：21 个关节平均误差 **0.0001 mm**，最大 **0.0001 mm**；手腕重投影误差 **0.0 px**。
- 投影手部顶点落在 `seg==255` 手 mask 内的比例 **80.46%**。
- 结论：单帧 MANO 解码链路通过；尚未生成全段接触视频，等用户确认。

### 环境改动

- 安装 CPU 版 `torch 2.15.0+cpu`、`smplx`、`trimesh`、`scipy`、`chumpy`、`opencv-python-headless`。
- `numpy` 固定 **1.23.5**、`scipy` 固定 **1.10.1**：官方 MANO 的 chumpy 与 numpy 2.x 不兼容。
- `manopth` 从本地源码 editable 安装；MANO 模型：`D:\ObjectCentric\mano_v1_2\models\MANO_RIGHT.pkl`。
- 旧标签测试 6/6 仍通过。

### 产物

- `D:\ObjectCentric\tools\mano_single_frame_check.py`：单帧解码、关节误差、手 mask 覆盖率、投影叠加图。
- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\mano_check\frame_0035_mano_overlay.png`
- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\mano_check\frame_0035_mano_check.json`

---

## 2026-11-16 星期一 · DexYCB 单序列：物体轨迹＋表面接触区域＋goal 视频

### 完成的任务

1. 从官方 DexYCB subject-01 包（Google Drive, 12 GB）用 HTTP Range 只取前 20 MB，流式解压出第一条序列 `20200709_150906` 的相机 `932122060861`；没有下载整包。
2. 从官方 calibration 包（16 KB）读取该相机内参；从官方 YCB 只下载被抓物体 `024_bowl` 的 google_16k mesh（7.25 MB），没有下载 1.4 GB 全 models 包。
3. 生成 74 帧样本标签与叠加视频；不训练模型。
4. 修正了上一版三个问题：第 0 帧缺失手被误标为可见；逐帧 20 mm 硬接触导致区域闪烁；`lift` 用相对首帧位移冒充离桌高度。
5. 将接触表示改为“手指折线附近的物体表面区域”，不再输出单点、法向、手指方向或阶段标签。

### 数据事实

- 序列：`20200709_150906`，相机：`932122060861`，74 帧。
- `meta.yml`：`ycb_ids=[1,13,15]`，`ycb_grasp_ind=1` ⇒ 被抓物体 `024_bowl`（YCB ID 13）。
- 手部有效帧：73；无效帧：`[0]`。第 0 帧 `pose_m` 全 0、`joint_2d/3d` 全 -1、手部 mask 为空，按官方缺失约定处理。
- 物体表示：`object_pose_cam` 为 YCB 模型系到相机系的 `[R|t]`；`object_origin_cam` 是模型原点，不是碗的几何中心；`object_center_cam` 是 mesh 包围盒中心变换后的位置。没有用相对首帧位移定义“抬起”。
- 接触距离：每根手指的 4 个关节连成折线，计算物体 mesh 顶点到该折线的最小距离；保留连续距离，不输出 `contact=True/False` 真值。
- 表面区域：距手指折线 ≤20 mm 且法向朝向手指的 mesh 顶点；首次进入用 20 mm，已进入后用 25 mm 跟踪，并选与上一帧重叠最大的连通面片；20/25 mm 是**区域尺度/手指近似半径**，不是接触物理阈值。
- 任务定义：只有一句话 `goal_text="pick up the bowl"`；不再生成 approach/grasp/lift/release 阶段。
- 物体轨迹参考点（首/末）：`object_center_cam` 从 `[-0.067717, 0.191692, 0.906836]` m 到 `[0.022334, 0.015502, 0.752660]` m。

### 区域稳定性（相邻帧顶点集 IoU，仅统计区域非空的相邻帧）

| 手指 | 测量对数 | 中位 IoU | 25 分位 IoU | 最小 IoU | IoU≥0.5 比例 | 区域顶点中位数 | 状态 ON 帧数 | 状态切换次数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| thumb | 48 | 0.851 | 0.742 | 0.089 | 0.979 | 306 | 49 | 1 |
| index | 42 | 0.802 | 0.672 | 0.469 | 0.976 | 15 | 43 | 1 |
| middle | 41 | 0.886 | 0.792 | 0.466 | 0.976 | 129 | 42 | 1 |
| ring | 41 | 0.813 | 0.658 | 0.222 | 0.878 | 25 | 42 | 1 |
| pinky | 0 | — | — | — | — | 0 | 0 | 0 |

接触状态使用进入 20 mm、跟踪 25 mm 的双半径：一旦某指进入，后续在与上一帧区域重叠最大的面片上继续跟踪；只有 25 mm 内完全没有候选面片时才退出。因此四个手指各只发生 **1 次** 状态切换，没有逐帧 ON/OFF。  
区域仍是几何候选，不是触觉/力真值；食指和无名指的区域顶点数很小（中位 15/25），视频里看起来接近小点，不能据此声称真实接触面积。


### 产物

- `D:\ObjectCentric\tools\build_dexycb_sample_video.py`：修改；读取数据、生成物体轨迹/表面区域、渲染视频。
- `D:\ObjectCentric\tools\test_build_dexycb_sample_video.py`：新建；6 个验收测试，覆盖缺失手、goal/无 stage、表面连通区域、区域稳定性、接触状态保持。
- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\labels_frame.npz`：覆盖；74 帧标签。
- `D:\ObjectCentric\data\processed\dexycb_20200709_150906\summary.json`：覆盖；本次统计。
- `D:\ObjectCentric\docs\videos\dexycb_20200709_150906_labels.mp4`：覆盖；74 帧、10 fps、7.4 s、640×480。
- `D:\ObjectCentric\data\raw\dexycb_20200709_150906\`：单序列 RGB/depth/labels/meta。
- `D:\ObjectCentric\data\raw\models\024_bowl\google_16k\`：单物体 mesh。

### 限制

- 表面区域是**几何伪标签**，不是触觉、接触力或真实接触面积；20 mm 区域半径、朝向过滤和 mesh 顶点分辨率都会影响边界。
- 区域只来自单相机 RGB-D、单序列、单物体；遮挡、双手、其他物体和真机手型尚未验证。
- 视频中区域用琥珀色点显示；区域为空时不画，不把空区域当“无接触真值”。
- 没有训练任何模型；产物只用于数据审计。

### 下一步

先让 Zirui 审核新视频，重点确认拇指/中指/无名指的稳定区域是否可用，以及食指的区域变化是否反映真实滑动而不是标注错误；确认后再决定是否扩展到更多序列/相机，不启动训练。
