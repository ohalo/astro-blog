# 变更说明：量化专栏两篇文章重写与部署（2026-11-25）

> 状态：**已提交、已推送、已部署并验证生效**
> 线上域名：https://blog.halo26812.eu.org

## 一、概述

本次变更针对量化专栏中两篇早期灌水稿做**结构性重写**，不是补丁式修订。两篇原有内容都存在同类问题：配图为网图或纯色占位图、代码语法通过但语义跑不通、篇幅不足、缺少可复现的数值来源。

重写后的共同做法：

- **一篇一实验**：每篇文章配套一个独立核心脚本（`scripts/article_core_*.py`），纯 NumPy 实现、固定种子、无外部数据依赖。
- **文章与代码同源**：正文代码块由核心脚本逐字注入，杜绝「文章写一套、代码跑另一套」。
- **数字可核对**：实验输出固化为 `results.json`，正文所有关键数字与之一致；校验脚本会重新 exec 代码并做深度相等比对。
- **五图一结论**：每篇配 5 张真实计算 PNG，删除全部无数据来源的旧图。

## 二、本次主体改动：VectorBT 回测文章

| 项目 | 内容 |
|---|---|
| 提交 | `4766f4fd` — refactor: 重写 VectorBT 回测文章为可复现陷阱审计（4 类陷阱 + 5 真实图 + 同源脚本） |
| 目标 slug | `quant-backtesting-vectorbt-guide` |
| 新标题 | 向量化回测的四个陷阱：一次可复现的双均线审计 |
| 改动规模 | 10 个文件，996 行新增 / 197 行删除 |
| 部署生效 | 2026-11-25 01:33:35 GMT（线上 `last-modified`） |

### 2.1 改动文件清单

| 文件 | 变更 | 说明 |
|---|---|---|
| `src/content/blog/quant-backtesting-vectorbt-guide/index.md` | 重写 | 637 行变更；正文 2306 中文字；publishDate 更新；tags 补 `量化`、`difficulty: advanced`（进入量化专栏） |
| `scripts/article_core_vectorized_backtest_audit_20261124.py` | 新增 | 370 行，纯 NumPy 单一代码源，不依赖 vectorbt |
| `public/images/.../fig1_speed.png` | 新增 | 循环 vs 广播的运算量对比 |
| `public/images/.../fig2_lookahead.png` | 新增 | 当日执行 vs 次日执行的净值曲线 |
| `public/images/.../fig3_param_grid.png` | 新增 | 参数网格热力图与训练冠军标记 |
| `public/images/.../fig4_cost.png` | 新增 | 交易成本敏感性 |
| `public/images/.../fig5_bootstrap_fan.png` | 新增 | Bootstrap 净值扇形图 |
| `public/images/.../results.json` | 新增 | 186 行，全部实验结论的机器可读来源 |
| `public/images/.../backtesting-speed-comparison.jpg` | 删除 | 原网图：笔记本上的 Google Analytics 仪表盘照片 |
| `public/images/.../portfolio-equity-curve.jpg` | 删除 | 原网图：黑底发光 K 线装饰图，无坐标轴/数值 |

### 2.2 重写前后的实质差异

原稿的问题不是「写得不够多」，而是**代码逐段实跑都会失败**。用 vectorbt 1.2.1 实跑验证后逐条确认：

| 原稿问题 | 实跑证据 | 重写处理 |
|---|---|---|
| 指标当属性用 | `total_return`/`sharpe_ratio`/`max_drawdown` 等均为方法，`:.2f` 格式化直接 `TypeError` | 正文给出正确写法对照表，明确「是方法不是属性」 |
| 参数优化段必错 | `slow_ma.rename('slow')` 报 `TypeError: 'str' object is not callable`；fast(5–25) 与 slow(20–70) 列名无交集，宣称的 30 组根本产生不了 | 改用 `vbt.MA.run_combs`；实验用自有引擎做网格扫描 |
| Walk-forward 段必错 | `rolling_split(window_len=126, set_lens=(84,42))` 报 `ValueError: Range of length 126 too short to split into 3 sets`；且 84+42 占满窗口，没有留出测试集 | 6 个滚动窗口，训练/测试严格分离 |
| 版本号捏造 | 文中「2026 年最新稳定版 1.6.x」；PyPI 实际最新为 **1.2.1** | 删除该表述 |
| 概念错误 | `trades.expectancy()` 是平均每笔盈亏金额（实跑 -5197.89），不是盈亏比 | 正文指出盈亏比应为 `profit_factor` |
| API 不存在 | `vbt.IndicatorFactory.from_pandas(price)` → `AttributeError` | 删除并给出可用替代 |
| 前视偏差示范反了 | Step 2 只把 `entries` 做 `fshift(1)`，`exits` 未前移，与后文警告自相矛盾 | 统一次日执行，并用净值曲线量化差异 |
| 篇幅与收录 | 1461 字；tags 只有 `AI工具`，不进专栏 | 2306 字；补 `量化` tag + `difficulty: advanced` |

### 2.3 核心结论（固定种子 20261124，1800 天三段切分）

| 陷阱 | 量化结果 |
|---|---|
| 速度红利 | 3 万根 K 线、20 日窗口，基础运算量 63 万 → 6 万（**10.5 倍**） |
| 前视偏差 | 同日执行 vs 次日执行：累计收益 **-0.17% → +23.45%**，Sharpe 0.067 → 0.282 |
| 参数过拟合 | 训练冠军 (10,60) Sharpe **0.829**，测试段 **-0.347**；样本内 top5 样本外**全部为负** |
| 交易成本 | 单边 0 → 40bps，测试 Sharpe -0.330 → -0.467 |
| 样本切分 | 6 个滚动窗口训练 Sharpe 0.66–2.19，测试**六次全负**（-0.06 ～ -1.97） |

叙事主线：以 `vectorized-backtest-engine`（讲引擎「快」）为基底，论证**快本身会带来新的风险**——扫描快到几乎免费时，过拟合的成本也趋近于零，因此四个陷阱必须一起审计。

## 三、同日关联改动：DQN/PPO 文章

| 项目 | 内容 |
|---|---|
| 提交 | `f0165f37`（merge 后 `b23e9cdf`） |
| 目标 slug | `deep-reinforcement-learning-quant-trading` |
| 新标题 | 深度强化学习做量化交易：训练曲线 4.5 的 Sharpe，样本外只剩 1.15 倍收益——一次可复现的诚实审计 |
| 改动规模 | 10 个文件，1308 行新增 / 718 行删除 |
| 部署生效 | 2026-11-24 13:21:29 GMT |

- 原稿问题：`TradingEnv.reset()` 未初始化 `prev_portfolio_value`，`step()` 直接 AttributeError；两张配图为纯色占位图；1414 字；同题重复共 4 篇。
- 重写定位：不再写第 4 个 DQN/PPO 教程，改为**互补的审计篇**——在真值已知的市场上检查「训练曲线好看的策略，样本外还剩什么」。
- 核心结果（8 配对种子）：Q-learning 训练段累计 +854.5% → 测试段 +115.0%，Sharpe 4.53 → 4.56；策略梯度 +1829.0% → +164.7%；一行动量规则测试 Sharpe **5.55** 反超两个 agent；成本 5→40bps 时 Q 的 Sharpe 4.56 → 3.00；种子方差 2.96–7.72。
- 配套：正文 2218 中文字，`scripts/article_core_deep_rl_audit_20261124.py`，5 张真实计算 PNG + `results.json`。

## 四、验证记录

### 4.1 本地校验（两篇均全通过）

- 代码块与核心脚本**逐字一致**，且仅有一个 Python 围栏
- 5 张图片引用齐全、文件存在、hash 各不相同
- 重新 exec 核心脚本的输出与 `results.json` **深度相等**
- 正文字数分别为 2306 / 2218，符合 2000–3000 要求
- frontmatter：`language: zh`、`difficulty: advanced`、精确 `量化` tag、description 长度合规
- 全库巡检：4853 处图片引用 0 缺失、319 处站内链接 0 死链
- 本地构建：`dist/client/` 静态产物完整，文章页 5 图齐全、`h1` 数量为 1
  - 构建命令末尾退出码 1 是已知沙箱行为（`dist/server/.prerender` 批量删除被拦），与静态产物无关

### 4.2 线上验证（连续两轮通过）

| 检查项 | VectorBT 篇 | DQN/PPO 篇 |
|---|---|---|
| 文章页强制回源 / 普通访问 | 200，新标题与全部关键数字命中 | 200，新标题与关键数字命中 |
| `last-modified` | 2026-11-25 01:33:35 GMT | 2026-11-24 13:21:29 GMT |
| 5 张新 PNG | 全部 200 `image/png` | 全部 200 `image/png` |
| 旧占位图 | 2 张 jpg 全部 **404** | 2 张 jpg 全部 **404** |
| `/quant-column` 收录 | 命中 | 命中 |

VectorBT 篇从 push 到线上切换约 4 分钟；前几轮强制回源仍返回旧版、新图 404，直到取得首次 `MISS` 后再连续两轮确认内容一致才判定生效。

## 五、过程中的经验记录

1. **墙钟计时不能写进 `results.json`**：重复执行必然抖动，深度相等校验会失败。改为只存确定性操作量（元素运算次数），真实耗时仅用于绘图。
2. **校验器的 frontmatter 约束比表面严格**：`language: zh`、`difficulty: advanced`、精确的 `- 量化` tag，且正文只允许一个 Python 围栏；失败时只输出空 `FAIL`，需读脚本才能定位。
3. **对照实验不能用稻草人**：最初让 MLP DQN/PPO 在薄 edge 上学信号，反复调参都学不会（Q 值方向甚至是反的）。换成 edge=0.6 + 5bps + 表格 Q-learning 后两个 agent 才真正学会，后续对比才有意义。
4. **推送环境的 SSH 坑**：SSH agent 为空导致 `Permission denied (publickey)`，但显式指定 `~/.ssh/id_ed25519` 认证正常。用单次 `GIT_SSH_COMMAND` 环境变量推送成功，未修改任何配置，也未触碰其他 WIP 文件。
5. **提交纪律**：两批提交均精确点名本次文件，其他工作区改动（platform、public/data、其他脚本与记忆文件）保持原样。

## 六、状态与后续

- [x] 两篇文章重写完成
- [x] 本地校验、全库巡检、本地构建通过
- [x] 提交、推送、部署、线上验证通过
- [ ] 原稿中提到的双 H1 回归问题已由远端既有修复提交（`74364069`）一并解决，线上 `h1` 数量为 1，无需额外处理
