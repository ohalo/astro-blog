# astro-blog 项目长期备忘

> **🎨 页面设计 / UI 改版任务，先读 [`DESIGN-SYSTEM.md`](./DESIGN-SYSTEM.md)** —— 黑金设计系统唯一权威规范（token / 三层 frame / 四层 CSS / 页面映射 / 复用组件 / 改造 SOP / 设计踩坑 / 三份 Ardot 设计稿链接）。本日志里的设计大段记录是过程留档，结论以该规范为准。

## 站点与部署
- 线上域名 https://blog.halo26812.eu.org（astro.config site），Vercel 部署约 3-6 分钟。
- 文章页 URL 返回 308 是尾斜杠重定向，curl 必须加 -L。
- **CDN 缓存很顽固**：`?cb=<ts>` 可能被忽略（`x-vercel-cache: HIT`、age 上千秒仍返回旧版）。可靠验证用 `-H 'Cache-Control: no-cache' -H 'Pragma: no-cache'` 强制回源，看到 `MISS` + 新 `last-modified` 才算部署生效。
- 但 **`MISS` 也可能仍是旧版**：部署尚未切换完成时，强制回源会拿到旧构建（新 `last-modified` 只是请求时间）。判定标准是**同时**出现 `MISS` + 线上 HTML 含新标题/新数字。实测 2026-11-07 推送后 ~3.5 分钟仍旧版、~5.5 分钟才全量生效，至少验证两轮。

## 量化专栏页面架构（重要，2026-11-07 查清）
- `/quant-column` 由 `src/pages/quant-column.astro` → `src/components/pages/QuantColumnContent.astro` 渲染，**不读取** `src/content/pages/quant-column.md`。历代自动化在该 md 里维护的「## 最新文章」分组是死内容，线上不展示。
- 组件按 `tags` 含 `量化/quant/交易/投资` 过滤 blog 集合，再按 `difficulty`（beginner/intermediate/advanced）分类，`byDateDesc` 按 publishDate 倒序。
- **文章要进专栏并置顶**：frontmatter 必须带 `量化` 类 tag + `difficulty: advanced`，且 `publishDate` 最新。仅改 quant-column.md 无效。
- 建议把自动化里「更新 quant-column.md」改成「校验/补齐新文章 frontmatter 标签」。

## 内容 schema 硬约束
- frontmatter `description` ≤ 600 字符（content collection schema，超长直接 build 失败）；内部不要有 ASCII 直引号（会提前闭合 YAML 双引号标量）。
- frontmatter 用 `publishDate`（不是 `date`）+ `language: zh`。
- 每篇文章标配：5 张真实计算 PNG 于 public/images/{slug}/，结果 JSON 与图同目录，正文数字必须与 JSON 一致。
- 文章内代码块必须自包含可运行（含数据生成 + `__main__`），并从 md 抽出来 exec 比对 JSON；禁止用「乘系数」伪造曲线、禁止把估计误差冒充预测误差、禁止 try/except 回退真值冒充拟合结果。
- frontmatter `image` 必须指向真实存在的文件；正文必须真的引用 5 张图（`![...](/images/{slug}/...)`），否则图是孤儿。
- 正文中文字数（不含代码块）2000-3000；`tags` 含「量化」+ `difficulty: advanced` 才会进专栏。

## 内容质量红线（2026-11-07 两轮检视总结）
- **生成前先查同题旧文**：`information-bottleneck-sequence`（11-01）与 `information-bottleneck-sequence-prediction`（10-26）标题一字不差；`pc-algorithm-causal-factor` 与 `pc-algorithm-causal-factor-discovery` 几乎同名。11-01 两篇是同主题劣化重复灌水版（776/826 字、假图、崩代码），10-26 版反而严谨（2166/1823 字、真实图、诚实边界）。重写时改做互补进阶篇并交叉引用，避免继续制造重复。
- **灌水版特征**：图片目录存在但正文 0 引用、图片找不到任何生成脚本、无 results.json、frontmatter cover.png 不存在、表格数字无计算来源、代码缺 import / 张量维度错、学术出处捏造（作者名+年份）。
- **学术出处必须核对**：IB = Tishby, Pereira & Bialek (1999)；PC = Spirtes & Glymour（1990 前后，姓氏首字母）。偏相关用精度矩阵 $\rho_{ij·Z}=-\Omega_{ij}/\sqrt{\Omega_{ii}\Omega_{jj}}$ + Fisher-z 双尾检验，不能用 $|r|<t_\alpha$。
- **共同随机数**：对照实验（如 β=0 vs β>0）必须让初始化与 minibatch 序列一致，重参数化噪声用独立流，否则差异被初始化噪声污染；报告验证集早停值，别用末点值把「过拟合更晚」当成泛化。
- 代码与文章同源做法：核心实验放 `scripts/*_core.py`，用 `inspect.getsource` 拼装文章代码块，`run_*()` 返回 (可 JSON 化统计, 画图数组)，保证 exec 输出与 results.json 逐项一致。

## 自动化选题与文件安全（2026-11-08 事故，必读）
- `scripts/select_blog_topics.py` 的 662 个候选对已被 1510 个现有目录**全部占用**。核对 slug 只能用 Python `os.listdir('src/content/blog')`，别用 `subprocess.run(['ls', ...], shell=True)`（结果不可靠，曾误判两个已存在 slug 为未占用，导致覆盖旧文）。
- 写入前双重确认：`git ls-files src/content/blog/<slug>` 与 `git ls-files public/images/<slug>`。**`public/images/{slug}/` 常已被旧文章占用，绝不整个 `rm -rf`**；误删用 `git checkout HEAD -- <dir>` 恢复。
- 池耗尽后自造主题，先按关键词 grep 现有目录（本站覆盖极广：execution 28 篇、cointegration 22 篇、bootstrap/kelly/copula 等均有多篇），选互补进阶角度并交叉引用。

## 数值实验实现坑（2026-11-08）
- **BOCD**：常数 hazard 下 `P(r_t=0|x_1:t)` 恒等于 `H=1/λ`，与数据无关，不能当检测分数；改用短 run-length 后验质量 `Σ_{r=1..10} P(r_t=r)`。CUSUM 对照必须报警后清零统计量、δ 固定、基准只用前 calib 天（无前视偏差），否则 ROC 被调参污染。
- **秩相关**：等相关矩阵经逐元素 `sin(πτ/2)` 后仍是等相关，结构上必然 PSD，用它测「非正定率」永远得 0；必须换异质相关矩阵（低秩因子+个体差异）才看得到边界（p=40,n=60 时 Kendall 100% 非 PSD 而 Pearson 已 0%）。
- Kendall tau 向量化：`D=np.sign(R[None,:,:]-R[:,None,:])` → `einsum('abi,abj->ij')/(n(n-1))`，与 scipy 差 1.4e-17。
- numpy 2.x 已删 `np.trapz`，用 `np.trapezoid`（写 fallback 兼容旧版）。
- 文章与代码同源的更简做法：核心脚本本身就是文章代码块，md 里放占位符由 build 脚本注入，再抽出来 exec 深度比对 results.json。

- **SGD 步长稳定条件**：期望 Hessian 的谱条件 γλ_max(H)<2 不等于单步稳定；真正出现的是 γ||x_t||²，重尾特征会让常步长扫描在大端偶发爆炸（2026-12-09 实测 γ=0.2 误差 1e122）。γ=a/t 还要给 t0（如 a/(t+60)）避开首步爆炸；Polyak 平均修方差阶数，不修目标漂移，漂移下平均可反输 2 倍。
- **变点模拟的基线分离**：生成 alternative 时，基线样本必须始终用 Σ0，突变段才用 Σ1；若基线误用 `_covariance(k)` 且 post 也是同一矩阵，等于零变化，功效全在虚警水平（2026-12-09 踩过）。端点单样本协方差重尾会主导 argmax，扫描要留 MARGIN，并同时报定位中位数与 90 分位。

## 同日多批次发布与线上校验（2026-11-08 傍晚补充）
- 同一天跑两批自动化时，第二批要置顶就把 `publishDate` 写成 ISO datetime（如 `'2026-11-08T09:20:00Z'`）；schema 是 `z.coerce.date()`，能正常解析，比上午纯日期批次（当天 00:00 UTC）晚即可排到 advanced 区最前。已由 dist 与线上双重确认，不影响页面显示。
- 验证线上中文标题**别用** `curl ... | grep -o '中文标题'`：专栏页是 1.5MB 单行 HTML，实测 grep 返回空但内容其实存在，会误判「没部署」。用 `curl -o /tmp/x.bin` 后由 Python 读 bytes → decode → 判断子串，或直接 Python urllib 取回。判定标准仍是 `MISS`/新 `last-modified` + 标题命中，且至少连续两轮通过。
- **连续两轮判定不要再要求两轮都 `MISS`**：强制回源第一次拿到 `MISS` 后，CDN 会把新版本缓存下来，后续轮次正常返回 `HIT`（带同样的新 `last-modified`）。正确条件是「新 `last-modified` + 标题/文章页/资产/普通访问全命中」，`MISS` 只作为首轮回源生效的证据。实测曾因写死两轮 MISS 而误报验证失败。
- **并发批次撞车（2026-12-10 第 57 次）**：fetch 后发现远端已有同日另一批提交时，用户 WIP 挡 `pull --rebase` 不要 stash；先精确 commit 本批，再 `git merge origin/main`，`quant-column.md` 同位置必冲突，按 `publishDate` 排序合并两个当日分组（晚的在上），再只 add 该文件提交合并。用户 WIP 全程不碰。

## 对照实验与误差口径（2026-11-08 晚间，重要）
- **对照方法必须同源优化器**：用「零填充 + 迭代 SVD」当低秩对照，会在观测噪声上越迭代越差（实测 15→80 轮误差反升），得出的「结构方法大胜」是打稻草人。改成与 CP-ALS 一样只在观测元素上做加权最小二乘的矩阵 ALS 后，差异才真正来自结构假设。
- **训练/留出误差背离**是过拟合的直接证据，比只报留出误差更有说服力：CP 训练 0.08923≈σ²（只解释信号）、留出 0.00156；参数多 15 倍的对照训练 0.06801（在拟合噪声）、留出 0.04331。
- 扫描中若信号强度随参数变化，**必须用 MSE/Var(真值) 归一化**，否则曲线上升只是尺度变化，会误读成「方法失效」。
- 低秩信号协方差是奇异的：日内平均后秩 3，直接拿它求 GMV oracle 会解出 0 波动的荒谬值；必须补上 σ²/H 的噪声对角项才是满秩真协方差。
- **e-process**：混合似然比鞅 `E_n=Σ w_k exp(μ_k S_n/σ² − n μ_k²/(2σ²))` + Ville 不等式给任意停止时刻的阈值 1/α；保持鞅性质要求似然模型正确，把真实 σ=1.3 当 1.0 会让误报从 0.0203 涨到 0.1143。混合先验宽度 τ 是隐藏调参（0.03→功效 0.0007，0.20→0.3793）。
- ALS 收敛判据 `1e-9*max(1,prev)` 对量级 0.09 的训练误差太严，会假性撞迭代上限；改 `1e-6*prev` 并给足迭代。

## 本机沙箱坑
- `.vercel/output` 有旧产物时 build 会触发 safe-delete 拦截（count>50）；先 `mv .vercel/output` 挪开再 build。

## 定时任务迁移到 dsh（2026-11-14）
- 原 WorkBuddy 自动化（ID 6a2858b0，每期发布 2 篇量化文，原调度 `FREQ=HOURLY;INTERVAL=6`）已整理成可自洽执行的 runbook：`quant-publish-runbook.md`。
- 机械半（校验/构建/git/部署）抽成可复用脚本：`scripts/quant_verify.py`（通用校验，替代每批次手写 build_verify_*.py）、`scripts/quant_publish.sh`（编排参考）、`scripts/quant_deploy_check.py`（部署轮询）。
- **dsh 落地包（已提交 `de8cb0bc`）**：`dsh-quant-publish-job.md`（任务定义 + cron + LLM 内容契约 + 踩坑速查）+ `scripts/dsh_entrypoint.sh`（dsh cron 调用的确定性发布入口，读 `.dsh_pending.json` → 校验→build→git push→部署轮询，无 pending 则 SKIP、校验失败不发布、slug 双查重防覆盖）。
- 关键认知：任务分两半——**内容生产（选题+真实数值实验+中文撰写）不可脚本化，需 LLM/人工**；**机械发布可纯脚本**。dsh 要全自动须侧也有 LLM（在调用 entrypoint 前写好 `.dsh_pending.json`）；否则 dsh 只跑半自动发布。
- `src/content/pages/quant-column.md` 确认是死内容（线上由 frontmatter 的 `量化` tag + `difficulty: advanced` 渲染），dsh 流水线不维护它。
- `scripts/select_blog_topics.py` 主池+兜底池已全耗尽（assert 0 崩溃），dsh 内容半必须自行设计 2 个不重复主题（grep 现有 1520+ 目录查重）。
- 迁移步骤：dsh 执行机装依赖(clone+npm+python 包+CJK 字体+github deploy key) → 跑通一次 entrypoint → 按建议每日（非每 6h）配 cron → 确认连续两次成功后再停用 WorkBuddy 自动化 6a2858b0。
- `npm run build` 末尾 `Rearranging server assets` 会拦 `dist/server/.prerender` 的批量删除（count>50），但静态产物已完整写在 **`dist/client/`**（不是 `dist/` 根）。与 Vercel 部署无关。

## 文章 stitch 与报表量纲（2026-11-15 傍晚）
- md 里的 `<!--CODE-->` 代码占位符必须**裸写**（独占一行、不带 ```python 围栏）；若写在围栏内，`stitch()` 会注入整块围栏形成双嵌套，verify 报「代码块与 core 不一致」。
- **tag 站内链接必须小写**：astro-pure 把标签统一转小写，frontmatter 写 `AI观察` 但 tag 页 URL 是 `/tags/ai观察`，`/tags/AI观察` 线上 404（2026-11-24 实测）。
- 全库巡检命令：`python3 scripts/quant_verify.py --all-images`（含 HTML `<img>`）与 `--all-links`（md 链接 + `<a href>` 站内死链），发版前可跑。
- 数值报表量纲要与正文理论桥一致（例：HP 的 λ 必须按 σ_ε²/q 换算，不能用 1/q）；DP/最优停止的实现性校验对象是**鞅极限 p0**（可选停时定理），不是先知才能兑现的 E[max]。
- 用户 WIP 挡 `git pull --rebase` 时先 `git fetch` 查远端是否真有更新：无更新直接 push 即可，别 stash 用户文件。批次提交一律 `git add` 精确点名，禁 `git add -A`。
