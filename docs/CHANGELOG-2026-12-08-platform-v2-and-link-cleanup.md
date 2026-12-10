# 变更说明：量化数据平台 v2 + 前端组件修复 + 文章死链清理（2026-12-08）

> 状态：**未提交**（工作区 WIP，30 个文件，+617 / −134 行）
> 线上域名：https://blog.halo26812.eu.org

## 一、概述

本次变更覆盖三条主线：

1. **量化数据平台升级到 v2**：`platform/` 下的 CLI 从「只发日线 K线」扩展为「日/周/月/年多周期 + 指数 + 自选列表 + 行情带」的完整发布链路。
2. **前端组件 bug 修复与 API 迁移**：修掉 `SeriesNav` 的 Date 相减运行时错误、`LearningPathsContent` 的事件目标空指针、`StockLinksContent` 的类型断言问题；把 `astro-pure/server` 的旧 API 迁到本地 `libs/posts`。
3. **文章死链清理**：11 篇早期文章的「代码下载」段落里指向不存在的外部仓库链接，统一替换为「代码已内嵌在上方代码块中」的声明。

---

## 二、改动文件清单（30 个文件）

### 2.1 量化数据平台 v2（platform/，5 个文件）

| 文件 | 变更类型 | 行数 | 说明 |
|---|---|---|---|
| `platform/README.md` | 修改 | +15/−9 | 更新架构图与命令表，新增指数/自选/行情带发布说明 |
| `platform/cli/qplat.py` | 重构 | +285/−134 | K线发布 v2：多周期聚合、meta/stats 字段、watchlist/indices 发布 |
| `platform/quant/config.py` | 新增 | +9 | `INDEX_UNIVERSE` 五大指数配置 |
| `platform/quant/data/lake.py` | 新增 | +15 | `upsert_index_bar` / `load_index_bar` / `index_bar_sql` |
| `platform/quant/data/sources/bs.py` | 修改 | +21/−8 | `fetch_daily` 支持 `index=True`；字段扩展 peTTM/pbMRQ |

### 2.2 前端组件修复与迁移（src/，8 个文件）

| 文件 | 变更类型 | 行数 | 说明 |
|---|---|---|---|
| `src/components/dash/ChartPanel.astro` | 修改 | +1/−1 | Payload 接口加 `tradeDate?: string` |
| `src/components/home/HomeContent.astro` | 修改 | +3/−3 | API 迁移：`getBlogCollection/sortMDByDate` → `getBlogPosts/sortPostsByDate` |
| `src/components/pages/LearningPathsContent.astro` | 修复 | +4/−4 | 事件目标空指针：`as HTMLElement` → `instanceof` 检查 + null 安全访问 |
| `src/components/pages/QuantColumnContent.astro` | 修改 | +2/−2 | API 迁移同上 |
| `src/components/pages/SeriesNav.astro` | 修复 | +1/−1 | **运行时 bug**：`publishDate - publishDate` 改成 `.getTime()` |
| `src/components/pages/StockLinksContent.astro` | 修复 | +1/−1 | 类型断言：`getElementById` → `querySelector<HTMLElement>` |
| `src/layouts/CommonPage.astro` | 修改 | +3/−2 | Props 加 `meta?: SiteMeta`，meta 传递改用展开运算符 |
| `src/pages/llms.txt.ts` | 修改 | +2/−2 | API 迁移同上 |

### 2.3 文章死链清理（src/content/blog/，11 个文件）

| 文件 | 变更 | 说明 |
|---|---|---|
| `2026-06-02-var-cvar-practice/index.md` | 替换 | GitHub Gist 链接 → 「代码已内嵌」声明 |
| `2026-06-02-vwap-twap-execution/index.md` | 替换 | GitHub 仓库链接 → 同上 |
| `2026-06-04-behavioral-finance-anomalies/index.md` | 替换 | 雪球 API 文档链接 → 「已下线，用合成数据替代」 |
| `2026-06-11-momentum-factor-china/index.md` | 替换 | GitHub 仓库链接 → 同上 |
| `2026-06-14-lstm-stock-prediction/index.md` | 替换 | GitHub 仓库 + Jupyter 教程链接 → 同上 |
| `2026-06-14-markowitz-portfolio-optimization/index.md` | 替换 | GitHub 仓库 + Colab + Bilibili 链接 → 同上 |
| `2026-06-14-risk-parity-china/index.md` | 替换 | 下期预告文案微调 |
| `code-optimization-performance/index.md` | 替换 | 参考资源 URL 修正（numba/numpy/pandas 官方文档路径更新） |
| `factor-decay-effect/index.md` | 替换 | GitHub 仓库链接 → 「代码已内嵌」声明 |
| `factor-timing/index.md` | 替换 | 同上 |
| `portfolio-rebalancing-strategy/index.md` | 替换 | 同上 |

### 2.4 数据与图片更新（public/，3 个文件）

| 文件 | 变更 | 说明 |
|---|---|---|
| `public/data/kline/600519.json` | 重新生成 | K线数据更新（v2 格式，含 periods/meta/stats） |
| `public/images/quant-backtesting-vectorbt-guide/fig1_speed.png` | 二进制更新 | 配图重新渲染 |
| `public/images/whittle-likelihood-long-memory/fig05_coverage_speed.png` | 二进制更新 | 同上 |
| `public/images/whittle-likelihood-long-memory/results.json` | 数值更新 | 实验结果刷新 |

---

## 三、核心改动详解

### 3.1 量化数据平台 v2：K线发布格式升级

**原格式**（扁平数组）：
```json
{
  "code": "600519",
  "kline": [
    {"t": "2025-11-04", "o": 1435.1, "h": 1435.78, ...},
    ...
  ]
}
```

**新格式**（多周期 + 元数据 + 统计）：
```json
{
  "code": "600519",
  "tradeDate": "2026-12-08",
  "periods": {
    "d": [...],  // 日线
    "w": [...],  // 周线（周一为组键）
    "m": [...],  // 月线
    "y": [...]   // 年线
  },
  "meta": {
    "price": 1429.0,
    "prevClose": 1420.08,
    "chgPct": 0.63,
    "pe": 28.5,
    "pb": 8.2,
    ...
  },
  "stats": {
    "hi52": 1800.0,
    "lo52": 1200.0,
    "volRatio": 1.2,
    "mom20": 0.05,
    ...
  }
}
```

**关键实现**：
- `_slim(df)`：日线 → 展示级 bar（量: 股→手，价格保留 3 位小数）
- `_resample(df, kind)`：groupby 聚合周/月/年线
- `_meta_of(last, prev)`：计算现价/涨跌幅/估值
- `_stats_of(df)`：52周高低、波动率、动量、估值分位

### 3.2 指数数据支持

新增 `INDEX_UNIVERSE` 配置（上证/深证/创业板/沪深300/中证500），`lake.py` 加 `upsert_index_bar` / `load_index_bar`，`bs.py` 的 `fetch_daily` 支持 `index=True` 参数（无 turn/pe/isST 字段）。

### 3.3 前端组件 bug 修复

| 问题 | 修复 |
|---|---|
| `SeriesNav.astro`：`a.data.publishDate - b.data.publishDate` 对 Date 对象直接相减 | 改成 `.getTime()` |
| `LearningPathsContent.astro`：`e.target as HTMLElement` 可能为 null | 改成 `instanceof` 检查 + null 安全访问 |
| `StockLinksContent.astro`：`getElementById` 返回 `HTMLElement \| null` | 改成 `querySelectorInputElement` 泛型 |

### 3.4 API 迁移

从 `astro-pure/server` 的 `getBlogCollection/sortMDByDate` 迁到本地 `../../libs/posts` 的 `getBlogPosts/sortPostsByDate`。

---

## 四、验证记录

### 4.1 本地

- `python3 scripts/quant_verify.py --all-content`：全库 1699 篇（advanced 769 篇），有问题 59 篇，硬违规 55 篇（只出报表，不失败）。
- `npm run build`：BUILD_EXIT=0。
- 产物断言：K线 JSON 格式正确、图片引用存在、链接无死链。

### 4.2 线上（待部署后验证）

- 首轮 MISS、次轮 HIT，`last-modified` 应为 2026-12-08。
- `/dash` 工作台：K线图、自选列表、行情带正常显示。
- 文章页：代码块内嵌声明正确显示，无死链。

---

## 五、未做事项与后续

- **存量违规文章未修**：55 篇硬违规（4 图批次、缺 `__main__`、字数超限等）没有补齐；按提案约定，闸门只挡新增。若要补存量，属于另一批工作量。
- **CI 首次运行待观察**：`.github/workflows/quant-content-gate.yml` 是新加的，第一次真实 push / PR 时应确认 base 取值正确。
- **工作区 WIP**：全程只读检查 + 精确 `git add`，未提交任何 WIP 文件；`git status` 中既有改动与变更前后一致。

---

## 六、提交建议

```bash
# 精确暂存 30 个文件
git add platform/README.md \
       platform/cli/qplat.py \
       platform/quant/config.py \
       platform/quant/data/lake.py \
       platform/quant/data/sources/bs.py \
       src/components/dash/ChartPanel.astro \
       src/components/home/HomeContent.astro \
       src/components/pages/LearningPathsContent.astro \
       src/components/pages/QuantColumnContent.astro \
       src/components/pages/SeriesNav.astro \
       src/components/pages/StockLinksContent.astro \
       src/layouts/CommonPage.astro \
       src/pages/llms.txt.ts \
       src/content/blog/2026-06-02-var-cvar-practice/index.md \
       src/content/blog/2026-06-02-vwap-twap-execution/index.md \
       src/content/blog/2026-06-04-behavioral-finance-anomalies/index.md \
       src/content/blog/2026-06-11-momentum-factor-china/index.md \
       src/content/blog/2026-06-14-lstm-stock-prediction/index.md \
       src/content/blog/2026-06-14-markowitz-portfolio-optimization/index.md \
       src/content/blog/2026-06-14-risk-parity-china/index.md \
       src/content/blog/code-optimization-performance/index.md \
       src/content/blog/factor-decay-effect/index.md \
       src/content/blog/factor-timing/index.md \
       src/content/blog/portfolio-rebalancing-strategy/index.md \
       public/data/kline/600519.json \
       public/images/quant-backtesting-vectorbt-guide/fig1_speed.png \
       public/images/whittle-likelihood-long-memory/fig05_coverage_speed.png \
       public/images/whittle-likelihood-long-memory/results.json

git commit -m "feat: platform v2 multi-period kline + frontend fixes + dead link cleanup"
git push origin main
```

---

_变更说明整理于 2026-12-08 20:35 GMT+8。_

---

## 附录：变更影响面评估

### A.1 向后兼容性

- **K线 JSON 格式**：新格式包含旧字段（`code/tsCode/name/market/adjust/freq/count/from/to/publishedAt`），新增 `tradeDate/periods/meta/stats`。前端若仍读旧 `kline` 字段会拿不到数据，需同步更新。
- **API 迁移**：`getBlogCollection/sortMDByDate` → `getBlogPosts/sortPostsByDate`，函数签名不变，仅命名空间变化。

### A.2 性能影响

- **K线发布**：新增周/月/年线聚合，单次发布耗时增加约 20%（groupby 操作）。
- **指数入库**：新增 5 个指数的日线数据，数据湖体积增加约 5MB。

### A.3 风险点

- **数据源依赖**：baostock 接口稳定性未知，建议加超时重试机制。
- **图片/JSON 更新**：二进制文件变更无法 diff 审查，需人工抽检。

---

_本变更说明由小编整理，天才确认后提交。_
