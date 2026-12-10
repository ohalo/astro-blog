# halo 技术博客 · 黑金设计系统（可复用规范 v1.0）

> **定位**：量化研究终端 × 金融编辑排版。近黑为底、香槟金为唯一强调色、衬线中文担标题、等宽字体担数字。
> **使用方式**：任何「新增页面 / 页面改版 / 查页面搞设计」任务，先读本文件 → 对照第 0 节设计稿 → 按第 5 节 SOP 落地。
> 本文件是黑金体系的**唯一权威规范**；`2026-11-16.md` / `2026-11-17.md` 里的大段设计记录是过程留档，结论以本文件为准。内容/部署类坑仍在 `MEMORY.md`。

---

## 0. Ardot 设计稿索引（均为 1440px 桌面、SCHEMATIC 结构示意，非截图）

| 文件 | 链接 | 覆盖屏 |
|---|---|---|
| 主视觉稿 | https://ardot.tencent.com/file/748042048289385 | 设计规范 / 首页 / 量化专栏 / 文章详情（4 屏） |
| 内页统一稿 | https://ardot.tencent.com/file/748083197515318 | 内页统一规范 / 三种页面变体 / 排版精修 v2（3 屏） |
| 四页重设计稿 | https://ardot.tencent.com/file/748280646310490 | 归档 / 关于 / 学习路线 / 站点政策（4 屏） |

改页面时优先在对应稿上补一屏对照，再落地代码；画布规则见 ardot-design-core skill。

---

## 1. Design Tokens（定义在 `src/assets/styles/blackgold.css` 的 `:root`）

**铁律**：金色占比 ≤ 10%；**不用纯黑 `#000`**（底色在 `#08080A`～`#141416` 间分层）；圆角 2–6px；描边统一 1px；所有数字/日期/英文眉标走等宽字体。

| 用途 | 变量 | 值 |
|---|---|---|
| 页面底 / 备选底 / 深底 | `--hg-bg` / `--hg-bg-alt` / `--hg-bg-deep` | `#0B0B0D` / `#0D0D0F` / `#08080A` |
| 卡片面 / 次级面 / 金调面 | `--hg-surface` / `--hg-surface-2` / `--hg-surface-gold` | `#141416` / `#111114` / `#191610` |
| 边框 / 软 / 发丝 | `--hg-border` / `--hg-border-soft` / `--hg-border-hair` | `#2A2824` / `#22211F` / `#1E1D1B` |
| 主金 / 亮 / 高亮 / 深 / 中 / 淡底 | `--hg-gold` / `--hg-gold-light` / `--hg-gold-bright` / `--hg-gold-deep` / `--hg-gold-mid` / `--hg-gold-tint` | `#C9A961` / `#D9B871` / `#E8C87E` / `#8A6D33` / `#A98845` / `#2A2113` |
| 标题白 / 次 / 三 / 正文 | `--hg-text` / `--hg-text-2` / `--hg-text-3` / `--hg-text-body` | `#F3F0E8` / `#E6E1D6` / `#D8D3C6` / `#C4BFB3` |
| 弱文 / 暗 / 更暗 / 最暗 | `--hg-muted` / `--hg-dim` / `--hg-dim-2` / `--hg-dim-3` | `#A29E94` / `#8E8A80` / `#6E6A62` / `#5A564F` |

**字体栈**
- 标题 `--hg-font-display`：Noto Serif SC → Source Han Serif SC/CN → Songti SC → Georgia serif（h1–h4 与 `.hg-display` 自动继承）
- 正文 `--hg-font-body`：Noto Sans SC → Source Han Sans SC → PingFang SC → system-ui
- 数字/眉标 `--hg-font-mono`：Geist Mono → JetBrains Mono → Menlo（`.hg-mono` / `.hg-num`，带 `tabular-nums`）
- 品牌字标 `--hg-font-brand`：Cormorant Garamond → Georgia

**布局**：`--hg-max: 90rem`（1440px）· `--hg-pad: 6rem`（96px）· `--hg-radius: 5px`。

---

## 2. 三层页面框架（`src/layouts/BaseLayout.astro` 的 `frame` prop）

| frame | `body[data-hg]` | 用于 | 容器来源 |
|---|---|---|---|
| `blackgold` | `full` | 首页 / 量化专栏 / 文章详情 | 页面内部自己写 `.hg-shell`（1440 / pad 96） |
| `page`（默认） | `page` | 其余所有内页 | BaseLayout 统一注入 `.hg-shell` + `HgInnerHead` |
| `classic` | `classic` | 极少数保留旧版 | 旧 70rem 窄栏 |

- **page 模式的页头文案**：由 `src/data/hg-page-meta.ts` 的 `RULES` 表按 pathname 前缀匹配（中英各一套），覆盖分页 / 标签 / 条款等动态路由；新增内容页要进表加一条（编号 01–14 已有，占满再扩展）。
- **页头组件**：`src/components/HgInnerHead.astro` —— 面包屑 → 金色英文眉标 → 衬线大标题 → 描述 → 右侧栏目编号。

---

## 3. 四层 CSS（`BaseLayout.astro` 中按此顺序 import，**后加载覆盖先加载**）

1. `blackgold.css` — token、Header/Footer、首页 Hero/Bento、专栏检索目录、文章正文、全局框架
2. `blackgold-pages.css` — page 框架/页头、编辑式索引、Prose、表单/分页/侧栏、UnoCSS 皮肤
3. `blackgold-refine.css` — 排版精修 v2：正文 16px/1.85、h2 27px 金竖线、链接分层；about / stock-links / learn / dash 专用
4. `blackgold-inner-v3.css` — 归档 / 政策 / 关于 / 学习 专用

**覆盖规律**：旧主题 UnoCSS 类（`text-sm`/`text-xs`/`bg-muted`）优先级高，统一层必须用 `body[data-hg='page']` + `!important` 覆盖。折叠菜单等**全局规则放 `blackgold.css`**，别写进 Astro scoped `<style>`（同特异性时打包顺序会互相覆盖）。

**页面 → 实现文件速查**

| 页面 | frame | 主要文件 |
|---|---|---|
| 首页 | blackgold | `src/pages/index.astro`、`src/components/home/HomeContent.astro` |
| 量化专栏 | blackgold | `src/pages/quant-column.astro`、`src/components/pages/QuantColumnContent.astro` |
| 文章详情 | blackgold | `src/layouts/BlogPost.astro`（正文/目录/公式/结果图/代码块） |
| 归档 | page | `src/pages/archives/index.astro`（真实数据算统计条+年份锚点） |
| 关于 | page | `src/pages/about/index.astro`、`src/components/pages/AboutContent.astro`、`about/*` |
| 学习路线 | page | `src/pages/learn.astro`、`src/components/pages/LearningPathsContent.astro` |
| 网址导航 | page | `src/pages/stock-links.astro`、`src/components/pages/StockLinksContent.astro` |
| 站点政策 | page | `src/pages/terms/index.astro`（4 张政策卡）+ 4 个 md 详情页 |
| 工作台/股票查询 | page | `src/pages/dash/index.astro`、`src/layouts/DashLayout.astro`、`src/components/dash/*` |
| 博客列表/搜索/标签/404/terms 等 | page | 走默认页头 + 全局皮肤，一般无需改模板 |

---

## 4. 可复用 UI 模式（照抄即可）

- **编辑式索引**：文章列表用 CSS counter 加序号（`post-preview > a::before`），配 日期 / 标题 / 摘要、细线分隔、hover 金色；替换旧圆角卡片 bullet。
- **卡片 / 统计条**：底 `#111114` + 1px `#2A2824` + 4–5px 圆角；数字加 `.hg-mono`（tabular-nums），大数字 28–30px 金色、标签 11px 灰。
- **进度条**：6px 金色渐变轨道 + 底 `#2A2824`；当前项用**左侧金竖线**而非整块高亮。
- **金句 / 座右铭**：深色底 + 左侧 3px 金竖线；英文/引言用 mono 或 display 字体。
- **兴趣 / 分类 chips**：横排标签；**emoji 一律换 `01`/`02` 等宽编号**（emoji 会引发字体跳变）。
- **链接分层**：正文段落链接保留下划线，卡片内链接去掉（防止全文「全是链接」污染）。
- **政策卡**：2×2 网格 = 编号 + 衬线标题 + 描述 + 阅读链接；详情页文档 h1 加 `.hg-doc-title` 保留。
- **终端模块头**（dash）：中文标题 + 英文小标 + 右侧说明，搜索并入同一基准线。

---

## 5. 新增 / 改造页面 SOP（下次直接照做）

1. **定 frame**：首页类 → `blackgold`；内容页 → `page`（默认）；新内容页在 `hg-page-meta.ts` 加一条 RULES（取未用编号）。
2. **建结构**：page 模式自动得统一页头；正文写进 `<slot>`，用语义 class（`hg-xxx`）挂样式，别依赖主题默认组件外观。
3. **写样式**：优先复用现有 `hg-` 类；新样式追加到对应 CSS 层末尾（全新页面建议加到 `blackgold-inner-v3.css`，或新建 `blackgold-inner-vN.css` 并在 `BaseLayout` 加 import）。
4. **配色**：只用第 1 节 token；金色只给强调元素，正文 `--hg-text-body`、弱化 `--hg-muted`。
5. **字体**：标题自动继承 display；数字手动加 `.hg-mono`；英文眉标 `.hg-mono` + `letter-spacing`。
6. **验证**：`npm run build`（先 `mv .vercel/output .vercel/output.prev-*` 绕开沙箱 safe-delete）→ 本地 `python3 -m http.server` + Edge headless 截图（桌面 1440 + 窄屏 500）→ 在 `dist/client` 查 DOM class 与 CSS token 是否命中。
7. **上线**：精确点名 `git add`（禁 `git add -A`，避开用户 WIP）→ push → 强制回源验证（校验方法见 `MEMORY.md`「同日多批次发布与线上校验」）。
8. **设计稿**（推荐）：先在对应 Ardot 文件补一屏 SCHEMATIC 对照再落地，方便用户确认方向。

---

## 6. 设计向踩坑速查（纯内容/部署坑见 MEMORY.md）

- 主题 scoped `<style>` 与全局 CSS 同特异性会互覆盖 → 折叠菜单等全局规则集中到 `blackgold.css` 并提高选择器特异性（如 `.hg-iconbtn.hg-menu-toggle`）。
- `[hidden]` 被 `display:flex` 覆盖 → 全局 `[hidden]{display:none!important}`。
- 详情页文档 h1 别被 `#content-header > h1` 隐藏 → 用 `:not(.hg-doc-title)`；隐藏副标题的 `> div` 要考虑里面是否有 `.hg-doc-title`/blockquote，否则误伤。
- 归档年份水印用 absolute 会和篇数叠字 → 改成横向年份锚点导航 + 统计条（用真实集合数据算数字）。
- Edge headless 必须 `--headless --no-sandbox`；`--headless=new` 本机 rc=-5 崩溃；390px 有约 500px 视口下限，窄屏用 500px 验证才可靠。
- Ardot 透明容器（`fills:[]`）单独截图会渲染成**绿底占位** → 给容器显式填色；`clipsContent:true` + 固定高会裁内容 → 改 `height:'hug_contents'`。
- 线上中文标题校验别用 `grep`（单行 1.5MB HTML 会漏判）→ Python 读 bytes decode 判断子串。
- 部署校验别把 CSS `text-transform:uppercase` 的效果当 HTML 源串（dash 眉标 HTML 是 `Terminal` 不是 `TERMINAL`）；校验脚本跳过非本站 CSS host（外部 katex CDN 会 502 中断循环）。
- 内联 `<script type="application/json" is:inline set:html>` 注入文章数据要把 `<` 转 `\u003c`；专栏主题匹配按「特异性优先」，否则泛化关键词会吞掉绝大多数文章。

---

_本文件随黑金体系演进更新；如代码已变，以 `src/assets/styles/blackgold*.css` 与 `src/layouts/BaseLayout.astro` 的实际实现为准，并回头修订本文件。_
