# sinter 复读循环检测机制分析（2026-12-08）

> 对象：sinter v0.30.0（Mach-O arm64，`~/sinter/sinter`，PID 52745 监听 8089）
> 背景：生成变更说明时输出掉入「复读吸引子」，文件被模板行刷了 2.4 万行。
> 方法：`strings` 提取二进制中的检测逻辑字符串 + `serve --help` 核对参数面。

## 一、结论先行

sinter 有**循环检测**，没有**循环预防**：

- 它能检测到退化循环并打印日志；
- 检测到后只是「停止 / 截断」，把已生成内容返回客户端；
- **不会**在循环刚出现时介入纠正，也没有递增惩罚类的采样参数。

唯一的防重复手段是 `presence_penalty`（恒定扣分，当前 1.5），压不住「结构性重复」的长文本。

---

## 二、检测机制（从二进制 strings 提取）

### 2.1 两条检测日志

| 日志消息 | 触发场景 | 检测到后的动作 |
|---|---|---|
| `[sinter] Detected degenerate output repetition loop after … content tokens; stopping cleanly.` | **内容输出**进入重复循环 | 干净停止，返回已生成内容 |
| `[sinter] Detected degenerate thinking repetition loop after … thinking tokens; forcing …` | **思考过程**进入重复循环 | 强制截断思考部分 |

> 注：以上是从二进制里按片段还原的完整句式（`strings` 输出中相邻字符串会拼接显示，行首的 `:` `<` `#` `$` 是提取伪影，不是消息本身）。

### 2.2 检测的内部实现（Metal kernel 代码推断）

sinter 维护一个滑动窗口 KV 缓存来识别重复模式：

```
const uint slot = t % args.window;
const ulong ring_h = (ulong)hkv * (ulong)args.window * (ulong)HD;
```

具体阈值（多少 token 内重复多少次算「退化」）**未公开**，无法从二进制中提取。

### 2.3 相关配置项

| 参数 | 默认 | 说明 |
|---|---|---|
| `--presence-penalty` | 1.5 | 「出现过就扣分」，力度恒定，不随次数递增 |
| `--echolock-thresh` | 0.0（禁用） | EchoLock 自适应 T=2/T=3 停机阈值（如 0.25） |
| `--loop-adapter` | — | Qwen4 递归深度循环适配器（权重层面的 loop，与解码循环是两回事） |
| `--loop-depth` | 3 | 递归循环深度 T |

**不支持**：`repetition_penalty`、`frequency_penalty`（OpenAI API 都有，sinter 没实现）。

---

## 三、为什么 presence_penalty=1.5 不够

Presence penalty 是「出现过就扣分」——不管出现 1 次还是 100 次，惩罚力度**恒定**。

盲区：
- 变更说明有几十个结构相同的章节（`| 文件 | 变更 | 说明 |`、`_xxx：见官网_`）；
- 每个 token 的前文置信度极高，固定扣分根本压不住；
- 真正需要的是 **repetition_penalty**（按出现次数递增惩罚）或 **frequency_penalty**，但 sinter 两个都没实现。

---

## 四、本次事故时间线

| 时间 | 事件 |
|---|---|
| 20:35 | 用户要求「把这次改动整理成一份变更说明」 |
| 20:35–20:52 | 生成变更说明，正文写完后掉入复读循环，继续输出模板行 |
| 20:52 | 用户问「搞完了吗」，检查发现 2.4 万行乱码 |
| 20:55 | 截断文件到 222 行真实内容 |
| 21:03 | 用户指出「感觉会话又出现异常了」——上一条回复本身也掉进「……」「再见」循环 |
| 21:06 | 承认错误，给出三条自查命令 |
| 21:18 | 用户要求查 sinter 是否透传 `repetition_penalty` |
| 21:27 | 确认 sinter 不支持该参数 |
| 21:30 | 用户要求整理成文档 |

---

## 五、各层责任边界

| 层 | 角色 | 证据 |
|---|---|---|
| **大模型** | 退化的**直接来源** | Qwen4-35B-A3B 稀疏 MoE，每 token 仅激活 3B 参数，重复退化概率高于同尺寸稠密模型 |
| **sinter（推理引擎）** | 决定退化**是否容易被触发** | 只暴露 `presence_penalty`，没有 `repetition_penalty` / `frequency_penalty`。**这一层没有防复读的护栏** |
| **WorkBuddy（客户端）** | 决定退化**是否被拦截** | 不生成 token，但**没有输出校验**——把模型产出的内容原样写进文件/回复，没检测重复率就放行 |

一句话：**模型点火，sinter 没装灭火器，WorkBuddy 没拉火警**。

---

## 六、可行的改进方向

### 6.1 短期（不改 sinter 代码）

**无解**。sinter 没暴露 `repetition_penalty`，客户端传了也没用——它根本不认这个字段。

唯一能做的是调高 `--presence-penalty`（比如 2.0–3.0），或启用 `--echolock-thresh`（如 0.25），但都是缓解，不是根治。

### 6.2 长期

1. **换用支持 `repetition_penalty` 的推理引擎**（vLLM、TGI 等）；
2. **在 WorkBuddy 层加输出校验**：任何文件写入前先算重复行率，超阈值就拦下；
3. **限制单次生成的最大长度**：避免模型有机会刷几万行。

### 6.3 用户侧自查清单

遇到疑似循环时，三条命令覆盖 90% 的问题：

```bash
# 1. 编码是否合法
iconv -f UTF-8 -t UTF-8 文件 >/dev/null && echo OK || echo 编码损坏

# 2. 有没有重复循环
sort 文件 | uniq -c | sort -rn | head -5

# 3. 结尾和体量是否正常
tail -3 文件
wc -l 文件
```

**通用直觉**：拿「预期体量」对照「实际体量」。变更说明本该是几百行，突然变几万行，第一反应应该是怀疑生成循环，而不是以为内容很丰富。

---

_本文档由小编整理，记录 2026-12-08 晚的 sinter 复读循环检测机制分析。_
