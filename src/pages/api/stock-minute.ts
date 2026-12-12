/**
 * 分时/五日 实时行情代理（阶段零唯一保留的 serverless 实时面）。
 * 路由：/api/stock-minute?code=600519&period=1|5
 *   period=1 当日分时(1分钟) / period=5 最近5日 5分钟K
 * 数据源：腾讯 ifzq（与 /api/stock 同族；web.ifzq=分时, ifzq=mkline）。
 * 失败降级：返回 200 + {pts:[], error}，前端显示提示而不是白屏。
 * 量字段说明：腾讯分钟量为当日累计值，这里统一转换为"该分钟增量"(手)。
 */
export const prerender = false

import type { APIRoute } from 'astro'

interface Pt {
  t: string // 'HH:MM' 或 'MM-DD HH:MM'
  p: number
  v: number // 手（该时段增量）
}

const UA =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/124.0'

function marketOf(code: string): string {
  if (/^\d{6}$/.test(code)) {
    // 920xxx 是北交所新代码段，必须先于「9 开头」规则判断。
    if (code.startsWith('920')) return 'bj'
    // 9 开头（900xxx）是沪 B，与 /api/stock、/api/stock-kline 的判定保持一致。
    if (code[0] === '6' || code[0] === '9') return 'sh'
    if (code[0] === '0' || code[0] === '3') return 'sz'
    if (code[0] === '4' || code[0] === '8') return 'bj'
  }
  throw new Error(`无法识别市场: ${code}`)
}

async function getJSON(url: string): Promise<any> {
  const r = await fetch(url, {
    headers: { 'User-Agent': UA, Referer: 'https://gu.qq.com/' },
    signal: AbortSignal.timeout(8000)
  })
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
  return r.json()
}

/** 当日分时：["0930 1404.00 150 21060000.00", ...]，第3列=累计手数 */
async function fetchMinute1(sym: string): Promise<{ pts: Pt[]; prevClose: number | null; date: string | null }> {
  const j = await getJSON(`https://web.ifzq.gtimg.cn/appstock/app/minute/query?code=${sym}`)
  const node = j?.data?.[sym]
  const rows: string[] = node?.data?.data || []
  if (!rows.length) throw new Error('minute empty')
  const qt: string[] = node?.qt?.[sym] || []
  const prevClose = qt.length > 4 ? parseFloat(qt[4]) || null : null
  const rawDate = qt[30] || ''
  const date = rawDate.length >= 8 ? `${rawDate.slice(0, 4)}-${rawDate.slice(4, 6)}-${rawDate.slice(6, 8)}` : null
  let cum = 0
  const pts: Pt[] = []
  for (const row of rows) {
    const [hhmm, price, vol] = row.split(' ')
    const p = parseFloat(price)
    if (!hhmm || isNaN(p)) continue
    const cv = parseFloat(vol) || 0
    pts.push({ t: `${hhmm.slice(0, 2)}:${hhmm.slice(2, 4)}`, p, v: Math.max(0, cv - cum) })
    cum = cv
  }
  return { pts, prevClose, date }
}

/** 五日：mkline m5，条目 [YYYYMMDDHHMM, open, close, high, low, 累计量, {}, ...] */
async function fetchMinute5(sym: string): Promise<{ pts: Pt[]; prevClose: number | null; date: string | null }> {
  const j = await getJSON(`https://ifzq.gtimg.cn/appstock/app/kline/mkline?param=${sym},m5,,330`)
  const node = j?.data?.[sym]
  const rows: string[][] = node?.m5 || []
  if (!rows.length) throw new Error('m5 empty')
  const prevClose = node?.prec != null ? parseFloat(node.prec) || null : null
  let lastDay = ''
  let cum = 0
  const pts: Pt[] = []
  for (const e of rows) {
    const dt = String(e[0] || '')
    if (dt.length < 12) continue
    const day = dt.slice(0, 8)
    const p = parseFloat(e[2])
    if (isNaN(p)) continue
    if (day !== lastDay) {
      lastDay = day
      cum = 0 // 新交易日，累计量归零
    }
    const cv = parseFloat(e[5]) || 0
    pts.push({
      t: `${day.slice(4, 6)}-${day.slice(6, 8)} ${dt.slice(8, 10)}:${dt.slice(10, 12)}`,
      p,
      v: Math.max(0, cv - cum)
    })
    cum = cv
  }
  const date = lastDay ? `${lastDay.slice(0, 4)}-${lastDay.slice(4, 6)}-${lastDay.slice(6, 8)}` : null
  return { pts, prevClose, date }
}

export const GET: APIRoute = async ({ url }) => {
  const code = url.searchParams.get('code') || ''
  const period = url.searchParams.get('period') === '5' ? '5' : '1'
  const json = (obj: unknown, status = 200) =>
    new Response(JSON.stringify(obj), {
      status,
      headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }
    })
  try {
    const sym = `${marketOf(code)}${code}`
    const { pts, prevClose, date } = period === '5' ? await fetchMinute5(sym) : await fetchMinute1(sym)
    return json({ code, period, sym, prevClose, date, pts, sources: { [period === '5' ? 'm5' : 'minute']: 'tencent' } })
  } catch (e: any) {
    return json({ code, period, prevClose: null, date: null, pts: [], error: String(e?.message || e) })
  }
}
