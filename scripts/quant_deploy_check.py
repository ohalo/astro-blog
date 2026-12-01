# -*- coding: utf-8 -*-
"""部署上线轮询校验（dsh 机械流水线用）。

处理 Vercel 部署的几个已知坑：
  - 部署延迟 3–6 分钟才全量生效；
  - 专栏页是 ~640KB 单行 HTML，不能用 grep 中文标题（会误判）；
  - 文章页 URL 返回 308 尾斜杠重定向，必须跟随；
  - CDN 缓存顽固，?cb= 时间戳可能被忽略，必须用 no-cache 强制回源；
  - 强制回源首轮拿到 MISS 后，后续轮次 HIT 属正常，判定条件是
    「新 last-modified + 专栏页含两篇链接 + 两文章页 200」且连续两轮通过；
  - 本机 urllib 偶发 timeout / ConnectionReset（11-19、11-22、11-25 均出现过），
    网络层异常必须重试并记为「本轮失败」，绝不能让整个轮询崩掉。

用法：
  python3 scripts/quant_deploy_check.py <slug1> <slug2> [--timeout 600] [--interval 30]
"""
import sys
import time
import urllib.request
import urllib.error

BASE = "https://blog.halo26812.eu.org"
NO_CACHE = {"Cache-Control": "no-cache", "Pragma": "no-cache"}
NETWORK_RETRIES = 2  # 额外重试次数（共 3 次请求）
BACKOFF_SECONDS = (2, 4)


def fetch(url, follow=True):
    """HTTP 错误按状态码返回；网络层异常退避重试后返回 None，不抛异常。"""
    req = urllib.request.Request(url, headers=NO_CACHE)
    for attempt in range(NETWORK_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
                return r.status, r.headers, data
        except urllib.error.HTTPError as e:
            # HTTPError 也带 headers（含 Location 重定向信息）
            return e.code, e.headers, b""
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            # HTTPError 是 URLError 子类，已被上面的分支先接住；这里只剩真正的网络故障。
            if attempt < NETWORK_RETRIES:
                wait = BACKOFF_SECONDS[attempt]
                print(f"  [net] {url} {type(e).__name__}，{wait}s 后重试 "
                      f"({attempt + 1}/{NETWORK_RETRIES})", flush=True)
                time.sleep(wait)
                continue
            print(f"  [net] {url} 连续 {NETWORK_RETRIES + 1} 次网络失败："
                  f"{type(e).__name__}: {e}；本轮记为失败", flush=True)
            return None, None, b""


def check_once(slugs):
    # 专栏页（强制回源）
    status, headers, data = fetch(f"{BASE}/quant-column")
    qc_ok = status == 200
    qc_text = data.decode("utf-8", "ignore")
    # 站点 trailingSlash: 'never'，专栏页内嵌 JSON 的链接形如 "/blog/{slug}"（无尾斜杠）。
    # 旧版查 "/blog/{slug}/" 永远命中 0 次，导致校验假失败空耗 600s。
    links_ok = all(f'"/blog/{s}"' in qc_text for s in slugs)
    lm = headers.get("Last-Modified", "") if headers else ""

    # 文章页（跟随 308 重定向）
    art_status = []
    for s in slugs:
        st, _, _ = fetch(f"{BASE}/blog/{s}/")
        art_status.append(st)
    art_ok = [st == 200 for st in art_status]
    net_fail = sum(st is None for st in [status] + art_status)

    return {
        "qc_status": status,
        "links_ok": links_ok,
        "last_modified": lm,
        "art_status": art_ok,
        "net_fail": net_fail,
        "all_ok": qc_ok and links_ok and all(art_ok),
    }


def main():
    args = sys.argv[1:]
    timeout = 600
    interval = 30
    value_flags = {"--timeout", "--interval"}
    slugs = []
    skip_next = False
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if a in value_flags:
            skip_next = True
            continue
        if a.startswith("--"):
            continue
        slugs.append(a)
    for i, a in enumerate(args):
        if a == "--timeout":
            timeout = int(args[i + 1])
        if a == "--interval":
            interval = int(args[i + 1])
    assert len(slugs) == 2, "需要恰好 2 个 slug"

    start = time.time()
    last_lm = ""
    consecutive = 0
    print(f"开始部署校验：slugs={slugs} timeout={timeout}s interval={interval}s")
    while time.time() - start < timeout:
        r = check_once(slugs)
        elapsed = int(time.time() - start)
        print(f"  [t+{elapsed}s] 专栏 {r['qc_status']} 链接{'✓' if r['links_ok'] else '✗'} "
              f"文章 {r['art_status']} LM={r['last_modified']} 网络失败 {r['net_fail']}")
        if r["all_ok"]:
            # 连续两轮通过（容忍首轮 HIT 旧构建）
            if r["last_modified"] and r["last_modified"] != last_lm:
                consecutive += 1
                last_lm = r["last_modified"]
            else:
                consecutive += 1
            if consecutive >= 2:
                print("✅ 部署校验通过（连续两轮全命中）")
                sys.exit(0)
        else:
            consecutive = 0
            last_lm = r["last_modified"]
        time.sleep(interval)

    print("❌ 部署校验超时未通过，请手动 curl 核查")
    sys.exit(1)


if __name__ == "__main__":
    main()
