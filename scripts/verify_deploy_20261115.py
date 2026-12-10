# -*- coding: utf-8 -*-
import urllib.request, time, sys
BASE = "https://blog.halo26812.eu.org"
qc = f"{BASE}/quant-column"
arts = ["/blog/benford-law-first-digit-audit/", "/blog/fast-ica-factor-recovery/"]
H = {"Cache-Control": "no-cache", "Pragma": "no-cache"}
slugs = ["benford-law-first-digit-audit", "fast-ica-factor-recovery"]
titles = ["本福特定律审计", "FastICA 独立成分分析"]


def fetch(u):
    req = urllib.request.Request(u, headers=H)
    try:
        r = urllib.request.urlopen(req, timeout=30)
        return r.read().decode("utf-8", "ignore"), r.headers, True
    except Exception as e:
        return "", {}, False


ok = 0
for i in range(1, 21):
    bodyQC, hdrQC, okQC = fetch(qc)
    a1, h1, o1 = fetch(BASE + arts[0])
    a2, h2, o2 = fetch(BASE + arts[1])
    qc_hit = all(s in bodyQC for s in slugs) and all(t in bodyQC for t in titles)
    a_hit = (arts[0].strip("/") in a1) and ("本福特定律审计" in a1) and \
           (arts[1].strip("/") in a2) and ("FastICA" in a2)
    cache = hdrQC.get("x-vercel-cache", "?")
    lm = hdrQC.get("last-modified", "?")
    print(f"R{i:02d} cache={cache} lm={lm} qc_hit={qc_hit} arts_hit={a_hit} len={len(bodyQC)}", flush=True)
    if qc_hit and a_hit:
        ok += 1
        if ok >= 2:
            print("DEPLOY_VERIFIED", flush=True)
            break
    else:
        ok = 0
    time.sleep(25)
print("FINAL_OK", ok, flush=True)
