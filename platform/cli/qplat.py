# -*- coding: utf-8 -*-
"""qplat —— 阶段零命令行入口（v2：工作台发布链路）。

用法（platform/ 目录下，.venv/bin/python -m cli.qplat <cmd>）：
    ingest-daily    --code 600519 [--start --end]     日线入库(含 peTTM/pbMRQ/turn)
    ingest-adjust   --code 600519                     复权因子入库
    ingest-calendar / ingest-list / ingest-index      日历 / 证券主表 / 五大指数
    publish-kline   --code 600519                     发布 K线 JSON v2（日周月年+meta+stats）
    publish-all / publish-watchlist / publish-indices
    daily                                             launchd 入口（codes.txt 全流程）
    status
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timedelta

import pandas as pd

from quant import config
from quant.data import lake
from quant.data.sources import bs


def _digits(ts_code: str) -> str:
    return ts_code.split(".")[1]


def _default_start() -> str:
    return (date.today() - timedelta(days=365 * config.DEFAULT_LOOKBACK_YEARS + 2)).isoformat()


def _r(x, nd=2):
    return None if x is None or pd.isna(x) else round(float(x), nd)


# ---------------- ingest ----------------

def cmd_ingest_daily(args) -> None:
    ts = bs.normalize_code(args.code)
    start, end = args.start or _default_start(), args.end or bs.today_str()
    df = bs.fetch_daily(ts, start, end, adjust="none")
    if df.empty:
        print(f"[ingest-daily] {ts}: {start}~{end} 无数据")
        return
    counts = lake.upsert_daily_bar(df)
    print(f"[ingest-daily] {ts} {start}~{end} 写入 {sum(counts.values())} 行, 分区 {counts}")


def cmd_ingest_adjust(args) -> None:
    ts = bs.normalize_code(args.code)
    start, end = args.start or _default_start(), args.end or bs.today_str()
    df = bs.fetch_adjust_factor(ts, start, end)
    counts = lake.upsert_adjust_factor(df)
    print(f"[ingest-adjust] {ts} 写入 {sum(counts.values())} 行除息因子, 分区 {counts}")


def cmd_ingest_calendar(args) -> None:
    start = args.start or "2010-01-01"
    end = args.end or (date.today() + timedelta(days=400)).isoformat()
    df = bs.fetch_trade_dates(start, end)
    lake.write_meta("trade_calendar", df)
    print(f"[ingest-calendar] {start}~{end} 交易日 {int((df['is_trading_day']==1).sum())} 天")


def cmd_ingest_list(args) -> None:
    df = bs.fetch_stock_list()
    lake.write_meta("instruments", df)
    print(f"[ingest-list] 股票 {len(df)} 只")


def cmd_ingest_index(args) -> None:
    for ts, name in config.INDEX_UNIVERSE:
        rows = lake.load_index_bar(ts)
        start = (rows["trade_date"].iloc[-1] if not rows.empty and _within_days(rows["trade_date"].iloc[-1], 400)
                 else _default_start())
        df = bs.fetch_daily(ts, start, bs.today_str(), index=True)
        if df.empty:
            print(f"[ingest-index] {ts} {name}: 无新数据")
            continue
        counts = lake.upsert_index_bar(df)
        print(f"[ingest-index] {ts} {name} 拉取 {len(df)} 行, 落盘后分区合计 {sum(counts.values())} 行")


def _within_days(d: str, n: int) -> bool:
    try:
        return (date.today() - date.fromisoformat(str(d))).days <= n
    except Exception:
        return False


# ---------------- publish v2 ----------------

def _slim(df: pd.DataFrame) -> list[dict]:
    """日线 -> 展示级 bar（量: 股→手）。"""
    return [
        {"t": str(r.trade_date), "o": _r(r.open, 3), "h": _r(r.high, 3), "l": _r(r.low, 3),
         "c": _r(r.close, 3), "v": int(round(float(r.volume or 0) / 100))}
        for r in df.itertuples()
    ]


def _resample(df: pd.DataFrame, kind: str) -> list[dict]:
    d = df.copy()
    dt = pd.to_datetime(d["trade_date"])
    if kind == "w":  # 周一为组键（与前端/设计稿口径一致）
        key = (dt - pd.to_timedelta(dt.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
    elif kind == "m":
        key = dt.dt.strftime("%Y-%m")
    else:
        key = dt.dt.strftime("%Y")
    d["_k"] = key
    out = (d.groupby("_k", sort=True)
            .agg(o=("open", "first"), h=("high", "max"), l=("low", "min"),
                 c=("close", "last"), v=("volume", "sum"), t=("trade_date", "last"))
            .reset_index())
    return [
        {"t": str(r.t), "o": _r(r.o, 3), "h": _r(r.h, 3), "l": _r(r.l, 3),
         "c": _r(r.c, 3), "v": int(round(float(r.v or 0) / 100))}
        for r in out.itertuples()
    ]


def _name_of(ts_code: str) -> str | None:
    inst = lake.meta_df("instruments")
    if not inst.empty:
        hit = inst[inst["ts_code"] == ts_code]
        if not hit.empty:
            return str(hit.iloc[0]["name"])
    return None


def _meta_of(last: pd.Series, prev: pd.Series) -> dict:
    chg = float(last.close) - float(prev.close)
    return {
        "price": _r(last.close), "prevClose": _r(prev.close), "chg": _r(chg),
        "chgPct": _r(chg / float(prev.close) * 100),
        "open": _r(last.open), "high": _r(last.high), "low": _r(last.low),
        "volume": int(round(float(last.volume or 0) / 100)),
        "amount": _r(last.amount), "turn": _r(last.turn),
        "pe": _r(getattr(last, "peTTM", None)), "pb": _r(getattr(last, "pbMRQ", None)),
    }


def _stats_of(df: pd.DataFrame) -> dict:
    w52 = df.tail(242)
    avg5 = df["volume"].iloc[-6:-1].mean()
    vol_ratio = float(df["volume"].iloc[-1]) / float(avg5) if avg5 and not pd.isna(avg5) else None
    rets = pd.Series(df["close"].tail(21).astype(float)).diff().dropna()  # 差分近似波动率输入
    import math
    lr = pd.Series([math.log(x) for x in df["close"].tail(21).astype(float)]).diff().dropna()
    vol_ann = float(lr.std(ddof=1)) * math.sqrt(242) if len(lr) > 5 else None
    mom20 = float(df["close"].iloc[-1] / df["close"].iloc[-21] - 1) if len(df) > 21 else None
    dd = float(df["close"].iloc[-1] / w52["high"].max() - 1)
    pe_s = df["peTTM"].dropna() if "peTTM" in df else pd.Series(dtype=float)
    pe_pct = float((pe_s <= pe_s.iloc[-1]).mean()) if len(pe_s) > 60 and not pd.isna(df["peTTM"].iloc[-1]) else None
    return {
        "hi52": _r(w52["high"].max()), "lo52": _r(w52["low"].min()),
        "avgVol5": int(round(float(avg5) / 100)) if avg5 and not pd.isna(avg5) else None,
        "volRatio": _r(vol_ratio), "vol20Ann": _r(vol_ann, 4), "mom20": _r(mom20, 4),
        "ddFromHi52": _r(dd, 4), "pePct": _r(pe_pct, 3),
    }


def publish_kline(ts_code: str) -> dict | None:
    """发布 K线 JSON v2：periods{d,w,m,y}+meta+stats，一次给全静态周期。"""
    df = lake.load_daily_bar(ts_code)
    df = df[df["close"].notna()].reset_index(drop=True)
    if len(df) < 2:
        print(f"[publish] {ts_code} 数据不足，先 ingest-daily")
        return None
    payload = {
        "code": _digits(ts_code), "tsCode": ts_code, "name": _name_of(ts_code),
        "market": ts_code.split(".")[0], "adjust": "none", "freq": "1d",
        "tradeDate": str(df["trade_date"].iloc[-1]),
        "publishedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "count": len(df), "from": str(df["trade_date"].iloc[0]), "to": str(df["trade_date"].iloc[-1]),
        "periods": {"d": _slim(df), "w": _resample(df, "w"), "m": _resample(df, "m"), "y": _resample(df, "y")},
        "meta": _meta_of(df.iloc[-1], df.iloc[-2]),
        "stats": _stats_of(df),
    }
    out_dir = config.PUBLISH_DIR / "kline"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{payload['code']}.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[publish-kline] {ts_code} {payload['count']}根(d)/{len(payload['periods']['w'])}(w)/"
          f"{len(payload['periods']['m'])}(m)/{len(payload['periods']['y'])}(y) -> {out.name} "
          f"{out.stat().st_size/1024:.0f}KB")
    return payload


def cmd_publish_kline(args) -> None:
    publish_kline(bs.normalize_code(args.code))


def cmd_publish_all(args) -> None:
    for ts in lake.lake_codes():
        publish_kline(ts)


def cmd_publish_watchlist(args) -> None:
    """自选列表发布：codes.txt -> watchlist.json（名称/现价/涨跌幅/60日spark）。"""
    items = []
    for raw in read_codes_file():
        ts = bs.normalize_code(raw)
        df = lake.load_daily_bar(ts)
        df = df[df["close"].notna()].reset_index(drop=True)
        if len(df) < 2:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        items.append({
            "code": _digits(ts), "tsCode": ts, "name": _name_of(ts),
            "price": _r(last.close), "prevClose": _r(prev.close),
            "chg": _r(float(last.close) - float(prev.close)),
            "chgPct": _r((float(last.close) / float(prev.close) - 1) * 100),
            "tradeDate": str(last.trade_date),
            "spark": [_r(x) for x in df["close"].tail(60).tolist()],
        })
    out_dir = config.PUBLISH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "watchlist.json").write_text(
        json.dumps({"updatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "tradeDate": items[-1]["tradeDate"] if items else None, "items": items},
                   ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[publish-watchlist] {len(items)} 只 -> watchlist.json")


def cmd_publish_indices(args) -> None:
    """行情带发布：五大指数 -> data/index/daily.json。"""
    items = []
    for ts, name in config.INDEX_UNIVERSE:
        df = lake.load_index_bar(ts)
        if len(df) < 2:
            print(f"[publish-indices] {ts} {name} 缺数据，先 ingest-index")
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        items.append({
            "code": _digits(ts), "market": ts.split(".")[0], "name": name,
            "price": _r(last.close), "chg": _r(float(last.close) - float(prev.close)),
            "chgPct": _r((float(last.close) / float(prev.close) - 1) * 100),
            "asOf": str(last.trade_date),
            "spark": [_r(x) for x in df["close"].tail(40).tolist()],
        })
    out_dir = config.PUBLISH_DIR / "index"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "daily.json").write_text(
        json.dumps({"updatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "items": items}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[publish-indices] {len(items)} 条 -> index/daily.json")


# ---------------- daily（launchd 入口） ----------------

def read_codes_file() -> list[str]:
    if not config.CODES_FILE.exists():
        raise SystemExit(f"缺少代码清单 {config.CODES_FILE}，一行一个代码，如 600519")
    return [re.sub(r"#.*", "", ln).strip() for ln in config.CODES_FILE.read_text(encoding="utf-8").splitlines() if re.sub(r"#.*", "", ln).strip()]


def _ingest_increment(ts: str, latest: str | None, with_adjust: bool = True) -> None:
    start = ((date.fromisoformat(latest) + timedelta(days=1)).isoformat() if latest else _default_start())
    end = bs.today_str()
    if start > end:
        return
    df = bs.fetch_daily(ts, start, end, adjust="none")
    if not df.empty:
        lake.upsert_daily_bar(df)
    if with_adjust:
        adj = bs.fetch_adjust_factor(ts, start, end)
        if not adj.empty:
            lake.upsert_adjust_factor(adj)
    print(f"[daily] {ts} 增量入库 {start}~{end}")


def cmd_daily(args) -> None:
    config.ensure_dirs()
    cal = bs.fetch_trade_dates("2010-01-01", (date.today() + timedelta(days=400)).isoformat())
    lake.write_meta("trade_calendar", cal)
    inst = bs.fetch_stock_list()
    if not inst.empty:
        lake.write_meta("instruments", inst)
    for raw in read_codes_file():
        ts = bs.normalize_code(raw)
        _ingest_increment(ts, lake.latest_trade_date(ts))
        publish_kline(ts)
    cmd_ingest_index(args)
    cmd_publish_indices(args)
    cmd_publish_watchlist(args)


def cmd_status(args) -> None:
    print(f"数据湖:   {config.DATA_DIR}\n发布目录: {config.PUBLISH_DIR}")
    codes = lake.lake_codes()
    print(f"入库股票: {len(codes)} 只")
    for ts in codes:
        print(f"  {ts}  {len(lake.load_daily_bar(ts))} 根  最新 {lake.latest_trade_date(ts)}")
    for name, fn in (("kline", lambda: (config.PUBLISH_DIR / "kline").glob("*.json")),
                     ("watchlist", lambda: [config.PUBLISH_DIR / "watchlist.json"]),
                     ("index/daily", lambda: [config.PUBLISH_DIR / "index" / "daily.json"])):
        files = [f for f in fn() if f.exists()]
        size = sum(f.stat().st_size for f in files) / 1024
        print(f"发布 {name}: {len(files)} 个 / {size:.1f} KB")


def main() -> None:
    p = argparse.ArgumentParser(prog="qplat", description="个人量化平台阶段零 CLI v2")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, code=True, span=True):
        sp = sub.add_parser(name)
        if code:
            sp.add_argument("--code", required=True)
        if span:
            sp.add_argument("--start"); sp.add_argument("--end")
        sp.set_defaults(fn=fn)
        return sp

    add("ingest-daily", cmd_ingest_daily)
    add("ingest-adjust", cmd_ingest_adjust)
    add("ingest-calendar", cmd_ingest_calendar, code=False)
    add("ingest-list", cmd_ingest_list, code=False, span=False)
    add("ingest-index", cmd_ingest_index, code=False, span=False)
    add("publish-kline", cmd_publish_kline, span=False)
    sp = sub.add_parser("publish-all"); sp.set_defaults(fn=cmd_publish_all)
    sp = sub.add_parser("publish-watchlist"); sp.set_defaults(fn=cmd_publish_watchlist)
    sp = sub.add_parser("publish-indices"); sp.set_defaults(fn=cmd_publish_indices)
    sp = sub.add_parser("daily"); sp.set_defaults(fn=cmd_daily)
    sp = sub.add_parser("status"); sp.set_defaults(fn=cmd_status)

    args = p.parse_args()
    config.ensure_dirs()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
