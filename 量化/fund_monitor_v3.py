

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_URL      = "https://api.fund.eastmoney.com/f10/lsjz"
# 实时估值接口（盘中每分钟刷新，返回当日估算净值 + 估算涨幅）
REALTIME_API = "https://fundgz.1234567.com.cn/js/{code}.js"
FUND_INFO_API = "https://fundapi.eastmoney.com/FundBaseInfo.aspx?fc={code}"

DEFAULT_TIMEOUT = 15
# 300 自然日 ≈ 210 交易日，足够覆盖 6 个月(126交易日) + MA60 预热 + 节假日缓冲
LOOKBACK_DAYS = 300
PAGE_SIZE = 150  # 单页加大，减少分页次数

FUND_LIST = [
    {"code": "008706", "name": "建信富时100",           "type": "QDII"},
    {"code": "025857", "name": "华夏中证电网设备",       "type": "股票型-行业指数"},
    {"code": "025209", "name": "永赢先锋半导体",         "type": "混合型偏股"},
    {"code": "016874", "name": "广发远见智选",           "type": "混合型偏股"},
    {"code": "006075", "name": "博时标普500",            "type": "QDII"},
    {"code": "160213", "name": "国泰纳斯达克100", "type": "QDII"},
    {"code": "110017", "name": "易方达增强回报债券",     "type": "债券型"},
    {"code": "002963", "name": "易方达黄金ETF",          "type": "黄金"},
{"code": "012922", "name": "易方达全球成长精选混合",          "type": "QDII"},
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://fund.eastmoney.com/",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

try:
    from rich.console import Console
    from rich.table import Table
    from rich import box

    console = Console()
    HAS_RICH = True
except ImportError:
    console = None
    HAS_RICH = False


# ─────────────────────────── 数据结构 ───────────────────────────

@dataclass(frozen=True)
class ProxyConfig:
    proxy_url: Optional[str] = None
    use_system_proxy: bool = False


@dataclass
class PullbackEvent:
    """单次回踩事件"""
    date: datetime
    ma_name: str          # "MA5" / "MA20" / "MA60" / "布林中轨"
    nav_at_touch: float   # 触碰时净值
    ma_val: float         # 均线值
    deviation_pct: float  # 偏离百分比（负=在均线下方）
    confirmed: bool       # True = 回踩后已反弹确认


# ─────────────────────────── 工具函数 ───────────────────────────

def is_nan(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def safe_float(value: Any) -> float:
    try:
        if value in (None, "", "--"):
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def safe_pct_text(value: float) -> str:
    if is_nan(value):
        return "—"
    return f"{value:+.2f}%"


# ─────────────────────────── 网络层 ───────────────────────────

def create_session(proxy: Optional[ProxyConfig] = None) -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    retry_strategy = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=20)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    proxy = proxy or ProxyConfig()
    if proxy.proxy_url:
        session.trust_env = False
        session.proxies.update({"http": proxy.proxy_url, "https": proxy.proxy_url})
    elif proxy.use_system_proxy:
        session.trust_env = True
    else:
        session.trust_env = False
        session.proxies = {"http": None, "https": None}
    return session


def request_json(session: requests.Session, url: str, *, params: Dict[str, Any], timeout: int = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    resp = session.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("接口返回不是 JSON 对象")
    return data


def fetch_realtime(
    fund_code: str,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """
    抓取基金实时估值（盘中每分钟刷新）。
    来源：fundgz.1234567.com.cn，返回 JSONP 格式，手动解析。

    返回字段：
        gsz       - 估算净值
        gszzl     - 估算涨幅（%，带正负号的字符串，如 "+1.23" / "-0.45"）
        gztime    - 估值时间，如 "2026-05-14 14:30"
        is_trading - 当前是否在交易时间内
        error     - 若抓取/解析失败则有此字段
    """
    import re
    url = REALTIME_API.format(code=fund_code)
    own_session = session is None
    if own_session:
        session = create_session()
    try:
        assert session is not None
        resp = session.get(url, timeout=8)
        text = resp.text.strip()
        # 响应格式: jsonpgz({"fundcode":"008706","name":"...","gsz":"1.4321","gszzl":"0.12","gztime":"2026-05-14 14:30"});
        m = re.search(r'jsonpgz\((\{.*?\})\)', text)
        if not m:
            return {"error": "JSONP解析失败"}
        import json
        data = json.loads(m.group(1))
        gsz   = safe_float(data.get("gsz", ""))
        gszzl = safe_float(data.get("gszzl", ""))
        gztime = data.get("gztime", "")

        # 判断是否交易时间（09:30-15:00，且估值时间是今天）
        is_trading = False
        if gztime:
            try:
                gz_dt = datetime.strptime(gztime, "%Y-%m-%d %H:%M")
                now = datetime.now()
                if gz_dt.date() == now.date():
                    t = gz_dt.time()
                    from datetime import time as dtime
                    is_trading = dtime(9, 30) <= t <= dtime(15, 0)
            except Exception:
                pass

        return {
            "gsz": gsz,           # 估算净值
            "gszzl": gszzl,       # 估算涨幅 %
            "gztime": gztime,     # 估值时间
            "is_trading": is_trading,
        }
    except Exception as exc:
        return {"error": str(exc)}
    finally:
        if own_session and session is not None:
            session.close()


def fetch_realtime_batch(
    codes: List[str],
    session: requests.Session,
) -> Dict[str, Dict[str, Any]]:
    """批量并发抓取实时估值，返回 {code: realtime_dict}。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    result: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(10, len(codes))) as pool:
        futures = {pool.submit(fetch_realtime, code, session): code for code in codes}
        for fut in as_completed(futures):
            code = futures[fut]
            try:
                result[code] = fut.result()
            except Exception as exc:
                result[code] = {"error": str(exc)}
    return result


#当输入的基金代码不存在时，调用下面的函数# ... existing code ...

def fetch_fund_info(
    fund_code: str,
    session: Optional[requests.Session] = None,
) -> Dict[str, str]:
    """
    获取基金基本信息（名称、类型）。

    优先从 FUND_LIST 查找，如果不存在则调用 API 查询。
    返回格式：{"code": "...", "name": "...", "type": "..."}
    """
    # 先在 FUND_LIST 中查找
    fund_info = next((f for f in FUND_LIST if f["code"] == fund_code), None)
    if fund_info:
        return fund_info

    # 不在列表中，调用 API 查询
    own_session = session is None
    if own_session:
        session = create_session()

    try:
        assert session is not None

        # 方法1：使用实时估值接口获取基金名称（最可靠）
        url = REALTIME_API.format(code=fund_code)
        resp = session.get(url, timeout=8)
        resp.raise_for_status()

        import re
        import json

        text = resp.text.strip()
        m = re.search(r'jsonpgz\((\{.*?\})\)', text)
        if m:
            data = json.loads(m.group(1))
            name = data.get("name", "")
            if name:
                # 实时接口只返回名称，类型需要通过其他方式获取
                # 尝试从基金代码前缀判断类型
                prefix = fund_code[:2]
                if prefix in ["00", "01", "02"]:
                    fund_type = "混合型"  # 大部分是混合型
                elif prefix in ["15", "16", "17", "18"]:
                    fund_type = "LOF/ETF"
                elif prefix in ["51", "52", "53", "56", "58"]:
                    fund_type = "ETF"
                else:
                    fund_type = "未知"

                return {
                    "code": fund_code,
                    "name": name,
                    "type": fund_type,
                }

        # 方法2：如果实时接口失败，尝试从天天基金网首页获取
        info_url = f"https://fund.eastmoney.com/{fund_code}.html"
        headers = HEADERS.copy()
        headers["Referer"] = "https://fund.eastmoney.com/"
        resp2 = session.get(info_url, timeout=8, headers=headers)

        if resp2.status_code == 200:
            html_text = resp2.text

            # 提取基金名称：<title>标签
            title_match = re.search(r'<title>([^<]+)</title>', html_text)
            if title_match:
                title = title_match.group(1)
                # 通常格式为："基金名称(代码)_天天基金网" 或 "基金名称(代码) - 天天基金网"
                name_match = re.match(r'([^(（]+)[(（](\d{6})[)）]', title)
                if name_match:
                    name = name_match.group(1).strip()
                else:
                    name = title.split("_")[0].split("-")[0].strip()
            else:
                name = f"基金{fund_code}"

            # 提取基金类型
            type_patterns = [
                r'基金类型[^>]*>[^<]*<[^>]*>([^<]+)</',
                r'"ftype"\s*:\s*"([^"]+)"',
                r'"JJLX"\s*:\s*"([^"]+)"',
            ]
            fund_type = "未知"
            for pattern in type_patterns:
                type_match = re.search(pattern, html_text)
                if type_match:
                    fund_type = type_match.group(1).strip()
                    break

            # 如果还是没找到类型，根据代码前缀推断
            if fund_type == "未知":
                prefix = fund_code[:2]
                type_map = {
                    "00": "混合型", "01": "混合型", "02": "混合型",
                    "15": "LOF", "16": "LOF", "17": "QDII", "18": "QDII",
                    "51": "ETF", "52": "ETF", "53": "ETF",
                    "56": "ETF", "58": "ETF",
                    "01": "债券型", "11": "债券型",
                }
                fund_type = type_map.get(prefix, "未知")

            return {
                "code": fund_code,
                "name": name,
                "type": fund_type,
            }

        # 所有方法都失败，返回默认值
        return {
            "code": fund_code,
            "name": f"基金{fund_code}",
            "type": "未知",
        }

    except Exception as exc:
        print(f"  [!] 获取基金 {fund_code} 信息失败: {exc}")
        return {
            "code": fund_code,
            "name": f"基金{fund_code}",
            "type": "未知",
        }
    finally:
        if own_session and session is not None:
            session.close()

# ... existing code ...





def fetch_nav_history(
    fund_code: str,
    days: int = LOOKBACK_DAYS,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """获取基金历史净值，支持分页，返回按日期升序的 DataFrame。"""
    end_date = datetime.today().strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")
    own_session = session is None
    if own_session:
        session = create_session()

    rows: List[Dict[str, Any]] = []
    page_index = 1

    try:
        assert session is not None
        while True:
            params = {
                "fundCode": fund_code,
                "pageIndex": page_index,
                "pageSize": PAGE_SIZE,
                "startDate": start_date,
                "endDate": end_date,
            }
            data = request_json(session, API_URL, params=params, timeout=12)
            payload = data.get("Data") or {}
            items = payload.get("LSJZList") or []
            if not items:
                break

            for item in items:
                trade_date = pd.to_datetime(item.get("FSRQ"), errors="coerce")
                nav = safe_float(item.get("DWJZ"))
                acc_nav = safe_float(item.get("LJJZ"))
                jzzzl = safe_float(item.get("JZZZL"))

                if pd.isna(trade_date) or is_nan(nav):
                    continue

                rows.append({
                    "date": trade_date,
                    "nav": nav,
                    "acc_nav": None if is_nan(acc_nav) else acc_nav,
                    "daily_return": None if is_nan(jzzzl) else jzzzl / 100,
                })

            total_count = int(payload.get("TotalCount") or 0)
            if total_count <= page_index * PAGE_SIZE:
                break
            page_index += 1

        if not rows:
            return pd.DataFrame()

        df = (
            pd.DataFrame(rows)
            .drop_duplicates(subset=["date"], keep="first")
            .sort_values("date")
            .reset_index(drop=True)
        )
        if df["daily_return"].isna().all():
            df["daily_return"] = df["nav"].pct_change()
        return df

    except requests.exceptions.ProxyError as exc:
        print(f"  [!] {fund_code} 代理错误: {exc}")
    except requests.exceptions.SSLError as exc:
        print(f"  [!] {fund_code} SSL错误: {exc}")
    except requests.exceptions.Timeout:
        print(f"  [!] {fund_code} 请求超时")
    except requests.exceptions.ConnectionError as exc:
        print(f"  [!] {fund_code} 连接错误: {exc}")
    except (ValueError, KeyError, TypeError) as exc:
        print(f"  [!] {fund_code} 数据解析失败: {exc}")
    except Exception as exc:
        print(f"  [!] {fund_code} 数据获取失败: {exc}")
    finally:
        if own_session and session is not None:
            session.close()
    return pd.DataFrame()


# ─────────────────────────── 技术指标 ───────────────────────────

def calc_ma(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=1).mean()


def calc_rsi(s: pd.Series, period: int = 14) -> float:
    if len(s) < period + 1:
        return float("nan")
    d = s.diff().dropna()
    gain = d.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-d.clip(upper=0)).rolling(period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    last = rsi.iloc[-1]
    return round(float(last), 1) if not pd.isna(last) else float("nan")


def _rsi_series(s: pd.Series, period: int = 14) -> pd.Series:
    d = s.diff()
    gain = d.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-d.clip(upper=0)).rolling(period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, Any]:
    ef = s.ewm(span=fast, adjust=False).mean()
    es = s.ewm(span=slow, adjust=False).mean()
    dif = ef - es
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = (dif - dea) * 2
    return {
        "dif": round(float(dif.iloc[-1]), 6),
        "dea": round(float(dea.iloc[-1]), 6),
        "hist": round(float(hist.iloc[-1]), 6),
        "cross": "金叉" if dif.iloc[-1] > dea.iloc[-1] else "死叉",
        "dif_series": dif,
        "dea_series": dea,
        "hist_series": hist,
    }


def calc_bollinger(s: pd.Series, window: int = 20, n: int = 2) -> Dict[str, Any]:
    if len(s) < window:
        empty = pd.Series(index=s.index, dtype="float64")
        return {
            "upper": float("nan"), "mid": float("nan"), "lower": float("nan"),
            "position": "样本不足", "band_width": float("nan"),
            "upper_series": empty, "lower_series": empty, "mid_series": empty,
        }

    ma = s.rolling(window, min_periods=window).mean()
    std = s.rolling(window, min_periods=window).std()
    up = ma + n * std
    lo = ma - n * std
    last = float(s.iloc[-1])
    mid = float(ma.iloc[-1])
    uv, lv = float(up.iloc[-1]), float(lo.iloc[-1])

    if pd.isna(mid) or pd.isna(uv) or pd.isna(lv):
        pos = "样本不足"
    elif last >= uv:
        pos = "上轨（超买）"
    elif last <= lv:
        pos = "下轨（超卖）"
    elif last > mid:
        pos = "中轨上方"
    else:
        pos = "中轨下方"

    bw = float("nan") if (pd.isna(mid) or mid == 0 or pd.isna(uv) or pd.isna(lv)) else round((uv - lv) / mid * 100, 2)
    return {
        "upper": round(uv, 4) if not pd.isna(uv) else float("nan"),
        "mid": round(mid, 4) if not pd.isna(mid) else float("nan"),
        "lower": round(lv, 4) if not pd.isna(lv) else float("nan"),
        "position": pos, "band_width": bw,
        "upper_series": up, "lower_series": lo, "mid_series": ma,
    }


def calc_drawdown(s: pd.Series) -> Dict[str, Any]:
    cm = s.cummax()
    dd = (s - cm) / cm
    return {
        "max_drawdown": round(float(dd.min()) * 100, 2),
        "current_drawdown": round(float(dd.iloc[-1]) * 100, 2),
        "series": dd * 100,
    }


def calc_returns(nav: pd.Series, dates: Optional[pd.Series] = None) -> Dict[str, float]:
    """
    计算各周期收益率。
    优先用日期定位（精确），回退用交易日计数（兼容无日期场景）。
    新基金成立不足目标周期时显示"—"（返回 nan），不用最早数据凑数。
    """
    # 重置索引，确保 nav 和 dates 的位置索引严格对齐
    nav_r   = nav.reset_index(drop=True)
    dates_r = dates.reset_index(drop=True) if dates is not None else None
    last_nav = float(nav_r.iloc[-1])
    last_date = dates_r.iloc[-1] if dates_r is not None else None

    def _by_date(days_back: int) -> float:
        """按自然日往前找最近交易日，index 严格用位置（iloc）。"""
        if dates_r is None or len(dates_r) < 2:
            return float("nan")
        cutoff = last_date - pd.Timedelta(days=days_back)
        # 找所有 <= cutoff 的行，取位置最大的（最近的）
        positions = dates_r[dates_r <= cutoff].index  # reset 后 index == 位置
        if positions.empty:
            return float("nan")
        base_pos = int(positions[-1])
        base = float(nav_r.iloc[base_pos])
        if base == 0:
            return float("nan")
        return round((last_nav / base - 1) * 100, 2)

    def _by_trading_days(periods: int) -> float:
        """无日期时按交易日偏移，作为 fallback。"""
        if len(nav_r) < periods + 1:
            return float("nan")
        base = float(nav_r.iloc[-(periods + 1)])
        if base == 0:
            return float("nan")
        return round((last_nav / base - 1) * 100, 2)

    if dates_r is not None:
        return {
            "1w": _by_date(7),
            "1m": _by_date(30),
            "3m": _by_date(91),
            "6m": _by_date(182),
        }
    return {
        "1w": _by_trading_days(5),
        "1m": _by_trading_days(21),
        "3m": _by_trading_days(63),
        "6m": _by_trading_days(126),
    }


def calc_volatility(dr: pd.Series) -> float:
    if dr.empty:
        return float("nan")
    std = dr.std()
    return float("nan") if pd.isna(std) else round(float(std) * math.sqrt(252) * 100, 2)


def calc_sharpe(dr: pd.Series, rf: float = 0.025) -> float:
    if dr.empty:
        return float("nan")
    exc = dr - rf / 252
    std = exc.std()
    if std == 0 or pd.isna(std):
        return float("nan")
    return round(float((exc.mean() / std) * math.sqrt(252)), 2)


def calc_momentum_score(nav: pd.Series) -> int:
    score = 50.0
    if len(nav) >= 22:
        score += (float(nav.iloc[-1]) / float(nav.iloc[-22]) - 1) * 200
    if len(nav) >= 64:
        score += (float(nav.iloc[-1]) / float(nav.iloc[-64]) - 1) * 100
    ma5 = float(calc_ma(nav, 5).iloc[-1])
    ma20 = float(calc_ma(nav, 20).iloc[-1])
    ma60 = float(calc_ma(nav, min(60, len(nav))).iloc[-1])
    if ma5 > ma20 > ma60:
        score += 10
    elif ma5 < ma20 < ma60:
        score -= 10
    if len(nav) >= 60 and float(nav.iloc[-1]) >= float(nav.tail(60).max()):
        score += 5
    return max(0, min(100, int(round(score))))


# ─────────────────────────── 回踩均线检测 ───────────────────────────

PULLBACK_THRESHOLD = 0.015   # 距均线 ±1.5% 以内视为"贴近"
CONFIRM_LOOKBACK   = 5       # 检测近 N 日内是否发生过回踩
BOUNCE_MIN         = 0.005   # 回踩后反弹确认至少 0.5%


def _detect_single_ma_pullback(
    nav: pd.Series,
    ma_series: pd.Series,
    ma_name: str,
    dates: pd.Series,
    lookback: int = CONFIRM_LOOKBACK,
) -> List[PullbackEvent]:
    """检测某条均线的回踩事件（近 lookback 日）。"""
    events: List[PullbackEvent] = []
    n = len(nav)
    if n < lookback + 2:
        return events

    window_nav = nav.iloc[-(lookback + 1):]
    window_ma  = ma_series.iloc[-(lookback + 1):]
    window_dates = dates.iloc[-(lookback + 1):]

    for i in range(len(window_nav) - 1):
        price = float(window_nav.iloc[i])
        ma_v  = float(window_ma.iloc[i])
        if pd.isna(ma_v) or ma_v == 0:
            continue

        dev = (price - ma_v) / ma_v  # 正 = 在均线上方
        # 条件：接触均线（在 ±threshold 之内）
        if abs(dev) > PULLBACK_THRESHOLD:
            continue

        # 确认：此后至少有一天净值高于当天（反弹）
        future_nav = window_nav.iloc[i + 1:]
        bounce = any(float(v) > price * (1 + BOUNCE_MIN) for v in future_nav)

        events.append(PullbackEvent(
            date=window_dates.iloc[i].to_pydatetime(),
            ma_name=ma_name,
            nav_at_touch=round(price, 4),
            ma_val=round(ma_v, 4),
            deviation_pct=round(dev * 100, 2),
            confirmed=bounce,
        ))
    return events


def calc_pullback_analysis(nav: pd.Series, dates: pd.Series, boll_mid: pd.Series) -> Dict[str, Any]:
    """
    全面回踩分析：
    - 返回近期各均线回踩事件
    - 当前距各均线偏离度
    - 综合回踩得分（用于信号加权）
    """
    ma5  = calc_ma(nav, 5)
    ma20 = calc_ma(nav, 20)
    ma60 = calc_ma(nav, min(60, len(nav)))

    events: List[PullbackEvent] = []
    events += _detect_single_ma_pullback(nav, ma5,      "MA5",    dates)
    events += _detect_single_ma_pullback(nav, ma20,     "MA20",   dates)
    events += _detect_single_ma_pullback(nav, ma60,     "MA60",   dates)
    events += _detect_single_ma_pullback(nav, boll_mid, "布林中轨", dates)

    # 当前净值距各均线偏离度
    last_nav = float(nav.iloc[-1])
    def dev(ma_s: pd.Series) -> float:
        v = float(ma_s.iloc[-1])
        return round((last_nav - v) / v * 100, 2) if (not pd.isna(v) and v != 0) else float("nan")

    current_deviation = {
        "MA5":   dev(ma5),
        "MA20":  dev(ma20),
        "MA60":  dev(ma60),
        "布林中轨": dev(boll_mid),
    }

    # 当前是否贴近某条均线
    near_ma: List[str] = [k for k, v in current_deviation.items() if not is_nan(v) and abs(v) <= PULLBACK_THRESHOLD * 100]

    # 近期确认回踩
    confirmed = [e for e in events if e.confirmed]

    # 回踩得分（0~10）：有效回踩越多越重要，MA60 权重更高
    score = 0.0
    weight = {"MA5": 1, "MA20": 2, "MA60": 3, "布林中轨": 2}
    for e in confirmed:
        score += weight.get(e.ma_name, 1)
    # 当前贴近均线且均线方向向上，额外加分
    for ma_name in near_ma:
        score += 0.5
    pullback_score = min(10, round(score, 1))

    # 人类可读摘要
    if confirmed:
        latest = max(confirmed, key=lambda e: e.date)
        summary = f"近期回踩{latest.ma_name}（{latest.date.strftime('%m/%d')}）已确认反弹↑"
    elif events:
        latest = max(events, key=lambda e: e.date)
        summary = f"近期回踩{latest.ma_name}（{latest.date.strftime('%m/%d')}），待确认"
    elif near_ma:
        summary = f"当前贴近 {'/'.join(near_ma)}，关注回踩机会"
    else:
        summary = "—"

    return {
        "events": events,
        "confirmed_events": confirmed,
        "current_deviation": current_deviation,
        "near_ma": near_ma,
        "pullback_score": pullback_score,
        "summary": summary,
    }


# ─────────────────────────── 信号 & 预警 ───────────────────────────

def is_equity_like(fund_type: str) -> bool:
    return any(key in fund_type for key in ["股票", "偏股", "行业指数", "QDII"])


def generate_signal(
    rsi: float,
    macd: Dict[str, Any],
    boll: Dict[str, Any],
    drawdown: Dict[str, Any],
    momentum: int,
    pullback: Dict[str, Any],
    fund_type: str,
) -> Dict[str, Any]:
    score = 0
    reasons: List[str] = []

    if not math.isnan(rsi):
        if rsi < 30:
            score += 2; reasons.append(f"RSI超卖({rsi})")
        elif rsi < 45:
            score += 1; reasons.append(f"RSI偏低({rsi})")
        elif rsi > 75:
            score -= 2; reasons.append(f"RSI超买({rsi})")
        elif rsi > 65:
            score -= 1; reasons.append(f"RSI偏高({rsi})")

    if macd["cross"] == "金叉":
        score += 1; reasons.append("MACD金叉")
    else:
        score -= 1; reasons.append("MACD死叉")

    if "下轨" in boll["position"]:
        score += 2; reasons.append("触及布林下轨")
    elif "上轨" in boll["position"]:
        score -= 2; reasons.append("触及布林上轨")

    if drawdown["current_drawdown"] < -15:
        score += 1; reasons.append("回撤较深")

    if momentum >= 70:
        score += 1; reasons.append(f"动量强({momentum})")
    elif momentum <= 30:
        score -= 1; reasons.append(f"动量弱({momentum})")

    # ★ 回踩加权
    pb_score = pullback["pullback_score"]
    if pb_score >= 5:
        score += 2; reasons.append(f"强回踩买点(得分{pb_score})")
    elif pb_score >= 2:
        score += 1; reasons.append(f"回踩支撑(得分{pb_score})")
    if pullback["confirmed_events"]:
        reasons.append(pullback["summary"])

    if fund_type == "债券型":
        score = max(score, 0)

    table = {3: "买入", 2: "买入", 1: "分批买入", 0: "持有", -1: "观察", -2: "减持"}
    signal = table.get(score, "卖出" if score <= -3 else "买入")
    return {"signal": signal, "score": score, "reasons": "，".join(reasons[:4])}


def generate_alerts(
    drawdown: Dict[str, Any],
    vol: float,
    rsi: float,
    fund_type: str,
    pullback: Dict[str, Any],
) -> List[Tuple[str, str]]:
    alerts: List[Tuple[str, str]] = []

    if drawdown["current_drawdown"] < -10:
        alerts.append(("danger", f"当前回撤 {drawdown['current_drawdown']}%，超 -10% 警戒"))
    if drawdown["max_drawdown"] < -20:
        alerts.append(("warning", f"历史最大回撤 {drawdown['max_drawdown']}%"))
    if not math.isnan(vol) and vol > 25:
        alerts.append(("warning", f"年化波动率 {vol}%，风险偏高"))
    if not math.isnan(rsi) and rsi > 75:
        alerts.append(("caution", f"RSI={rsi} 超买，注意调整风险"))
    if is_equity_like(fund_type) and drawdown["current_drawdown"] < -5:
        alerts.append(("info", "偏股/股票型建议设置 -8% 止损线"))

    # ★ 回踩预警
    if pullback["confirmed_events"]:
        alerts.append(("info", f"✨ 回踩确认: {pullback['summary']}"))
    elif pullback["near_ma"]:
        alerts.append(("caution", f"⚡ 当前贴近 {'/'.join(pullback['near_ma'])}，关注入场机会"))

    return alerts or [("ok", "暂无风险预警")]


# ─────────────────────────── 主分析入口 ───────────────────────────

def analyze_fund(
    fund: Dict[str, str],
    session: Optional[requests.Session] = None,
    verbose: bool = True,
    realtime: Optional[Dict[str, Any]] = None,   # 由外部批量预取后传入
) -> Dict[str, Any]:
    code, name, fund_type = fund["code"], fund["name"], fund["type"]
    if verbose:
        print(f"  ⏳ {code} {name} ...", end=" ", flush=True)

    df = fetch_nav_history(code, session=session)
    if df.empty or len(df) < 20:
        if verbose:
            print("❌")
        return {"code": code, "name": name, "type": fund_type, "error": "数据不足（少于20条）"}

    nav = df["nav"]
    daily_ret = nav.pct_change().dropna()

    rsi      = calc_rsi(nav)
    macd     = calc_macd(nav)
    boll     = calc_bollinger(nav)
    drawdown = calc_drawdown(nav)
    returns  = calc_returns(nav, df["date"])
    vol      = calc_volatility(daily_ret)
    sharpe   = calc_sharpe(daily_ret)
    momentum = calc_momentum_score(nav)
    pullback = calc_pullback_analysis(nav, df["date"], boll["mid_series"])
    signal   = generate_signal(rsi, macd, boll, drawdown, momentum, pullback, fund_type)
    alerts   = generate_alerts(drawdown, vol, rsi, fund_type, pullback)

    ma5  = round(float(calc_ma(nav, 5).iloc[-1]), 4)
    ma20 = round(float(calc_ma(nav, 20).iloc[-1]), 4)
    ma60 = round(float(calc_ma(nav, min(60, len(nav))).iloc[-1]), 4)
    trend = "多头排列↑" if ma5 > ma20 > ma60 else "空头排列↓" if ma5 < ma20 < ma60 else "均线交叉"

    if verbose:
        print("✅")

    return {
        "code": code, "name": name, "type": fund_type,
        "latest_nav": round(float(nav.iloc[-1]), 4),
        "latest_date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
        "returns": returns,
        "ma": {"ma5": ma5, "ma20": ma20, "ma60": ma60, "trend": trend},
        "rsi": rsi, "macd": macd, "bollinger": boll,
        "drawdown": drawdown, "volatility": vol, "sharpe": sharpe,
        "momentum": momentum, "signal": signal, "alerts": alerts,
        "pullback": pullback,
        "realtime": realtime or {},   # 实时估值（盘中有效，收盘后为空或旧数据）
        "_df": df,
    }


# ─────────────────────────── 输出层 ───────────────────────────

SIGNAL_COLOR = {
    "买入": "bold green", "分批买入": "green", "持有": "yellow",
    "观察": "cyan", "减持": "orange3", "卖出": "bold red",
}
ALERT_ICON = {"danger": "🔴", "warning": "🟡", "caution": "🟠", "info": "🔵", "ok": "🟢"}


def print_summary(results: Iterable[Dict[str, Any]]) -> None:
    if not HAS_RICH:
        _plain(results)
        return

    table = Table(
        title=f"基金量化监控  {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        box=box.ROUNDED, show_lines=True, header_style="bold", border_style="dim",
    )
    for col, width, align in [
        ("代码", 8, "left"), ("名称", 14, "left"),
        ("净值(昨)", 9, "right"), ("今日估值", 9, "right"), ("今日涨幅", 9, "right"),
        ("近1周", 8, "right"), ("近1月", 8, "right"), ("近3月", 8, "right"),
        ("RSI", 6, "right"), ("MACD", 7, "center"),
        ("回踩信号", 22, "left"),
        ("动量", 6, "right"), ("最大回撤", 9, "right"),
        ("夏普", 6, "right"), ("信号", 8, "center"),
    ]:
        table.add_column(col, width=width, justify=align)

    for r in results:
        if "error" in r:
            table.add_row(r["code"], r["name"], *["—"] * 14)
            continue

        def fr(v: float) -> str:
            if is_nan(v) or math.isnan(v):
                return "—"
            color = "green" if v > 0 else "red" if v < 0 else "white"
            return f"[{color}]{v:+.2f}%[/]"

        sc = SIGNAL_COLOR.get(r["signal"]["signal"], "white")
        max_dd = r["drawdown"]["max_drawdown"]
        dd_text = f"[red]{max_dd}%[/]" if max_dd < 0 else f"{max_dd}%"
        pb = r["pullback"]
        pb_text = pb["summary"] if pb["summary"] != "—" else "—"

        # 实时估值
        rt = r.get("realtime", {})
        gsz   = rt.get("gsz",   float("nan"))
        gszzl = rt.get("gszzl", float("nan"))
        if "error" in rt or not rt:
            gsz_text   = "—"
            gszzl_text = "—"
        elif rt.get("is_trading"):
            gsz_text   = str(gsz) if not is_nan(gsz) else "—"
            gszzl_text = fr(gszzl)
        else:
            # 非交易时间：显示最后一次估值作参考，加灰色提示
            gsz_text   = f"[dim]{gsz}[/]" if not is_nan(gsz) else "—"
            gszzl_text = f"[dim]{gszzl:+.2f}%[/]" if not is_nan(gszzl) else "—"

        table.add_row(
            r["code"], r["name"],
            str(r["latest_nav"]),
            gsz_text, gszzl_text,
            fr(r["returns"]["1w"]), fr(r["returns"]["1m"]), fr(r["returns"]["3m"]),
            "—" if math.isnan(r["rsi"]) else str(r["rsi"]),
            r["macd"]["cross"],
            pb_text,
            str(r["momentum"]),
            dd_text,
            "—" if math.isnan(r["sharpe"]) else str(r["sharpe"]),
            f"[{sc}]{r['signal']['signal']}[/]",
        )
    console.print(table)


def print_detail(r: Dict[str, Any]) -> None:
    if "error" in r:
        print(f"{r['code']} {r['name']}: {r['error']}")
        return

    sep = "─" * 66
    rt = r.get("realtime", {})
    rt_suffix = ""
    if rt and "error" not in rt and not is_nan(rt.get("gszzl", float("nan"))):
        tag = "🟢盘中" if rt.get("is_trading") else "⚪收盘后"
        rt_suffix = f"  |  估值 {rt.get('gsz','—')} ({rt['gszzl']:+.2f}%)  {tag} {rt.get('gztime','')}"
    print(f"\n{sep}")
    print(f"  {r['code']}  {r['name']}  [{r['type']}]  净值(昨) {r['latest_nav']} ({r['latest_date']}){rt_suffix}")
    print(sep)

    ret = r["returns"]
    print("  " + "  |  ".join([
        f"近1周: {safe_pct_text(ret['1w'])}",
        f"近1月: {safe_pct_text(ret['1m'])}",
        f"近3月: {safe_pct_text(ret['3m'])}",
        f"近6月: {safe_pct_text(ret['6m'])}",
    ]))

    ma = r["ma"]
    print(f"\n  均线:  {ma['trend']}  MA5={ma['ma5']}  MA20={ma['ma20']}  MA60={ma['ma60']}")
    print(f"  RSI(14): {'—' if math.isnan(r['rsi']) else r['rsi']}   MACD: {r['macd']['cross']}  (DIF={r['macd']['dif']})")
    print(f"  布林带:  {r['bollinger']['position']}  带宽={safe_pct_text(r['bollinger']['band_width'])}")
    print(f"  回撤:    最大 {r['drawdown']['max_drawdown']}%  当前 {r['drawdown']['current_drawdown']}%")
    print(f"  波动率:  {'—' if math.isnan(r['volatility']) else str(r['volatility']) + '%'}（年化）  夏普: {'—' if math.isnan(r['sharpe']) else r['sharpe']}")
    print(f"  动量:    {r['momentum']}/100")

    # ── 回踩分析详情 ──
    pb = r["pullback"]
    print(f"\n  ── 回踩均线分析 ──")
    print(f"  综合回踩得分: {pb['pullback_score']}/10    摘要: {pb['summary']}")
    dev = pb["current_deviation"]
    print(f"  当前偏离度:   MA5 {safe_pct_text(dev['MA5'])}  "
          f"MA20 {safe_pct_text(dev['MA20'])}  "
          f"MA60 {safe_pct_text(dev['MA60'])}  "
          f"布林中轨 {safe_pct_text(dev['布林中轨'])}")
    if pb["events"]:
        print(f"  近期回踩事件:")
        for e in sorted(pb["events"], key=lambda x: x.date, reverse=True)[:5]:
            status = "✅已确认反弹" if e.confirmed else "⏳待确认"
            print(f"    {e.date.strftime('%m/%d')} 回踩{e.ma_name}  "
                  f"净值={e.nav_at_touch}  均线={e.ma_val}  "
                  f"偏离={e.deviation_pct:+.2f}%  {status}")
    else:
        print("  近期暂无回踩事件")

    print(f"\n  ▶ 操作建议: 【{r['signal']['signal']}】  ({r['signal']['reasons']})")
    for level, msg in r["alerts"]:
        print(f"  {ALERT_ICON.get(level, '•')} {msg}")


def _plain(results: Iterable[Dict[str, Any]]) -> None:
    print(f"\n{'=' * 92}")
    print(f"{'代码':<8} {'名称':<16} {'净值':>7} {'近1周':>8} {'近1月':>8} {'近3月':>8} {'RSI':>6} {'MACD':>7} {'动量':>5} {'回踩':>12} {'信号':>8}")
    print("-" * 92)
    for r in results:
        if "error" in r:
            print(f"{r['code']:<8} {r['name']:<16}  数据异常")
            continue
        pb_sum = r["pullback"]["summary"][:10] if r["pullback"]["summary"] != "—" else "—"
        print(
            f"{r['code']:<8} {r['name']:<16} {r['latest_nav']:>7} "
            f"{safe_pct_text(r['returns']['1w']):>8} "
            f"{safe_pct_text(r['returns']['1m']):>8} "
            f"{safe_pct_text(r['returns']['3m']):>8} "
            f"{('—' if math.isnan(r['rsi']) else r['rsi']):>6} {r['macd']['cross']:>7} "
            f"{r['momentum']:>5} {pb_sum:>12} {r['signal']['signal']:>8}"
        )
    print("=" * 92)


def export_csv(results: Iterable[Dict[str, Any]], filename: str = "fund_report.csv") -> None:
    rows = []
    for r in results:
        if "error" in r:
            continue
        pb = r["pullback"]
        rows.append({
            "代码": r["code"], "名称": r["name"], "类型": r["type"],
            "最新净值": r["latest_nav"], "净值日期": r["latest_date"],
            "近1周(%)": r["returns"]["1w"], "近1月(%)": r["returns"]["1m"],
            "近3月(%)": r["returns"]["3m"], "近6月(%)": r["returns"]["6m"],
            "RSI": r["rsi"], "MACD": r["macd"]["cross"],
            "布林带": r["bollinger"]["position"],
            "最大回撤(%)": r["drawdown"]["max_drawdown"],
            "当前回撤(%)": r["drawdown"]["current_drawdown"],
            "年化波动(%)": r["volatility"], "夏普比率": r["sharpe"],
            "动量评分": r["momentum"],
            "回踩得分": pb["pullback_score"],
            "回踩摘要": pb["summary"],
            "MA5偏离(%)": pb["current_deviation"]["MA5"],
            "MA20偏离(%)": pb["current_deviation"]["MA20"],
            "MA60偏离(%)": pb["current_deviation"]["MA60"],
            "操作建议": r["signal"]["signal"],
            "信号理由": r["signal"]["reasons"],
            "风险预警": " | ".join(msg for _, msg in r["alerts"]),
            "分析时间": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
    pd.DataFrame(rows).to_csv(filename, index=False, encoding="utf-8-sig")
    print(f"\n  ✅ 已导出：{filename}")


# ─────────────────────────── 图表 ───────────────────────────

PERIOD_DAYS = {"1m": 21, "3m": 63, "6m": 126, "all": 9999}


def plot_fund(r: Dict[str, Any], period: str = "3m") -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        import matplotlib.patches as mpatches
    except ImportError:
        print("需要 matplotlib：pip install matplotlib")
        return

    if "error" in r or "_df" not in r:
        return

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130

    df = r["_df"]
    # ── 截取时间窗口 ──
    cutoff_days = PERIOD_DAYS.get(period, 63)
    cutoff_date = datetime.today() - timedelta(days=cutoff_days + 10)
    df = df[df["date"] >= pd.Timestamp(cutoff_date)].reset_index(drop=True)
    if df.empty or len(df) < 5:
        print(f"  [!] {r['code']} 该时间段数据不足，无法绘图")
        return

    nav   = df["nav"]
    dates = df["date"]

    ma5  = calc_ma(nav, 5)
    ma20 = calc_ma(nav, 20)
    ma60 = calc_ma(nav, min(60, len(nav)))
    boll = calc_bollinger(nav)
    macd = calc_macd(nav)
    rsi_s = _rsi_series(nav)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1.2, 1.2]})
    period_label = {"1m": "近1个月", "3m": "近3个月", "6m": "近6个月", "all": "全部"}.get(period, period)
    fig.suptitle(
        f"{r['code']}  {r['name']}  ({r['type']})  "
        f"净值={r['latest_nav']}  [{period_label}]  信号：{r['signal']['signal']}",
        fontsize=13, fontweight="bold",
    )

    # ── 子图1：净值 + 均线 + 布林带 + 回踩标记 ──
    ax1 = axes[0]
    if len(boll["upper_series"]) == len(dates):
        ax1.fill_between(dates, boll["upper_series"], boll["lower_series"], alpha=0.07, color="#3498db")
        ax1.plot(dates, boll["upper_series"], "--", color="#3498db", lw=0.7, alpha=0.5)
        ax1.plot(dates, boll["lower_series"], "--", color="#3498db", lw=0.7, alpha=0.5)
        ax1.plot(dates, boll["mid_series"],   "--", color="#95a5a6", lw=0.9, alpha=0.6, label="布林中轨")

    ax1.plot(dates, nav,  color="#2c3e50", lw=2,   label="净值",  zorder=5)
    ax1.plot(dates, ma5,  color="#e67e22", lw=1.2, label="MA5")
    ax1.plot(dates, ma20, color="#3498db", lw=1.2, label="MA20")
    ax1.plot(dates, ma60, color="#9b59b6", lw=1.2, label="MA60")

    # ── 在图上标注回踩事件 ──
    pullback_events = r["pullback"]["events"]
    start_ts = pd.Timestamp(cutoff_date)
    for evt in pullback_events:
        evt_ts = pd.Timestamp(evt.date)
        if evt_ts < start_ts:
            continue
        color  = "#27ae60" if evt.confirmed else "#e67e22"
        marker = "^" if evt.confirmed else "v"
        ax1.scatter(evt_ts, evt.nav_at_touch, color=color, marker=marker,
                    s=80, zorder=10, label=None)
        ax1.annotate(
            f"回踩{evt.ma_name}" + ("✓" if evt.confirmed else "?"),
            xy=(evt_ts, evt.nav_at_touch),
            xytext=(0, 12 if evt.confirmed else -18),
            textcoords="offset points",
            fontsize=7, color=color, ha="center",
        )

    # 图例补充回踩标记说明
    confirmed_patch = mpatches.Patch(color="#27ae60", label="回踩确认↑")
    pending_patch   = mpatches.Patch(color="#e67e22", label="回踩待确认")
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles=handles + [confirmed_patch, pending_patch],
               fontsize=8, loc="upper left", ncol=4)
    ax1.set_ylabel("净值")
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # ── 子图2：MACD ──
    ax2 = axes[1]
    hist = macd["hist_series"]
    if len(hist) == len(dates):
        ax2.bar(dates, hist, color=["#e74c3c" if v >= 0 else "#2ecc71" for v in hist],
                width=1, alpha=0.75)
        ax2.plot(dates, macd["dif_series"], color="#3498db", lw=1.2, label="DIF")
        ax2.plot(dates, macd["dea_series"], color="#e67e22", lw=1.2, label="DEA")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_ylabel("MACD")
    ax2.legend(fontsize=9, loc="upper left", ncol=3)
    ax2.grid(True, alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # ── 子图3：RSI + 偏离度 ──
    ax3 = axes[2]
    if len(rsi_s) == len(dates):
        ax3.plot(dates, rsi_s, color="#8e44ad", lw=1.5, label="RSI(14)")
        ax3.axhline(70, color="red",   ls="--", lw=0.9, alpha=0.7, label="超买70")
        ax3.axhline(30, color="green", ls="--", lw=0.9, alpha=0.7, label="超卖30")
        ax3.fill_between(dates, rsi_s, 70, where=(rsi_s >= 70), alpha=0.15, color="red")
        ax3.fill_between(dates, rsi_s, 30, where=(rsi_s <= 30), alpha=0.15, color="green")
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("RSI")
    ax3.legend(fontsize=9, loc="upper left", ncol=3)
    ax3.grid(True, alpha=0.25)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    plt.tight_layout()
    fname = f"chart_{r['code']}_{period}.png"
    plt.savefig(fname, bbox_inches="tight")
    print(f"  📊 {fname}")
    plt.show()


# ─────────────────────────── 运行入口 ───────────────────────────

def run(
    fund_codes: Optional[List[str]] = None,
    detail: bool = False,
    export: bool = False,
    do_plot: bool = False,
    period: str = "3m",
    proxy: Optional[ProxyConfig] = None,
) -> List[Dict[str, Any]]:
    targets = [f for f in FUND_LIST if f["code"] in fund_codes] if fund_codes else FUND_LIST
    if not targets:
        print(f"未找到基金：{fund_codes}")
        return []

    session = create_session(proxy=proxy)
    try:
        print(f"\n📡 抓取 {len(targets)} 只基金（天天基金网）...")
        if proxy and proxy.proxy_url:
            print(f"   🔑 使用代理: {proxy.proxy_url}")
        elif proxy and proxy.use_system_proxy:
            print("   🌐 使用系统代理环境变量")
        else:
            print("   🔒 代理已禁用")
        print()

        # ── 并发预取所有基金的实时估值 ──
        codes = [f["code"] for f in targets]
        print("  ⚡ 实时估值抓取中...")
        rt_map = fetch_realtime_batch(codes, session)
        # 判断是否有任何一只在交易时间
        any_trading = any(v.get("is_trading") for v in rt_map.values() if "error" not in v)
        if any_trading:
            print("  📈 当前为交易时间，实时估值已获取")
        else:
            print("  💤 非交易时间，显示最后估值作参考")
        print()

        results = [
            analyze_fund(f, session=session, realtime=rt_map.get(f["code"], {}))
            for f in targets
        ]
        print(f"\n✅ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        print_summary(results)
        if detail:
            for r in results:
                print_detail(r)
        if export:
            export_csv(results)
        if do_plot:
            for r in results:
                plot_fund(r, period=period)
        return results
    finally:
        session.close()


def parse_proxy_config(args: argparse.Namespace) -> ProxyConfig:
    if args.proxy:
        return ProxyConfig(proxy_url=args.proxy, use_system_proxy=False)
    if args.system_proxy:
        return ProxyConfig(proxy_url=None, use_system_proxy=True)
    return ProxyConfig(proxy_url=None, use_system_proxy=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="基金量化监控 v3.0（回踩均线增强版）")
    ap.add_argument("--fund",   nargs="+", help="指定基金代码")
    ap.add_argument("--detail", action="store_true", help="显示详细报告")
    ap.add_argument("--export", action="store_true", help="导出 CSV 文件")
    ap.add_argument("--plot",   action="store_true", help="生成技术图表")
    ap.add_argument("--period", choices=["1m", "3m", "6m", "all"], default="3m",
                    help="图表时间窗口：1m=近1月 3m=近3月 6m=近6月 all=全部（默认3m）")
    ap.add_argument("--watch",  action="store_true", help="每 5 分钟刷新")

    proxy_group = ap.add_mutually_exclusive_group()
    proxy_group.add_argument("--proxy",        type=str,           help="指定代理，如 http://proxy:8080")
    proxy_group.add_argument("--system-proxy", action="store_true", help="使用系统代理环境变量")
    proxy_group.add_argument("--no-proxy",     action="store_true", help="禁用代理（默认）")

    args   = ap.parse_args()
    proxy  = parse_proxy_config(args)

    if args.watch:
        print("👀 监控模式（Ctrl+C 退出）")
        while True:
            try:
                run(args.fund, args.detail, args.export, args.plot, args.period, proxy)
                print("  ⏰ 5分钟后刷新...\n")
                time.sleep(300)
            except KeyboardInterrupt:
                print("\n已退出。")
                break
    else:
        run(args.fund, args.detail, args.export, args.plot, args.period, proxy)


if __name__ == "__main__":
    main()