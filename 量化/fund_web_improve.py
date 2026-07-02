"""
fund_web_app.py — 基金量化分析 Web 应用
整合 fund_monitor_v3.py + fund_pyqt.py 核心逻辑，提供 Web API + 前端界面
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import sqlite3
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

from flask import Flask, Response, jsonify, request, send_from_directory

# ══════════════════════════════════════════════════════════════════
#  常量 & 配置
# ══════════════════════════════════════════════════════════════════

API_URL       = "https://api.fund.eastmoney.com/f10/lsjz"
REALTIME_API  = "https://fundgz.1234567.com.cn/js/{code}.js"
FUND_INFO_API = "https://fundapi.eastmoney.com/FundBaseInfo.aspx?fc={code}"

DEFAULT_TIMEOUT = 15
LOOKBACK_DAYS   = 300
PAGE_SIZE       = 150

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

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fund_app.db")
DEBUG_MODE = os.environ.get("FLASK_DEBUG", "0") == "1"
TOKEN_MAX_AGE = 86400 * 30  # 30 天登录有效期

FUND_LIST = [
    {"code": "008706", "name": "建信富时100",           "type": "QDII"},
    {"code": "025857", "name": "华夏中证电网设备",       "type": "股票型-行业指数"},
    {"code": "025209", "name": "永赢先锋半导体",         "type": "混合型偏股"},
    {"code": "016874", "name": "广发远见智选",           "type": "混合型偏股"},
    {"code": "006075", "name": "博时标普500",            "type": "QDII"},
    {"code": "160213", "name": "国泰纳斯达克100",        "type": "QDII"},
    {"code": "110017", "name": "易方达增强回报债券",     "type": "债券型"},
    {"code": "002963", "name": "易方达黄金ETF",          "type": "黄金"},
    {"code": "012922", "name": "易方达全球成长精选混合",  "type": "QDII"},
]

PULLBACK_THRESHOLD = 0.015
CONFIRM_LOOKBACK   = 5
BOUNCE_MIN         = 0.005

# 简易内存缓存
_CACHE_NAV: Dict[str, Tuple[float, pd.DataFrame]] = {}       # code -> (timestamp, df)
_CACHE_REALTIME: Dict[str, Tuple[float, Dict]] = {}           # code -> (timestamp, data)
_CACHE_NAV_TTL = 300   # 净值历史缓存 5 分钟
_CACHE_RT_TTL  = 30     # 实时估值缓存 30 秒


# ══════════════════════════════════════════════════════════════════
#  数据结构
# ══════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ProxyConfig:
    proxy_url: Optional[str] = None
    use_system_proxy: bool = False


@dataclass
class PullbackEvent:
    date: datetime
    ma_name: str
    nav_at_touch: float
    ma_val: float
    deviation_pct: float
    confirmed: bool


@dataclass
class AgentConfig:
    api_key: str = ""  # 从环境变量 DASHSCOPE_API_KEY 读取，或从前端传入
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model: str = "qwen-plus"
    ai_timeout: int = 60
    total_capital: float = 100_000.0
    max_single_position_pct: float = 0.20
    max_portfolio_risk_pct: float = 0.05
    max_drawdown_threshold: float = -0.10
    risk_free_rate: float = 0.025
    kelly_fraction_cap: float = 0.50
    use_half_kelly: bool = True
    atr_periods: int = 14
    atr_multiplier: float = 2.5
    take_profit_levels: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.5])
    staged_buy_splits: int = 3
    max_sector_concentration: float = 0.40
    proxy: Optional[ProxyConfig] = None


def _detect_base_url(api_key: str, model: str) -> str:
    """返回默认 API 地址。

    阿里云 DashScope / 百炼 已支持通义千问、DeepSeek、GLM 等主流模型，
    因此默认使用 DashScope 地址，不按模型名切换。

    如果你持有其他平台直连 Key（如 DeepSeek 或智谱官网 key），
    请在前端「API 地址」输入框中手动修改。
    """
    return "https://dashscope.aliyuncs.com/compatible-mode/v1"


@dataclass
class StopLossLevel:
    label: str
    nav: float
    pct_from_current: float
    loss_amount: float
    trigger_reason: str


@dataclass
class TakeProfitLevel:
    label: str
    nav: float
    pct_from_current: float
    profit_amount: float
    action: str


@dataclass
class PositionAdvice:
    fund_code: str
    fund_name: str
    signal: str
    kelly_fraction: float
    suggested_amount: float
    suggested_shares: float
    per_tranche_amount: float
    tranches: int
    stop_losses: List[StopLossLevel]
    take_profits: List[TakeProfitLevel]
    max_loss_amount: float
    risk_reward_ratio: float
    var_95: float
    expected_annual_return: float
    fuse_triggered: bool
    fuse_reason: str
    advice_text: str
    execution_plan: str
    win_rate: float = 0.0
    win_rate_reason: str = ""


# ══════════════════════════════════════════════════════════════════
#  工具函数
# ══════════════════════════════════════════════════════════════════

def is_nan(value: Any) -> bool:
    """检查值是否为 NaN；pd.isna 对所有类型都安全"""
    return bool(pd.isna(value))

def safe_float(value: Any) -> float:
    try:
        if value in (None, "", "--"):
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")

def _safe_json(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, pd.DataFrame):
        return None  # DataFrame 不可序列化，已在计算中使用后丢弃
    if isinstance(v, dict):
        return {k: _safe_json(vv) for k, vv in v.items() if k != "_df"}
    if isinstance(v, list):
        return [_safe_json(i) for i in v]
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    return v


# ══════════════════════════════════════════════════════════════════
#  网络层
# ══════════════════════════════════════════════════════════════════

def create_session(proxy: Optional[ProxyConfig] = None) -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    retry_strategy = Retry(
        total=3, backoff_factor=0.8,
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


# ══════════════════════════════════════════════════════════════════
#  数据库层
# ══════════════════════════════════════════════════════════════════

def get_db() -> sqlite3.Connection:
    """获取数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    """初始化数据库表结构（含旧版自动迁移）"""
    with get_db() as conn:
        # 检测旧版 schema（users 表用 phone 而非 username）
        cols = [c[1] for c in conn.execute("PRAGMA table_info(users)").fetchall()] if \
               conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'").fetchone() else []

        if "phone" in cols and "username" not in cols:
            # 旧版 schema → 迁移
            print("[DB] 检测到旧版数据库，正在自动迁移...")
            # 备份旧数据
            old_users = conn.execute("SELECT id, phone, nickname, created_at FROM users").fetchall()
            old_funds = conn.execute("SELECT * FROM user_funds").fetchall()
            old_snaps = conn.execute("SELECT * FROM analysis_snapshots").fetchall()
            # 重建表
            conn.executescript("""
                DROP TABLE IF EXISTS analysis_snapshots;
                DROP TABLE IF EXISTS user_funds;
                DROP TABLE IF EXISTS verification_codes;
                DROP TABLE IF EXISTS users;
            """)
            conn.executescript("""
                CREATE TABLE users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT    UNIQUE NOT NULL,
                    password_hash TEXT    NOT NULL,
                    nickname      TEXT    DEFAULT '',
                    created_at    TEXT    DEFAULT (datetime('now', 'localtime')),
                    last_login    TEXT    DEFAULT (datetime('now', 'localtime'))
                );

                CREATE TABLE user_funds (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id     INTEGER NOT NULL,
                    fund_code   TEXT    NOT NULL,
                    fund_name   TEXT    DEFAULT '',
                    fund_type   TEXT    DEFAULT '',
                    amount      REAL    DEFAULT 0,
                    profit      REAL    DEFAULT 0,
                    created_at  TEXT    DEFAULT (datetime('now', 'localtime')),
                    updated_at  TEXT    DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (user_id) REFERENCES users(id),
                    UNIQUE(user_id, fund_code)
                );

                CREATE TABLE analysis_snapshots (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id        INTEGER NOT NULL,
                    fund_code      TEXT    NOT NULL,
                    fund_name      TEXT    DEFAULT '',
                    fund_type      TEXT    DEFAULT '',
                    latest_nav     REAL,
                    latest_date    TEXT,
                    signal         TEXT,
                    signal_score   INTEGER DEFAULT 0,
                    rsi            REAL,
                    momentum       INTEGER,
                    sharpe         REAL,
                    volatility     REAL,
                    cur_drawdown   REAL,
                    max_drawdown   REAL,
                    returns_1m     REAL,
                    returns_3m     REAL,
                    returns_6m     REAL,
                    ai_signal      TEXT,
                    ai_score       INTEGER,
                    kelly_pct      REAL,
                    suggested_amt  REAL,
                    analysis_json  TEXT    NOT NULL,
                    generated_at   TEXT    DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );
            """)
            # 恢复旧用户数据（以手机号为 username，设置默认密码）
            from werkzeug.security import generate_password_hash
            for u in old_users:
                conn.execute(
                    "INSERT INTO users (id, username, password_hash, nickname, created_at) VALUES (?, ?, ?, ?, ?)",
                    (u["id"], u["phone"], generate_password_hash(u["phone"][-6:]), u["nickname"] or u["phone"][-4:], u["created_at"]),
                )
            for f in old_funds:
                conn.execute(
                    "INSERT INTO user_funds (user_id, fund_code, fund_name, fund_type, amount, profit) VALUES (?, ?, ?, ?, ?, ?)",
                    (f["user_id"], f["fund_code"], f["fund_name"], f["fund_type"], f["amount"], f["profit"]),
                )
            print(f"[DB] 迁移完成: {len(old_users)} 个用户已迁移（默认密码为手机号后6位）")
        else:
            # 新版 schema 或全新数据库
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT    UNIQUE NOT NULL,
                    password_hash TEXT    NOT NULL,
                    nickname      TEXT    DEFAULT '',
                    created_at    TEXT    DEFAULT (datetime('now', 'localtime')),
                    last_login    TEXT    DEFAULT (datetime('now', 'localtime'))
                );

                CREATE TABLE IF NOT EXISTS user_funds (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id     INTEGER NOT NULL,
                    fund_code   TEXT    NOT NULL,
                    fund_name   TEXT    DEFAULT '',
                    fund_type   TEXT    DEFAULT '',
                    amount      REAL    DEFAULT 0,
                    profit      REAL    DEFAULT 0,
                    created_at  TEXT    DEFAULT (datetime('now', 'localtime')),
                    updated_at  TEXT    DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (user_id) REFERENCES users(id),
                    UNIQUE(user_id, fund_code)
                );

                CREATE TABLE IF NOT EXISTS analysis_snapshots (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id        INTEGER NOT NULL,
                    fund_code      TEXT    NOT NULL,
                    fund_name      TEXT    DEFAULT '',
                    fund_type      TEXT    DEFAULT '',
                    latest_nav     REAL,
                    latest_date    TEXT,
                    signal         TEXT,
                    signal_score   INTEGER DEFAULT 0,
                    rsi            REAL,
                    momentum       INTEGER,
                    sharpe         REAL,
                    volatility     REAL,
                    cur_drawdown   REAL,
                    max_drawdown   REAL,
                    returns_1m     REAL,
                    returns_3m     REAL,
                    returns_6m     REAL,
                    ai_signal      TEXT,
                    ai_score       INTEGER,
                    kelly_pct      REAL,
                    suggested_amt  REAL,
                    analysis_json  TEXT    NOT NULL,
                    generated_at   TEXT    DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );
            """)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_user_funds_user ON user_funds(user_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_snapshots_user ON analysis_snapshots(user_id, generated_at)")


# ══════════════════════════════════════════════════════════════════
#  密码工具（基于 werkzeug，Flask 自带依赖）
# ══════════════════════════════════════════════════════════════════

from werkzeug.security import generate_password_hash, check_password_hash


def create_user(username: str, password: str) -> Tuple[bool, str]:
    """
    创建新用户。返回 (success, message)。
    - username: 3-20 位字母/数字/下划线/中文
    - password: 至少 6 位
    """
    username = username.strip()
    if not re.match(r"^[\w一-鿿]{3,20}$", username):
        return False, "账号需为 3-20 位字母、数字、下划线或中文"
    if len(password) < 6:
        return False, "密码至少需要 6 位"
    if len(password) > 64:
        return False, "密码不能超过 64 位"

    with get_db() as conn:
        existing = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if existing:
            return False, "该账号已被注册"

        conn.execute(
            "INSERT INTO users (username, password_hash, nickname) VALUES (?, ?, ?)",
            (username, generate_password_hash(password), username),
        )
    return True, "注册成功"


def verify_password(username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    验证用户名密码。成功返回用户信息字典，失败返回 None。
    """
    with get_db() as conn:
        user = conn.execute(
            "SELECT id, username, password_hash, nickname FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if not user:
            return None
        if not check_password_hash(user["password_hash"], password):
            return None
        # 更新最后登录时间
        conn.execute(
            "UPDATE users SET last_login = datetime('now', 'localtime') WHERE id = ?",
            (user["id"],),
        )
        return {"id": user["id"], "username": user["username"], "nickname": user["nickname"]}


def fetch_realtime(fund_code: str, session: Optional[requests.Session] = None) -> Dict[str, Any]:
    # 读取缓存（TTL 30秒）
    cached = _CACHE_REALTIME.get(fund_code)
    if cached and time.time() - cached[0] < _CACHE_RT_TTL:
        return cached[1]

    url = REALTIME_API.format(code=fund_code)
    own_session = session is None
    if own_session:
        session = create_session()
    try:
        assert session is not None
        resp = session.get(url, timeout=8)
        text = resp.text.strip()
        m = re.search(r'jsonpgz\((\{.*?\})\)', text)
        if not m:
            return {"error": "JSONP解析失败"}
        data = json.loads(m.group(1))
        gsz   = safe_float(data.get("gsz", ""))
        gszzl = safe_float(data.get("gszzl", ""))
        gztime = data.get("gztime", "")
        is_trading = False
        if gztime:
            try:
                gz_dt = datetime.strptime(gztime, "%Y-%m-%d %H:%M")
                now = datetime.now()
                if gz_dt.date() == now.date():
                    from datetime import time as dtime
                    t = gz_dt.time()
                    is_trading = dtime(9, 30) <= t <= dtime(15, 0)
            except Exception:
                pass
        result = {"gsz": gsz, "gszzl": gszzl, "gztime": gztime, "is_trading": is_trading}
        _CACHE_REALTIME[fund_code] = (time.time(), result)
        return result
    except Exception as exc:
        return {"error": str(exc)}
    finally:
        if own_session and session is not None:
            session.close()


def fetch_realtime_batch(codes: List[str], session: Optional[requests.Session] = None) -> Dict[str, Dict[str, Any]]:
    """并发获取多只基金实时估值；每个线程使用独立 session 以保证线程安全"""
    result: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(10, len(codes))) as pool:
        futures = {pool.submit(fetch_realtime, code, None): code for code in codes}
        for fut in as_completed(futures):
            code = futures[fut]
            try:
                result[code] = fut.result()
            except Exception as exc:
                result[code] = {"error": str(exc)}
    return result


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
                    "11": "债券型", "16": "债券型",
                    "15": "LOF", "16": "LOF", "17": "QDII", "18": "QDII",
                    "51": "ETF", "52": "ETF", "53": "ETF",
                    "56": "ETF", "58": "ETF",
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


def fetch_nav_history(fund_code: str, days: int = LOOKBACK_DAYS, session: Optional[requests.Session] = None) -> pd.DataFrame:
    """获取基金净值历史数据（带 TTL 缓存）"""
    cache_key = f"{fund_code}_{days}"
    cached = _CACHE_NAV.get(cache_key)
    if cached and time.time() - cached[0] < _CACHE_NAV_TTL:
        return cached[1].copy()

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
                "fundCode": fund_code, "pageIndex": page_index,
                "pageSize": PAGE_SIZE, "startDate": start_date, "endDate": end_date,
            }
            resp = session.get(API_URL, params=params, timeout=12)
            resp.raise_for_status()
            data = resp.json()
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
                    "date": trade_date, "nav": nav,
                    "acc_nav": None if is_nan(acc_nav) else acc_nav,
                    "daily_return": None if is_nan(jzzzl) else jzzzl / 100,
                })
            # API 每页固定返回约20条，翻到空页为止（最多20页防死循环）
            if len(items) == 0 or page_index >= 20:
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
        # 存入缓存
        _CACHE_NAV[cache_key] = (time.time(), df.copy())
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        if own_session and session is not None:
            session.close()


# ══════════════════════════════════════════════════════════════════
#  技术指标
# ══════════════════════════════════════════════════════════════════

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
    """计算 RSI 序列（保持索引对齐，用于图表）"""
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
        "dif_series": dif, "dea_series": dea, "hist_series": hist,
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
    """计算各周期收益率（按交易日数量回溯，最稳定可靠）"""
    # 去除 NaN，确保数据干净
    clean = nav.dropna().reset_index(drop=True)
    if len(clean) < 6:
        return {"1w": float("nan"), "1m": float("nan"), "3m": float("nan"), "6m": float("nan")}

    last = float(clean.iloc[-1])
    if last <= 0:
        return {"1w": float("nan"), "1m": float("nan"), "3m": float("nan"), "6m": float("nan")}

    def _ret(trading_days: int) -> float:
        """取 N 个交易日前的净值算收益率"""
        if len(clean) <= trading_days:
            return float("nan")
        base = float(clean.iloc[-(trading_days + 1)])
        if base <= 0 or is_nan(base):
            return float("nan")
        return round((last / base - 1) * 100, 2)

    return {
        "1w": _ret(5),      # 约5个交易日
        "1m": _ret(21),     # 约21个交易日
        "3m": _ret(63),     # 约63个交易日
        "6m": _ret(126),    # 约126个交易日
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


# ══════════════════════════════════════════════════════════════════
#  回踩均线检测
# ══════════════════════════════════════════════════════════════════

def _detect_single_ma_pullback(nav, ma_series, ma_name, dates, lookback=CONFIRM_LOOKBACK):
    events = []
    n = len(nav)
    if n < lookback + 2:
        return events
    window_nav = nav.iloc[-(lookback + 1):]
    window_ma = ma_series.iloc[-(lookback + 1):]
    window_dates = dates.iloc[-(lookback + 1):]
    for i in range(len(window_nav) - 1):
        price = float(window_nav.iloc[i])
        ma_v = float(window_ma.iloc[i])
        if pd.isna(ma_v) or ma_v == 0:
            continue
        dev = (price - ma_v) / ma_v
        if abs(dev) > PULLBACK_THRESHOLD:
            continue
        future_nav = window_nav.iloc[i + 1:]
        bounce = any(float(v) > price * (1 + BOUNCE_MIN) for v in future_nav)
        events.append(PullbackEvent(
            date=window_dates.iloc[i].to_pydatetime(),
            ma_name=ma_name, nav_at_touch=round(price, 4),
            ma_val=round(ma_v, 4), deviation_pct=round(dev * 100, 2),
            confirmed=bounce,
        ))
    return events


def calc_pullback_analysis(nav, dates, boll_mid):
    ma5 = calc_ma(nav, 5)
    ma20 = calc_ma(nav, 20)
    ma60 = calc_ma(nav, min(60, len(nav)))
    events = []
    events += _detect_single_ma_pullback(nav, ma5, "MA5", dates)
    events += _detect_single_ma_pullback(nav, ma20, "MA20", dates)
    events += _detect_single_ma_pullback(nav, ma60, "MA60", dates)
    events += _detect_single_ma_pullback(nav, boll_mid, "布林中轨", dates)

    last_nav = float(nav.iloc[-1])
    def dev(ma_s):
        v = float(ma_s.iloc[-1])
        return round((last_nav - v) / v * 100, 2) if (not pd.isna(v) and v != 0) else float("nan")

    current_deviation = {
        "MA5": dev(ma5), "MA20": dev(ma20),
        "MA60": dev(ma60), "布林中轨": dev(boll_mid),
    }
    near_ma = [k for k, v in current_deviation.items() if not is_nan(v) and abs(v) <= PULLBACK_THRESHOLD * 100]
    confirmed = [e for e in events if e.confirmed]
    score = 0.0
    weight = {"MA5": 1, "MA20": 2, "MA60": 3, "布林中轨": 2}
    for e in confirmed:
        score += weight.get(e.ma_name, 1)
    for ma_name in near_ma:
        score += 0.5
    pullback_score = min(10, round(score, 1))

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
        "events": events, "confirmed_events": confirmed,
        "current_deviation": current_deviation, "near_ma": near_ma,
        "pullback_score": pullback_score, "summary": summary,
    }


# ══════════════════════════════════════════════════════════════════
#  信号 & 预警
# ══════════════════════════════════════════════════════════════════

def is_equity_like(fund_type: str) -> bool:
    return any(key in fund_type for key in ["股票", "偏股", "行业指数", "QDII"])

def generate_signal(rsi, macd, boll, drawdown, momentum, pullback, fund_type):
    score = 0
    reasons = []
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

def generate_alerts(drawdown, vol, rsi, fund_type, pullback):
    alerts = []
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
    if pullback["confirmed_events"]:
        alerts.append(("info", f"✨ 回踩确认: {pullback['summary']}"))
    elif pullback["near_ma"]:
        alerts.append(("caution", f"⚡ 当前贴近 {'/'.join(pullback['near_ma'])}，关注入场机会"))
    return alerts or [("ok", "暂无风险预警")]


# ══════════════════════════════════════════════════════════════════
#  风险画像 & 趋势结构
# ══════════════════════════════════════════════════════════════════

def calc_risk_profile(vol: float, sharpe: float, cur_dd: float, max_dd: float) -> Dict[str, Any]:
    """生成风险画像：等级 + 各维度评级"""
    # 波动率评级
    if is_nan(vol) or vol < 12:
        vol_rating, vol_label = "低", "✅"
    elif vol < 20:
        vol_rating, vol_label = "中等", "⚠️"
    elif vol < 30:
        vol_rating, vol_label = "偏高", "🟠"
    else:
        vol_rating, vol_label = "极高", "🔴"

    # 夏普评级
    if is_nan(sharpe):
        sharpe_rating, sharpe_label = "—", "⚪"
    elif sharpe > 1.5:
        sharpe_rating, sharpe_label = "优秀", "✅"
    elif sharpe > 0.5:
        sharpe_rating, sharpe_label = "良好", "🟢"
    elif sharpe > 0:
        sharpe_rating, sharpe_label = "一般", "🟡"
    else:
        sharpe_rating, sharpe_label = "较差", "🔴"

    # 回撤评级
    if is_nan(cur_dd):
        dd_rating, dd_label = "—", "⚪"
    elif cur_dd > -5:
        dd_rating, dd_label = "轻微", "✅"
    elif cur_dd > -12:
        dd_rating, dd_label = "中等", "⚠️"
    elif cur_dd > -20:
        dd_rating, dd_label = "较深", "🟠"
    else:
        dd_rating, dd_label = "严重", "🔴"

    # 综合风险等级
    risk_score = 0
    if vol_rating in ("偏高", "极高"): risk_score += 2
    elif vol_rating == "中等": risk_score += 1
    if sharpe_rating in ("一般", "较差"): risk_score += 1
    elif sharpe_rating == "较差": risk_score += 2
    if dd_rating in ("较深", "严重"): risk_score += 1
    risk_level = "低风险" if risk_score <= 1 else "中等风险" if risk_score <= 3 else "高风险"

    return {
        "risk_level": risk_level,
        "vol_rating": vol_rating, "vol_label": vol_label,
        "sharpe_rating": sharpe_rating, "sharpe_label": sharpe_label,
        "dd_rating": dd_rating, "dd_label": dd_label,
        "vol": round(vol, 1) if not is_nan(vol) else None,
        "sharpe": round(sharpe, 2) if not is_nan(sharpe) else None,
        "cur_dd": round(cur_dd, 1) if not is_nan(cur_dd) else None,
        "max_dd": round(max_dd, 1) if not is_nan(max_dd) else None,
    }


def calc_trend_structure(nav: pd.Series, ma5_s: pd.Series, ma20_s: pd.Series, ma60_s: pd.Series,
                         macd_cross: str, rsi_val: float, momentum: int, boll_pos: str) -> Dict[str, Any]:
    """生成趋势结构分析"""
    n = len(nav)

    # 趋势强度 0-100
    strength = 50.0
    # 均线排列贡献 ±20
    if len(ma5_s) >= 3 and len(ma20_s) >= 3 and len(ma60_s) >= 3:
        last_ma5 = float(ma5_s.iloc[-1])
        last_ma20 = float(ma20_s.iloc[-1])
        last_ma60 = float(ma60_s.iloc[-1])
        if last_ma5 > last_ma20 > last_ma60:
            strength += 20
        elif last_ma5 < last_ma20 < last_ma60:
            strength -= 20
    # MACD 方向贡献 ±15
    if macd_cross == "金叉":
        strength += 15
    else:
        strength -= 10
    # RSI 位置贡献 ±15
    if not is_nan(rsi_val):
        if rsi_val > 60:
            strength += 10
        elif rsi_val < 40:
            strength -= 10
        if rsi_val > 50:
            strength += 5
        else:
            strength -= 5
    # 布林带位置贡献 ±10
    if "上轨" in boll_pos:
        strength -= 5
    elif "下轨" in boll_pos:
        strength += 5
    # 动量贡献
    if momentum > 60:
        strength += 5
    elif momentum < 40:
        strength -= 5
    strength = max(0, min(100, int(round(strength))))

    # 趋势阶段判定
    if strength >= 75:
        phase = "强势上涨"
        phase_emoji = "🚀"
    elif strength >= 55:
        phase = "温和上涨"
        phase_emoji = "📈"
    elif strength >= 45:
        phase = "横盘震荡"
        phase_emoji = "➡️"
    elif strength >= 25:
        phase = "温和下跌"
        phase_emoji = "📉"
    else:
        phase = "加速下跌"
        phase_emoji = "🔻"

    # 近期高低点（60日窗口）
    w = min(60, n)
    recent_high = round(float(nav.iloc[-w:].max()), 4)
    recent_low = round(float(nav.iloc[-w:].min()), 4)
    last_nav = float(nav.iloc[-1])

    # 关键价位
    key_levels = {}
    for name, series in [("MA20", ma20_s), ("MA60", ma60_s)]:
        v = float(series.iloc[-1])
        if not is_nan(v) and v > 0:
            dist = round((last_nav / v - 1) * 100, 2)
            key_levels[name] = {"value": round(v, 4), "distance_pct": dist,
                                "type": "支撑" if dist > 0 else "压力"}

    # 布林上下轨
    boll_upper_v = float(ma20_s.iloc[-1] + 2 * nav.iloc[-w:].std()) if len(nav) >= 20 else float("nan")
    boll_lower_v = float(ma20_s.iloc[-1] - 2 * nav.iloc[-w:].std()) if len(nav) >= 20 else float("nan")
    if not is_nan(boll_upper_v):
        key_levels["布林上轨"] = {"value": round(boll_upper_v, 4),
                                  "distance_pct": round((last_nav / boll_upper_v - 1) * 100, 2), "type": "压力"}
    if not is_nan(boll_lower_v):
        key_levels["布林下轨"] = {"value": round(boll_lower_v, 4),
                                  "distance_pct": round((last_nav / boll_lower_v - 1) * 100, 2), "type": "支撑"}

    # 多空信号计数
    bull = 0
    bear = 0
    if macd_cross == "金叉": bull += 1
    else: bear += 1
    if not is_nan(rsi_val):
        if rsi_val < 40: bull += 1
        elif rsi_val > 60: bear += 1
    if momentum >= 60: bull += 1
    elif momentum <= 40: bear += 1
    if "下轨" in boll_pos: bull += 1
    elif "上轨" in boll_pos: bear += 1

    return {
        "phase": phase, "phase_emoji": phase_emoji, "strength": strength,
        "recent_high": recent_high, "recent_low": recent_low,
        "high_dist_pct": round((last_nav / recent_high - 1) * 100, 2),
        "low_dist_pct": round((last_nav / recent_low - 1) * 100, 2),
        "key_levels": key_levels,
        "bull_signals": bull, "bear_signals": bear,
    }


# ══════════════════════════════════════════════════════════════════
#  主分析入口
# ══════════════════════════════════════════════════════════════════

def analyze_fund(fund, session=None, realtime=None):
    code, name, fund_type = fund["code"], fund["name"], fund["type"]
    df = fetch_nav_history(code, session=session)
    if df.empty or len(df) < 20:
        return {"code": code, "name": name, "type": fund_type, "error": "数据不足（少于20条）"}
    nav = df["nav"]
    daily_ret = nav.pct_change().dropna()
    rsi = calc_rsi(nav)
    macd = calc_macd(nav)
    boll = calc_bollinger(nav)
    drawdown = calc_drawdown(nav)
    returns = calc_returns(nav, df["date"])
    vol = calc_volatility(daily_ret)
    sharpe = calc_sharpe(daily_ret)
    momentum = calc_momentum_score(nav)
    pullback = calc_pullback_analysis(nav, df["date"], boll["mid_series"])
    signal = generate_signal(rsi, macd, boll, drawdown, momentum, pullback, fund_type)
    alerts = generate_alerts(drawdown, vol, rsi, fund_type, pullback)
    ma5_val = round(float(calc_ma(nav, 5).iloc[-1]), 4)
    ma20_val = round(float(calc_ma(nav, 20).iloc[-1]), 4)
    ma60_val = round(float(calc_ma(nav, min(60, len(nav))).iloc[-1]), 4)
    trend = "多头排列↑" if ma5_val > ma20_val > ma60_val else "空头排列↓" if ma5_val < ma20_val < ma60_val else "均线交叉"

    # 预计算 MA 序列（复用以避免 _build_chart_data 重复计算）
    ma5_series = calc_ma(nav, 5)
    ma20_series = calc_ma(nav, 20)
    ma60_series = calc_ma(nav, min(60, len(nav)))

    # 生成图表数据
    chart_data = _build_chart_data(df, nav, macd, boll, ma5_series, ma20_series, ma60_series)

    # 风险画像 + 趋势结构
    risk_profile = calc_risk_profile(vol, sharpe, drawdown["current_drawdown"], drawdown["max_drawdown"])
    trend_structure = calc_trend_structure(nav, ma5_series, ma20_series, ma60_series,
                                           macd["cross"], rsi, momentum, boll["position"])

    return {
        "code": code, "name": name, "type": fund_type,
        "latest_nav": round(float(nav.iloc[-1]), 4),
        "latest_date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
        "returns": returns,
        "ma": {"ma5": ma5_val, "ma20": ma20_val, "ma60": ma60_val, "trend": trend},
        "rsi": rsi, "macd": {
            "cross": macd["cross"], "dif": macd["dif"],
            "dea": macd["dea"], "hist": macd["hist"],
        },
        "bollinger": {
            "position": boll["position"], "band_width": boll["band_width"],
            "upper": boll["upper"], "mid": boll["mid"], "lower": boll["lower"],
        },
        "drawdown": {"max_drawdown": drawdown["max_drawdown"], "current_drawdown": drawdown["current_drawdown"]}, "volatility": vol, "sharpe": sharpe,
        "momentum": momentum, "signal": signal, "alerts": [{"level": lv, "msg": msg} for lv, msg in alerts],
        "risk_profile": risk_profile,
        "trend_structure": trend_structure,
        "pullback": {
            "events": [
                {"date": e.date.strftime("%Y-%m-%d"), "ma_name": e.ma_name,
                 "nav_at_touch": e.nav_at_touch, "ma_val": e.ma_val,
                 "deviation_pct": e.deviation_pct, "confirmed": e.confirmed}
                for e in pullback["events"]
            ],
            "confirmed_events": [
                {"date": e.date.strftime("%Y-%m-%d"), "ma_name": e.ma_name,
                 "nav_at_touch": e.nav_at_touch, "ma_val": e.ma_val,
                 "deviation_pct": e.deviation_pct, "confirmed": e.confirmed}
                for e in pullback["confirmed_events"]
            ],
            "current_deviation": pullback["current_deviation"],
            "near_ma": pullback["near_ma"],
            "pullback_score": pullback["pullback_score"],
            "summary": pullback["summary"],
        },
        "realtime": realtime or {},
        "chart_data": chart_data,
        "_df": df,  # 保留原始 DataFrame 供 ATR 等高级计算使用
    }


def _build_chart_data(df, nav, macd, boll, ma5_series, ma20_series, ma60_series) -> Dict[str, Any]:
    """构建前端图表需要的序列数据（接收预计算的 MA 序列以避免重复计算）"""
    dates = df["date"].dt.strftime("%Y-%m-%d").tolist()

    ma5  = ma5_series.round(4).tolist()
    ma20 = ma20_series.round(4).tolist()
    ma60 = ma60_series.round(4).tolist()

    boll_upper = boll["upper_series"].round(4).tolist() if len(boll["upper_series"]) == len(nav) else []
    boll_mid   = boll["mid_series"].round(4).tolist() if len(boll["mid_series"]) == len(nav) else []
    boll_lower = boll["lower_series"].round(4).tolist() if len(boll["lower_series"]) == len(nav) else []

    dif_series  = macd["dif_series"].round(6).tolist()
    dea_series  = macd["dea_series"].round(6).tolist()
    hist_series = macd["hist_series"].round(6).tolist()

    rsi_s = _rsi_series(nav).round(1).tolist()

    # 回撤序列
    cm = nav.cummax()
    dd_series = ((nav - cm) / cm * 100).round(2).tolist()

    # 只取最近180个数据点，减少传输量
    limit = 180
    sl = slice(-limit, None)

    return {
        "dates": dates[sl],
        "nav": nav.round(4).tolist()[sl],
        "ma5": ma5[sl], "ma20": ma20[sl], "ma60": ma60[sl],
        "boll_upper": boll_upper[sl] if boll_upper else [],
        "boll_mid": boll_mid[sl] if boll_mid else [],
        "boll_lower": boll_lower[sl] if boll_lower else [],
        "dif": dif_series[sl], "dea": dea_series[sl], "hist": hist_series[sl],
        "rsi": rsi_s[sl],
        "drawdown": dd_series[sl],
    }


# ══════════════════════════════════════════════════════════════════
#  风险管理
# ══════════════════════════════════════════════════════════════════

def _calc_atr(df, periods=14):
    if df is None or len(df) < periods + 1:
        return float("nan")
    highs = df["nav"].rolling(2).max()
    lows = df["nav"].rolling(2).min()
    prev_close = df["nav"].shift(1)
    tr = pd.concat([highs - lows, (highs - prev_close).abs(), (lows - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.rolling(periods).mean().iloc[-1]
    return round(float(atr), 6) if not math.isnan(atr) else float("nan")

def _calc_var_95(vol_annual_pct, amount):
    if math.isnan(vol_annual_pct) or vol_annual_pct <= 0 or amount <= 0:
        return 0.0
    daily_vol = vol_annual_pct / 100 / math.sqrt(252)
    return round(amount * daily_vol * 1.645, 2)

def _kelly_fraction(win_rate, win_loss_ratio):
    if win_loss_ratio <= 0 or not (0 < win_rate < 1):
        return 0.0
    b, p, q = win_loss_ratio, win_rate, 1 - win_rate
    f = (b * p - q) / b
    return max(0.0, min(f, 1.0))

def _estimate_win_rate(signal_score, momentum, rsi, sharpe, cur_drawdown):
    """基于多维指标估算胜率，返回 (win_rate, reason_text)"""
    base = 0.50
    reasons = []
    if signal_score > 0:
        base += signal_score * 0.03
        reasons.append(f"信号评分+{signal_score}")
    elif signal_score < 0:
        base += signal_score * 0.03
        reasons.append(f"信号评分{signal_score}")
    if momentum > 65:
        base += 0.06
        reasons.append(f"动量强势({momentum})")
    elif momentum < 35:
        base -= 0.06
        reasons.append(f"动量弱势({momentum})")
    if not math.isnan(rsi):
        if rsi < 30:
            base += 0.07
            reasons.append(f"RSI超卖({rsi:.0f})")
        elif rsi > 75:
            base -= 0.07
            reasons.append(f"RSI超买({rsi:.0f})")
    if not math.isnan(sharpe):
        if sharpe > 1.5:
            base += 0.05
            reasons.append(f"夏普优秀({sharpe:.1f})")
        elif sharpe < 0:
            base -= 0.05
            reasons.append(f"夏普为负({sharpe:.1f})")
    if cur_drawdown < -15:
        base += 0.03
        reasons.append(f"深度回撤区({cur_drawdown:.1f}%)，均值回归概率提升")
    win_rate = max(0.28, min(0.78, base))
    return round(win_rate, 3), "；".join(reasons) if reasons else "基础胜率估算"


def calc_position_advice(result, cfg):
    code = result["code"]
    name = result["name"]
    signal_info = result["signal"]
    signal = signal_info["signal"]
    score = signal_info["score"]
    nav = result["latest_nav"]
    drawdown_cur = result["drawdown"]["current_drawdown"]
    drawdown_max = result["drawdown"]["max_drawdown"]
    momentum = result["momentum"]
    rsi = result.get("rsi", float("nan"))
    sharpe = result.get("sharpe", float("nan"))
    vol = result.get("volatility", float("nan"))

    fuse_reason = ""
    fuse = False
    dd_pct = drawdown_cur / 100
    if dd_pct < cfg.max_drawdown_threshold:
        fuse = True
        fuse_reason = f"当前回撤 {drawdown_cur}% 已触及熔断线"
    if not math.isnan(rsi) and rsi > 82 and momentum > 78:
        fuse = True
        fuse_reason = f"RSI={rsi:.0f} 且动量={momentum} 双重极端超买"
    if fuse:
        return PositionAdvice(
            fund_code=code, fund_name=name, signal="卖出",
            kelly_fraction=0.0, suggested_amount=0.0, suggested_shares=0.0,
            per_tranche_amount=0.0, tranches=0,
            stop_losses=[], take_profits=[],
            max_loss_amount=0.0, risk_reward_ratio=0.0, var_95=0.0,
            expected_annual_return=0.0, fuse_triggered=True, fuse_reason=fuse_reason,
            advice_text=f"⚠️ 熔断触发：{fuse_reason}",
            execution_plan="立即执行全额止损出场",
            win_rate=0.0, win_rate_reason="熔断已触发，跳过胜率评估",
        )

    win_rate, win_rate_reason = _estimate_win_rate(score, momentum, rsi, sharpe, drawdown_cur)
    if not math.isnan(sharpe) and sharpe > 0:
        rr = max(1.0, min(sharpe * 0.85, 3.5))
    else:
        ret_3m = result["returns"].get("3m") or 0
        rr = max(1.0, min(abs(ret_3m) / max(abs(drawdown_max), 1) * 2, 3.0))

    kelly_full = _kelly_fraction(win_rate, rr)
    kelly = kelly_full * 0.5 if cfg.use_half_kelly else kelly_full
    signal_cap = {"买入": 1.0, "分批买入": 0.70, "持有": 0.35, "观察": 0.10, "减持": 0.0, "卖出": 0.0}
    kelly *= signal_cap.get(signal, 0.5)
    kelly = min(kelly, cfg.max_single_position_pct, cfg.kelly_fraction_cap)

    amount = round(cfg.total_capital * kelly, 2)
    shares = round(amount / nav, 2) if nav > 0 else 0.0
    tranches = cfg.staged_buy_splits if signal == "分批买入" else 1
    per_tranche = round(amount / tranches, 2)

    # 优先使用 ATR 计算动态止损，回退到波动率方法
    df = result.get("_df")
    atr = _calc_atr(df, cfg.atr_periods) if df is not None else float("nan")
    daily_vol_pct = (vol / 100 / math.sqrt(252)) if not math.isnan(vol) else 0.012
    if not math.isnan(atr) and atr > 0 and nav > 0:
        stop_pct_primary = (atr * cfg.atr_multiplier) / nav
        stop_basis = f"ATR({cfg.atr_periods})×{cfg.atr_multiplier}"
    else:
        stop_pct_primary = max(0.04, daily_vol_pct * 12)
        stop_basis = "12日波动率"
    stop_pct_primary = max(0.03, min(stop_pct_primary, 0.15))

    stop_losses = [
        StopLossLevel("技术止损（主）", round(nav * (1 - stop_pct_primary), 4),
                      round(-stop_pct_primary * 100, 2), round(amount * stop_pct_primary, 2),
                      f"跌破 {stop_basis} 止损位"),
        StopLossLevel("心理止损（次）", round(nav * (1 - stop_pct_primary * 1.5), 4),
                      round(-stop_pct_primary * 1.5 * 100, 2), round(amount * stop_pct_primary * 1.5, 2),
                      "反弹无力则全清"),
        StopLossLevel("熔断保本线", round(nav * (1 + cfg.max_drawdown_threshold), 4),
                      round(cfg.max_drawdown_threshold * 100, 2), round(amount * abs(cfg.max_drawdown_threshold), 2),
                      "触及组合最大回撤熔断线"),
    ]

    tp_actions = ["减仓 1/3", "减仓 1/2", "全部止盈"]
    take_profits = []
    for i, r_mult in enumerate(cfg.take_profit_levels):
        tp_pct = stop_pct_primary * rr * r_mult
        take_profits.append(TakeProfitLevel(
            f"第{i+1}档止盈（{r_mult}R）", round(nav * (1 + tp_pct), 4),
            round(tp_pct * 100, 2), round(amount * tp_pct, 2),
            tp_actions[i] if i < len(tp_actions) else "视情况处理",
        ))

    max_loss = round(amount * stop_pct_primary, 2)
    var_95 = _calc_var_95(vol, amount)
    exp_annual_ret = round(sharpe * vol + cfg.risk_free_rate * 100, 2) if (not math.isnan(sharpe) and not math.isnan(vol) and vol > 0) else float("nan")

    if signal in ("买入", "分批买入") and amount > 0:
        advice_text = f"建议投入 ¥{amount:,.0f}（Kelly={kelly*100:.1f}%），止损 {stop_losses[0].nav}"
    elif signal == "持有":
        advice_text = f"维持持仓，止损移至 {stop_losses[0].nav}"
    else:
        advice_text = "信号偏空，建议减持控制风险"

    return PositionAdvice(
        fund_code=code, fund_name=name, signal=signal,
        kelly_fraction=round(kelly, 4), suggested_amount=amount,
        suggested_shares=shares, per_tranche_amount=per_tranche,
        tranches=tranches, stop_losses=stop_losses, take_profits=take_profits,
        max_loss_amount=max_loss, risk_reward_ratio=round(rr, 2),
        var_95=var_95, expected_annual_return=exp_annual_ret,
        fuse_triggered=False, fuse_reason="", advice_text=advice_text,
        execution_plan=advice_text,
        win_rate=round(win_rate, 4), win_rate_reason=win_rate_reason,
    )


# ══════════════════════════════════════════════════════════════════
#  Flask App & 认证
# ══════════════════════════════════════════════════════════════════

app = Flask(__name__, static_folder="static", static_url_path="/static")

# 持久化密钥：优先读环境变量 → 读文件 → 生成新密钥并写入文件（确保重启后 token 仍有效）
def _load_or_create_secret_key() -> str:
    env_key = os.environ.get("FLASK_SECRET_KEY", "")
    if env_key:
        return env_key
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".secret_key")
    if os.path.exists(key_file):
        with open(key_file, "r") as f:
            return f.read().strip()
    new_key = secrets.token_hex(32)
    with open(key_file, "w") as f:
        f.write(new_key)
    return new_key

app.config["SECRET_KEY"] = _load_or_create_secret_key()
serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"])

# 密码重置主控密钥（不设则无法重置）
PASSWORD_RESET_KEY = os.environ.get("PASSWORD_RESET_KEY", "")

# 初始化数据库
init_db()


def require_auth(f):
    """登录鉴权装饰器：从 Authorization Bearer 头解析用户令牌"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = (request.headers.get("Authorization", "")).replace("Bearer ", "", 1).strip()
        if not token:
            return jsonify({"error": "请先登录", "code": "AUTH_REQUIRED"}), 401
        try:
            user = serializer.loads(token, max_age=TOKEN_MAX_AGE)
            request.current_user = user  # {"id": ..., "phone": ...}
        except SignatureExpired:
            return jsonify({"error": "登录已过期，请重新登录", "code": "TOKEN_EXPIRED"}), 401
        except BadSignature:
            return jsonify({"error": "无效的登录凭证", "code": "INVALID_TOKEN"}), 401
        return f(*args, **kwargs)
    return decorated


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


# ══════════════════════════════════════════════════════════════════
#  认证相关 API（账号密码登录）
# ══════════════════════════════════════════════════════════════════

@app.route("/api/auth/register", methods=["POST"])
def api_register():
    """注册新用户"""
    data = request.get_json(force=True, silent=True) or {}
    username = (data.get("username") or "").strip()
    password = (data.get("password") or "")

    if not username or not password:
        return jsonify({"error": "账号和密码不能为空", "success": False}), 400

    success, message = create_user(username, password)
    if not success:
        return jsonify({"error": message, "success": False}), 400

    return jsonify({"success": True, "message": message})


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    """账号密码登录，返回 JWT 令牌"""
    data = request.get_json(force=True, silent=True) or {}
    username = (data.get("username") or "").strip()
    password = (data.get("password") or "")

    if not username or not password:
        return jsonify({"error": "账号和密码不能为空", "success": False}), 400

    user = verify_password(username, password)
    if not user:
        return jsonify({"error": "账号或密码错误", "success": False}), 401

    token = serializer.dumps({"id": user["id"], "username": user["username"]})
    return jsonify({
        "success": True,
        "token": token,
        "user": {"id": user["id"], "username": user["username"], "nickname": user["nickname"]},
        "message": "登录成功",
    })


@app.route("/api/auth/reset-password", methods=["POST"])
def api_reset_password():
    """
    重置密码：需要提供主控密钥（PASSWORD_RESET_KEY 环境变量）。
    如果未设置该环境变量，则不支持重置。
    """
    if not PASSWORD_RESET_KEY:
        return jsonify({"error": "服务端未配置重置密钥，无法重置密码", "success": False}), 403

    data = request.get_json(force=True, silent=True) or {}
    username = (data.get("username") or "").strip()
    reset_key = (data.get("reset_key") or "").strip()
    new_password = (data.get("new_password") or "")

    if not username or not reset_key or not new_password:
        return jsonify({"error": "账号、重置密钥和新密码不能为空", "success": False}), 400

    if reset_key != PASSWORD_RESET_KEY:
        return jsonify({"error": "重置密钥错误", "success": False}), 403

    if len(new_password) < 6:
        return jsonify({"error": "新密码至少需要 6 位", "success": False}), 400

    from werkzeug.security import generate_password_hash
    with get_db() as conn:
        user = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if not user:
            return jsonify({"error": "账号不存在", "success": False}), 404
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), user["id"]),
        )

    return jsonify({"success": True, "message": "密码重置成功，请使用新密码登录"})


@app.route("/api/auth/me", methods=["GET"])
@require_auth
def api_me():
    """获取当前登录用户信息"""
    user = request.current_user
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, username, nickname, created_at, last_login FROM users WHERE id = ?",
            (user["id"],),
        ).fetchone()
        if not row:
            return jsonify({"error": "用户不存在"}), 404
        return jsonify({
            "success": True,
            "user": {
                "id": row["id"],
                "username": row["username"],
                "nickname": row["nickname"],
                "created_at": row["created_at"],
                "last_login": row["last_login"],
            },
        })


# ══════════════════════════════════════════════════════════════════
#  用户持仓 CRUD API
# ══════════════════════════════════════════════════════════════════

@app.route("/api/user/funds", methods=["GET"])
@require_auth
def api_get_funds():
    """获取用户保存的监控池"""
    user_id = request.current_user["id"]
    with get_db() as conn:
        rows = conn.execute(
            "SELECT fund_code, fund_name, fund_type, amount, profit, updated_at "
            "FROM user_funds WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    return jsonify({
        "success": True,
        "funds": [
            {
                "code": r["fund_code"], "name": r["fund_name"],
                "type": r["fund_type"], "amount": r["amount"],
                "profit": r["profit"], "updated_at": r["updated_at"],
            }
            for r in rows
        ],
    })


@app.route("/api/user/funds", methods=["POST"])
@require_auth
def api_save_funds():
    """批量保存用户监控池（全量替换）"""
    user_id = request.current_user["id"]
    data = request.get_json(force=True, silent=True) or {}
    funds = data.get("funds") or []

    if not isinstance(funds, list):
        return jsonify({"error": "funds 应为数组", "success": False}), 400

    with get_db() as conn:
        # 删除旧数据
        conn.execute("DELETE FROM user_funds WHERE user_id = ?", (user_id,))
        # 插入新数据
        for f in funds:
            conn.execute(
                """INSERT OR REPLACE INTO user_funds (user_id, fund_code, fund_name, fund_type, amount, profit, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, datetime('now', 'localtime'))""",
                (
                    user_id,
                    f.get("code", "").strip(),
                    f.get("name", ""),
                    f.get("type", ""),
                    float(f.get("amount", 0) or 0),
                    float(f.get("profit", 0) or 0),
                ),
            )

    return jsonify({"success": True, "message": f"已保存 {len(funds)} 只基金"})


@app.route("/api/user/funds/<code>", methods=["DELETE"])
@require_auth
def api_delete_fund(code):
    """删除单只基金"""
    user_id = request.current_user["id"]
    with get_db() as conn:
        conn.execute(
            "DELETE FROM user_funds WHERE user_id = ? AND fund_code = ?",
            (user_id, code),
        )
    return jsonify({"success": True, "message": f"已移除 {code}"})


# ══════════════════════════════════════════════════════════════════
#  分析快照 API（持久化历史记录）
# ══════════════════════════════════════════════════════════════════

@app.route("/api/analysis/history", methods=["GET"])
@require_auth
def api_analysis_history():
    """获取用户的历史分析快照列表（轻量摘要）"""
    user_id = request.current_user["id"]
    limit = request.args.get("limit", 20, type=int)

    with get_db() as conn:
        rows = conn.execute(
            """SELECT id, fund_code, fund_name, fund_type, latest_nav, latest_date,
                      signal, signal_score, rsi, momentum, returns_1m, returns_3m,
                      cur_drawdown, ai_signal, ai_score, generated_at
               FROM analysis_snapshots
               WHERE user_id = ?
               ORDER BY generated_at DESC LIMIT ?""",
            (user_id, limit),
        ).fetchall()

    return jsonify({
        "success": True,
        "snapshots": [dict(r) for r in rows],
    })


@app.route("/api/analysis/history/<int:snap_id>", methods=["GET"])
@require_auth
def api_analysis_detail(snap_id):
    """获取单条分析快照的完整 JSON"""
    user_id = request.current_user["id"]
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM analysis_snapshots WHERE id = ? AND user_id = ?",
            (snap_id, user_id),
        ).fetchone()
        if not row:
            return jsonify({"error": "记录不存在", "success": False}), 404
        data = dict(row)
        data["analysis_json"] = json.loads(data["analysis_json"])
        return jsonify({"success": True, "snapshot": data})


@app.route("/api/analysis/history/<int:snap_id>", methods=["DELETE"])
@require_auth
def api_delete_snapshot(snap_id):
    """删除单条历史记录"""
    user_id = request.current_user["id"]
    with get_db() as conn:
        conn.execute(
            "DELETE FROM analysis_snapshots WHERE id = ? AND user_id = ?",
            (snap_id, user_id),
        )
    return jsonify({"success": True, "message": f"已删除记录 #{snap_id}"})


def _save_analysis_snapshots(user_id: int, results: List[Dict]) -> None:
    """将分析结果写入 analysis_snapshots 表（内部函数）"""
    with get_db() as conn:
        for r in results:
            if "error" in r:
                continue
            signal_info = r.get("signal", {})
            returns = r.get("returns", {})
            pos = r.get("position", {})
            ai = r.get("ai_decision", {})

            conn.execute(
                """INSERT INTO analysis_snapshots
                   (user_id, fund_code, fund_name, fund_type, latest_nav, latest_date,
                    signal, signal_score, rsi, momentum, sharpe, volatility,
                    cur_drawdown, max_drawdown, returns_1m, returns_3m, returns_6m,
                    ai_signal, ai_score, kelly_pct, suggested_amt, analysis_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id,
                    r.get("code", ""),
                    r.get("name", ""),
                    r.get("type", ""),
                    r.get("latest_nav"),
                    r.get("latest_date"),
                    signal_info.get("signal"),
                    signal_info.get("score"),
                    r.get("rsi"),
                    r.get("momentum"),
                    r.get("sharpe"),
                    r.get("volatility"),
                    (r.get("drawdown") or {}).get("current_drawdown"),
                    (r.get("drawdown") or {}).get("max_drawdown"),
                    returns.get("1m"),
                    returns.get("3m"),
                    returns.get("6m"),
                    ai.get("ai_signal") if isinstance(ai, dict) else None,
                    ai.get("ai_score") if isinstance(ai, dict) else None,
                    (pos.get("kelly_fraction") or 0) * 100 if isinstance(pos, dict) else None,
                    pos.get("suggested_amount") if isinstance(pos, dict) else None,
                    json.dumps(_safe_json(r), ensure_ascii=False),
                ),
            )


@app.route("/api/analyze", methods=["POST"])
@require_auth
def api_analyze():
    """核心分析接口：接收基金列表，返回量化分析结果（并发处理 + 缓存）"""
    data = request.get_json(force=True, silent=True) or {}
    funds = data.get("funds", [])
    api_key = data.get("api_key", "")
    model = data.get("model", "qwen-plus")
    base_url = data.get("base_url", "")
    total_capital = float(data.get("total_capital", 100000))

    if not funds:
        return jsonify({"error": "请至少添加一只基金", "success": False}), 400

    # 优先使用环境变量中的 API Key
    if not api_key or api_key.startswith("sk-your"):
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    # 自动检测 base_url：前端传入 > 自动检测 > 默认值
    if not base_url:
        base_url = _detect_base_url(api_key, model)

    results: List[Dict[str, Any]] = []
    cfg = AgentConfig(
        api_key=api_key, base_url=base_url, model=model,
        total_capital=total_capital,
        use_half_kelly=True,
    )

    def _analyze_single(item: Dict[str, Any]) -> Dict[str, Any]:
        """分析单只基金（在线程池中并发执行）"""
        code = item.get("code", "").strip()
        amount = float(item.get("amount", 0))
        profit = float(item.get("profit", 0))

        if not code or not code.isdigit() or len(code) != 6:
            return {"code": code, "name": "—", "type": "—", "error": "基金代码格式错误"}

        try:
            # 每个线程使用独立 session（线程安全）
            local_session = create_session()
            try:
                fund_info = fetch_fund_info(code, local_session)
                rt_data = fetch_realtime(code, local_session)  # 复用线程 session
                result = analyze_fund(fund_info, session=local_session, realtime=rt_data)

                if "error" not in result:
                    # AI 决策
                    if api_key and not api_key.startswith("sk-your"):
                        try:
                            ai_decision = get_ai_decision(result, cfg)
                            result["ai_decision"] = ai_decision
                        except Exception as e:
                            result["ai_decision"] = {"error": str(e)}
                    else:
                        result["ai_decision"] = {"error": "未配置API Key"}

                    # 仓位建议（始终基于总资金计算，amount 仅用于前端展示）
                    pos = calc_position_advice(result, cfg)
                    result["position"] = _safe_json(asdict(pos))
                    result["user_amount"] = amount
                    result["user_profit"] = profit

                return _safe_json(result)
            finally:
                local_session.close()
        except Exception as e:
            return {"code": code, "name": "—", "type": "—", "error": str(e)}

    # 并发分析（max_workers=5，避免对 API 源站压力过大）
    with ThreadPoolExecutor(max_workers=min(5, len(funds))) as pool:
        futures = [pool.submit(_analyze_single, item) for item in funds]
        for fut in futures:
            try:
                results.append(fut.result())
            except Exception as e:
                results.append({"code": "—", "name": "—", "type": "—", "error": str(e)})

    # 组合分析
    portfolio: Dict[str, Any] = {}
    if len(results) > 1:
        portfolio = _calc_portfolio_summary_simple(results, total_capital)
        # 添加相关性分析
        corr_data = calc_portfolio_correlation(results)
        if corr_data:
            portfolio.update(corr_data)

    # 保存分析快照到数据库
    try:
        _save_analysis_snapshots(request.current_user["id"], results)
    except Exception as e:
        print(f"[!] 保存分析快照失败: {e}")

    return jsonify({
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
        "portfolio": _safe_json(portfolio),
    })


@app.route("/api/fund_info/<code>")
def api_fund_info(code):
    """获取基金基本信息"""
    session = create_session()
    info = fetch_fund_info(code, session)
    session.close()
    return jsonify(_safe_json(info))


@app.route("/api/export/csv", methods=["POST"])
@require_auth
def api_export_csv():
    """导出分析结果为 CSV 文件（UTF-8 BOM，Excel 兼容）"""
    data = request.get_json(force=True, silent=True) or {}
    funds = data.get("funds", [])
    api_key = data.get("api_key", "")
    model = data.get("model", "qwen-plus")
    total_capital = float(data.get("total_capital", 100000))

    if not api_key or api_key.startswith("sk-your"):
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    if not funds:
        return jsonify({"error": "请至少添加一只基金"}), 400

    session = create_session()
    rows = []
    for item in funds:
        code = item.get("code", "").strip()
        try:
            fund_info = fetch_fund_info(code, session)
            rt_map = fetch_realtime_batch([code])
            result = analyze_fund(fund_info, session=session, realtime=rt_map.get(code, {}))

            if "error" in result:
                continue

            rows.append({
                "代码": code,
                "名称": result.get("name", ""),
                "类型": result.get("type", ""),
                "最新净值": result.get("latest_nav", ""),
                "日期": result.get("latest_date", ""),
                "近1周": fmt_csv_ret(result.get("returns", {}).get("1w")),
                "近1月": fmt_csv_ret(result.get("returns", {}).get("1m")),
                "近3月": fmt_csv_ret(result.get("returns", {}).get("3m")),
                "近6月": fmt_csv_ret(result.get("returns", {}).get("6m")),
                "RSI": result.get("rsi", ""),
                "MACD": result.get("macd", {}).get("cross", ""),
                "布林带": result.get("bollinger", {}).get("position", ""),
                "最大回撤%": result.get("drawdown", {}).get("max_drawdown", ""),
                "当前回撤%": result.get("drawdown", {}).get("current_drawdown", ""),
                "年化波动率%": result.get("volatility", ""),
                "夏普比率": result.get("sharpe", ""),
                "动量评分": result.get("momentum", ""),
                "回踩评分": result.get("pullback", {}).get("pullback_score", ""),
                "信号": result.get("signal", {}).get("signal", ""),
                "信号评分": result.get("signal", {}).get("score", ""),
                "信号理由": result.get("signal", {}).get("reasons", ""),
                "MA5": result.get("ma", {}).get("ma5", ""),
                "MA20": result.get("ma", {}).get("ma20", ""),
                "MA60": result.get("ma", {}).get("ma60", ""),
                "均线趋势": result.get("ma", {}).get("trend", ""),
            })
        except Exception:
            continue
    session.close()

    if not rows:
        return jsonify({"error": "无有效分析结果可导出"}), 400

    # 生成 CSV
    import io
    output = io.StringIO()
    fieldnames = [
        "代码", "名称", "类型", "最新净值", "日期",
        "近1周", "近1月", "近3月", "近6月",
        "RSI", "MACD", "布林带", "最大回撤%", "当前回撤%",
        "年化波动率%", "夏普比率", "动量评分", "回踩评分",
        "信号", "信号评分", "信号理由", "MA5", "MA20", "MA60", "均线趋势",
    ]
    writer = __import__("csv").DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

    # UTF-8 BOM 确保 Excel 正确识别中文
    bom = "﻿"
    csv_content = bom + output.getvalue()
    output.close()

    return Response(
        csv_content,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=fund_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "Content-Type": "text/csv; charset=utf-8",
        },
    )


def fmt_csv_ret(v: Any) -> str:
    """CSV 收益率格式化"""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:+.2f}%"


# ══════════════════════════════════════════════════════════════════
#  MD 报告导出
# ══════════════════════════════════════════════════════════════════

MD_AI_ANALYSIS_PROMPT = """你是一位资深基金分析师，请基于以下量化数据生成专业的基金分析报告章节。
只输出纯 JSON，不加 markdown 代码块。

数据：
基金名称：{name}（{code}） 类型：{fund_type}
最新净值：{nav}（{date}）
今日估值涨幅：{gszzl}
均线排列：{trend}  MA5={ma5}  MA20={ma20}  MA60={ma60}
MA20偏离：{ma20_dev}%
RSI(14)：{rsi}  动量评分：{momentum}/100
MACD：{macd_cross}  DIF={macd_dif}  DEA={macd_dea}
布林带：{boll_pos}  带宽：{boll_bw}%
年化波动率：{vol}%  夏普比率：{sharpe}
当前回撤：{cur_dd}%  最大回撤：{max_dd}%
1周：{r1w}%  1月：{r1m}%  3月：{r3m}%  6月：{r6m}%
回踩信号：{pullback_summary}（得分 {pb_score}/10）
量化信号：{signal}（评分 {sig_score}）
支撑位(MA60/Boll下轨)：{support_levels}
压力位(MA20/Boll上轨)：{resistance_levels}

输出 JSON：
{{
  "fundamental_analysis": "基本面与估值深度分析（200-300字）：结合基金类型、历史表现、当前估值分位，客观分析该基金的投资价值和潜在风险",
  "industry_sentiment": "行业生态与市场情绪全景（150-200字）：该基金所属行业/板块当前的市场情绪、资金流向、机构态度",
  "news_summary": "近期消息时间汇总（100-150字）：梳理近期对该基金/行业有影响的政策、宏观事件",
  "industry_dynamics": "行业动态（100-150字）：该行业最新发展趋势和关键变化",
  "comprehensive_view": "综合观点（150-200字）：综合量化信号和基本面，给出明确的多空判断和置信度",
  "trading_strategy": "交易执行策略（150-200字）：具体的买入/卖出/持仓操作建议、分批计划、时机选择",
  "risk_assessment": "风险评估与应对（150-200字）：主要风险因素、应对预案、止损执行计划"
}}"""


def get_md_ai_analysis(result: Dict[str, Any], cfg: "AgentConfig") -> Dict[str, str]:
    """调用 AI 生成 MD 报告的定性分析章节"""
    if not cfg.api_key or cfg.api_key.startswith("sk-your"):
        return {k: "> ⚠️ 未配置 API Key，定性分析不可用" for k in [
            "fundamental_analysis", "industry_sentiment", "news_summary",
            "industry_dynamics", "comprehensive_view", "trading_strategy", "risk_assessment",
        ]}

    r = result
    rt = r.get("realtime", {})
    gszzl = rt.get("gszzl", float("nan"))
    gszzl_str = f"{gszzl:+.2f}%" if not (isinstance(gszzl, float) and math.isnan(gszzl)) else "—"

    def _f(v, d=2):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.{d}f}"
        return str(v)

    nav_val = r["latest_nav"]
    ma20_v = r["ma"]["ma20"]
    ma20_dev = round((nav_val - ma20_v) / ma20_v * 100, 2) if ma20_v and ma20_v != 0 else float("nan")

    # 支撑位与压力位
    boll = r["bollinger"]
    support_parts = []
    if not is_nan(r["ma"].get("ma60")):
        support_parts.append(f"MA60={r['ma']['ma60']}")
    if not is_nan(boll.get("lower")):
        support_parts.append(f"布林下轨={boll['lower']}")
    resistance_parts = []
    if not is_nan(r["ma"].get("ma20")):
        resistance_parts.append(f"MA20={r['ma']['ma20']}")
    if not is_nan(boll.get("upper")):
        resistance_parts.append(f"布林上轨={boll['upper']}")

    prompt = MD_AI_ANALYSIS_PROMPT.format(
        name=r["name"], code=r["code"], fund_type=r["type"],
        nav=r["latest_nav"], date=r["latest_date"], gszzl=gszzl_str,
        trend=r["ma"]["trend"],
        ma5=_f(r["ma"]["ma5"], 4), ma20=_f(r["ma"]["ma20"], 4), ma60=_f(r["ma"]["ma60"], 4),
        ma20_dev=_f(ma20_dev),
        rsi=_f(r["rsi"]), momentum=r["momentum"],
        macd_cross=r["macd"]["cross"],
        macd_dif=_f(r["macd"]["dif"], 6), macd_dea=_f(r["macd"]["dea"], 6),
        boll_pos=boll["position"], boll_bw=_f(boll.get("band_width")),
        vol=_f(r.get("volatility")), sharpe=_f(r.get("sharpe")),
        cur_dd=_f(r["drawdown"]["current_drawdown"]), max_dd=_f(r["drawdown"]["max_drawdown"]),
        r1w=_f(r["returns"].get("1w")), r1m=_f(r["returns"].get("1m")),
        r3m=_f(r["returns"].get("3m")), r6m=_f(r["returns"].get("6m")),
        pullback_summary=r["pullback"]["summary"],
        pb_score=r["pullback"]["pullback_score"],
        signal=r["signal"]["signal"], sig_score=r["signal"]["score"],
        support_levels="；".join(support_parts) if support_parts else "暂无显著支撑",
        resistance_levels="；".join(resistance_parts) if resistance_parts else "暂无显著压力",
    )

    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": "你是一位资深基金分析师。只输出纯 JSON，不加 markdown 代码块。"},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 3000, "temperature": 0.4,
        "response_format": {"type": "json_object"},
    }
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=cfg.ai_timeout)
        resp.raise_for_status()
        raw = resp.json()
        choices = raw.get("choices") or []
        if not choices:
            return {"error": "API 无响应"}
        content = (choices[0].get("message", {}).get("content") or "").strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        return json.loads(content.strip())
    except Exception as e:
        return {"error": str(e)}


def generate_md_report(result: Dict[str, Any], user_amount: float, user_profit: float,
                        ai_sections: Dict[str, str], ai_model: str = "—") -> str:
    """编译完整的 Markdown 报告"""
    r = result
    rt = r.get("realtime", {})
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _f(v, d=2):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.{d}f}"
        return str(v)

    nav = r["latest_nav"]

    # 收益率计算
    if user_amount > 0:
        cost = user_amount - user_profit
        profit_rate = (user_profit / cost * 100) if cost > 0 else 0.0
    else:
        profit_rate = float("nan")

    # 今日估值
    gsz = rt.get("gsz")
    gszzl = rt.get("gszzl")
    gztime = rt.get("gztime", "")
    is_trading = rt.get("is_trading", False)
    if gsz is not None and not is_nan(gsz):
        gszzl_s = f"{gszzl:+.2f}%" if not is_nan(gszzl) else "—"
        today_line = (
            f"- 盘中估值：**{gsz}**　"
            f"涨幅：**{gszzl_s}**（{'盘中' if is_trading else '盘后'}，{gztime or '—'}）"
        )
    else:
        today_line = "- 暂无实时估值数据"

    # 趋势判断
    trend = r["ma"]["trend"]
    trend_emoji = "🟢" if "多头" in trend else "🔴" if "空头" in trend else "🟡"

    # 动能指标
    macd = r["macd"]
    macd_emoji = "🟢 金叉" if macd["cross"] == "金叉" else "🔴 死叉"
    rsi_val = r["rsi"]
    rsi_status = "超买区" if not is_nan(rsi_val) and rsi_val > 70 else "超卖区" if not is_nan(rsi_val) and rsi_val < 30 else "中性"

    # Bollinger
    boll = r["bollinger"]
    boll_pos = boll["position"]

    # ATR-based stop
    atr_val = float("nan")
    df = r.get("_df")
    if df is not None:
        atr_val = _calc_atr(df, 14)

    # 支撑位和压力位
    support_lines = []
    resist_lines = []
    ma60_v = r["ma"].get("ma60")
    if ma60_v and not is_nan(ma60_v):
        support_lines.append(f"- **MA60 均线支撑**：{ma60_v}（{'上方' if nav > ma60_v else '下方'}{abs(round((nav / ma60_v - 1) * 100, 2))}%）")
    boll_lower = boll.get("lower")
    if boll_lower and not is_nan(boll_lower):
        support_lines.append(f"- **布林下轨**：{boll_lower}（偏离 {round((nav / boll_lower - 1) * 100, 2)}%）")
    ma20_v = r["ma"].get("ma20")
    if ma20_v and not is_nan(ma20_v):
        resist_lines.append(f"- **MA20 均线压力**：{ma20_v}（{'上方' if nav > ma20_v else '下方'}{abs(round((nav / ma20_v - 1) * 100, 2))}%）")
    boll_upper = boll.get("upper")
    if boll_upper and not is_nan(boll_upper):
        resist_lines.append(f"- **布林上轨**：{boll_upper}（偏离 {round((nav / boll_upper - 1) * 100, 2)}%）")

    # 信号
    signal = r["signal"]
    sig = signal["signal"]
    sig_emoji = {"买入": "🟢", "分批买入": "🔵", "持有": "🟡", "观察": "🟠", "减持": "🟠", "卖出": "🔴"}.get(sig, "⚪")

    # 止损止盈
    pos = r.get("position", {})
    sl_lines = ""
    if pos and pos.get("stop_losses"):
        for sl in pos["stop_losses"]:
            sl_nav = sl.get('nav') or 0
            sl_pct = sl.get('pct_from_current') or 0
            sl_lines += f"| {sl.get('label', '—')} | {sl_nav} | {sl_pct}% | {sl.get('trigger_reason', '—')} |\n"
    tp_lines = ""
    if pos and pos.get("take_profits"):
        for tp in pos["take_profits"]:
            tp_nav = tp.get('nav') or 0
            tp_pct = tp.get('pct_from_current') or 0
            tp_lines += f"| {tp.get('label', '—')} | {tp_nav} | +{tp_pct}% | {tp.get('action', '—')} |\n"

    # AI 章节
    ai = ai_sections or {}
    ai_fundamental = ai.get("fundamental_analysis", "—")
    ai_industry = ai.get("industry_sentiment", "—")
    ai_news = ai.get("news_summary", "—")
    ai_dynamics = ai.get("industry_dynamics", "—")
    ai_view = ai.get("comprehensive_view", "—")
    ai_strategy = ai.get("trading_strategy", "—")
    ai_risk = ai.get("risk_assessment", "—")

    report = f"""# 📊 {r['name']}（{r['code']}）量化分析报告

> 生成时间：**{now_str}**　|　基金类型：**{r['type']}**　|　数据日期：**{r['latest_date']}**

---

## 一、持仓概览

| 项目 | 数据 |
|------|------|
| 最新净值 | **{nav}** |
| 持有金额 | ¥{(user_amount or 0):,.0f} |
| 持有收益 | {'+' if (user_profit or 0) >= 0 else ''}¥{(user_profit or 0):,.0f} |
| 收益率 | {'+' if not is_nan(profit_rate) and profit_rate >= 0 else ''}{_f(profit_rate)}% |
| 最新净值日期 | {r['latest_date']} |

---

## 二、今日市场表现

{today_line}
- 交易状态：{'🟢 交易中' if is_trading else '⚫ 已收盘'}

---

## 三、基本面与估值深度分析

{ai_fundamental}

**量化估值参考**：
- 布林带位置：**{boll_pos}**（带宽 {_f(boll.get('band_width'))}%）
- 当前偏离均线：MA5={_f(r['pullback']['current_deviation'].get('MA5'))}%　MA20={_f(r['pullback']['current_deviation'].get('MA20'))}%　MA60={_f(r['pullback']['current_deviation'].get('MA60'))}%
- 历史最大回撤：**{r['drawdown']['max_drawdown']}%**　当前回撤：**{r['drawdown']['current_drawdown']}%**

---

## 四、近3个月走势回顾

| 周期 | 收益率 |
|------|--------|
| 近1周 | {_f(r['returns'].get('1w'))}% |
| 近1月 | {_f(r['returns'].get('1m'))}% |
| 近3月 | {_f(r['returns'].get('3m'))}% |
| 近6月 | {_f(r['returns'].get('6m'))}% |

- 年化波动率：**{_f(r.get('volatility'))}%**
- 夏普比率：**{_f(r.get('sharpe'))}**
- 年化预期收益：**{_f(pos.get('expected_annual_return'))}%**

---

## 五、估值水平

- 布林带：**{boll_pos}**　带宽 **{_f(boll.get('band_width'))}%**
  - 上轨：{_f(boll.get('upper'), 4)}　中轨：{_f(boll.get('mid'), 4)}　下轨：{_f(boll.get('lower'), 4)}
- 当前净值在布林带中的位置反映了{'估值偏高，注意回调风险' if '上轨' in boll_pos else '估值偏低，存在超跌反弹机会' if '下轨' in boll_pos else '估值处于合理区间'}

---

## 六、动能指标

| 指标 | 数值 | 状态 |
|------|------|------|
| RSI(14) | {_f(rsi_val)} | {rsi_status} |
| MACD | DIF={_f(macd['dif'], 6)} DEA={_f(macd['dea'], 6)} | {macd_emoji} |
| 动量评分 | {r['momentum']}/100 | {'强势' if r['momentum'] >= 60 else '弱势' if r['momentum'] <= 40 else '中性'} |
| 量化信号 | **{sig}**（评分 {signal['score']}） | {sig_emoji} |

信号依据：{signal['reasons']}

---

## 七、走势分析

- 均线排列：{trend_emoji} **{trend}**
  - MA5: {_f(r['ma']['ma5'], 4)}　MA20: {_f(r['ma']['ma20'], 4)}　MA60: {_f(r['ma']['ma60'], 4)}
- 回踩信号：**{r['pullback']['summary']}**
- 回踩评分：**{r['pullback']['pullback_score']}/10**

---

## 八、支撑位与压力位

### 🛡️ 支撑位
{chr(10).join(support_lines) if support_lines else '> 暂无显著技术支撑位'}

### 🎯 压力位
{chr(10).join(resist_lines) if resist_lines else '> 暂无显著技术压力位'}

> 💡 当前 ATR(14)：{_f(atr_val, 6)}（动态止损参考）

---

## 九、行业生态与市场情绪全景

{ai_industry}

---

## 十、近期消息与政策汇总

{ai_news}

---

## 十一、行业动态

{ai_dynamics}

---

## 十二、综合观点

{ai_view}

---

## 十三、交易执行策略

{ai_strategy}

**量化参考方案**：
- Kelly 建议仓位：**{(pos.get('kelly_fraction') or 0) * 100:.1f}%**
- 建议投入金额：**¥{(pos.get('suggested_amount') or 0):,.0f}**
- 盈亏比：**1:{_f(pos.get('risk_reward_ratio'))}**
- 每日 VaR(95%)：**¥{(pos.get('var_95') or 0):,.0f}**
{f'- 分批建仓：分 **{pos.get("tranches") or 1}** 批，每批 ¥**{(pos.get("per_tranche_amount") or 0):,.0f}**' if (pos.get('tranches') or 0) > 1 else ''}

---

## 十四、风险评估与应对

{ai_risk}

### 止损计划
{'| 级别 | 止损净值 | 跌幅 | 触发条件 |' + chr(10) + '|------|----------|------|----------|' + chr(10) + sl_lines if sl_lines else '> 暂无止损计划'}

### 止盈计划
{'| 级别 | 止盈净值 | 涨幅 | 操作 |' + chr(10) + '|------|----------|------|------|' + chr(10) + tp_lines if tp_lines else '> 暂无止盈计划'}

---

## 十五、量化信号总结

| 维度 | 评估 |
|------|------|
| 趋势 | {trend_emoji} {trend} |
| 动能 | RSI={_f(rsi_val)}（{rsi_status}） MACD={macd_emoji} |
| 估值 | {boll_pos} |
| 回踩 | {r['pullback']['summary']} |
| 风险 | 波动率 {_f(r.get('volatility'))}%　夏普 {_f(r.get('sharpe'))}　回撤 {r['drawdown']['current_drawdown']}% |
| **综合信号** | {sig_emoji} **{sig}**（评分 {signal['score']}，动量 {r['momentum']}/100） |

---

> 📝 本报告由量化模型 + AI 分析自动生成，仅供参考，不构成投资建议。投资有风险，入市需谨慎。
> 生成引擎：fund_web_app v2.0　|　AI 模型：{ai_model}
"""
    return report


@app.route("/api/export/md", methods=["POST"])
@require_auth
def api_export_md():
    """导出单只基金的 Markdown 专业分析报告"""
    data = request.get_json(force=True, silent=True) or {}
    funds = data.get("funds", [])
    api_key = data.get("api_key", "")
    model = data.get("model", "deepseek-v4-flash")
    base_url = data.get("base_url", "")
    total_capital = float(data.get("total_capital", 100000))

    if not api_key or api_key.startswith("sk-your"):
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    if not base_url:
        base_url = _detect_base_url(api_key, model)

    if not funds:
        return jsonify({"error": "请至少添加一只基金"}), 400

    # 只分析第一只基金
    item = funds[0]
    code = item.get("code", "").strip()
    amount = float(item.get("amount", 0))
    profit = float(item.get("profit", 0))

    if not code or not code.isdigit() or len(code) != 6:
        return jsonify({"error": "基金代码格式错误"}), 400

    session = create_session()
    cfg = AgentConfig(
        api_key=api_key, base_url=base_url, model=model,
        total_capital=total_capital,
        use_half_kelly=True,
    )

    try:
        fund_info = fetch_fund_info(code, session)
        rt_map = fetch_realtime_batch([code])
        result = analyze_fund(fund_info, session=session, realtime=rt_map.get(code, {}))

        if "error" in result:
            return jsonify({"error": result["error"]}), 400

        # 仓位建议
        temp_cfg = AgentConfig(
            api_key=api_key, base_url=base_url, model=model,
            total_capital=amount if amount > 0 else total_capital,
            use_half_kelly=True,
        )
        pos = calc_position_advice(result, temp_cfg)
        result["position"] = _safe_json(asdict(pos))
        result["user_amount"] = amount
        result["user_profit"] = profit

        # AI 定性分析
        ai_sections = get_md_ai_analysis(result, cfg)
        if isinstance(ai_sections, dict) and "error" in ai_sections:
            ai_sections = {}

        # 编译 MD
        md_content = generate_md_report(result, amount, profit, ai_sections, model)

        return Response(
            md_content,
            mimetype="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename=report_{code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                "Content-Type": "text/markdown; charset=utf-8",
            },
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        session.close()


def _calc_portfolio_summary_simple(results, total_capital):
    """组合风险摘要（增强版：含加权预期收益和最大亏损占比）"""
    valid = [r for r in results if "error" not in r]
    if not valid:
        return {}
    total_invest = sum(r.get("position", {}).get("suggested_amount", 0) for r in valid)
    total_var = sum(r.get("position", {}).get("var_95", 0) for r in valid)
    total_max_loss = sum(r.get("position", {}).get("max_loss_amount", 0) for r in valid)

    # 加权预期年化收益（按建议金额加权）
    weighted_return = 0.0
    if total_invest > 0:
        for r in valid:
            exp_ret = r.get("position", {}).get("expected_annual_return")
            if exp_ret and not is_nan(exp_ret):
                weight = r.get("position", {}).get("suggested_amount", 0) / total_invest
                weighted_return += exp_ret * weight

    return {
        "total_invest": total_invest,
        "cash_reserved": round(total_capital - total_invest, 2),
        "invest_ratio_pct": round(total_invest / total_capital * 100, 1) if total_capital > 0 else 0,
        "portfolio_var_95_daily": total_var,
        "portfolio_max_loss": total_max_loss,
        "max_loss_ratio_pct": round(total_max_loss / total_capital * 100, 2) if total_capital > 0 else 0,
        "weighted_expected_return": round(weighted_return, 2),
        "fund_count": len(valid),
    }


def calc_portfolio_correlation(results: List[Dict]) -> Dict[str, Any]:
    """计算组合相关性矩阵、类型分布和集中度预警"""
    from collections import Counter

    valid = [r for r in results if "error" not in r and r.get("_df") is not None]
    if len(valid) < 2:
        return {}

    # 收集日收益序列，按日期对齐
    return_series = {}
    for r in valid:
        df = r.get("_df")
        if df is None or df.empty:
            continue
        code = r["code"]
        dr = df.set_index("date")["daily_return"].dropna()
        if len(dr) >= 20:
            return_series[code] = dr

    if len(return_series) < 2:
        return {}

    # 构建日收益合并 DataFrame
    ret_df = pd.DataFrame(return_series)
    corr_matrix = ret_df.corr()

    # 平均相关系数
    codes_list = list(corr_matrix.columns)
    n = len(codes_list)
    total_corr = 0.0
    count = 0
    high_corr_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            val = float(corr_matrix.iloc[i, j])
            if not is_nan(val):
                total_corr += val
                count += 1
                if val > 0.85:
                    high_corr_pairs.append({
                        "fund1": codes_list[i], "fund2": codes_list[j],
                        "correlation": round(val, 3),
                    })

    avg_corr = round(total_corr / count, 3) if count > 0 else 0.0
    if avg_corr < 0.30:
        corr_quality = "分散化良好"
    elif avg_corr < 0.60:
        corr_quality = "分散化有限"
    elif avg_corr < 0.80:
        corr_quality = "相关性较高"
    else:
        corr_quality = "高度同质化"

    # 类型分布和集中度预警
    type_counter: Counter[str] = Counter()
    for r in valid:
        ft = r.get("type", "未知")
        type_counter[ft] += 1

    type_distribution = dict(type_counter.most_common())
    concentration_warnings = []
    for ft, cnt in type_distribution.items():
        ratio = cnt / len(valid)
        if ratio > 0.50:
            concentration_warnings.append(f"⚠️ {ft} 类基金占比 {ratio*100:.0f}%，超过 50% 集中度警戒线")

    # 相关性矩阵转为可序列化的 dict
    corr_serializable = {
        "codes": list(corr_matrix.columns),
        "matrix": corr_matrix.round(3).values.tolist(),
    }

    return {
        "avg_correlation": avg_corr,
        "correlation_quality": corr_quality,
        "high_corr_pairs": high_corr_pairs,
        "type_distribution": type_distribution,
        "concentration_warnings": concentration_warnings,
        "correlation_matrix": corr_serializable,
    }


# ══════════════════════════════════════════════════════════════════
#  AI 决策层
# ══════════════════════════════════════════════════════════════════

AGENT_SYSTEM_PROMPT = """你是一位拥有15年经验的中国公募基金量化投资顾问（CFA持证），精通技术分析与基本面结合研判。
你将接收标准化的技术指标数据，输出专业的结构化投资决策 JSON。

五维分析框架：
1. 趋势：均线排列（多头/空头/交叉）、MACD 方向、布林带位置
2. 动量：RSI 超买超卖、动量评分、短期收益变化
3. 估值：回撤深度、布林带偏离度、历史百分位
4. 风险：波动率、最大回撤、夏普比率
5. 时机：回踩支撑确认、MACD 金叉/死叉、RSI 拐点

决策原则：
- 债券型/货币型基金：保守评分，偏向持有/分批，风控等级 +1
- 当 MA/RSI/MACD 信号一致时，显著提高置信度
- 信号冲突时降低置信度，偏向保守
- 深度回撤区（>15%）结合 RSI 背离考虑均值回归机会

风险等级定义（1-5）：
- 1级：年化波动 <5%，回撤<5%，适合保守型
- 2级：波动 5-12%，回撤<10%
- 3级：波动 12-20%，回撤<20%，中等风险
- 4级：波动 20-30%，回撤<35%
- 5级：波动 >30% 或回撤>35%，高风险

评分标准（ai_score，-5到+5）：
- ≥+4：强烈买入（多指标共振，趋势+动量+回踩同时确认）
- +2~+3：买入（技术面偏多，有支撑确认）
- +1：分批布局（存在机会但需控制仓位）
- 0：持有/观察（信号中性，等待更明确方向）
- -1~-2：谨慎/减持（技术面走弱，风险增加）
- ≤-3：卖出（趋势破位，止损信号明确）

核心原则：
1. 只输出纯 JSON，不加 markdown 代码块或任何解释文字
2. JSON 结构严格遵循给定格式，字段类型不得改变
3. 结合基金类型合理调整风险偏好
"""

AGENT_USER_TEMPLATE = """请对以下基金进行全面技术分析：

═══ 基金概况 ═══
名称：{name}（{code}）
类型：{fund_type}
最新净值：{nav}（{date}）
今日估值涨幅：{gszzl}

═══ 趋势分析 ═══
均线排列：{trend}
MA5={ma5}  MA20={ma20}  MA60={ma60}  MA20偏离={ma20_dev}%
MACD：{macd_cross}  DIF={macd_dif}  DEA={macd_dea}  HIST={macd_hist}
布林带：{boll_pos}  带宽：{boll_bw}%

═══ 动量与估值 ═══
RSI(14)：{rsi}
动量评分：{momentum}/100
回撤：当前 {cur_dd}% | 最大 {max_dd}% | 恢复程度 {dd_recovery}

═══ 风险指标 ═══
年化波动率：{vol}%
夏普比率：{sharpe}
收益：1周 {r1w}%  1月 {r1m}%  3月 {r3m}%  6月 {r6m}%

═══ 回踩信号 ═══
{pullback_summary}（得分 {pb_score}/10）
贴近均线：{near_ma}
偏离度：{deviation_detail}

输出 JSON：
{{"ai_signal":"买入|分批买入|持有|观察|减持|卖出","ai_score":0,"confidence":0.0,"risk_level":3,"signal_consistency":"多空一致|偏多|偏空|分歧","trend_strength":"强势上涨|温和上涨|横盘整理|温和下跌|加速下跌","key_factors":["因素1","因素2","因素3"],"short_term_view":"短期展望（1-2周）","medium_term_view":"中期展望（1-3月）","risk_warning":"风险提示","entry_timing":"入场时机建议"}}"""


def get_ai_decision(result, cfg):
    if not cfg.api_key or len(cfg.api_key) < 10 or cfg.api_key.startswith("sk-your"):
        return {"error": "未配置有效 API Key，请在分析设置中填写真实的 API Key"}

    r = result
    rt = r.get("realtime", {})
    gszzl = rt.get("gszzl", float("nan"))
    gszzl_str = f"{gszzl:+.2f}%" if not (isinstance(gszzl, float) and math.isnan(gszzl)) else "—"

    def _fmt(v, decimals=2):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.{decimals}f}"
        return str(v)

    # 计算 MA20 偏离度
    nav_val = r["latest_nav"]
    ma20_val = r["ma"]["ma20"]
    ma20_dev = round((nav_val - ma20_val) / ma20_val * 100, 2) if ma20_val and ma20_val != 0 else float("nan")

    # 回撤恢复程度
    cur_dd = r["drawdown"]["current_drawdown"]
    max_dd = r["drawdown"]["max_drawdown"]
    if max_dd and max_dd < 0 and cur_dd != 0:
        dd_recovery = f"已从最大回撤恢复{round((1 - abs(cur_dd)/abs(max_dd))*100, 0):.0f}%"
    elif cur_dd >= 0 and max_dd < 0:
        dd_recovery = "已完全恢复，处于新高区域"
    else:
        dd_recovery = "—"

    # 贴近均线
    near_ma = "/".join(r["pullback"].get("near_ma", [])) or "—"

    # 偏离度详情
    dev_detail = r["pullback"].get("current_deviation", {})
    deviation_parts = []
    for mname, dev_pct in dev_detail.items():
        if not is_nan(dev_pct):
            deviation_parts.append(f"{mname}: {dev_pct:+.2f}%")
    deviation_detail = "；".join(deviation_parts) if deviation_parts else "—"

    prompt = AGENT_USER_TEMPLATE.format(
        name=r["name"], code=r["code"], fund_type=r["type"],
        nav=r["latest_nav"], date=r["latest_date"], gszzl=gszzl_str,
        trend=r["ma"]["trend"],
        ma5=_fmt(r["ma"]["ma5"], 4), ma20=_fmt(r["ma"]["ma20"], 4), ma60=_fmt(r["ma"]["ma60"], 4),
        ma20_dev=_fmt(ma20_dev),
        macd_cross=r["macd"]["cross"],
        macd_dif=_fmt(r["macd"]["dif"], 6), macd_dea=_fmt(r["macd"]["dea"], 6), macd_hist=_fmt(r["macd"]["hist"], 6),
        rsi=_fmt(r["rsi"]),
        momentum=r["momentum"], boll_pos=r["bollinger"]["position"],
        boll_bw=_fmt(r["bollinger"]["band_width"]),
        pullback_summary=r["pullback"]["summary"],
        pb_score=r["pullback"]["pullback_score"],
        near_ma=near_ma,
        deviation_detail=deviation_detail,
        cur_dd=_fmt(r["drawdown"]["current_drawdown"]),
        max_dd=_fmt(r["drawdown"]["max_drawdown"]),
        dd_recovery=dd_recovery,
        vol=_fmt(r.get("volatility")), sharpe=_fmt(r.get("sharpe")),
        r1w=_fmt(r["returns"].get("1w")), r1m=_fmt(r["returns"].get("1m")),
        r3m=_fmt(r["returns"].get("3m")), r6m=_fmt(r["returns"].get("6m")),
    )

    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 2000, "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=cfg.ai_timeout)
        if not resp.ok:
            # 返回 HTTP 状态码和服务器错误信息，帮助用户排查
            err_detail = resp.text[:300] if resp.text else f"HTTP {resp.status_code}"
            return {"error": f"API 请求失败 [{resp.status_code}]：{err_detail}"}
        raw = resp.json()
        choices = raw.get("choices") or []
        if not choices:
            return {"error": "API 无响应（choices 为空）"}
        content = (choices[0].get("message", {}).get("content") or "").strip()
        # 剥离可能的 markdown 代码块包裹
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        return json.loads(content.strip())
    except json.JSONDecodeError as e:
        return {"error": f"AI 响应 JSON 解析失败: {e}"}
    except requests.exceptions.Timeout:
        return {"error": f"AI 请求超时（{cfg.ai_timeout}秒）"}
    except requests.exceptions.ConnectionError as e:
        return {"error": f"无法连接到 AI 服务（{url}）：{e}"}
    except Exception as e:
        return {"error": f"AI 请求失败: {e}"}


# ══════════════════════════════════════════════════════════════════
#  启动
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    if not os.path.exists(static_dir):
        os.makedirs(static_dir, exist_ok=True)
    port = int(os.environ.get("FLASK_PORT", "5009"))

    # 启动横幅
    print("=" * 55)
    print("  基金量化分析 Web 应用")
    print(f"  访问地址: http://localhost:{port}")
    print("-" * 55)

    # 数据库状态
    db_exists = os.path.exists(DB_PATH)
    print(f"  数据库: {DB_PATH}")
    print(f"  状态: {'已存在' if db_exists else '首次启动，已自动创建'}")

    # 认证方式
    print("  认证方式: 账号密码登录")
    if db_exists:
        with get_db() as conn:
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        print(f"  已注册用户: {count} 人")

    print("=" * 55)
    app.run(debug=DEBUG_MODE, host="0.0.0.0", port=port)