import os
import re
import json
import time
import hashlib
import threading
import sqlite3
import logging
import warnings
import calendar
import pytz
import datetime
import telebot
from telebot.types import InlineKeyboardMarkup, InlineKeyboardButton
from flask import Flask, request
from apscheduler.schedulers.background import BackgroundScheduler
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import feedparser
import openai

# Suppress Pandas/yfinance deprecation warnings from flooding Render logs
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Pandas4Warning.*")
try:
    from pandas.errors import Pandas4Warning
    warnings.filterwarnings("ignore", category=Pandas4Warning)
except ImportError:
    pass

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Browser User-Agent to prevent Israeli/US RSS feeds (Globes, Calcalist, Yahoo) from blocking requests
BROWSER_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

# Environment Variables
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL", "").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# ==========================================
# TUNABLE STRATEGY & ANTI-SPAM CONFIGURATION
# ==========================================
MIN_NEWS_SCORE_CATALYST = 8.0      # High bar for breaking catalysts
MIN_NEWS_SCORE_EARNINGS = 8.0      # High bar for earnings reports
NEWS_COOLDOWN_HOURS = 72           # 3 days cooldown per ticker
TECH_COOLDOWN_HOURS = 72           # 3 days cooldown per ticker
MIN_US_PRICE = 5.0                 # Avoid penny / micro-cap volatile stocks (< $5)
MIN_DAILY_LIQUIDITY_USD = 5000000  # $5M daily liquidity for US stocks
MIN_DAILY_LIQUIDITY_ILS = 2000000  # 2M ILS daily liquidity for TASE stocks
MAX_POSITIVE_GAP_PCT = 5.0         # Anti-chasing: don't chase >5% intraday spikes
MIN_NEGATIVE_GAP_PCT = -2.0        # Reject "sell the news" drops (> 2% down)
ALLOW_CLOSED_MARKET_ALERTS = False # Prevent overnight / holiday noise on closed markets
MAX_RSI_FOR_NEWS = 70.0            # Avoid buying overbought spikes (RSI > 70)
MIN_SMA50_RATIO_FOR_NEWS = 0.90    # Avoid severe falling knives (>10% below SMA50)

# Built-in Market Holidays (YYYY-MM-DD) for 2026-2027 (zero external dependency)
US_MARKET_HOLIDAYS = {
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
    "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
    "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06",
    "2027-11-25", "2027-12-24",
}

TASE_MARKET_HOLIDAYS = {
    # 2026 (major TASE full-day closures)
    "2026-03-03", "2026-04-02", "2026-04-08", "2026-04-22",
    "2026-05-22", "2026-09-12", "2026-09-13", "2026-09-21",
    "2026-09-26", "2026-10-03",
    # 2027 (major TASE full-day closures)
    "2027-03-23", "2027-04-22", "2027-04-28", "2027-05-12",
    "2027-06-11", "2027-10-02", "2027-10-03", "2027-10-11",
    "2027-10-16", "2027-10-23",
}

# Initialize API Clients
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

gemini_client = None
if GEMINI_API_KEY:
    try:
        from google import genai
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        logging.warning(f"Gemini (google.genai) initialization failed: {e}")

groq_client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception as e:
        logging.warning(f"Groq initialization failed: {e}")

# Initialize Telegram Bot & Flask App
bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN, threaded=False) if TELEGRAM_BOT_TOKEN else None
app = Flask(__name__)

# Track processed Telegram update_ids in memory to break any Webhook retry loops immediately
PROCESSED_UPDATE_IDS = set()
UPDATE_LOCK = threading.Lock()

# Active Stock-Focused News Feeds (US + Israel RSS)
BROAD_NEWS_FEEDS = [
    # US & Global Markets
    "https://finance.yahoo.com/news/rssindex",
    "https://search.cnbc.com/rs/search/combinedrender?source=yahoo&partnerId=2001&collection=finance&limit=30",
    "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines",
    "https://www.globenewswire.com/RssFeed/orgclass/1/feedTitle/GlobeNewswire%20-%20News%20about%20Public%20Companies",
    "https://www.investing.com/rss/news_25.rss",
    # Israeli Markets (TASE & Dual-Listed - Hebrew & English)
    "https://www.globes.co.il/webservice/rss/rssfeeder.asmx/FeederNode?iID=585",
    "https://www.globes.co.il/webservice/rss/rssfeeder.asmx/FeederNode?iID=2",
    "https://en.globes.co.il/WebService/Rss/RssFeeder.asmx/FeederNode?iID=1725",
    "https://www.calcalist.co.il/GeneralRSS/0,16335,L-3774,00.xml"
]

# Watchlist for Technical Scanner (~46 Tickers)
WATCHLIST = [
    # US Stocks
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "UNH", "JNJ",
    "JPM", "V", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "PEP", "KO",
    "BAC", "COST", "MCD", "WMT", "CSCO", "AMD", "CRM", "INTC", "NFLX", "QCOM",
    # Israeli Stocks (.TA)
    "TEVA.TA", "NICE.TA", "ICL.TA", "MZR.TA", "LUMI.TA", "POLI.TA", "DSCT.TA", "FIBI.TA",
    "HARL.TA", "PHOE.TA", "ENLT.TA", "ENOG.TA", "BEZQ.TA", "AZRG.TA", "BIG.TA", "SAEN.TA"
]

TZ_IL = pytz.timezone("Asia/Jerusalem")
TZ_US = pytz.timezone("America/New_York")
DB_PATH = "trading_bot_state.db"


# ==========================================
# 0. PERSISTENT SQLITE STATE MANAGEMENT
# ==========================================

def init_db():
    """Initializes SQLite tables so state survives Render server restarts (if persistent disk is mounted)."""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS ticker_cooldowns (
                ticker TEXT PRIMARY KEY,
                last_sent_ts REAL
            )
        ''')
        c.execute('''
            CREATE TABLE IF NOT EXISTS processed_links (
                link TEXT PRIMARY KEY,
                processed_ts REAL
            )
        ''')
        c.execute('''
            CREATE TABLE IF NOT EXISTS processed_titles (
                title_hash TEXT PRIMARY KEY,
                raw_title TEXT,
                processed_ts REAL
            )
        ''')
        c.execute('''
            CREATE TABLE IF NOT EXISTS alerts_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                source TEXT,
                ticker TEXT,
                event_type TEXT,
                quality_score REAL,
                entry_price REAL,
                sl_price REAL,
                tp1_price REAL,
                tp2_price REAL,
                currency TEXT,
                gap_percent REAL,
                rsi REAL,
                summary_hebrew TEXT
            )
        ''')
        cutoff = time.time() - (7 * 86400)
        c.execute('DELETE FROM processed_links WHERE processed_ts < ?', (cutoff,))
        c.execute('DELETE FROM processed_titles WHERE processed_ts < ?', (cutoff,))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"SQLite init error: {e}")

init_db()

def is_in_cooldown(ticker: str, hours: int = 72) -> bool:
    """Checks if ticker was alerted within the last N hours."""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT last_sent_ts FROM ticker_cooldowns WHERE ticker = ?', (ticker,))
        row = c.fetchone()
        conn.close()
        if row and (time.time() - row[0]) < (hours * 3600):
            return True
        return False
    except Exception:
        return False

def set_cooldown(ticker: str):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('REPLACE INTO ticker_cooldowns (ticker, last_sent_ts) VALUES (?, ?)', (ticker, time.time()))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"SQLite set_cooldown error: {e}")

def is_link_processed(link: str) -> bool:
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT 1 FROM processed_links WHERE link = ?', (link,))
        exists = c.fetchone() is not None
        conn.close()
        return exists
    except Exception:
        return False

def mark_link_processed(link: str):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('REPLACE INTO processed_links (link, processed_ts) VALUES (?, ?)', (link, time.time()))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"SQLite mark_link error: {e}")

def compute_title_hash(title: str) -> str:
    """Normalizes headline text to prevent duplicate syndicated stories across RSS feeds."""
    clean = re.sub(r'[^a-zA-Z0-9\u0590-\u05FF ]+', ' ', (title or "").lower())
    clean = re.sub(r'\s+', ' ', clean).strip()[:80]
    return hashlib.sha256(clean.encode('utf-8')).hexdigest()

def is_title_processed(title: str) -> bool:
    if not title or len(title.strip()) < 10:
        return False
    try:
        t_hash = compute_title_hash(title)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT 1 FROM processed_titles WHERE title_hash = ?', (t_hash,))
        exists = c.fetchone() is not None
        conn.close()
        return exists
    except Exception:
        return False

def mark_title_processed(title: str):
    if not title or len(title.strip()) < 10:
        return
    try:
        t_hash = compute_title_hash(title)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            'REPLACE INTO processed_titles (title_hash, raw_title, processed_ts) VALUES (?, ?, ?)',
            (t_hash, title[:200], time.time())
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"SQLite mark_title error: {e}")

def log_alert_history(
    source: str,
    ticker: str,
    event_type: str,
    quality_score: float,
    entry_price: float,
    sl_price: float,
    tp1_price: float,
    tp2_price: float,
    currency: str,
    gap_percent: float = 0.0,
    rsi: float = 0.0,
    summary_hebrew: str = ""
):
    """Saves every sent alert to SQLite so real performance can be tracked empirically over time."""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO alerts_history (
                created_at, source, ticker, event_type, quality_score,
                entry_price, sl_price, tp1_price, tp2_price, currency,
                gap_percent, rsi, summary_hebrew
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.datetime.now(TZ_IL).strftime("%Y-%m-%d %H:%M:%S"),
            source, ticker, event_type, quality_score,
            entry_price, sl_price, tp1_price, tp2_price, currency,
            round(gap_percent, 2), round(rsi, 1), summary_hebrew[:500]
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"SQLite log_alert_history error: {e}")


# ==========================================
# 1. FAILOVER AI ENGINE
# ==========================================

def analyze_with_ai(prompt: str) -> str:
    """Executes AI requests with direct failover: OpenAI -> Gemini -> Groq."""
    if OPENAI_API_KEY:
        try:
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.15
            )
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"OpenAI API error: {e}. Falling back to Gemini...")

    if gemini_client:
        try:
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            return response.text
        except Exception as e:
            logging.error(f"Gemini API error: {e}. Falling back to Groq...")

    if groq_client:
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.15
            )
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"Groq API error: {e}.")

    logging.error("ALL AI providers failed to return a response!")
    return ""


# ==========================================
# 2. MARKET HOURS, HOLIDAYS, LIVE PRICE, CURRENCY & ATR HELPERS
# ==========================================

def smart_round(price: float) -> float:
    """Uses 4 decimal places for low-priced stocks so Stop-Loss % isn't distorted."""
    if price < 2.0:
        return round(price, 4)
    return round(price, 2)

def format_price(price: float, currency_sym: str) -> str:
    """Formats prices cleanly in USD, ILS, or Israeli Agorot."""
    decimals = 4 if price < 2.0 else 2
    if currency_sym == "אג'":
        return f"{price:,.{decimals}f} אג'"
    return f"{currency_sym}{price:,.{decimals}f}"

def is_supported_market_ticker(ticker: str) -> bool:
    """Allows ONLY US stocks (no dot suffix, or class shares like BRK-B/BRK.B) and Israeli stocks (.TA)."""
    if not ticker:
        return False
    if ticker.endswith(".TA"):
        return True
    if "." in ticker:
        parts = ticker.split(".")
        if len(parts) == 2 and parts[1] in ["A", "B"] and parts[0].isalpha():
            return True
        return False
    if ticker.isdigit():
        return False
    return True

def get_tradingview_url(ticker: str) -> str:
    """Converts .TA tickers to TLV format for TradingView URLs."""
    if ticker.endswith(".TA"):
        clean_sym = ticker.replace(".TA", "")
        return f"https://www.tradingview.com/symbols/TLV-{clean_sym}/"
    return f"https://www.tradingview.com/symbols/{ticker}/"

def check_market_status(ticker: str) -> str:
    """Checks market trading hours AND official holiday calendars for US and TASE."""
    if ticker.endswith(".TA"):
        now_il = datetime.datetime.now(TZ_IL)
        date_str = now_il.strftime("%Y-%m-%d")
        if date_str in TASE_MARKET_HOLIDAYS:
            return "Israel (TASE) (CLOSED - Holiday)"
        weekday = now_il.weekday()
        if weekday in [6, 0, 1, 2, 3]:
            current_time = now_il.time()
            if datetime.time(10, 0) <= current_time <= datetime.time(17, 25):
                return "Israel (TASE) (OPEN)"
        return "Israel (TASE) (CLOSED)"
    else:
        now_us = datetime.datetime.now(TZ_US)
        date_str = now_us.strftime("%Y-%m-%d")
        if date_str in US_MARKET_HOLIDAYS:
            return "US Markets (CLOSED - Holiday)"
        us_weekday = now_us.weekday()
        if us_weekday < 5:
            us_time = now_us.time()
            if datetime.time(4, 0) <= us_time < datetime.time(9, 30):
                return "US Markets (PRE_MARKET)"
            elif datetime.time(9, 30) <= us_time <= datetime.time(16, 0):
                return "US Markets (OPEN)"
            elif datetime.time(16, 0) < us_time <= datetime.time(20, 0):
                return "US Markets (AFTER_HOURS)"
        return "US Markets (CLOSED)"

def resolve_currency_symbol(ticker: str, raw_currency: str, live_price: float, t_obj=None) -> tuple[str, bool]:
    """
    Reliably detects whether a TASE (.TA) stock is quoted in Agorot (ILA) or Shekels (ILS),
    avoiding the bug where yfinance returns 'ILS' or None while the price is in Agorot (e.g. STRS.TA).
    """
    if not ticker.endswith(".TA"):
        return "$", False

    curr_upper = (raw_currency or "").upper()
    if curr_upper == "ILA":
        return "אג'", True

    # Secondary check using yfinance .info if available
    if t_obj is not None:
        try:
            info_curr = str(t_obj.info.get("currency", "")).upper()
            if info_curr == "ILA":
                return "אג'", True
        except Exception:
            pass

    # Fallback heuristic: virtually all TASE equities on Yahoo Finance are quoted in Agorot.
    # If price >= 500 (e.g. STRS.TA at 11,440), it is definitively Agorot unless explicitly proven otherwise.
    if live_price >= 500:
        return "אג'", True

    return "₪", False

def get_live_quote_and_liquidity(ticker: str) -> dict:
    """
    Fetches live price (including extended hours), previous close, gap %,
    20-day average liquidity (properly normalized for TASE Agorot 'ILA'),
    and currency symbol.
    """
    try:
        t_obj = yf.Ticker(ticker)
        hist = t_obj.history(period="25d")
        if hist.empty or len(hist) < 5:
            return {"valid": False, "reason": "no_history"}

        avg_volume_20d = float(hist['Volume'].tail(20).mean())
        prev_close = float(hist['Close'].iloc[-2]) if len(hist) >= 2 else float(hist['Close'].iloc[-1])
        live_price = float(hist['Close'].iloc[-1])
        raw_currency = "" if ticker.endswith(".TA") else "USD"

        try:
            fast = t_obj.fast_info
            if hasattr(fast, 'last_price') and fast.last_price and fast.last_price > 0:
                live_price = float(fast.last_price)
            if hasattr(fast, 'previous_close') and fast.previous_close and fast.previous_close > 0:
                prev_close = float(fast.previous_close)
            if hasattr(fast, 'currency') and fast.currency:
                raw_currency = str(fast.currency).upper()
        except Exception:
            pass

        currency_sym, is_agorot = resolve_currency_symbol(ticker, raw_currency, live_price, t_obj)
        if is_agorot:
            price_in_base_currency = live_price / 100.0
        elif ticker.endswith(".TA"):
            price_in_base_currency = live_price
        else:
            price_in_base_currency = live_price
            if live_price < MIN_US_PRICE:
                return {"valid": False, "reason": "penny_stock"}

        daily_liquidity = price_in_base_currency * avg_volume_20d
        min_liq = MIN_DAILY_LIQUIDITY_ILS if ticker.endswith(".TA") else MIN_DAILY_LIQUIDITY_USD
        if daily_liquidity < min_liq:
            return {"valid": False, "reason": "low_liquidity"}

        gap_percent = ((live_price - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

        return {
            "valid": True,
            "live_price": live_price,
            "prev_close": prev_close,
            "gap_percent": gap_percent,
            "avg_volume_20d": avg_volume_20d,
            "liquidity": daily_liquidity,
            "currency_sym": currency_sym,
            "is_agorot": is_agorot
        }
    except Exception as e:
        logging.error(f"Quote/liquidity error for {ticker}: {e}")
        return {"valid": False, "reason": "error"}

def get_news_technical_context(ticker: str, live_price: float) -> dict:
    """
    Computes ATR(14), SMA50, and RSI(14) for news-triggered trades so Stop-Loss
    adapts to each stock's real volatility and falling knives / extreme spikes are filtered out.
    """
    try:
        df = yf.download(ticker, period="75d", interval="1d", progress=False)
        if df.empty or len(df) < 20:
            return {"ok": True, "risk_pct": 4.5, "rsi": 55.0, "sma50": live_price}

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
        df['RSI'] = ta.rsi(df['Close'], length=14)
        df['SMA50'] = ta.sma(df['Close'], length=50)

        curr_atr = float(df['ATR'].iloc[-1]) if not pd.isna(df['ATR'].iloc[-1]) else (live_price * 0.03)
        curr_rsi = float(df['RSI'].iloc[-1]) if not pd.isna(df['RSI'].iloc[-1]) else 55.0
        curr_sma50 = float(df['SMA50'].iloc[-1]) if not pd.isna(df['SMA50'].iloc[-1]) else live_price

        # Dynamic ATR-based stop loss: 1.5x ATR, clamped between 3.0% and 6.5%
        atr_risk_pct = (1.5 * curr_atr / live_price) * 100.0 if live_price > 0 else 4.5
        risk_pct = max(3.0, min(6.5, atr_risk_pct))

        return {
            "ok": True,
            "risk_pct": risk_pct,
            "rsi": curr_rsi,
            "sma50": curr_sma50,
            "atr": curr_atr
        }
    except Exception as e:
        logging.warning(f"Technical context fallback for {ticker}: {e}")
        return {"ok": True, "risk_pct": 4.5, "rsi": 55.0, "sma50": live_price}

def is_earnings_within_days(ticker: str, days: int = 3) -> bool:
    """Checks if the company has an upcoming earnings report within N days."""
    try:
        t_obj = yf.Ticker(ticker)
        cal = t_obj.calendar
        if cal is not None and isinstance(cal, dict) and 'Earnings Date' in cal:
            earnings_dates = cal['Earnings Date']
            if earnings_dates:
                next_date = earnings_dates[0]
                if isinstance(next_date, datetime.datetime):
                    next_date = next_date.date()
                today = datetime.date.today()
                delta = (next_date - today).days
                if 0 <= delta <= days:
                    return True
    except Exception:
        pass
    return False

def is_article_fresh(entry, max_age_hours: float = 12.0) -> bool:
    """Rejects RSS articles older than max_age_hours to prevent stale alerts."""
    parsed_time = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed_time:
        return True
    try:
        pub_ts = calendar.timegm(parsed_time)
        age_hours = (time.time() - pub_ts) / 3600.0
        return age_hours <= max_age_hours
    except Exception:
        return True

def get_intraday_volume_pace(ticker: str) -> float:
    """Estimates normalized relative volume pace based on elapsed market session."""
    if ticker.endswith(".TA"):
        now_il = datetime.datetime.now(TZ_IL)
        start = now_il.replace(hour=10, minute=0, second=0, microsecond=0)
        total_minutes = 445.0
        elapsed = (now_il - start).total_seconds() / 60.0
    else:
        now_us = datetime.datetime.now(TZ_US)
        start = now_us.replace(hour=9, minute=30, second=0, microsecond=0)
        total_minutes = 390.0
        elapsed = (now_us - start).total_seconds() / 60.0

    if elapsed <= 15:
        return 1.0
    return min(elapsed / total_minutes, 1.0)


# ==========================================
# 3. TWO-TIER BREAKING NEWS & EARNINGS FILTER
# ==========================================

def parse_ai_json(text: str) -> dict:
    try:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return json.loads(text)
    except Exception:
        return {}

def clean_md(text: str) -> str:
    """Escapes Markdown special characters in dynamic titles so Telegram never fails to send."""
    if not text:
        return ""
    return text.replace("*", "").replace("_", " ").replace("`", "'").replace("[", "(").replace("]", ")")

NEWS_SCAN_LOCK = threading.Lock()

def scan_breaking_news_events(manual_chat_id=None):
    """
    Two-Tier News Scanner (US + Israeli Feeds ONLY) with:
    - Title deduplication before calling AI
    - Strict entity/ticker match verification (prevents wrong-company mappings)
    - Rejection of non-binding rumors/talks ("in talks", "considering", "potential pathway")
    - Headline-first sentiment check
    - Holiday & closed-market spam prevention
    - Anti-chasing (Max Gap 5%, Max RSI 70) & negative gap ("sell the news") filtering
    - ATR-based dynamic Stop Loss & 1:2 / 1:3 R:R targets
    """
    if not NEWS_SCAN_LOCK.acquire(blocking=False):
        logging.info("News scan already running in background, skipping duplicate trigger.")
        if manual_chat_id and bot:
            bot.send_message(manual_chat_id, "⏳ סריקת חדשות כבר רצה כעת ברקע, אנא המתן לסיומה.")
        return

    try:
        is_manual = manual_chat_id is not None
        logging.info(f"Starting Enhanced News & Earnings Scan (Manual={is_manual})...")

        max_age = 36.0 if is_manual else 12.0

        stats = {
            "feeds_ok": 0,
            "feeds_empty": 0,
            "articles_evaluated": 0,
            "skipped_dup_title": 0,
            "ai_failed": 0,
            "rejected_irrelevant": 0,
            "rejected_entity_mismatch": 0,
            "rejected_non_binding": 0,
            "rejected_foreign": 0,
            "rejected_score": 0,
            "rejected_cooldown": 0,
            "rejected_closed": 0,
            "rejected_liquidity": 0,
            "rejected_chasing": 0,
            "rejected_sell_news": 0,
            "rejected_technical": 0,
            "alerts_sent": 0,
            "sample_logs": []
        }

        for feed_url in BROAD_NEWS_FEEDS:
            try:
                feed = feedparser.parse(feed_url, agent=BROWSER_USER_AGENT)
                if not feed.entries:
                    stats["feeds_empty"] += 1
                    logging.warning(f"Feed returned 0 entries: {feed_url}")
                    continue

                stats["feeds_ok"] += 1
                entries_limit = 6 if is_manual else 30

                for entry in feed.entries[:entries_limit]:
                    if is_manual and stats["articles_evaluated"] >= 45:
                        break

                    link = entry.get("link", "")
                    title = entry.get("title", "")
                    if not link:
                        continue

                    if not is_manual and is_link_processed(link):
                        continue

                    if not is_manual and is_title_processed(title):
                        stats["skipped_dup_title"] += 1
                        mark_link_processed(link)
                        continue

                    if not is_article_fresh(entry, max_age_hours=max_age):
                        if not is_manual:
                            mark_link_processed(link)
                        continue

                    stats["articles_evaluated"] += 1
                    summary = entry.get("summary", "")
                    content_text = f"{title}\n{summary}"

                    prompt = f"""
                    You are a senior hedge fund analyst filtering market-moving news (in English or Hebrew) for HIGH-CONVICTION BUY setups ONLY in US (NYSE/NASDAQ) and Israeli (TASE) stocks.
                    Be VERY selective to prevent false positives and alert spam.

                    Headline: "{title}"
                    Summary: "{summary}"

                    STRICT CLASSIFICATION & REJECTION RULES:
                    1. MARKET RESTRICTION: ONLY analyze companies traded on US exchanges (NYSE/NASDAQ) or Tel Aviv Stock Exchange (TASE, `.TA`). If foreign (.HK, .SS, .SZ, .L, .TO, etc.), set "is_relevant_trade" to false and "ticker" to null.
                    2. STRICT ENTITY MATCH ("company_name", "entity_match_confirmed"):
                       - Identify the EXACT primary company in the Headline.
                       - NEVER map a company to a different ticker with a similar name!
                       - Examples of mistakes to avoid: "Ari Real Estate" / "ארי נדל\"ן" is NOT Azrieli Group (AZRG.TA); "Isracard" / "ישראכרט" is NOT Delek Group (DLEKG.TA).
                       - If you are not 100% certain of the exact Yahoo Finance ticker for the primary company in the headline, set "entity_match_confirmed": false and "is_relevant_trade": false.
                    3. HEADLINE-FIRST SENTIMENT ("mixed_or_negative"):
                       - Evaluate the HEADLINE first! If the headline reports a cancellation, protest, setback, lawsuit, dilution, missed earnings, or lowered guidance — set "mixed_or_negative": true EVEN IF the summary mentions an older positive deal.
                    4. BINDING FACTS ONLY ("is_binding_fact"):
                       - Set "is_binding_fact": false (and reject!) for rumors, leaks, "in talks", "considering", "wants to buy", "on the way to a deal", "מגעים", "שוקלת", "רוצה לרכוש", "בדרך לעסקה".
                       - For biotech/pharma: reject early-stage announcements like "potential accelerated approval pathway" or "plans trial"; ONLY accept final FDA approvals, Phase 3 positive top-line results, or binding major pharma buyouts.
                       - For M&A: if the headline company is the ACQUIRER spending heavy cash/debt to buy another company or asset, be cautious and only approve if it's clearly accretive; otherwise score below 8.0.
                    5. EVENT TYPE ("event_type"):
                       - "breaking_catalyst": SIGNED/COMPLETED major contracts or defense orders with disclosed value, final FDA approval, Phase 3 trial success, or clearly positive binding strategic deal.
                       - "earnings_report": Quarterly/annual financial earnings releases (דוחות כספיים).
                       - "other": Routine commentary, analyst opinions, earnings previews, PR fluff, conferences, webinars, or general macro news.
                    6. TICKER IDENTIFICATION ("ticker"):
                       - US stocks: standard symbol (e.g., NVDA, AAPL, LMT).
                       - Israeli stocks (TASE): Yahoo Finance `.TA` ticker (e.g., אלביט מערכות -> ESLT.TA, טבע -> TEVA.TA, בנק לאומי -> LUMI.TA, הפועלים -> POLI.TA, נייס -> NICE.TA, אורמת -> ORA.TA, קמטק -> CAMT.TA, נובה -> NVMI.TA, אנלייט -> ENLT.TA, עזריאלי -> AZRG.TA, בזק -> BEZQ.TA, איי.סי.אל -> ICL.TA, אל על -> ELAL.TA, נקסט ויז'ן -> NXSN.TA, ארית -> ARYT.TA, דיסקונט -> DSCT.TA, מזרחי טפחות -> MZTF.TA, הפניקס -> PHOE.TA, הראל -> HARL.TA, כלל ביטוח -> CLIS.TA, מגדל -> MGDL.TA, שופרסל -> SAE.TA, ביג -> BIG.TA, מליסרון -> MLSR.TA, אמות -> AMOT.TA, גב-ים -> GVYM.TA, דלק -> DLEKG.TA, ניו-מד -> NWMD.TA, אנרג'יאן -> ENOG.TA, אלקטרה -> ELTR.TA, שפיר -> SPEN.TA, שיכון ובינוי -> SKBN.TA, חילן -> HLN.TA, מטריקס -> MTRX.TA, וואן טכנולוגיות -> ONE.TA, גילת -> GILT.TA, איתוראן -> ITRN.TA, פריורטק -> PRTC.TA, טאואר -> TSEM.TA, סאפיינס -> SPNS.TA, אודיוקודס -> AUDC.TA).
                    7. QUALITY SCORE ("quality_score", 1 to 10):
                       - 8.0-10.0: Rare, CLOSED/BINDING, undeniably material catalyst or clean earnings beat WITH raised guidance.
                       - Below 8.0: Non-binding talks, mixed headline, speculative biotech, PR fluff, or routine news.

                    Return ONLY valid JSON:
                    {{
                      "is_relevant_trade": true/false,
                      "company_name": "Exact company name from headline",
                      "entity_match_confirmed": true/false,
                      "is_binding_fact": true/false,
                      "event_type": "breaking_catalyst" or "earnings_report" or "other",
                      "ticker": "SYMBOL" or "SYMBOL.TA" or null,
                      "mixed_or_negative": true/false,
                      "strong_catalyst_or_guidance": true/false,
                      "quality_score": number_1_to_10,
                      "summary_hebrew": "ניתוח והסקה קצרים בעברית",
                      "recommendation_hebrew": "המלצה מפורטת בעברית"
                    }}
                    """

                    ai_response = analyze_with_ai(prompt)
                    if not is_manual:
                        mark_link_processed(link)
                        mark_title_processed(title)

                    if not ai_response:
                        stats["ai_failed"] += 1
                        continue

                    parsed = parse_ai_json(ai_response)
                    ticker = (parsed.get("ticker") or "").upper().strip()
                    event_type = parsed.get("event_type", "other")
                    score = float(parsed.get("quality_score", 0))
                    mixed = parsed.get("mixed_or_negative", True)
                    strong_catalyst = parsed.get("strong_catalyst_or_guidance", False)
                    entity_confirmed = parsed.get("entity_match_confirmed", False)
                    is_binding = parsed.get("is_binding_fact", False)

                    if not parsed.get("is_relevant_trade") or not ticker or mixed or event_type == "other":
                        stats["rejected_irrelevant"] += 1
                        if len(stats["sample_logs"]) < 6:
                            stats["sample_logs"].append(f"- סונן ({event_type}, ציון {score}): {title[:55]}...")
                        continue

                    if not entity_confirmed:
                        stats["rejected_entity_mismatch"] += 1
                        logging.info(f"Skipped unconfirmed entity match for {ticker}: {title[:60]}")
                        continue

                    if not is_binding:
                        stats["rejected_non_binding"] += 1
                        logging.info(f"Skipped non-binding rumor/talk for {ticker}: {title[:60]}")
                        continue

                    if not is_supported_market_ticker(ticker):
                        stats["rejected_foreign"] += 1
                        logging.info(f"Skipped foreign non-US/IL ticker: {ticker}")
                        continue

                    if event_type == "breaking_catalyst":
                        if score < MIN_NEWS_SCORE_CATALYST or not strong_catalyst:
                            stats["rejected_score"] += 1
                            continue
                        header_type = "🚨 **איתות חדשותי מובחר - עדיפות עליונה (קנייה)**"
                    elif event_type == "earnings_report":
                        if score < MIN_NEWS_SCORE_EARNINGS or not strong_catalyst:
                            stats["rejected_score"] += 1
                            continue
                        header_type = "📄 **איתות דוח כספי מובחר (קנייה)**"
                    else:
                        continue

                    if not is_manual and is_in_cooldown(ticker, hours=NEWS_COOLDOWN_HOURS):
                        stats["rejected_cooldown"] += 1
                        continue

                    market_status = check_market_status(ticker)
                    if not is_manual and not ALLOW_CLOSED_MARKET_ALERTS and "CLOSED" in market_status:
                        stats["rejected_closed"] += 1
                        logging.info(f"Skipped closed-market news alert for {ticker} ({market_status})")
                        continue

                    quote = get_live_quote_and_liquidity(ticker)
                    if not quote.get("valid"):
                        stats["rejected_liquidity"] += 1
                        continue

                    price = quote["live_price"]
                    gap_pct = quote["gap_percent"]
                    currency_sym = quote["currency_sym"]

                    # Anti-chasing: reject intraday spikes > MAX_POSITIVE_GAP_PCT (5%)
                    if gap_pct > MAX_POSITIVE_GAP_PCT:
                        stats["rejected_chasing"] += 1
                        logging.info(f"Skipped chasing spike for {ticker} (Gap: {gap_pct:+.2f}%)")
                        continue

                    # Reject "sell the news" reactions
                    if gap_pct < MIN_NEGATIVE_GAP_PCT:
                        stats["rejected_sell_news"] += 1
                        logging.info(f"Skipped sell-the-news drop for {ticker} (Gap: {gap_pct:+.2f}%)")
                        continue

                    # ATR-based dynamic risk & basic technical health check (RSI <= 70)
                    tech_ctx = get_news_technical_context(ticker, price)
                    curr_rsi = tech_ctx.get("rsi", 55.0)
                    curr_sma50 = tech_ctx.get("sma50", price)

                    if curr_rsi > MAX_RSI_FOR_NEWS or (curr_sma50 > 0 and price < curr_sma50 * MIN_SMA50_RATIO_FOR_NEWS):
                        stats["rejected_technical"] += 1
                        logging.info(f"Skipped news alert for {ticker} due to tech filter (RSI={curr_rsi:.1f}, price vs SMA50)")
                        continue

                    risk_pct = tech_ctx.get("risk_pct", 4.5)
                    tp1_pct = risk_pct * 2.0
                    tp2_pct = risk_pct * 3.0

                    sl = smart_round(price * (1 - risk_pct / 100.0))
                    tp1 = smart_round(price * (1 + tp1_pct / 100.0))
                    tp2 = smart_round(price * (1 + tp2_pct / 100.0))
                    tv_url = get_tradingview_url(ticker)

                    safe_title = clean_md(title)
                    safe_summary = clean_md(parsed.get("summary_hebrew", ""))
                    safe_rec = clean_md(parsed.get("recommendation_hebrew", ""))

                    gap_note = f" (שינוי יומי: {gap_pct:+.2f}%)" if abs(gap_pct) >= 0.1 else ""
                    closed_note = "\n🕒 *השוק סגור כעת – התראת מעקב בלבד (נשלחה מסריקה ידנית).*" if "CLOSED" in market_status else ""

                    msg = (
                        f"{header_type}\n"
                        f"**מניה:** {ticker} | **ציון AI:** {score}/10 🔥\n"
                        f"**מצב שוק:** {market_status}{gap_note} | **RSI:** {curr_rsi:.0f}\n"
                        f"**כותרת/דיווח:** {safe_title}\n\n"
                        f"💡 **ניתוח והסקה:**\n{safe_summary}\n\n"
                        f"📌 **המלצת קנייה:** {safe_rec}"
                        f"{closed_note}\n\n"
                        f"🎯 **פרמטרי פוזיציה (BUY - מותאם ATR):**\n"
                        f"• מחיר כניסה חי משוער: {format_price(price, currency_sym)}\n"
                        f"• Stop Loss ({risk_pct:.1f}%): {format_price(sl, currency_sym)}\n"
                        f"• Target 1 ({tp1_pct:.1f}%): {format_price(tp1, currency_sym)} *(מימוש 50% והעלאת סטופ לכניסה)*\n"
                        f"• Target 2 ({tp2_pct:.1f}%): {format_price(tp2, currency_sym)}"
                    )

                    markup = InlineKeyboardMarkup()
                    markup.add(
                        InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_{ticker}_{price}_{sl}_{'AG' if quote['is_agorot'] else 'BASE'}"),
                        InlineKeyboardButton("📈 TradingView", url=tv_url)
                    )

                    target_chat = manual_chat_id or TELEGRAM_CHAT_ID
                    if bot and target_chat:
                        bot.send_message(target_chat, msg, parse_mode="Markdown", reply_markup=markup)
                        log_alert_history(
                            source="news", ticker=ticker, event_type=event_type,
                            quality_score=score, entry_price=price, sl_price=sl,
                            tp1_price=tp1, tp2_price=tp2, currency=currency_sym,
                            gap_percent=gap_pct, rsi=curr_rsi, summary_hebrew=safe_summary
                        )
                        if not is_manual:
                            set_cooldown(ticker)
                        stats["alerts_sent"] += 1
                        logging.info(f"Sent {event_type} alert for {ticker} (Score: {score}, Risk: {risk_pct:.1f}%, Gap: {gap_pct:.2f}%)")

            except Exception as e:
                logging.error(f"Error processing feed {feed_url}: {e}")

        logging.info(f"Finished News Scan. Stats: {stats}")

        if is_manual and bot:
            samples_text = "\n".join(stats["sample_logs"]) if stats["sample_logs"] else "אין דוגמאות סינון"
            report_msg = (
                f"📋 דוח בקרת סריקת חדשות ידנית (ארה\"ב + ישראל - {int(max_age)} שעות אחרונות):\n\n"
                f"• פידים תקינים שנטענו: {stats['feeds_ok']} מתוך {len(BROAD_NEWS_FEEDS)}\n"
                f"• כתבות טריות שנותחו ע\"י AI: {stats['articles_evaluated']}\n"
                f"• כותרות כפולות שנחסמו לפני AI: {stats['skipped_dup_title']}\n"
                f"• התראות חדשותיות שנשלחו: {stats['alerts_sent']}\n\n"
                f"🔍 פירוט סינונים:\n"
                f"• כתבות כלליות / PR / לא רלוונטיות: {stats['rejected_irrelevant']}\n"
                f"• חוסר התאמת ישות/טיקר: {stats['rejected_entity_mismatch']}\n"
                f"• ידיעות לא מחייבות (מגעים/שמועות): {stats['rejected_non_binding']}\n"
                f"• מניות זרות שנחסמו: {stats['rejected_foreign']}\n"
                f"• ציון איכות נמוך מהסף ({MIN_NEWS_SCORE_CATALYST}): {stats['rejected_score']}\n"
                f"• נחסמו עקב שוק סגור / חג: {stats['rejected_closed']}\n"
                f"• פני-סטוקס / נזילות נמוכה: {stats['rejected_liquidity']}\n"
                f"• נחסמו עקב זינוק יומי (>{MAX_POSITIVE_GAP_PCT}%): {stats['rejected_chasing']}\n"
                f"• נחסמו עקב ירידה למרות חדשות (<{MIN_NEGATIVE_GAP_PCT}%): {stats['rejected_sell_news']}\n"
                f"• נחסמו עקב סינון טכני (RSI>{MAX_RSI_FOR_NEWS}/SMA50): {stats['rejected_technical']}\n"
                f"• שגיאות חיבור למנוע AI: {stats['ai_failed']}\n\n"
                f"📝 דוגמאות לכותרות שנסרקו וסוננו:\n{samples_text}"
            )
            bot.send_message(manual_chat_id, report_msg)
    finally:
        NEWS_SCAN_LOCK.release()


# ==========================================
# 4. ENHANCED TECHNICAL WATCHLIST SCANNER
# ==========================================

def scan_watchlist_technical(manual_chat_id=None):
    """Enhanced MA20 Pullback Scanner."""
    is_manual = manual_chat_id is not None
    logging.info(f"Starting Enhanced Technical Watchlist Scan (Manual={is_manual})...")
    sent_count = 0

    for ticker in WATCHLIST:
        try:
            if not is_manual and is_in_cooldown(ticker, hours=TECH_COOLDOWN_HOURS):
                continue

            market_status = check_market_status(ticker)
            if "CLOSED" in market_status:
                continue

            if is_earnings_within_days(ticker, days=3):
                continue

            quote = get_live_quote_and_liquidity(ticker)
            if not quote.get("valid"):
                continue

            price = quote["live_price"]
            avg_vol_20d = quote["avg_volume_20d"]
            currency_sym = quote["currency_sym"]

            df = yf.download(ticker, period="75d", interval="1d", progress=False)
            if df.empty or len(df) < 35:
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df['SMA20'] = ta.sma(df['Close'], length=20)
            df['SMA40'] = ta.sma(df['Close'], length=40)
            df['SMA50'] = ta.sma(df['Close'], length=50)
            df['RSI'] = ta.rsi(df['Close'], length=14)
            df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)

            curr_sma20 = float(df['SMA20'].iloc[-1])
            prev_sma20_5d = float(df['SMA20'].iloc[-6])
            curr_sma40 = float(df['SMA40'].iloc[-1]) if 'SMA40' in df and not pd.isna(df['SMA40'].iloc[-1]) else curr_sma20
            curr_sma50 = float(df['SMA50'].iloc[-1]) if 'SMA50' in df and not pd.isna(df['SMA50'].iloc[-1]) else curr_sma20
            curr_rsi = float(df['RSI'].iloc[-1]) if not pd.isna(df['RSI'].iloc[-1]) else 55.0
            curr_atr = float(df['ATR'].iloc[-1]) if not pd.isna(df['ATR'].iloc[-1]) else (price * 0.025)

            trend_ok = (curr_sma20 > curr_sma40 or curr_sma20 > curr_sma50) and (curr_sma20 > prev_sma20_5d)
            if not trend_ok:
                continue

            dist_percent = ((price - curr_sma20) / curr_sma20) * 100
            if not (0.0 <= dist_percent <= 1.5):
                continue

            if not (45.0 <= curr_rsi <= 65.0):
                continue

            open_price = float(df['Open'].iloc[-1])
            high_price = float(df['High'].iloc[-1])
            low_price = float(df['Low'].iloc[-1])
            close_price = float(df['Close'].iloc[-1])
            curr_volume = float(df['Volume'].iloc[-1])

            body = abs(close_price - open_price)
            lower_shadow = min(open_price, close_price) - low_price

            is_hammer = (lower_shadow >= 2 * body) and (low_price <= curr_sma20 * 1.005)
            is_strong_green = (close_price > open_price) and (close_price >= (high_price + open_price) / 2)

            if not (is_hammer or is_strong_green):
                continue

            session_pace = get_intraday_volume_pace(ticker)
            expected_vol_so_far = avg_vol_20d * session_pace
            rvol = curr_volume / expected_vol_so_far if expected_vol_so_far > 0 else 1.0

            if rvol < 1.1:
                continue

            atr_stop = price - (1.5 * curr_atr)
            sma_stop = curr_sma20 * 0.992
            raw_sl = min(atr_stop, sma_stop)

            min_sl_price = price * 0.945
            max_sl_price = price * 0.970

            sl_price = smart_round(max(min_sl_price, min(max_sl_price, raw_sl)))
            if sl_price >= curr_sma20:
                continue

            risk_pct = ((price - sl_price) / price) * 100
            tp1_pct = risk_pct * 2.0
            tp2_pct = risk_pct * 3.0

            tp1_price = smart_round(price * (1 + tp1_pct / 100))
            tp2_price = smart_round(price * (1 + tp2_pct / 100))

            tv_url = get_tradingview_url(ticker)
            pattern_desc = "נר פטיש" if is_hammer else "נר ירוק חזק עקב נגיעה ב-MA20"

            msg = (
                f"🎯 **התראת כניסה: אסטרטגיית שייטת ממוצע 20**\n"
                f"**מניה:** {ticker} | **עוצמה:** HIGH 🔥\n"
                f"**מצב שוק:** {market_status}\n\n"
                f"💡 **ניתוח והסקה:**\n"
                f"• מיקום ממוצע 20: {format_price(curr_sma20, currency_sym)} (מרחק: {dist_percent:.2f}% | שיפוע עולה)\n"
                f"• תבנית שנצפתה: {pattern_desc} (נפח יחסי: {rvol:.1f}x | RSI: {curr_rsi:.0f})\n"
                f"• בדיקת סטופ לוס ({risk_pct:.1f}% מותאם ATR): {format_price(sl_price, currency_sym)} (מתחת לתמיכת MA20)\n\n"
                f"📌 **המלצת קנייה:** כניסה מומלצת על בסיס נגיעה ואישור תמיכה ב-MA20.\n\n"
                f"🎯 **פרמטרי פוזיציה (BUY):**\n"
                f"• מחיר כניסה משוער: {format_price(price, currency_sym)}\n"
                f"• Stop Loss ({risk_pct:.1f}%): {format_price(sl_price, currency_sym)}\n"
                f"• Target 1 ({tp1_pct:.1f}%): {format_price(tp1_price, currency_sym)} *(מימוש 50% והעלאת סטופ לכניסה)*\n"
                f"• Target 2 ({tp2_pct:.1f}%): {format_price(tp2_price, currency_sym)}"
            )

            markup = InlineKeyboardMarkup()
            markup.add(
                InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_{ticker}_{price}_{sl_price}_{'AG' if quote['is_agorot'] else 'BASE'}"),
                InlineKeyboardButton("📈 TradingView", url=tv_url)
            )

            target_chat = manual_chat_id or TELEGRAM_CHAT_ID
            if bot and target_chat:
                bot.send_message(target_chat, msg, parse_mode="Markdown", reply_markup=markup)
                log_alert_history(
                    source="tech", ticker=ticker, event_type="ma20_pullback",
                    quality_score=0.0, entry_price=price, sl_price=sl_price,
                    tp1_price=tp1_price, tp2_price=tp2_price, currency=currency_sym,
                    gap_percent=quote["gap_percent"], rsi=curr_rsi, summary_hebrew=pattern_desc
                )
                if not is_manual:
                    set_cooldown(ticker)
                sent_count += 1

        except Exception as e:
            logging.error(f"Error scanning ticker {ticker}: {e}")

    logging.info("Finished Enhanced Technical Watchlist Scan.")
    if is_manual and bot:
        bot.send_message(manual_chat_id, f"✅ סריקה טכנית ידנית הסתיימה. נמצאו ונשלחו {sent_count} איתותים.")


# ==========================================
# 5. TELEGRAM INTERACTIVE HANDLERS (NON-BLOCKING)
# ==========================================

def run_demo_us(chat_id):
    sample_title = "NVIDIA Announces Major Expansion of AI Data Center Partnerships and Sovereign AI Infrastructure Contracts"
    prompt = f"""
    Analyze this breaking news headline for a stock trading alert: "{sample_title}"
    Return ONLY valid JSON:
    {{
      "ticker": "NVDA",
      "quality_score": 9.0,
      "summary_hebrew": "אנבידיה מודיעה על הרחבה משמעותית של שיתופי פעולה וחוזי תשתית AI למרכזי נתונים.",
      "recommendation_hebrew": "מומנטום חיובי חזק בעקבות חוזים חדשים; מתאים למעקב וכניסה מבוקרת."
    }}
    """
    ai_res = analyze_with_ai(prompt)
    if not ai_res:
        bot.send_message(chat_id, "❌ שגיאה: אף מנוע AI (OpenAI/Gemini/Groq) לא החזיר תשובה! בדוק את מפתחות ה-API ב-Render.")
        return

    quote = get_live_quote_and_liquidity("NVDA")
    if not quote.get("valid"):
        bot.send_message(chat_id, "❌ שגיאה בשליפת מחיר חי עבור NVDA מ-Yahoo Finance.")
        return

    price = quote["live_price"]
    tech_ctx = get_news_technical_context("NVDA", price)
    risk_pct = tech_ctx.get("risk_pct", 4.0)
    sl = smart_round(price * (1 - risk_pct / 100.0))
    tp1 = smart_round(price * (1 + risk_pct * 2 / 100.0))
    tp2 = smart_round(price * (1 + risk_pct * 3 / 100.0))
    market_status = check_market_status("NVDA")

    msg = (
        f"🧪 **[בדיקת מערכת ארה\"ב] איתות חדשותי מובחר (קנייה)**\n"
        f"**מניה:** NVDA | **ציון AI:** 9.0/10 🔥\n"
        f"**מצב שוק:** {market_status}\n"
        f"**כותרת/דיווח:** {sample_title}\n\n"
        f"💡 **ניתוח והסקה:**\nהמערכת הצליחה להתחבר למנוע ה-AI, לשלוף מחיר שוק חי ולחשב סטופ דינמי מבוסס ATR.\n\n"
        f"🎯 **פרמטרי פוזיציה (BUY - מותאם ATR):**\n"
        f"• מחיר כניסה חי משוער: {format_price(price, '$')}\n"
        f"• Stop Loss ({risk_pct:.1f}%): {format_price(sl, '$')}\n"
        f"• Target 1 ({risk_pct * 2:.1f}%): {format_price(tp1, '$')}\n"
        f"• Target 2 ({risk_pct * 3:.1f}%): {format_price(tp2, '$')}"
    )
    markup = InlineKeyboardMarkup()
    markup.add(
        InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_NVDA_{price}_{sl}_BASE"),
        InlineKeyboardButton("📈 TradingView", url=get_tradingview_url("NVDA"))
    )
    bot.send_message(chat_id, msg, parse_mode="Markdown", reply_markup=markup)

def run_demo_il(chat_id):
    sample_title = "אלביט מערכות זכתה בחוזה ענק בהיקף של כ-600 מיליון דולר לאספקת מערכות הגנה מתקדמות"
    prompt = f"""
    Analyze this Hebrew breaking news headline for an Israeli stock trading alert: "{sample_title}"
    Map the Israeli company to its Yahoo Finance .TA ticker and return ONLY valid JSON:
    {{
      "ticker": "ESLT.TA",
      "quality_score": 9.2,
      "summary_hebrew": "אלביט מערכות מדווחת על זכייה בחוזה משמעותי המחזק את צבר ההזמנות הביטחוני.",
      "recommendation_hebrew": "קטליזטור חיובי מובהק במניית אלביט בתל אביב."
    }}
    """
    ai_res = analyze_with_ai(prompt)
    if not ai_res:
        bot.send_message(chat_id, "❌ שגיאה: אף מנוע AI לא החזיר תשובה.")
        return

    parsed = parse_ai_json(ai_res)
    ticker = (parsed.get("ticker") or "ESLT.TA").upper().strip()

    quote = get_live_quote_and_liquidity(ticker)
    if not quote.get("valid"):
        bot.send_message(chat_id, f"❌ שגיאה בשליפת מחיר חי עבור {ticker} מ-Yahoo Finance.")
        return

    price = quote["live_price"]
    currency_sym = quote["currency_sym"]
    tech_ctx = get_news_technical_context(ticker, price)
    risk_pct = tech_ctx.get("risk_pct", 4.0)
    sl = smart_round(price * (1 - risk_pct / 100.0))
    tp1 = smart_round(price * (1 + risk_pct * 2 / 100.0))
    tp2 = smart_round(price * (1 + risk_pct * 3 / 100.0))
    market_status = check_market_status(ticker)

    il_summary = parsed.get('summary_hebrew', 'זיהוי מוצלח של חברה ישראלית מכותרת בעברית ושליפת מחיר בבורסת תל אביב.')
    msg = (
        f"🧪 **[בדיקת מערכת ישראל] איתות חדשותי מובחר (קנייה)**\n"
        f"**מניה:** {ticker} | **ציון AI:** {parsed.get('quality_score', 9.0)}/10 🔥\n"
        f"**מצב שוק:** {market_status}\n"
        f"**כותרת/דיווח:** {sample_title}\n\n"
        f"💡 **ניתוח והסקה:**\n{il_summary}\n\n"
        f"🎯 **פרמטרי פוזיציה (BUY - מותאם ATR):**\n"
        f"• מחיר כניסה חי משוער: {format_price(price, currency_sym)}\n"
        f"• Stop Loss ({risk_pct:.1f}%): {format_price(sl, currency_sym)}\n"
        f"• Target 1 ({risk_pct * 2:.1f}%): {format_price(tp1, currency_sym)}\n"
        f"• Target 2 ({risk_pct * 3:.1f}%): {format_price(tp2, currency_sym)}"
    )
    markup = InlineKeyboardMarkup()
    markup.add(
        InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_{ticker}_{price}_{sl}_{'AG' if quote['is_agorot'] else 'BASE'}"),
        InlineKeyboardButton("📈 TradingView", url=get_tradingview_url(ticker))
    )
    bot.send_message(chat_id, msg, parse_mode="Markdown", reply_markup=markup)


if bot:
    @bot.callback_query_handler(func=lambda call: call.data.startswith("calc_"))
    def handle_calc_risk(call):
        try:
            parts = call.data.split("_")
            ticker = parts[1]
            price = float(parts[2])
            sl = float(parts[3])
            unit_flag = parts[4] if len(parts) > 4 else ("AG" if ticker.endswith(".TA") and price >= 500 else "BASE")
            currency_sym = "אג'" if unit_flag == "AG" else ("₪" if ticker.endswith(".TA") else "$")

            msg = bot.send_message(
                call.message.chat.id,
                f"📊 **חישוב גודל פוזיציה עבור {ticker}**\n"
                f"מחיר כניסה: {format_price(price, currency_sym)} | סטופ לוס: {format_price(sl, currency_sym)}\n\n"
                f"אנא הקלד את סכום הסיכון הכספי שברצונך לסכן (ביחידות המטבע של המניה: {currency_sym}):"
            )
            bot.register_next_step_handler(msg, process_risk_amount, ticker, price, sl, currency_sym)
        except Exception as e:
            logging.error(f"Callback error: {e}")

    def process_risk_amount(message, ticker, price, sl, currency_sym):
        try:
            risk_amount = float(message.text.strip())
            risk_per_share = price - sl

            if risk_per_share <= 0:
                bot.reply_to(message, "שגיאה בחישוב: מחיר הסטופ לוס חייב להיות נמוך ממחיר הכניסה.")
                return

            shares = int(risk_amount / risk_per_share)
            total_position = shares * price
            potential_profit_2r = shares * (risk_per_share * 2)

            res_msg = (
                f"🧮 **תוצאות חישוב סיכון ל-{ticker}:**\n\n"
                f"• סכום סיכון מבוקש: {format_price(risk_amount, currency_sym)}\n"
                f"• כמות מניות לקנייה: **{shares}** מניות\n"
                f"• שווי פוזיציה כולל: {format_price(total_position, currency_sym)}\n"
                f"• רווח פוטנציאלי ביעד 1 (יחס 1:2): {format_price(potential_profit_2r, currency_sym)}"
            )
            bot.send_message(message.chat.id, res_msg, parse_mode="Markdown")
        except ValueError:
            bot.reply_to(message, "נא להזין מספר תקין בלבד.")
        except Exception as e:
            logging.error(f"Risk calculation error: {e}")

    @bot.message_handler(commands=['start', 'status'])
    def cmd_start_or_status(message):
        bot.reply_to(
            message,
            "🤖 PazPSTrading Bot v3.6 (Holiday Calendar + Entity Validation + Anti-Chasing) פעיל ומוכן!\n\n"
            "פקודות בקרה זמינות:\n"
            "• /test_news - סריקת חדשות ידנית ברקע + דוח אבחון מפורט\n"
            "• /test_tech - סריקה טכנית ידנית ברקע\n"
            "• /test_news_demo - סימולציה למניה אמריקאית (NVDA)\n"
            "• /test_news_demo_il - סימולציה למניה ישראלית (ESLT.TA)"
        )

    @bot.message_handler(commands=['test_news'])
    def cmd_test_news(message):
        bot.reply_to(message, "🔍 מריץ סריקת חדשות ידנית ברקע (המתן כ-30-45 שניות לדוח סיכום)...")
        threading.Thread(target=scan_breaking_news_events, args=(message.chat.id,), daemon=True).start()

    @bot.message_handler(commands=['test_news_demo'])
    def cmd_test_news_demo(message):
        bot.reply_to(message, "🧪 מריץ סימולציה לשוק האמריקאי (NVDA)...")
        threading.Thread(target=run_demo_us, args=(message.chat.id,), daemon=True).start()

    @bot.message_handler(commands=['test_news_demo_il'])
    def cmd_test_news_demo_il(message):
        bot.reply_to(message, "🧪 מריץ סימולציה לשוק הישראלי (ESLT.TA)...")
        threading.Thread(target=run_demo_il, args=(message.chat.id,), daemon=True).start()

    @bot.message_handler(commands=['test_tech'])
    def cmd_test_tech(message):
        bot.reply_to(message, "📊 מריץ סריקה טכנית ידנית ברקע...")
        threading.Thread(target=scan_watchlist_technical, args=(message.chat.id,), daemon=True).start()


# ==========================================
# 6. FLASK WEBHOOK & SCHEDULER SETUP
# ==========================================

@app.route("/", methods=["GET"])
def index():
    return "PazPSTrading Bot v3.6 (Holiday Calendar + Entity Validation + Anti-Chasing) is running smoothly!", 200

@app.route("/set_webhook", methods=["GET"])
def set_webhook_route():
    if bot and RENDER_EXTERNAL_URL:
        webhook_url = f"{RENDER_EXTERNAL_URL}/webhook"
        bot.remove_webhook()
        bot.set_webhook(url=webhook_url)
        return f"Webhook successfully set to {webhook_url}", 200
    return "Failed to set Webhook", 400

@app.route("/webhook", methods=["POST"])
def webhook():
    if request.headers.get('content-type') == 'application/json':
        json_string = request.get_data().decode('utf-8')
        update = telebot.types.Update.de_json(json_string)

        # Deduplicate Telegram update_id to prevent Webhook retry loops
        with UPDATE_LOCK:
            if update.update_id in PROCESSED_UPDATE_IDS:
                return '', 200
            PROCESSED_UPDATE_IDS.add(update.update_id)
            if len(PROCESSED_UPDATE_IDS) > 1000:
                PROCESSED_UPDATE_IDS.clear()

        if bot:
            bot.process_new_updates([update])
        return '', 200
    return 'Invalid', 400


scheduler = BackgroundScheduler(timezone=pytz.utc)
if not scheduler.running:
    scheduler.add_job(scan_breaking_news_events, 'interval', minutes=15)
    scheduler.add_job(scan_watchlist_technical, 'interval', minutes=30)
    scheduler.start()

if bot and RENDER_EXTERNAL_URL:
    try:
        webhook_url = f"{RENDER_EXTERNAL_URL}/webhook"
        bot.remove_webhook()
        bot.set_webhook(url=webhook_url)
    except Exception as e:
        logging.error(f"Error registering Webhook: {e}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
