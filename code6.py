import os
import re
import json
import time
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
    """Initializes SQLite tables so state survives Render server restarts."""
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
        # Cleanup records older than 7 days
        cutoff = time.time() - (7 * 86400)
        c.execute('DELETE FROM processed_links WHERE processed_ts < ?', (cutoff,))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"SQLite init error: {e}")

init_db()

def is_in_cooldown(ticker: str, hours: int = 24) -> bool:
    """Checks if ticker was alerted within the last N hours."""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('SELECT last_sent_ts FROM ticker_cooldowns WHERE ticker = ?', (ticker,))
        row = c.fetchone()
        conn.close()
        if row:
            if (time.time() - row[0]) < (hours * 3600):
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
                temperature=0.2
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
                temperature=0.2
            )
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"Groq API error: {e}.")

    logging.error("ALL AI providers failed to return a response!")
    return ""


# ==========================================
# 2. MARKET HOURS, LIVE PRICE & SAFETY CHECKS
# ==========================================

def is_supported_market_ticker(ticker: str) -> bool:
    """Allows ONLY US stocks (no dot suffix, or class shares like BRK-B/BRK.B) and Israeli stocks (.TA)."""
    if not ticker:
        return False
    if ticker.endswith(".TA"):
        return True
    # Reject foreign exchange suffixes like .HK, .SS, .SZ, .L, .TO, .AX, .DE, etc.
    if "." in ticker:
        # Allow rare US class shares like BRK.B
        parts = ticker.split(".")
        if len(parts) == 2 and parts[1] in ["A", "B"] and parts[0].isalpha():
            return True
        return False
    # Reject pure numeric foreign codes (e.g. 9669, 0700)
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
    now_il = datetime.datetime.now(TZ_IL)
    weekday = now_il.weekday()

    if ticker.endswith(".TA"):
        if weekday in [6, 0, 1, 2, 3]:
            current_time = now_il.time()
            if datetime.time(10, 0) <= current_time <= datetime.time(17, 25):
                return "Israel (TASE) (OPEN)"
        return "Israel (TASE) (CLOSED)"
    else:
        now_us = datetime.datetime.now(TZ_US)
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

def get_live_quote_and_liquidity(ticker: str) -> dict:
    """
    Fetches live price (including extended hours), previous close, gap %,
    and 20-day average liquidity.
    """
    try:
        t_obj = yf.Ticker(ticker)
        hist = t_obj.history(period="25d")
        if hist.empty or len(hist) < 5:
            return {"valid": False}

        avg_volume_20d = float(hist['Volume'].tail(20).mean())
        prev_close = float(hist['Close'].iloc[-2]) if len(hist) >= 2 else float(hist['Close'].iloc[-1])
        live_price = float(hist['Close'].iloc[-1])

        # Try fetching real-time / extended hours price via fast_info
        try:
            fast = t_obj.fast_info
            if hasattr(fast, 'last_price') and fast.last_price and fast.last_price > 0:
                live_price = float(fast.last_price)
            if hasattr(fast, 'previous_close') and fast.previous_close and fast.previous_close > 0:
                prev_close = float(fast.previous_close)
        except Exception:
            pass

        # Minimum daily liquidity threshold ($500k for US, ₪500k for TASE)
        daily_liquidity = live_price * avg_volume_20d
        if daily_liquidity < 500000:
            return {"valid": False}

        gap_percent = ((live_price - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

        return {
            "valid": True,
            "live_price": live_price,
            "prev_close": prev_close,
            "gap_percent": gap_percent,
            "avg_volume_20d": avg_volume_20d,
            "liquidity": daily_liquidity
        }
    except Exception as e:
        logging.error(f"Quote/liquidity error for {ticker}: {e}")
        return {"valid": False}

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
        return True  # Allow if feed doesn't provide timestamp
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
        total_minutes = 445.0  # 10:00 to 17:25
        elapsed = (now_il - start).total_seconds() / 60.0
    else:
        now_us = datetime.datetime.now(TZ_US)
        start = now_us.replace(hour=9, minute=30, second=0, microsecond=0)
        total_minutes = 390.0  # 09:30 to 16:00
        elapsed = (now_us - start).total_seconds() / 60.0

    if elapsed <= 15:
        return 1.0  # Too early in session to penalize volume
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

def scan_breaking_news_events(manual_chat_id=None):
    """
    Two-Tier News Scanner (US + Israeli Feeds ONLY) with Diagnostics:
    - Tier 1 (Top Priority): Contracts, FDA/Medical trials, Defense/Security tensions, Geopolitics, Leadership/M&A (Score >= 6.5).
    - Tier 2 (Strict Secondary Priority): Exceptional Actual Earnings Reports (Score >= 8.0, no mixed signals, strong guidance).
    - Strictly filters ONLY US (NYSE/NASDAQ) and Israeli (TASE .TA) tickers.
    """
    is_manual = manual_chat_id is not None
    logging.info(f"Starting Two-Tier Breaking News & Earnings Scan (Manual={is_manual})...")

    # In manual test mode, look back 36 hours (catches Friday US / Thursday IL news on weekends)
    max_age = 36.0 if is_manual else 12.0

    stats = {
        "feeds_ok": 0,
        "feeds_empty": 0,
        "articles_evaluated": 0,
        "ai_failed": 0,
        "rejected_irrelevant": 0,
        "rejected_foreign": 0,
        "rejected_score": 0,
        "rejected_cooldown": 0,
        "rejected_liquidity": 0,
        "rejected_chasing": 0,
        "alerts_sent": 0,
        "sample_logs": []
    }

    for feed_url in BROAD_NEWS_FEEDS:
        try:
            # Pass browser User-Agent so Globes, Calcalist & Yahoo don't block the request
            feed = feedparser.parse(feed_url, agent=BROWSER_USER_AGENT)
            if not feed.entries:
                stats["feeds_empty"] += 1
                logging.warning(f"Feed returned 0 entries: {feed_url}")
                continue

            stats["feeds_ok"] += 1
            # In manual test mode, inspect top 6 fresh articles per feed (up to 50 total) across both US & IL feeds
            entries_limit = 6 if is_manual else 30

            for entry in feed.entries[:entries_limit]:
                if is_manual and stats["articles_evaluated"] >= 50:
                    break

                link = entry.get("link", "")
                if not link:
                    continue

                if not is_manual and is_link_processed(link):
                    continue

                if not is_article_fresh(entry, max_age_hours=max_age):
                    if not is_manual:
                        mark_link_processed(link)
                    continue

                stats["articles_evaluated"] += 1
                title = entry.get("title", "")
                summary = entry.get("summary", "")
                content_text = f"{title}\n{summary}"

                prompt = f"""
                You are a senior hedge fund analyst categorizing and filtering market-moving news (in English or Hebrew) for high-probability BUY setups ONLY in US (NYSE/NASDAQ) and Israeli (TASE) stocks.
                Analyze the following news item:

                Headline/Content: "{content_text}"

                CLASSIFICATION & RULES:
                1. MARKET RESTRICTION: ONLY analyze companies traded on US exchanges (NYSE/NASDAQ) or Tel Aviv Stock Exchange (TASE, `.TA`). If the company is traded on Hong Kong (.HK), China (.SS/.SZ), London (.L), Canada (.TO), or any other foreign exchange, set "is_relevant_trade" to false and "ticker" to null.
                2. EVENT TYPE ("event_type"):
                   - "breaking_catalyst": Major contracts/deals (חוזים ועסקאות ענק), medical/clinical trial results, FDA approvals, defense/security developments (תעשיות ביטחוניות / מתיחות ביטחונית), geopolitical developments, M&A (מיזוגים ורכישות), strategic partnerships, major executive/CEO announcements, or major positive company catalysts.
                   - "earnings_report": Quarterly/annual financial earnings releases (דוחות כספיים).
                   - "other": Routine commentary, analyst opinions, earnings previews ("what to expect"), or general macro news without a clear actionable stock.
                3. PREVIEW FILTER: If this is an earnings preview or prediction before a report, classify as "other" and set "is_relevant_trade" to false.
                4. TICKER IDENTIFICATION ("ticker"):
                   - For US stocks, use standard symbol (e.g., NVDA, AAPL, LMT).
                   - For Israeli companies traded on Tel Aviv Stock Exchange (TASE), map the Hebrew/English company name to its Yahoo Finance `.TA` ticker (e.g., אלביט מערכות -> ESLT.TA, טבע -> TEVA.TA, בנק לאומי -> LUMI.TA, הפועלים -> POLI.TA, נייס -> NICE.TA, אורמת -> ORA.TA, קמטק -> CAMT.TA, נובה -> NVMI.TA, אנלייט -> ENLT.TA, עזריאלי -> AZRG.TA, בזק -> BEZQ.TA, איי.סי.אל -> ICL.TA, אל על -> ELAL.TA, נקסט ויז'ן -> NXSN.TA, ארית -> ARYT.TA, דיסקונט -> DSCT.TA, מזרחי טפחות -> MZTF.TA, הפניקס -> PHOE.TA, הראל -> HARL.TA, כלל ביטוח -> CLIS.TA, מגדל -> MGDL.TA, שופרסל -> SAE.TA, ביג -> BIG.TA, מליסרון -> MLSR.TA, אמות -> AMOT.TA, גב-ים -> GVYM.TA, דלק -> DLEKG.TA, ניו-מד -> NWMD.TA, אנרג'יאן -> ENOG.TA, אלקטרה -> ELTR.TA, שפיר -> SPEN.TA, שיכון ובינוי -> SKBN.TA, חילן -> HLN.TA, מטריקס -> MTRX.TA, וואן טכנולוגיות -> ONE.TA, גילת -> GILT.TA, איתוראן -> ITRN.TA, פריורטק -> PRTC.TA, טאואר -> TSEM.TA, סאפיינס -> SPNS.TA, אודיוקודס -> AUDC.TA).
                   - If it's a dual-listed Israeli company and the news is from an Israeli source, prefer the `.TA` ticker (or US ticker if clearly US-focused).
                5. MIXED SIGNALS ("mixed_or_negative"): True if the news is negative for the stock or has major caveats (e.g., missed revenue, lowered guidance, trial failure, lawsuit, regulatory fine).
                6. GUIDANCE / CATALYST STRENGTH ("strong_catalyst_or_guidance"): True if guidance was raised OR the non-earnings catalyst is significant and concrete.
                7. QUALITY SCORE ("quality_score", 1 to 10):
                   - For "breaking_catalyst": 6.5-10.0 = concrete positive catalyst affecting a specific stock (contract win, successful trial, defense demand, strategic leadership return, major partnership).
                   - For "earnings_report": 8.0-10.0 = clean beats WITH raised guidance or strong outperformance. Anything routine/minor/mixed must score <= 7.5.

                Return ONLY valid JSON:
                {{
                  "is_relevant_trade": true/false,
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

                if not ai_response:
                    stats["ai_failed"] += 1
                    continue

                parsed = parse_ai_json(ai_response)
                ticker = (parsed.get("ticker") or "").upper().strip()
                event_type = parsed.get("event_type", "other")
                score = float(parsed.get("quality_score", 0))
                mixed = parsed.get("mixed_or_negative", True)
                strong_catalyst = parsed.get("strong_catalyst_or_guidance", False)

                if not parsed.get("is_relevant_trade") or not ticker or mixed or event_type == "other":
                    stats["rejected_irrelevant"] += 1
                    if len(stats["sample_logs"]) < 6:
                        stats["sample_logs"].append(f"- סונן ({event_type}, ציון {score}): {title[:55]}...")
                    continue

                # Hard block on non-US / non-Israeli stocks (e.g., .HK, .SS, .L)
                if not is_supported_market_ticker(ticker):
                    stats["rejected_foreign"] += 1
                    logging.info(f"Skipped foreign non-US/IL ticker: {ticker}")
                    continue

                if event_type == "breaking_catalyst":
                    if score < 6.5:
                        stats["rejected_score"] += 1
                        logging.info(f"Skipped Tier-1 Catalyst {ticker}: Score={score} (< 6.5)")
                        continue
                    header_type = "🚨 **איתות חדשותי מתפרץ - עדיפות עליונה (קנייה)**"
                elif event_type == "earnings_report":
                    if score < 8.0 or not strong_catalyst:
                        stats["rejected_score"] += 1
                        logging.info(f"Skipped Tier-2 Earnings {ticker}: Score={score}, StrongGuidance={strong_catalyst}")
                        continue
                    header_type = "📄 **איתות דוח כספי מובחר (קנייה)**"
                else:
                    continue

                if not is_manual and is_in_cooldown(ticker, hours=24):
                    stats["rejected_cooldown"] += 1
                    continue

                market_status = check_market_status(ticker)
                quote = get_live_quote_and_liquidity(ticker)
                if not quote.get("valid"):
                    stats["rejected_liquidity"] += 1
                    logging.info(f"Skipped {ticker}: Invalid ticker or low liquidity.")
                    continue

                price = quote["live_price"]
                gap_pct = quote["gap_percent"]

                # Updated Anti-Chasing Filter: Block only extreme spikes > 15%, warn if > 5%
                if gap_pct > 15.0:
                    stats["rejected_chasing"] += 1
                    logging.info(f"Anti-Chasing blocked {ticker}: Already surged +{gap_pct:.2f}%.")
                    continue

                currency_sym = "₪" if ticker.endswith(".TA") else "$"
                sl = round(price * 0.965, 2)  # 3.5% Stop Loss for news volatility
                tp1 = round(price * 1.07, 2)
                tp2 = round(price * 1.14, 2)
                tv_url = get_tradingview_url(ticker)

                safe_title = clean_md(title)
                safe_summary = clean_md(parsed.get("summary_hebrew", ""))
                safe_rec = clean_md(parsed.get("recommendation_hebrew", ""))

                gap_note = f" (שינוי יומי: {gap_pct:+.2f}%)" if abs(gap_pct) >= 0.1 else ""
                chasing_warning = "\n⚠️ *שים לב: המניה כבר רשמה עלייה חדה בעקבות הידיעה – שקול כניסה מדורגת.*" if gap_pct > 5.0 else ""
                closed_note = "\n🕒 *השוק סגור כעת – ההתראה נשלחת להיערכות לקראת פתיחת המסחר.*" if "CLOSED" in market_status else ""

                msg = (
                    f"{header_type}\n"
                    f"**מניה:** {ticker} | **ציון AI:** {score}/10 🔥\n"
                    f"**מצב שוק:** {market_status}{gap_note}\n"
                    f"**כותרת/דיווח:** {safe_title}\n\n"
                    f"💡 **ניתוח והסקה:**\n{safe_summary}\n\n"
                    f"📌 **המלצת קנייה:** {safe_rec}"
                    f"{chasing_warning}{closed_note}\n\n"
                    f"🎯 **פרמטרי פוזיציה (BUY):**\n"
                    f"• מחיר כניסה חי משוער: {currency_sym}{price:.2f}\n"
                    f"• Stop Loss (3.5%): {currency_sym}{sl:.2f}\n"
                    f"• Target 1 (7%): {currency_sym}{tp1:.2f} *(בהגעה ליעד: מימוש 50% והעלאת סטופ למחיר כניסה)*\n"
                    f"• Target 2 (14%): {currency_sym}{tp2:.2f}"
                )

                markup = InlineKeyboardMarkup()
                markup.add(
                    InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_{ticker}_{price}_{sl}"),
                    InlineKeyboardButton("📈 TradingView", url=tv_url)
                )

                target_chat = manual_chat_id or TELEGRAM_CHAT_ID
                if bot and target_chat:
                    bot.send_message(target_chat, msg, parse_mode="Markdown", reply_markup=markup)
                    if not is_manual:
                        set_cooldown(ticker)
                    stats["alerts_sent"] += 1
                    logging.info(f"Sent {event_type} alert for {ticker} (Score: {score}, Gap: {gap_pct:.2f}%)")

        except Exception as e:
            logging.error(f"Error processing feed {feed_url}: {e}")

    logging.info(f"Finished News Scan. Stats: {stats}")

    # Send diagnostic summary report when triggered manually (plain text so special chars never break sending)
    if is_manual and bot:
        samples_text = "\n".join(stats["sample_logs"]) if stats["sample_logs"] else "אין דוגמאות סינון"
        report_msg = (
            f"📋 דוח בקרת סריקת חדשות ידנית (ארה\"ב + ישראל - {int(max_age)} שעות אחרונות):\n\n"
            f"• פידים תקינים שנטענו: {stats['feeds_ok']} מתוך {len(BROAD_NEWS_FEEDS)}\n"
            f"• כתבות טריות שנותחו ע\"י AI: {stats['articles_evaluated']}\n"
            f"• התראות חדשותיות שנשלחו: {stats['alerts_sent']}\n\n"
            f"🔍 פירוט סינונים:\n"
            f"• כתבות כלליות / לא רלוונטיות: {stats['rejected_irrelevant']}\n"
            f"• מניות זרות שנחסמו (לא ארה\"ב/ישראל): {stats['rejected_foreign']}\n"
            f"• ציון איכות נמוך מהסף: {stats['rejected_score']}\n"
            f"• טיקר לא תקין / נזילות נמוכה: {stats['rejected_liquidity']}\n"
            f"• נחסמו עקב זינוק קיצוני (>15%): {stats['rejected_chasing']}\n"
            f"• שגיאות חיבור למנוע AI: {stats['ai_failed']}\n\n"
            f"📝 דוגמאות לכותרות שנסרקו וסוננו:\n{samples_text}"
        )
        bot.send_message(manual_chat_id, report_msg)


# ==========================================
# 4. ENHANCED TECHNICAL WATCHLIST SCANNER
# ==========================================

def scan_watchlist_technical(manual_chat_id=None):
    """
    Enhanced MA20 Pullback Scanner:
    1. Rising SMA20 slope + SMA20 > SMA40/SMA50
    2. Pullback zone: 0.0% to 1.5% above SMA20
    3. RSI(14) between 45 and 65 (healthy pullback momentum)
    4. Confirmation candle (Hammer or Strong Green) + Normalized Volume Pace >= 1.1x
    5. Earnings Blackout check (skips if earnings within 3 days)
    6. ATR-adjusted Stop Loss below SMA20 (capped between 3.0% and 5.5%)
    """
    is_manual = manual_chat_id is not None
    logging.info(f"Starting Enhanced Technical Watchlist Scan (Manual={is_manual})...")
    sent_count = 0

    for ticker in WATCHLIST:
        try:
            if not is_manual and is_in_cooldown(ticker, hours=48):
                continue

            market_status = check_market_status(ticker)
            if "CLOSED" in market_status:
                continue

            # Skip if earnings report is imminent (within 3 days)
            if is_earnings_within_days(ticker, days=3):
                logging.info(f"Skipped {ticker}: Upcoming earnings within 3 days.")
                continue

            quote = get_live_quote_and_liquidity(ticker)
            if not quote.get("valid"):
                continue

            price = quote["live_price"]
            avg_vol_20d = quote["avg_volume_20d"]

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

            # 1. Trend & Rising SMA20 Slope Check
            trend_ok = (curr_sma20 > curr_sma40 or curr_sma20 > curr_sma50) and (curr_sma20 > prev_sma20_5d)
            if not trend_ok:
                continue

            # 2. Pullback Zone Check (0% to 1.5% above SMA20)
            dist_percent = ((price - curr_sma20) / curr_sma20) * 100
            if not (0.0 <= dist_percent <= 1.5):
                continue

            # 3. RSI Pullback Sweet Spot (45 to 65)
            if not (45.0 <= curr_rsi <= 65.0):
                continue

            # 4. Candle Pattern & Normalized Volume Check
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

            # 5. Dynamic ATR Stop Loss (Below SMA20, bounded between 3.0% and 5.5%)
            atr_stop = price - (1.5 * curr_atr)
            sma_stop = curr_sma20 * 0.992  # Just below SMA20 support
            raw_sl = min(atr_stop, sma_stop)

            min_sl_price = price * 0.945  # Max 5.5% risk cap
            max_sl_price = price * 0.970  # Min 3.0% risk floor

            sl_price = round(max(min_sl_price, min(max_sl_price, raw_sl)), 2)
            if sl_price >= curr_sma20:
                continue

            risk_pct = ((price - sl_price) / price) * 100
            tp1_pct = risk_pct * 2.0
            tp2_pct = risk_pct * 3.0

            tp1_price = round(price * (1 + tp1_pct / 100), 2)
            tp2_price = round(price * (1 + tp2_pct / 100), 2)

            currency_sym = "₪" if ticker.endswith(".TA") else "$"
            tv_url = get_tradingview_url(ticker)
            pattern_desc = "נר פטיש" if is_hammer else "נר ירוק חזק עקב נגיעה ב-MA20"

            msg = (
                f"🎯 **התראת כניסה: אסטרטגיית שייטת ממוצע 20**\n"
                f"**מניה:** {ticker} | **עוצמה:** HIGH 🔥\n"
                f"**מצב שוק:** {market_status}\n\n"
                f"💡 **ניתוח והסקה:**\n"
                f"• מיקום ממוצע 20: {currency_sym}{curr_sma20:.2f} (מרחק: {dist_percent:.2f}% | שיפוע עולה)\n"
                f"• תבנית שנצפתה: {pattern_desc} (נפח יחסי: {rvol:.1f}x | RSI: {curr_rsi:.0f})\n"
                f"• בדיקת סטופ לוס ({risk_pct:.1f}% מותאם ATR): {currency_sym}{sl_price:.2f} (מתחת לתמיכת MA20)\n\n"
                f"📌 **המלצת קנייה:** כניסה מומלצת על בסיס נגיעה ואישור תמיכה ב-MA20.\n\n"
                f"🎯 **פרמטרי פוזיציה (BUY):**\n"
                f"• מחיר כניסה משוער: {currency_sym}{price:.2f}\n"
                f"• Stop Loss ({risk_pct:.1f}%): {currency_sym}{sl_price:.2f}\n"
                f"• Target 1 ({tp1_pct:.1f}%): {currency_sym}{tp1_price:.2f} *(מימוש 50% והעלאת סטופ לכניסה)*\n"
                f"• Target 2 ({tp2_pct:.1f}%): {currency_sym}{tp2_price:.2f}"
            )

            markup = InlineKeyboardMarkup()
            markup.add(
                InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_{ticker}_{price}_{sl_price}"),
                InlineKeyboardButton("📈 TradingView", url=tv_url)
            )

            target_chat = manual_chat_id or TELEGRAM_CHAT_ID
            if bot and target_chat:
                bot.send_message(target_chat, msg, parse_mode="Markdown", reply_markup=markup)
                if not is_manual:
                    set_cooldown(ticker)
                sent_count += 1
                logging.info(f"Sent technical alert for {ticker} (RVOL: {rvol:.2f}, RSI: {curr_rsi:.1f}, Risk: {risk_pct:.1f}%)")

        except Exception as e:
            logging.error(f"Error scanning ticker {ticker}: {e}")

    logging.info("Finished Enhanced Technical Watchlist Scan.")
    if is_manual and bot:
        bot.send_message(manual_chat_id, f"✅ סריקה טכנית ידנית הסתיימה. נמצאו ונשלחו {sent_count} איתותים.")


# ==========================================
# 5. TELEGRAM INTERACTIVE HANDLERS
# ==========================================

if bot:
    @bot.callback_query_handler(func=lambda call: call.data.startswith("calc_"))
    def handle_calc_risk(call):
        try:
            _, ticker, price_str, sl_str = call.data.split("_")
            price = float(price_str)
            sl = float(sl_str)
            currency_sym = "₪" if ticker.endswith(".TA") else "$"

            msg = bot.send_message(
                call.message.chat.id,
                f"📊 **חישוב גודל פוזיציה עבור {ticker}**\n"
                f"מחיר כניסה: {currency_sym}{price} | סטופ לוס: {currency_sym}{sl}\n\n"
                f"אנא הקלד את סכום הסיכון הכספי שברצונך לסכן (לדוגמה: 100 או 500):"
            )
            bot.register_next_step_handler(msg, process_risk_amount, ticker, price, sl)
        except Exception as e:
            logging.error(f"Callback error: {e}")

    def process_risk_amount(message, ticker, price, sl):
        try:
            risk_amount = float(message.text.strip())
            risk_per_share = price - sl
            currency_sym = "₪" if ticker.endswith(".TA") else "$"

            if risk_per_share <= 0:
                bot.reply_to(message, "שגיאה בחישוב: מחיר הסטופ לוס חייב להיות נמוך ממחיר הכניסה.")
                return

            shares = int(risk_amount / risk_per_share)
            total_position = shares * price
            potential_profit_2r = shares * (risk_per_share * 2)

            res_msg = (
                f"🧮 **תוצאות חישוב סיכון ל-{ticker}:**\n\n"
                f"• סכום סיכון מבוקש: {currency_sym}{risk_amount:.2f}\n"
                f"• כמות מניות לקנייה: **{shares}** מניות\n"
                f"• שווי פוזיציה כולל: {currency_sym}{total_position:,.2f}\n"
                f"• רווח פוטנציאלי ביעד 1 (יחס 1:2): {currency_sym}{potential_profit_2r:,.2f}"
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
            "🤖 PazPSTrading Bot v3.3 (US + Israel Only) פעיל, מחובר לשרת ומוכן לפעולה!\n\n"
            "פקודות בקרה זמינות:\n"
            "• /test_news - סריקת חדשות ודוחות ידנית (36 שעות אחורה, ארה\"ב + ישראל) + דוח אבחון מלא\n"
            "• /test_tech - סריקה טכנית ידנית על ה-Watchlist\n"
            "• /test_news_demo - בדיקת סימולציה למניה אמריקאית (NVDA)\n"
            "• /test_news_demo_il - בדיקת סימולציה למניה ישראלית מידיעה בעברית (אלביט מערכות - ESLT.TA)"
        )

    @bot.message_handler(commands=['test_news'])
    def cmd_test_news(message):
        bot.reply_to(message, "🔍 מריץ סריקת חדשות ידנית על הפידים החיים בארה\"ב ובישראל (36 שעות אחורה, המתן כ-30-45 שניות לדוח סיכום)...")
        scan_breaking_news_events(manual_chat_id=message.chat.id)

    @bot.message_handler(commands=['test_news_demo'])
    def cmd_test_news_demo(message):
        """Simulates a real US breaking news event to verify AI, live pricing, and Telegram formatting end-to-end."""
        bot.reply_to(message, "🧪 מריץ בדיקת סימולציה מלאה לשוק האמריקאי (NVDA)...")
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
            bot.send_message(message.chat.id, "❌ שגיאה: אף מנוע AI (OpenAI/Gemini/Groq) לא החזיר תשובה! בדוק את מפתחות ה-API ב-Render.")
            return

        quote = get_live_quote_and_liquidity("NVDA")
        if not quote.get("valid"):
            bot.send_message(message.chat.id, "❌ שגיאה בשליפת מחיר חי עבור NVDA מ-Yahoo Finance.")
            return

        price = quote["live_price"]
        sl = round(price * 0.965, 2)
        tp1 = round(price * 1.07, 2)
        tp2 = round(price * 1.14, 2)
        market_status = check_market_status("NVDA")

        msg = (
            f"🧪 **[בדיקת מערכת ארה\"ב] איתות חדשותי מתפרץ (קנייה)**\n"
            f"**מניה:** NVDA | **ציון AI:** 9.0/10 🔥\n"
            f"**מצב שוק:** {market_status}\n"
            f"**כותרת/דיווח:** {sample_title}\n\n"
            f"💡 **ניתוח והסקה:**\nהמערכת הצליחה להתחבר למנוע ה-AI, לשלוף מחיר שוק חי בדולרים ולבנות איתות מלא.\n\n"
            f"🎯 **פרמטרי פוזיציה (BUY):**\n"
            f"• מחיר כניסה חי משוער: ${price:.2f}\n"
            f"• Stop Loss (3.5%): ${sl:.2f}\n"
            f"• Target 1 (7%): ${tp1:.2f}\n"
            f"• Target 2 (14%): ${tp2:.2f}"
        )
        markup = InlineKeyboardMarkup()
        markup.add(
            InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_NVDA_{price}_{sl}"),
            InlineKeyboardButton("📈 TradingView", url=get_tradingview_url("NVDA"))
        )
        bot.send_message(message.chat.id, msg, parse_mode="Markdown", reply_markup=markup)

    @bot.message_handler(commands=['test_news_demo_il'])
    def cmd_test_news_demo_il(message):
        """Simulates a Hebrew breaking news event for an Israeli TASE stock (Elbit Systems)."""
        bot.reply_to(message, "🧪 מריץ בדיקת סימולציה מלאה לשוק הישראלי (ידיעה בעברית על אלביט מערכות)...")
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
            bot.send_message(message.chat.id, "❌ שגיאה: אף מנוע AI לא החזיר תשובה.")
            return

        parsed = parse_ai_json(ai_res)
        ticker = (parsed.get("ticker") or "ESLT.TA").upper().strip()

        quote = get_live_quote_and_liquidity(ticker)
        if not quote.get("valid"):
            bot.send_message(message.chat.id, f"❌ שגיאה בשליפת מחיר חי עבור {ticker} מ-Yahoo Finance.")
            return

        price = quote["live_price"]
        sl = round(price * 0.965, 2)
        tp1 = round(price * 1.07, 2)
        tp2 = round(price * 1.14, 2)
        market_status = check_market_status(ticker)

        msg = (
            f"🧪 **[בדיקת מערכת ישראל] איתות חדשותי מתפרץ (קנייה)**\n"
            f"**מניה:** {ticker} | **ציון AI:** {parsed.get('quality_score', 9.0)}/10 🔥\n"
            f"**מצב שוק:** {market_status}\n"
            f"**כותרת/דיווח:** {sample_title}\n\n"
            f"💡 **ניתוח והסקה:**\n{parsed.get('summary_hebrew', 'זיהוי מוצלח של חברה ישראלית מכותרת בעברית ושליפת מחיר בבורסת ת\"א.')}\n\n"
            f"🎯 **פרמטרי פוזיציה (BUY):**\n"
            f"• מחיר כניסה חי משוער: ₪{price:.2f}\n"
            f"• Stop Loss (3.5%): ₪{sl:.2f}\n"
            f"• Target 1 (7%): ₪{tp1:.2f}\n"
            f"• Target 2 (14%): ₪{tp2:.2f}"
        )
        markup = InlineKeyboardMarkup()
        markup.add(
            InlineKeyboardButton("🎯 בצע עסקה / חישוב סיכון", callback_data=f"calc_{ticker}_{price}_{sl}"),
            InlineKeyboardButton("📈 TradingView", url=get_tradingview_url(ticker))
        )
        bot.send_message(message.chat.id, msg, parse_mode="Markdown", reply_markup=markup)

    @bot.message_handler(commands=['test_tech'])
    def cmd_test_tech(message):
        bot.reply_to(message, "📊 מריץ סריקה טכנית משודרגת על ה-Watchlist...")
        scan_watchlist_technical(manual_chat_id=message.chat.id)


# ==========================================
# 6. FLASK WEBHOOK & SCHEDULER SETUP
# ==========================================

@app.route("/", methods=["GET"])
def index():
    return "PazPSTrading Bot v3.3 (US + Israel Only) is running smoothly!", 200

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
