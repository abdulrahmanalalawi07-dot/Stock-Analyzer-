# -*- coding: utf-8 -*-
"""
محلل الأسهم للمضاربة — سوق تداول السعودي والأسواق الأمريكية
اكتب رمز السهم (مثل 2222 أو AAPL) ويعطيك:
هل السهم مناسب للمضاربة الآن، منطقة الدخول، وقف الخسارة، والأهداف.

التشغيل محلياً:  streamlit run app.py
"""
import math

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# الرموز
# ------------------------------------------------------------------
SAUDI_NAMES = {
    "2222": "أرامكو السعودية", "1120": "مصرف الراجحي", "1180": "البنك الأهلي السعودي",
    "2010": "سابك", "7010": "إس تي سي", "1211": "معادن", "2082": "أكوا باور",
    "1150": "مصرف الإنماء", "1010": "بنك الرياض", "4190": "جرير",
    "2280": "المراعي", "4013": "سليمان الحبيب", "5110": "الكهرباء السعودية",
    "1060": "البنك السعودي الأول", "1050": "البنك السعودي الفرنسي", "1140": "بنك البلاد",
    "1080": "البنك العربي الوطني", "2350": "كيان السعودية", "2020": "سابك للمغذيات الزراعية",
    "2310": "سبكيم", "2290": "ينساب", "2001": "كيمانول", "4002": "المواساة", "4004": "دله الصحية",
    "4164": "النهدي", "4001": "أسواق العثيم", "4003": "إكسترا", "4280": "المملكة القابضة",
    "4300": "دار الأركان", "4321": "سينومي سنترز", "4250": "جبل عمر", "7020": "موبايلي",
    "7030": "زين السعودية", "7203": "علم", "7202": "سلوشنز", "2050": "صافولا", "6010": "نادك",
    "1830": "لجام للرياضة", "3030": "أسمنت السعودية", "3020": "أسمنت اليمامة", "3060": "أسمنت ينبع",
    "3050": "أسمنت الجنوب", "1303": "الصناعات الكهربائية", "1302": "بوان", "2083": "مرافق",
    "4030": "البحري", "4031": "الخدمات الأرضية", "1111": "مجموعة تداول", "8010": "التعاونية",
    "8210": "بوبا العربية", "2081": "الخريف", "4220": "إعمار المدينة الاقتصادية",
    "4100": "مكة للإنشاء", "4200": "الدريس", "2250": "المجموعة السعودية", "1320": "أنابيب السعودية",
    "2330": "المتقدمة", "6004": "كاتريون", "4142": "كابلات الرياض", "2223": "لوبريف",
    "4263": "سال", "4261": "ذيب", "1810": "سيرا", "4007": "الحمادي", "4009": "السعودي الألماني الصحية",
    "4005": "رعاية", "2060": "التصنيع",
}


def normalize_symbol(raw: str) -> str:
    s = (raw or "").strip().upper().replace(" ", "")
    if not s:
        return ""
    if s in ("TASI", "تاسي"):
        return "^TASI.SR"
    if s.isdigit():  # رمز تداول مثل 2222
        return f"{s}.SR"
    return s


def is_saudi(symbol: str) -> bool:
    return symbol.endswith(".SR")


# ------------------------------------------------------------------
# المؤشرات
# ------------------------------------------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l = d["Close"], d["High"], d["Low"]
    d["SMA20"] = c.rolling(20).mean()
    d["SMA50"] = c.rolling(50).mean()
    d["SMA200"] = c.rolling(200).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = (100 - 100 / (1 + rs)).fillna(100)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIG"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_HIST"] = d["MACD"] - d["MACD_SIG"]

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["VOL20"] = d["Volume"].rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    d["BBU"] = d["SMA20"] + 2 * sd
    d["BBL"] = d["SMA20"] - 2 * sd
    return d


def swing_levels(d: pd.DataFrame, atr: float, lookback: int = 150, k: int = 3):
    """قمم وقيعان محورية من آخر فترة، مع دمج المستويات المتقاربة."""
    x = d.tail(lookback)
    highs, lows = x["High"].values, x["Low"].values
    pts = []
    for i in range(k, len(x) - k):
        if highs[i] == highs[i - k:i + k + 1].max():
            pts.append(highs[i])
        if lows[i] == lows[i - k:i + k + 1].min():
            pts.append(lows[i])
    pts.append(d["High"].tail(252).max())
    pts.append(d["Low"].tail(252).min())
    pts = sorted(pts)
    merged, group = [], [pts[0]]
    for p in pts[1:]:
        if p - group[-1] <= 0.5 * atr:
            group.append(p)
        else:
            merged.append(sum(group) / len(group))
            group = [p]
    merged.append(sum(group) / len(group))
    return merged


# ------------------------------------------------------------------
# التحليل وخطة الصفقة
# ------------------------------------------------------------------
def analyze(df: pd.DataFrame) -> dict:
    d = add_indicators(df)
    last = d.iloc[-1]
    price, atr = float(last["Close"]), float(last["ATR"])
    sma20, sma50, sma200 = last["SMA20"], last["SMA50"], last["SMA200"]
    rsi = float(last["RSI"])
    has200 = not math.isnan(sma200)

    levels = swing_levels(d, atr)
    supports = [p for p in levels if p < price - 0.1 * atr]
    resists = [p for p in levels if p > price + 0.1 * atr]

    score, reasons = 50, []

    def add(pts, text):
        nonlocal score
        score += pts
        reasons.append((pts, text))

    # الاتجاه
    if price > sma50:
        add(12, "السعر فوق متوسط 50 يوم — الاتجاه المتوسط صاعد")
    else:
        add(-15, "السعر تحت متوسط 50 يوم — الاتجاه المتوسط هابط")
    if sma20 > sma50:
        add(8, "متوسط 20 فوق متوسط 50 — الزخم القصير إيجابي")
    else:
        add(-8, "متوسط 20 تحت متوسط 50 — الزخم القصير سلبي")
    if has200:
        if price > sma200:
            add(8, "السعر فوق متوسط 200 يوم — الاتجاه العام صاعد")
        else:
            add(-10, "السعر تحت متوسط 200 يوم — الاتجاه العام هابط")

    # الزخم
    if rsi > 72:
        add(-12, f"RSI عند {rsi:.0f} — تشبع شرائي، الدخول الآن مطاردة")
    elif rsi >= 60:
        add(4, f"RSI عند {rsi:.0f} — زخم قوي لكنه يقترب من التشبع")
    elif rsi >= 45:
        add(8, f"RSI عند {rsi:.0f} — زخم صحي ومجال للصعود")
    elif rsi >= 35:
        add(-4, f"RSI عند {rsi:.0f} — زخم ضعيف")
    else:
        add(-6, f"RSI عند {rsi:.0f} — تشبع بيعي، الارتداد محتمل لكن البيع مسيطر")

    hist = d["MACD_HIST"].tail(3).values
    if last["MACD"] > last["MACD_SIG"]:
        add(8, "MACD فوق خط الإشارة — إشارة إيجابية")
    else:
        add(-8, "MACD تحت خط الإشارة — إشارة سلبية")
    if hist[-1] > hist[-2] > hist[-3]:
        add(4, "هيستوجرام MACD يتحسن آخر 3 أيام")
    elif hist[-1] < hist[-2] < hist[-3]:
        add(-4, "هيستوجرام MACD يضعف آخر 3 أيام")

    # السيولة: أحجام أيام الصعود مقابل أيام النزول
    t = d.tail(20)
    up_v = t.loc[t["Close"] > t["Close"].shift(1), "Volume"].mean()
    dn_v = t.loc[t["Close"] < t["Close"].shift(1), "Volume"].mean()
    if up_v and dn_v and not math.isnan(up_v) and not math.isnan(dn_v):
        ratio = up_v / dn_v
        if ratio > 1.2:
            add(6, "السيولة في أيام الصعود أعلى من أيام النزول — دخول مشترين")
        elif ratio < 0.8:
            add(-6, "السيولة في أيام النزول أعلى — ضغط بيع")

    ext = (price - sma20) / atr if atr else 0
    if ext > 2.5:
        add(-10, "السعر بعيد جداً عن متوسط 20 — الأفضل انتظار تصحيح")

    # ---------------- منطقة الدخول ----------------
    near_sup = [s for s in supports if price - s <= 2.5 * atr]
    cands = near_sup + ([float(sma20)] if sma20 < price and price - sma20 <= 2.5 * atr else [])
    if cands:
        base = max(cands)
        if price - base <= 0.6 * atr:
            entry, zone, entry_type = price, (base, price), "now"
        else:
            entry = base + 0.25 * atr
            zone, entry_type = (base, base + 0.5 * atr), "pullback"
    else:
        entry = price - 0.75 * atr
        zone, entry_type = (price - atr, price - 0.5 * atr), "pullback"

    breakout = None
    if resists and resists[0] - price <= 1.0 * atr:
        breakout = resists[0] + 0.1 * atr

    # ---------------- وقف الخسارة ----------------
    below = [s for s in supports if s < entry - 0.2 * atr]
    base_sl = max(below) if below else float(d["Low"].tail(20).min())
    stop = base_sl - 0.5 * atr
    note_far = False
    if entry - stop < 1.0 * atr:
        stop = entry - 1.0 * atr
    if entry - stop > 3.0 * atr:
        stop, note_far = entry - 2.0 * atr, True
    stop = max(stop, entry * 0.90)  # لا تتجاوز المخاطرة 10%
    risk = entry - stop

    # ---------------- الأهداف ----------------
    above = [r for r in levels if r > entry + risk + 0.1 * atr]
    if above and (above[0] - 0.1 * atr - entry) / risk <= 3:
        t1 = above[0] - 0.1 * atr
    else:
        t1 = entry + 2 * risk
    nxt = [r for r in levels if r > t1 + 0.5 * atr]
    t2 = nxt[0] - 0.1 * atr if nxt and (nxt[0] - entry) / risk <= 5 else t1 + 1.5 * risk
    rr1, rr2 = (t1 - entry) / risk, (t2 - entry) / risk
    if rr1 < 1.5:
        add(-10, f"العائد للهدف الأول {rr1:.1f} ضعف المخاطرة فقط — المقاومة قريبة")

    score = int(max(0, min(100, score)))
    downtrend = price < sma50 and sma20 < sma50
    if downtrend or score < 55:
        verdict, tone = "غير مناسب للمضاربة حالياً", "bad"
    elif score >= 70 and entry_type == "now":
        verdict, tone = "مناسب للمضاربة", "good"
    else:
        verdict, tone = "مناسب بحذر — انتظر منطقة الدخول", "mid"

    # شروط تحوّل السهم لمناسب (تُعرض بدل خطة الصفقة إذا الحكم سلبي)
    conditions = []
    if price <= sma50:
        conditions.append(f"إغلاق يومي فوق متوسط 50 يوم (حالياً عند {sma50:,.2f})")
    if sma20 <= sma50:
        conditions.append("صعود متوسط 20 يوم فوق متوسط 50 يوم (تأكيد انعكاس الاتجاه)")
    if last["MACD"] <= last["MACD_SIG"]:
        conditions.append("تقاطع MACD للأعلى فوق خط الإشارة")
    if rsi > 72:
        conditions.append("تهدئة RSI تحت 65 أو تصحيح السعر نحو متوسط 20 يوم")
    elif rsi < 45:
        conditions.append("صعود RSI فوق 50")
    if has200 and price <= sma200:
        conditions.append(f"يُفضّل أيضاً الإغلاق فوق متوسط 200 يوم (عند {sma200:,.2f}) لتأكيد الاتجاه العام")
    if not conditions:
        conditions.append("تحسّن نسبة العائد للمخاطرة: إما تصحيح للسعر نحو الدعم أو اختراق المقاومة القريبة")

    chg = lambda n: (price / float(d["Close"].iloc[-1 - n]) - 1) * 100 if len(d) > n else float("nan")
    return dict(
        d=d, price=price, atr=atr, rsi=rsi, score=score, verdict=verdict, tone=tone,
        reasons=reasons, entry=entry, zone=zone, entry_type=entry_type, breakout=breakout,
        stop=stop, risk=risk, t1=t1, t2=t2, rr1=rr1, rr2=rr2, note_far=note_far,
        supports=sorted(supports, reverse=True)[:3], resists=resists[:3],
        hi52=float(d["High"].tail(252).max()), lo52=float(d["Low"].tail(252).min()),
        chg1=chg(1), chg5=chg(5), chg21=chg(21), downtrend=downtrend,
        date=d.index[-1], conditions=conditions,
    )


# ------------------------------------------------------------------
# الواجهة
# ------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');
.stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp li, .stApp input, .stApp button p,
.stApp summary p, .verdict, .card, .row3 { grid-template-columns: repeat(auto-fit, minmax(80px, 1fr)); }
.row3 .card { padding: 10px; }
.pick { border: 1px solid rgba(128,128,128,.3); border-radius: 14px; padding: 14px; margin: 10px 0 14px; }
.pick-h { display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; font-size: 19px; }
.pick-h span { font-size: 15px; font-weight: 700; }
.pick-s { opacity: .8; font-size: 14px; margin: 4px 0 10px; }
.code { direction: ltr; unicode-bidi: isolate; font-weight: 400; opacity: .75; }
.mid-t { color: #b7791f; }
.key { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 13px; opacity: .85; margin: -6px 0 4px; }
.key i { display: inline-block; width: 14px; height: 10px; border-radius: 2px; margin-left: 5px; vertical-align: middle; }
.read { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; margin-bottom: 10px; }
.read div { border-radius: 10px; padding: 10px 14px; border: 1px solid rgba(128,128,128,.2); border-right: 4px solid var(--c); }
.read b { display: block; } .read p { margin: 2px 0 0; }
.r-g { --c: #0a7d4f; } .r-b { --c: #b42318; } .r-m { --c: #e3a008; }
.reason { font-family: 'Tajawal', sans-serif !important; }
.stApp h1 { font-size: clamp(30px, 7vw, 42px); line-height: 1.1; }
.stApp { direction: rtl; }
.stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp div[data-testid="stMarkdownContainer"] { text-align: right; }
[data-testid="stMetricValue"] { direction: ltr; text-align: right; }
.verdict { border-radius: 14px; padding: 18px 20px; margin: 8px 0 14px; color: #fff; }
.verdict h2 { margin: 0; font-size: 26px; color: #fff; }
.verdict p { margin: 6px 0 0; opacity: .92; color: #fff; }
.good { background: #0a7d4f; } .mid { background: #b7791f; } .bad { background: #b42318; }
.plan { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin: 6px 0 12px; }
.card { border-radius: 12px; padding: 12px 14px; border: 1px solid rgba(128,128,128,.25); }
.card small { display: block; opacity: .75; font-size: 13px; }
.card b { display: block; font-size: 22px; direction: ltr; text-align: right; }
.card span { font-size: 13px; opacity: .8; }
.c-entry { border-right: 5px solid #1f6feb; } .c-stop { border-right: 5px solid #b42318; }
.c-t1 { border-right: 5px solid #0a7d4f; } .c-t2 { border-right: 5px solid #0a7d4f; }
.row3 { grid-template-columns: repeat(auto-fit, minmax(80px, 1fr)); }
.row3 .card { padding: 10px; }
.reason { padding: 6px 0; border-bottom: 1px solid rgba(128,128,128,.15); }
.plus { color: #0a7d4f; font-weight: 700; } .minus { color: #b42318; font-weight: 700; }
</style>
"""


def fmt(x, dec=2):
    return f"{x:,.{dec}f}"


def load(symbol: str):
    import yfinance as yf
    tk = yf.Ticker(symbol)
    df = tk.history(period="2y", interval="1d", auto_adjust=True)
    if df is None or df.empty:
        return None, {}
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df[df["Volume"].fillna(0) >= 0]
    meta = {}
    try:
        info = tk.info or {}
        meta = {
            "name": info.get("longName") or info.get("shortName"),
            "currency": info.get("currency"),
            "pe": info.get("trailingPE"),
            "mcap": info.get("marketCap"),
            "sector": info.get("sector"),
        }
    except Exception:
        pass
    return df, meta


LAYERS = ["المتوسطات", "بولنجر", "الدعم والمقاومة", "خطة الصفقة", "الإشارات"]


def chart(a: dict, cur: str, layers=None, saudi=False):
    """شارت كامل: شموع + متوسطات + بولنجر + دعوم ومقاومات + خطة + إشارات + حجم + RSI + MACD."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    layers = LAYERS if layers is None else layers
    G, R, B, AMB, PUR = "#0a7d4f", "#b42318", "#1f6feb", "#e3a008", "#8250df"
    d = a["d"].tail(130)
    x = d.index
    show_plan = "خطة الصفقة" in layers and a["tone"] != "bad"
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=[0.56, 0.12, 0.15, 0.17],
                        subplot_titles=("", "الحجم", f"RSI 14 = {a['rsi']:.0f}", "MACD"))
    fig.for_each_annotation(lambda an: an.update(font=dict(size=12)))

    # بولنجر
    if "بولنجر" in layers:
        fig.add_trace(go.Scatter(x=x, y=d["BBU"], line=dict(color="rgba(128,128,128,.7)", width=1, dash="dot"),
                                 name="بولنجر العلوي", hoverinfo="skip", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=d["BBL"], line=dict(color="rgba(128,128,128,.7)", width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(128,128,128,.10)", name="نطاق بولنجر",
                                 hoverinfo="skip"), row=1, col=1)

    # الشموع
    fig.add_trace(go.Candlestick(x=x, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name="السعر", increasing_line_color=G, decreasing_line_color=R), row=1, col=1)

    # المتوسطات
    if "المتوسطات" in layers:
        for col, color in (("SMA20", B), ("SMA50", AMB), ("SMA200", PUR)):
            if d[col].notna().any():
                fig.add_trace(go.Scatter(x=x, y=d[col], name=col.replace("SMA", "متوسط "),
                                         line=dict(color=color, width=1.6)), row=1, col=1)

    # نطاق المحور: الشموع + البولنجر + الخطة (بدون ما يتمدد على متوسط 200 البعيد)
    hi, lo = float(d["High"].max()), float(d["Low"].min())
    if "بولنجر" in layers:
        hi, lo = max(hi, float(d["BBU"].max())), min(lo, float(d["BBL"].min()))
    if show_plan:
        hi, lo = max(hi, a["t2"]), min(lo, a["stop"])
    pad = (hi - lo) * 0.05
    hi, lo = hi + pad, lo - pad

    # الدعوم والمقاومات
    if "الدعم والمقاومة" in layers:
        z = 0.25 * a["atr"]
        zones = [(r, "rgba(255,111,89,.18)", "مقاومة", "#d9452f") for r in a["resists"]] + \
                [(s_, "rgba(14,165,164,.18)", "دعم", "#0b8584") for s_ in a["supports"]]
        last_lbl = None
        for lv, fill, nm, col in sorted(zones, key=lambda t: -t[0]):
            if not (lo < lv < hi):
                continue
            fig.add_hrect(y0=lv - z, y1=lv + z, fillcolor=fill, line_width=0, row=1, col=1)
            if last_lbl is None or abs(last_lbl - lv) > (hi - lo) * 0.04:
                fig.add_annotation(x=1, xref="x domain", y=lv + z, yref="y", text=f"<b>{nm} {fmt(lv)}</b>",
                                   showarrow=False, xanchor="right", yanchor="bottom",
                                   font=dict(color=col, size=11), bgcolor="rgba(255,255,255,.6)")
                last_lbl = lv
        if lo < a["hi52"] < hi and not any(abs(r - a["hi52"]) < 0.5 * a["atr"] for r in a["resists"]):
            fig.add_hline(y=a["hi52"], line=dict(color="gray", dash="dot", width=1), row=1, col=1,
                          annotation_text=f"قمة 52 أسبوع {fmt(a['hi52'])}", annotation_position="top",
                          annotation_font_color="gray")

    # خطة الصفقة: منطقة الربح والمخاطرة
    if show_plan:
        fig.add_hrect(y0=a["entry"], y1=a["t2"], fillcolor="rgba(10,125,79,.08)", line_width=0, row=1, col=1)
        fig.add_hrect(y0=a["stop"], y1=a["entry"], fillcolor="rgba(192,57,43,.11)", line_width=0, row=1, col=1)
        for name, y, color, dash in (("هدف 2", a["t2"], G, "dot"), ("هدف 1", a["t1"], G, "dash"),
                                     ("دخول", a["entry"], B, "dash"), ("وقف", a["stop"], R, "dot")):
            fig.add_hline(y=y, line=dict(color=color, dash=dash, width=1.4), row=1, col=1,
                          annotation_text=f"<b>{name} {fmt(y)}</b>", annotation_position="top left",
                          annotation_font_color=color)

    # إشارات تقاطع المتوسطات
    if "الإشارات" in layers:
        s20, s50 = d["SMA20"], d["SMA50"]
        up = (s20 > s50) & (s20.shift(1) <= s50.shift(1))
        dn = (s20 < s50) & (s20.shift(1) >= s50.shift(1))
        for mask, color, txt, pos in ((up, G, "تقاطع إيجابي", "bottom center"), (dn, R, "تقاطع سلبي", "top center")):
            if mask.any():
                fig.add_trace(go.Scatter(x=x[mask], y=s20[mask], mode="markers+text", text=[txt] * int(mask.sum()),
                                         textposition=pos, textfont=dict(color=color, size=11),
                                         marker=dict(symbol="circle-open", size=14, color=color, line=dict(width=2.5)),
                                         name=txt, showlegend=False), row=1, col=1)

    # آخر سعر
    lc = float(d["Close"].iloc[-1])
    fig.add_hline(y=lc, line=dict(color=G if a["chg1"] >= 0 else R, width=0.8), row=1, col=1,
                  annotation_text=f"<b>{fmt(lc)}</b>", annotation_position="bottom right",
                  annotation_font=dict(color="white"), annotation_bgcolor=G if a["chg1"] >= 0 else R)

    # الحجم
    vcol = np.where(d["Close"] >= d["Open"], "rgba(10,125,79,.55)", "rgba(180,35,24,.55)")
    fig.add_trace(go.Bar(x=x, y=d["Volume"], marker_color=vcol, name="الحجم", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["VOL20"], line=dict(color="gray", width=1.2), name="متوسط الحجم",
                             showlegend=False), row=2, col=1)

    # RSI
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(192,57,43,.10)", line_width=0, row=3, col=1)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(10,125,79,.10)", line_width=0, row=3, col=1)
    fig.add_hline(y=50, line=dict(color="gray", dash="dot", width=1), row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["RSI"], name="RSI", line=dict(color=PUR, width=1.6), showlegend=False),
                  row=3, col=1)

    # MACD
    h = d["MACD_HIST"]
    grow = h.abs() >= h.shift(1).abs()
    hcol = [(("rgba(10,125,79,.8)" if g_ else "rgba(10,125,79,.35)") if v >= 0 else
             ("rgba(180,35,24,.8)" if g_ else "rgba(180,35,24,.35)")) for v, g_ in zip(h, grow)]
    fig.add_trace(go.Bar(x=x, y=h, marker_color=hcol, name="الهيستوجرام", showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["MACD"], name="MACD", line=dict(color=B, width=1.4), showlegend=False),
                  row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["MACD_SIG"], name="الإشارة", line=dict(color=AMB, width=1.4),
                             showlegend=False), row=4, col=1)
    if "الإشارات" in layers:
        dm = d["MACD"] - d["MACD_SIG"]
        mu, md = (dm > 0) & (dm.shift(1) <= 0), (dm < 0) & (dm.shift(1) >= 0)
        for mask, sym, color, nm in ((mu, "triangle-up", G, "تقاطع MACD إيجابي"),
                                     (md, "triangle-down", R, "تقاطع MACD سلبي")):
            if mask.any():
                fig.add_trace(go.Scatter(x=x[mask], y=d["MACD"][mask], mode="markers", name=nm, showlegend=False,
                                         marker=dict(symbol=sym, size=10, color=color)), row=4, col=1)

    weekend = ["fri", "sun"] if saudi else ["sat", "mon"]
    fig.update_xaxes(rangebreaks=[dict(bounds=weekend)])
    fig.update_layout(height=820, margin=dict(l=6, r=6, t=24, b=6), xaxis_rangeslider_visible=False,
                      showlegend=False, hovermode="x unified",
                      bargap=0.15)
    fig.update_yaxes(range=[lo, hi], title_text=cur, row=1, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[30, 50, 70], row=3, col=1)
    return fig


def read_chart(a: dict) -> list:
    """قراءة الشارت بالكلام: (العنوان، اللون g/b/m، النص)."""
    d = a["d"]
    i = len(d) - 1
    c = float(d["Close"].iloc[i])
    col = lambda k, j=i: float(d[k].iloc[j])
    pd_ = lambda x_, y_: (x_ / y_ - 1) * 100
    sg = lambda v: f"{v:+.1f}%"
    out = []

    s20, s50, s200 = col("SMA20"), col("SMA50"), col("SMA200")
    sl = pd_(s50, col("SMA50", i - 10))
    if c > s20 > s50:
        t, x = "g", f"السعر فوق متوسط 20 ({fmt(s20)}) ومتوسط 20 فوق متوسط 50 ({fmt(s50)}) — ترتيب صاعد."
    elif c < s20 < s50:
        t, x = "b", f"السعر تحت متوسط 20 ({fmt(s20)}) ومتوسط 20 تحت متوسط 50 ({fmt(s50)}) — ترتيب هابط."
    else:
        t, x = "m", f"السعر بين المتوسطات (20: {fmt(s20)} • 50: {fmt(s50)}) — الاتجاه غير محسوم."
    x += f" متوسط 50 {'يميل للصعود' if sl > .3 else 'يميل للنزول' if sl < -.3 else 'شبه أفقي'} ({sg(sl)} آخر 10 أيام)."
    if not math.isnan(s200):
        x += (f" والسعر فوق متوسط 200 ({fmt(s200)}) — الاتجاه العام صاعد." if c > s200
              else f" والسعر تحت متوسط 200 ({fmt(s200)}) — الاتجاه العام هابط.")
    out.append(("الاتجاه", t, x))

    cr = None
    for j in range(i, max(i - 60, 0), -1):
        a1, a0 = col("SMA20", j) - col("SMA50", j), col("SMA20", j - 1) - col("SMA50", j - 1)
        if a1 > 0 >= a0:
            cr = ("u", i - j); break
        if a1 < 0 <= a0:
            cr = ("d", i - j); break
    if cr:
        when = f"قبل {cr[1]} يوم" if cr[1] else "اليوم"
        out.append(("تقاطع المتوسطات", "g" if cr[0] == "u" else "b",
                    f"متوسط 20 {'قطع متوسط 50 للأعلى' if cr[0] == 'u' else 'قطع متوسط 50 للأسفل'} {when} — "
                    + ("إشارة إيجابية للزخم (الدائرة الخضراء على الشارت)." if cr[0] == "u"
                       else "إشارة سلبية للزخم (الدائرة الحمراء على الشارت).")))
    else:
        out.append(("تقاطع المتوسطات", "m", "ما فيه تقاطع بين متوسط 20 و50 آخر 60 يوم — الاتجاه الحالي مستمر بدون إشارة جديدة."))

    bw = (d["BBU"] - d["BBL"]) / d["SMA20"]
    avg = float(bw.tail(120).mean())
    up_, lw_ = col("BBU"), col("BBL")
    pb = (c - lw_) / (up_ - lw_) if up_ > lw_ else 0.5
    bx, bt = f"السعر عند {pb*100:.0f}% من نطاق بولنجر ({fmt(lw_)} – {fmt(up_)}). ", "g"
    if pb > 1:
        bt, bx = "m", bx + "أغلق فوق الحد العلوي — قوة شرائية، لكن التصحيح القريب محتمل."
    elif pb > .8:
        bt, bx = "m", bx + "قريب من الحد العلوي — زخم قوي، لا تطارد السعر."
    elif pb < 0:
        bt, bx = "b", bx + "أغلق تحت الحد السفلي — ضغط بيع قوي، والارتداد ممكن لكنه مخاطرة."
    elif pb < .2:
        bt, bx = "m", bx + "قريب من الحد السفلي — منطقة ارتداد محتملة إذا الاتجاه العام صاعد."
    else:
        bx += "في وسط النطاق — حركة طبيعية."
    if float(bw.iloc[i]) < .75 * avg:
        bx += " النطاق ضيق جداً (انضغاط) — غالباً تجي بعده حركة قوية، راقب اتجاه الخروج."
    out.append(("نطاق بولنجر", bt, bx))

    r, r5 = col("RSI"), col("RSI", i - 5)
    rt = "b" if r > 70 else "m" if r < 30 else "g" if 45 <= r <= 65 else "m"
    rs = ("تشبع شرائي — الأفضل انتظار تهدئة." if r > 70 else "تشبع بيعي — ارتداد محتمل لكن لا تستعجل." if r < 30
          else "فوق 50 — المشترين مسيطرين." if r >= 50 else "تحت 50 — البائعين مسيطرين.")
    out.append(("مؤشر RSI", rt, f"عند {r:.0f} ({'صاعد' if r >= r5 else 'نازل'} من {r5:.0f} قبل 5 أيام). {rs}"))

    mc = None
    for j in range(i, max(i - 30, 0), -1):
        a1, a0 = col("MACD", j) - col("MACD_SIG", j), col("MACD", j - 1) - col("MACD_SIG", j - 1)
        if a1 > 0 >= a0:
            mc = ("u", i - j); break
        if a1 < 0 <= a0:
            mc = ("d", i - j); break
    ab = col("MACD") > col("MACD_SIG")
    gr = abs(col("MACD_HIST")) > abs(col("MACD_HIST", i - 1))
    mtxt = f"{'فوق' if ab else 'تحت'} خط الإشارة و{'فوق' if col('MACD') > 0 else 'تحت'} الصفر"
    if mc:
        mtxt += f"، وآخر تقاطع {'إيجابي' if mc[0] == 'u' else 'سلبي'} {'قبل ' + str(mc[1]) + ' يوم' if mc[1] else 'اليوم'}"
    mtxt += ". " + (("الزخم الإيجابي يقوى." if gr else "الزخم الإيجابي يضعف.") if ab
                    else ("الزخم السلبي يقوى." if gr else "الزخم السلبي يضعف."))
    out.append(("مؤشر MACD", "g" if ab else "b", mtxt))

    vr = col("Volume") / col("VOL20") if col("VOL20") else 1
    ud = c >= col("Close", i - 1)
    vt = ("g" if ud else "b") if vr > 1.3 else "m"
    vx = (" مع صعود — دخول سيولة يؤكد الحركة." if ud else " مع نزول — خروج سيولة، انتبه.") if vr > 1.3 else \
         (" — تداول هادئ، الحركة بدون تأكيد." if vr < .7 else " — تداول طبيعي.")
    out.append(("الحجم والسيولة", vt, f"حجم آخر يوم {vr:.1f}× متوسط 20 يوم{vx}"))

    ns = a["supports"][0] if a["supports"] else None
    nr = a["resists"][0] if a["resists"] else None
    sx = (f"أقرب مقاومة {fmt(nr)} ({sg(pd_(nr, c))})" if nr else "السهم عند أعلى مستوياته — ما فيه مقاومة قريبة")
    sx += (f"، وأقرب دعم {fmt(ns)} ({sg(pd_(ns, c))})" if ns else "، وما فيه دعم قريب")
    sx += f". قمة 52 أسبوع {fmt(a['hi52'])} ({sg(pd_(a['hi52'], c))} عن السعر)."
    out.append(("الدعم والمقاومة", "m", sx))

    o, h, l = col("Open"), col("High"), col("Low")
    bd, rg = abs(c - o), (h - l) or 1
    uw, lw = h - max(o, c), min(o, c) - l
    if bd < .1 * rg:
        ct, cn = "m", "دوجي — تردد وتوازن بين المشترين والبائعين، انتظر شمعة تأكيد."
    elif lw > 2 * bd and uw < bd:
        ct, cn = "g", "مطرقة — رفض للنزول، إشارة ارتداد محتملة خاصة عند الدعم."
    elif uw > 2 * bd and lw < bd:
        ct, cn = "b", "شهاب — رفض للصعود، إشارة ضعف محتملة خاصة عند المقاومة."
    elif bd > 1.2 * a["atr"]:
        ct = "g" if c > o else "b"
        cn = "شمعة صاعدة قوية — سيطرة واضحة للمشترين." if c > o else "شمعة هابطة قوية — سيطرة واضحة للبائعين."
    else:
        ct, cn = "m", ("شمعة صاعدة عادية." if c > o else "شمعة هابطة عادية.")
    out.append(("شمعة آخر يوم", ct, cn))
    return out


SAUDI_SCAN = [
    "2222", "1120", "1180", "2010", "7010", "1211", "2082", "1150", "1010", "1060", "1050", "1140",
    "1080", "4190", "2280", "4013", "5110", "2350", "2020", "2310", "2290", "2001", "4002", "4004",
    "4164", "4001", "4003", "4280", "4300", "4321", "4250", "7020", "7030", "7203", "7202", "2050",
    "6010", "1830", "3030", "3020", "3060", "3050", "1303", "1302", "2083", "4030", "4031", "1111",
    "8010", "8210", "2081", "4220", "4100", "4200", "2250", "1320", "2330", "6004", "4142", "2223",
    "4263", "4261", "1810", "4007", "4009", "4005", "2060",
]
US_SCAN = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX", "JPM", "V", "MA",
    "COST", "LLY", "UNH", "XOM", "WMT", "ORCL", "CRM", "ADBE", "INTC", "QCOM", "MU", "PLTR", "UBER",
    "SHOP", "COIN", "CRWD", "PANW", "NOW", "SNOW", "ABNB", "BA", "CAT", "GE", "DIS", "NKE", "SBUX",
    "PYPL", "SMCI", "ARM", "TSM", "ASML", "BABA", "PDD", "PFE", "KO", "PEP", "MCD", "HD", "GS", "MS",
    "BAC", "WFC", "SOFI", "ANET", "DELL", "MRVL", "LULU",
]


def scan(market: str) -> list:
    """يفحص قائمة الأسهم ويرجع المرشحين مرتبين من الأفضل."""
    import yfinance as yf
    codes = SAUDI_SCAN if market == "sa" else US_SCAN
    tickers = [normalize_symbol(c) for c in codes]
    raw = yf.download(tickers, period="1y", interval="1d", group_by="ticker",
                      auto_adjust=True, threads=True, progress=False)
    picks, checked = [], 0
    for code, t in zip(codes, tickers):
        try:
            df = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception:
            continue
        if len(df) < 120:
            continue
        checked += 1
        try:
            a = analyze(df)
        except Exception:
            continue
        if a["tone"] == "bad" or a["rr1"] < 1.5:
            continue
        a.pop("d", None)
        a["code"] = code
        picks.append(a)
    picks.sort(key=lambda a: (a["tone"] == "good", a["score"], a["rr1"]), reverse=True)
    return picks[:5], checked


def scanner():
    import streamlit as st
    scan_cached = st.cache_data(ttl=1800, show_spinner=False)(scan)
    st.caption("يفحص أكثر الأسهم سيولة بنفس قواعد التحليل، ويعرض أفضل 3 إلى 5 فرص للمضاربة.")
    market = st.radio("السوق", ["السوق السعودي", "السوق الأمريكي"], horizontal=True)
    if not st.button("ابحث عن الفرص", type="primary", width="stretch"):
        return
    mk = "sa" if market == "السوق السعودي" else "us"
    cur_ar = "ريال" if mk == "sa" else "دولار"
    with st.spinner("جاري فحص الأسهم... (قد يأخذ دقيقة)"):
        try:
            picks, checked = scan_cached(mk)
        except Exception as e:
            st.error(f"تعذّر جلب البيانات الآن، جرّب بعد دقيقة. ({type(e).__name__})")
            return
    if checked == 0:
        st.error("تعذّر جلب بيانات الأسهم الآن، جرّب بعد دقيقة.")
        return
    if not picks:
        st.warning(f"فحصت {checked} سهم وما فيه ولا سهم يحقق الشروط اليوم. السوق ضعيف — الأفضل الانتظار.")
        return
    note = "" if len(picks) >= 3 else " — السوق ضعيف، فالفرص قليلة اليوم"
    st.success(f"فحصت {checked} سهم، وهذي أفضل {len(picks)} فرص{note}")
    for a in picks:
        name = SAUDI_NAMES.get(a["code"]) or a["code"]
        if a["entry_type"] == "now":
            when = "دخول من السعر الحالي"
        else:
            when = f"انتظر نزوله لمنطقة {fmt(a['zone'][0])} – {fmt(a['zone'][1])}"
        tone_cls = "plus" if a["tone"] == "good" else "mid-t"
        st.markdown(f"""
<div class="pick">
 <div class="pick-h"><b>{name} <span class="code">({a['code']})</span></b><span class="{tone_cls}">{a['verdict']}</span></div>
 <div class="pick-s">آخر سعر {fmt(a['price'])} {cur_ar} • التقييم {a['score']}/100 • {when}</div>
 <div class="plan">
  <div class="card c-entry"><small>الدخول</small><b>{fmt(a['entry'])}</b></div>
  <div class="card c-stop"><small>الوقف</small><b>{fmt(a['stop'])}</b><span>-{a['risk']/a['entry']*100:.1f}%</span></div>
  <div class="card c-t1"><small>الهدف 1</small><b>{fmt(a['t1'])}</b><span>+{(a['t1']/a['entry']-1)*100:.1f}%</span></div>
  <div class="card c-t2"><small>الهدف 2</small><b>{fmt(a['t2'])}</b><span>+{(a['t2']/a['entry']-1)*100:.1f}%</span></div>
 </div>
</div>""", unsafe_allow_html=True)
    st.caption("للتفاصيل والرسم البياني: اكتب رمز السهم في تبويب «تحليل سهم». "
               "النتائج آلية وليست توصية — راجع أخبار الشركة والتزم بالوقف.")


def main():
    import streamlit as st

    st.set_page_config(page_title="محلل الأسهم للمضاربة", page_icon="📈", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("محلل الأسهم للمضاربة")
    tab1, tab2 = st.tabs(["تحليل سهم", "أفضل الفرص"])
    with tab1:
        single()
    with tab2:
        scanner()


def single():
    import streamlit as st
    st.caption("اكتب رمز سهم سعودي (مثل 2222) أو أمريكي (مثل AAPL أو NVDA)")

    load_cached = st.cache_data(ttl=900, show_spinner=False)(load)

    with st.form("q"):
        raw = st.text_input("رمز السهم", placeholder="2222 أو AAPL")
        with st.expander("إعدادات حجم الصفقة (اختياري)"):
            capital = st.number_input("رأس المال المخصص للمضاربة", min_value=0.0, value=50000.0, step=1000.0)
            risk_pct = st.slider("أقصى خسارة من رأس المال في الصفقة الواحدة %", 0.25, 5.0, 1.0, 0.25)
        go_btn = st.form_submit_button("حلّل السهم", width="stretch", type="primary")

    if go_btn and raw.strip():
        st.session_state["last_symbol"] = raw.strip()
    raw = st.session_state.get("last_symbol", "")
    if not raw:
        st.info("التحليل يناسب المضاربة السريعة (من أيام إلى أسابيع) على الإطار اليومي.")
        return

    symbol = normalize_symbol(raw)
    with st.spinner("جاري جلب البيانات والتحليل..."):
        try:
            df, meta = load_cached(symbol)
        except Exception as e:  # شبكة أو حظر مؤقت من Yahoo
            st.error(f"تعذّر جلب البيانات الآن، جرّب بعد دقيقة. ({type(e).__name__})")
            return
    if df is None or len(df) < 60:
        st.error(f"ما لقيت بيانات كافية للرمز {symbol}. تأكد من الرمز (السعودي 4 أرقام، الأمريكي حروف).")
        return

    a = analyze(df)
    saudi = is_saudi(symbol)
    cur = meta.get("currency") or ("SAR" if saudi else "USD")
    cur_ar = {"SAR": "ريال", "USD": "دولار"}.get(cur, cur)
    code = symbol.replace(".SR", "")
    name = SAUDI_NAMES.get(code) or meta.get("name") or symbol

    st.subheader(f"{name} ({code})")
    pc = lambda v: f'<b class="{"plus" if v >= 0 else "minus"}">{v:+.1f}%</b>'
    st.markdown(f'''<div class="plan row3">
 <div class="card"><small>آخر سعر ({cur_ar})</small><b>{fmt(a["price"])}</b></div>
 <div class="card"><small>اليوم</small>{pc(a["chg1"])}</div>
 <div class="card"><small>أسبوع</small>{pc(a["chg5"])}</div>
 <div class="card"><small>شهر</small>{pc(a["chg21"])}</div>
</div>''', unsafe_allow_html=True)
    st.caption(f"آخر إغلاق بتاريخ {a['date']:%Y-%m-%d} • البيانات من Yahoo Finance وقد تتأخر 15–20 دقيقة")

    sub = {"good": "الإشارات الفنية متوافقة والسعر في منطقة دخول جيدة.",
           "mid": "الاتجاه مقبول لكن السعر الحالي ليس أفضل نقطة دخول.",
           "bad": "الإشارات الفنية سلبية؛ المخاطرة أعلى من العائد المتوقع."}[a["tone"]]
    st.markdown(f'<div class="verdict {a["tone"]}"><h2>{a["verdict"]}</h2>'
                f'<p>التقييم الفني: {a["score"]} من 100 — {sub}</p></div>', unsafe_allow_html=True)

    if a["tone"] == "bad":
        st.markdown("#### متى يصير السهم مناسب للدخول؟")
        st.markdown("ما فيه خطة دخول الآن. راقب السهم، ولا تفكر في الدخول إلا بعد ما تتحقق هذي الشروط:")
        st.markdown("\n".join(f"- {c}" for c in a["conditions"]))
        watch = []
        if a["resists"]:
            watch.append(f"**مقاومة للمراقبة:** {fmt(a['resists'][0])} — إغلاق فوقها بسيولة عالية إشارة تحسّن.")
        if a["supports"]:
            watch.append(f"**دعم للمراقبة:** {fmt(a['supports'][0])} — كسره يعني نزول إضافي محتمل.")
        if watch:
            st.markdown("\n".join(f"- {w}" for w in watch))
        st.caption("لما تتحقق الشروط، حلّل السهم من جديد وبيطلع لك سعر الدخول والوقف والأهداف.")
    else:
        if a["entry_type"] == "now":
            entry_note = f"الدخول من السعر الحالي حتى {fmt(a['zone'][0])}"
        else:
            entry_note = f"انتظر نزول السعر لمنطقة {fmt(a['zone'][0])} – {fmt(a['zone'][1])}"
        risk_pct_trade = a["risk"] / a["entry"] * 100
        st.markdown("#### خطة الصفقة")
        st.markdown(f"""
<div class="plan">
 <div class="card c-entry"><small>سعر الدخول</small><b>{fmt(a['entry'])}</b><span>{entry_note}</span></div>
 <div class="card c-stop"><small>وقف الخسارة</small><b>{fmt(a['stop'])}</b><span>إغلاق يومي تحته = خروج ({risk_pct_trade:.1f}-%)</span></div>
 <div class="card c-t1"><small>الهدف الأول</small><b>{fmt(a['t1'])}</b><span>+{(a['t1']/a['entry']-1)*100:.1f}% • العائد {a['rr1']:.1f} × المخاطرة</span></div>
 <div class="card c-t2"><small>الهدف الثاني</small><b>{fmt(a['t2'])}</b><span>+{(a['t2']/a['entry']-1)*100:.1f}% • العائد {a['rr2']:.1f} × المخاطرة</span></div>
</div>""", unsafe_allow_html=True)

        tips = ["عند الهدف الأول: بِع نصف الكمية وارفع وقف الخسارة لسعر الدخول.",
                "الباقي يُترك للهدف الثاني مع وقف متحرك تحت متوسط 20 يوم."]
        if a["breakout"]:
            tips.insert(0, f"دخول بديل بالاختراق: إغلاق يومي فوق {fmt(a['breakout'])} بحجم تداول أعلى من المعتاد.")
        if a["note_far"]:
            tips.append("أقرب دعم بعيد عن الدخول، لذلك الوقف محسوب على تذبذب السهم (ATR) — خفّف الكمية.")
        if saudi:
            tips.append("قرّب الأسعار لأقرب وحدة تغيّر سعري في تداول عند وضع الأوامر.")
        st.markdown("\n".join(f"- {t}" for t in tips))

        if capital > 0 and a["risk"] > 0:
            qty = math.floor(capital * risk_pct / 100 / a["risk"])
            qty = min(qty, math.floor(capital / a["entry"]))
            cost, loss = qty * a["entry"], qty * a["risk"]
            st.markdown("#### حجم الصفقة المقترح")
            st.markdown(f'''<div class="plan">
 <div class="card"><small>عدد الأسهم</small><b>{qty:,}</b></div>
 <div class="card"><small>قيمة الصفقة ({cur_ar})</small><b>{fmt(cost, 0)}</b></div>
 <div class="card"><small>الخسارة لو ضرب الوقف ({cur_ar})</small><b class="minus">{fmt(loss, 0)}</b></div>
</div>''', unsafe_allow_html=True)

    st.markdown("#### تحليل الشارت")
    layers = st.pills("طبقات الشارت", LAYERS, selection_mode="multi", default=LAYERS,
                      key="layers", label_visibility="collapsed")
    st.plotly_chart(chart(a, cur_ar, layers or [], saudi), width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False})
    key = [("#1f6feb", "متوسط 20"), ("#e3a008", "متوسط 50"), ("#8250df", "متوسط 200"),
           ("rgba(128,128,128,.35)", "نطاق بولنجر"), ("rgba(255,111,89,.5)", "مقاومة"), ("rgba(14,165,164,.5)", "دعم")]
    if a["tone"] != "bad":
        key += [("rgba(10,125,79,.4)", "منطقة الربح"), ("rgba(192,57,43,.4)", "منطقة المخاطرة")]
    st.markdown('<div class="key">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in key)
                + "</div>", unsafe_allow_html=True)
    st.caption("الدوائر = تقاطع متوسط 20 مع 50 • المثلثات = تقاطع MACD مع خط الإشارة • "
               "RSI فوق 70 تشبع شرائي وتحت 30 تشبع بيعي • المس الشارت لتفاصيل أي يوم، "
               "واضغط الأزرار فوقه لإخفاء أو إظهار الطبقات")

    st.markdown("#### قراءة الشارت")
    st.markdown('<div class="read">' + "".join(
        f'<div class="r-{t}"><b>{h}</b><p>{x}</p></div>' for h, t, x in read_chart(a)) + "</div>",
        unsafe_allow_html=True)

    st.markdown("#### أسباب التقييم")
    html = "".join(
        f'<div class="reason"><span class="{"plus" if p > 0 else "minus"}">{"+" if p > 0 else "−"}{abs(p)}</span> &nbsp;{t}</div>'
        for p, t in a["reasons"])
    st.markdown(html, unsafe_allow_html=True)

    st.markdown("#### المستويات المهمة")
    c1, c2 = st.columns(2)
    c1.markdown("**المقاومات**\n" + ("\n".join(f"- {fmt(r)}" for r in a["resists"]) or "- السهم عند أعلى مستوياته"))
    c2.markdown("**الدعوم**\n" + ("\n".join(f"- {fmt(s)}" for s in a["supports"]) or "- لا يوجد دعم قريب"))
    st.caption(f"أعلى 52 أسبوع: {fmt(a['hi52'])} • أدنى 52 أسبوع: {fmt(a['lo52'])} • "
               f"التذبذب اليومي (ATR): {fmt(a['atr'])}")

    extra = []
    if meta.get("sector"):
        extra.append(f"القطاع: {meta['sector']}")
    if meta.get("pe"):
        extra.append(f"مكرر الربحية: {meta['pe']:.1f}")
    if meta.get("mcap"):
        extra.append(f"القيمة السوقية: {meta['mcap']/1e9:,.1f} مليار {cur_ar}")
    if extra:
        st.caption(" • ".join(extra))

    st.divider()
    st.caption("هذا تحليل فني آلي مبني على الأسعار السابقة، وليس توصية استثمارية. "
               "راجع الأخبار وإعلانات الشركة قبل أي قرار، والتزم بوقف الخسارة.")


if __name__ == "__main__":
    main()
