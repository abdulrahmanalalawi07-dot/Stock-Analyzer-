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

    chg = lambda n: (price / float(d["Close"].iloc[-1 - n]) - 1) * 100 if len(d) > n else float("nan")
    return dict(
        d=d, price=price, atr=atr, rsi=rsi, score=score, verdict=verdict, tone=tone,
        reasons=reasons, entry=entry, zone=zone, entry_type=entry_type, breakout=breakout,
        stop=stop, risk=risk, t1=t1, t2=t2, rr1=rr1, rr2=rr2, note_far=note_far,
        supports=sorted(supports, reverse=True)[:3], resists=resists[:3],
        hi52=float(d["High"].tail(252).max()), lo52=float(d["Low"].tail(252).min()),
        chg1=chg(1), chg5=chg(5), chg21=chg(21), downtrend=downtrend,
        date=d.index[-1],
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


def chart(a: dict, cur: str):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    d = a["d"].tail(130)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.16, 0.22],
                        vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"],
                                 close=d["Close"], name="السعر",
                                 increasing_line_color="#0a7d4f", decreasing_line_color="#b42318"),
                  row=1, col=1)
    for col, color in (("SMA20", "#1f6feb"), ("SMA50", "#e3a008"), ("SMA200", "#8250df")):
        if d[col].notna().any():
            fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col.replace("SMA", "متوسط "),
                                     line=dict(color=color, width=1.4)), row=1, col=1)
    lines = [("دخول", a["entry"], "#1f6feb", "dash"), ("وقف", a["stop"], "#b42318", "dot"),
             ("هدف 1", a["t1"], "#0a7d4f", "dash"), ("هدف 2", a["t2"], "#0a7d4f", "dot")]
    for name, y, color, dash in lines:
        fig.add_hline(y=y, line=dict(color=color, dash=dash, width=1.3), row=1, col=1,
                      annotation_text=f"{name} {fmt(y)}", annotation_position="top left",
                      annotation_font_color=color)
    colors = np.where(d["Close"] >= d["Open"], "#0a7d4f", "#b42318")
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=colors, name="الحجم",
                         showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI", line=dict(color="#8250df")),
                  row=3, col=1)
    for y in (30, 70):
        fig.add_hline(y=y, line=dict(color="gray", dash="dot", width=1), row=3, col=1)
    fig.update_layout(height=640, margin=dict(l=8, r=8, t=10, b=8), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.04, x=0), hovermode="x unified")
    fig.update_yaxes(title_text=cur, row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return fig


def main():
    import streamlit as st

    st.set_page_config(page_title="محلل الأسهم للمضاربة", page_icon="📈", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("محلل الأسهم للمضاربة")
    st.caption("اكتب رمز سهم سعودي (مثل 2222) أو أمريكي (مثل AAPL أو NVDA)")

    load_cached = st.cache_data(ttl=900, show_spinner=False)(load)

    with st.form("q"):
        raw = st.text_input("رمز السهم", placeholder="2222 أو AAPL")
        with st.expander("إعدادات حجم الصفقة (اختياري)"):
            capital = st.number_input("رأس المال المخصص للمضاربة", min_value=0.0, value=50000.0, step=1000.0)
            risk_pct = st.slider("أقصى خسارة من رأس المال في الصفقة الواحدة %", 0.25, 5.0, 1.0, 0.25)
        go_btn = st.form_submit_button("حلّل السهم", width="stretch", type="primary")

    if not go_btn or not raw.strip():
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

    if a["entry_type"] == "now":
        entry_note = f"الدخول من السعر الحالي حتى {fmt(a['zone'][0])}"
    else:
        entry_note = f"انتظر نزول السعر لمنطقة {fmt(a['zone'][0])} – {fmt(a['zone'][1])}"
    risk_pct_trade = a["risk"] / a["entry"] * 100
    st.markdown("#### خطة الصفقة")
    if a["tone"] == "bad":
        st.warning("الخطة أدناه للمتابعة فقط — لا يُنصح بالدخول حتى تتحسن الإشارات.")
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

    st.markdown("#### الرسم البياني")
    st.plotly_chart(chart(a, cur_ar), width="stretch", config={"displayModeBar": False})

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
