import json
import re
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st
import yfinance as yf
import pandas as pd
from google import genai

# 1. 앱 기본 설정
st.set_page_config(page_title="나만의 AI 주식 비서", page_icon="📈", layout="wide")

st.title("📈 나만의 AI 주식 분석 & 시뮬레이션")
st.caption("국장(코스피200+코스닥150) / 미장(S&P500+나스닥100) 우량주 기반")

# 기본 AI 모델 우선순위
DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.0-flash",
    "gemini-2.5-pro",
]

# 국장 대표 우량주 풀 (코스피200 + 코스닥150 핵심)
KR_UNIVERSE = {
    "삼성전자": "005930.KS", "SK하이닉스": "000660.KS", "현대차": "005380.KS",
    "기아": "000270.KS", "한화에어로스페이스": "012450.KS", "HD현대중공업": "329180.KS",
    "KB금융": "105560.KS", "셀트리온": "068270.KS", "NAVER": "035420.KS",
    "삼성바이오로직스": "207940.KS", "두산에너빌리티": "034020.KS", "알테오젠": "196170.KQ",
}

# 미장 대표 우량주 풀 (S&P500 + 나스닥100 핵심)
US_UNIVERSE = {
    "엔비디아 (NVDA)": "NVDA", "애플 (AAPL)": "AAPL", "마이크로소프트 (MSFT)": "MSFT",
    "아마존 (AMZN)": "AMZN", "구글 (GOOGL)": "GOOGL", "메타 (META)": "META",
    "테슬라 (TSLA)": "TSLA", "브로드컴 (AVGO)": "AVGO", "일라이릴리 (LLY)": "LLY",
    "JP모건 (JPM)": "JPM", "팔란티어 (PLTR)": "PLTR", "코스트코 (COST)": "COST",
}

# 빠른 검색용 매핑
KR_TICKER_MAP = {k.lower().replace(" ", ""): v for k, v in KR_UNIVERSE.items()}
KR_TICKER_MAP.update({
    "하이닉스": "000660.KS", "네이버": "035420.KS", "카카오": "035720.KS",
    "포스코홀딩스": "005490.KS", "lg에너지솔루션": "373220.KS", "에코프로비엠": "247540.KQ",
    "에코프로": "086520.KQ", "신한지주": "055550.KS", "hlb": "028300.KQ",
})

# 세션 상태 초기화
if "model_priority" not in st.session_state:
    st.session_state["model_priority"] = DEFAULT_MODELS
if "ping_results" not in st.session_state:
    st.session_state["ping_results"] = []


def init_sim_state():
    if "sim_data" not in st.session_state:
        st.session_state["sim_data"] = {
            "KR": {
                "단타": {"seed": 5_000_000, "cash": 5_000_000, "holdings": {}},
                "중기⭐": {"seed": 10_000_000, "cash": 10_000_000, "holdings": {}},
                "장기": {"seed": 10_000_000, "cash": 10_000_000, "holdings": {}},
                "logs": [],
            },
            "US": {
                "단타": {"seed": 4000.0, "cash": 4000.0, "holdings": {}},
                "중기⭐": {"seed": 7000.0, "cash": 7000.0, "holdings": {}},
                "장기": {"seed": 7000.0, "cash": 7000.0, "holdings": {}},
                "logs": [],
            },
        }


init_sim_state()


# ⭐ 1. 무료 실시간 구글 뉴스 RSS 수집
def fetch_google_news(query: str, market: str, max_items: int = 5):
    try:
        if market == "KR":
            q = urllib.parse.quote(f"{query} 주가 OR 실적")
            url = f"https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
        else:
            q = urllib.parse.quote(f"{query} stock OR earnings")
            url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"

        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_data = resp.read()

        root = ET.fromstring(xml_data)
        news_list = []
        for item in root.findall(".//item")[:max_items]:
            title = item.findtext("title", "").strip()
            pub_date = item.findtext("pubDate", "").strip()
            link = item.findtext("link", "").strip()
            if title:
                news_list.append({"title": title, "date": pub_date, "link": link})
        return news_list
    except Exception:
        return []


# ⭐ 2. 실제 주가 & 6개월 차트 수집 (yfinance)
def fetch_stock_chart(query: str, market: str):
    q_clean = query.strip()
    ticker_symbol = None

    if market == "KR":
        if q_clean.isdigit() and len(q_clean) == 6:
            for suffix in [".KS", ".KQ"]:
                hist = yf.Ticker(q_clean + suffix).history(period="6mo")
                if not hist.empty:
                    return q_clean + suffix, hist
        mapped = KR_TICKER_MAP.get(q_clean.lower().replace(" ", ""))
        if mapped:
            ticker_symbol = mapped
    else:
        if q_clean.isascii():
            ticker_symbol = q_clean.upper()

    if not ticker_symbol:
        try:
            search_res = yf.Search(q_clean, max_results=3).quotes
            if search_res:
                ticker_symbol = search_res[0].get("symbol")
        except Exception:
            pass

    if ticker_symbol:
        try:
            hist = yf.Ticker(ticker_symbol).history(period="6mo")
            if not hist.empty:
                return ticker_symbol, hist
        except Exception:
            pass

    return None, None


# ⭐ 3. AI 모델 호출 공통 함수 (우선순위 자동 전환)
def call_gemini(prompt: str, key: str):
    client = genai.Client(api_key=key)
    errors = []
    for model_name in st.session_state["model_priority"]:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            return response.text, model_name
        except Exception as e:
            errors.append(f"[{model_name}] {e}")
            continue
    raise RuntimeError("모든 AI 모델 호출 실패:\n" + "\n".join(errors))


# ⭐ 4. 전체 제미나이 모델 병렬 신호 테스트
def ping_single_model(model_name: str, key: str):
    start = time.time()
    try:
        client = genai.Client(api_key=key)
        client.models.generate_content(model=model_name, contents="hi")
        return {"model": model_name, "status": "🟢 성공", "time": round(time.time() - start, 2)}
    except Exception:
        return {"model": model_name, "status": "🔴 실패", "time": 999.0}


def run_all_models_ping(key: str):
    client = genai.Client(api_key=key)
    candidates = []
    for m in client.models.list():
        name = m.name.replace("models/", "")
        actions = getattr(m, "supported_actions", []) or []
        if (
            "gemini" in name.lower()
            and "generateContent" in actions
            and not any(x in name.lower() for x in ["embedding", "imagen", "veo", "tts", "audio"])
        ):
            candidates.append(name)

    results = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(ping_single_model, m, key): m for m in candidates}
        for future in as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda x: x["time"])
    return results


# ⭐ 5. 기업 요약 분석 함수
def analyze_company(company_name: str, market_label: str, news_items: list, key: str):
    news_text = "\n".join([f"- [{n['date']}] {n['title']}" for n in news_items]) if news_items else "(수집된 최신 뉴스 없음)"
    prompt = f"""
    너는 전문 주식 애널리스트야. 사용자가 '{market_label}'의 '{company_name}'에 대해 분석을 요청했어.
    아래 [실시간 수집된 최신 뉴스]를 반영해 4가지 항목을 깔끔하게 한국어로 정리해 줘.

    [실시간 수집된 최신 뉴스]
    {news_text}

    [작성 항목]
    1. **기업 한 줄 요약**: 무엇으로 돈을 버는 회사인지 초보자도 이해하기 쉽게
    2. **주력 제품 및 서비스**: 핵심 매출원 2~3가지
    3. **최근 핵심 이슈 (실시간 뉴스 기반)**: 최근 호재/악재 및 주가 영향 요약
    4. **우량주 체크**: 코스피200/코스닥150(국장) 또는 S&P500/나스닥100(미장) 해당 여부 및 주의점
    """
    return call_gemini(prompt, key)


# ⭐ 6. AI 3종 시뮬레이션 매매 판단 함수 (JSON 반환)
def run_ai_simulation_step(market_code: str, strategy: str, stock_name: str, ticker: str, key: str):
    hist = yf.Ticker(ticker).history(period="1mo")
    if hist.empty:
        raise ValueError(f"{stock_name}({ticker})의 실제 주가를 불러오지 못했습니다.")

    current_price = float(hist["Close"].iloc[-1])
    price_5d_ago = float(hist["Close"].iloc[-5]) if len(hist) >= 5 else current_price
    change_5d = ((current_price - price_5d_ago) / price_5d_ago) * 100

    news_items = fetch_google_news(stock_name.split(" (")[0], market_code, max_items=4)
    news_text = "\n".join([f"- {n['title']}" for n in news_items]) if news_items else "최신 뉴스 없음"

    portfolio = st.session_state["sim_data"][market_code][strategy]
    holding_qty = portfolio["holdings"].get(ticker, {}).get("qty", 0)
    currency_unit = "원" if market_code == "KR" else "달러($)"

    strategy_desc = {
        "단타": "짧은 추세, 단기 수급, 최근 이슈 중심의 단기 스윙 전략",
        "중기⭐": "실적 모멘텀, 산업 트렌드, 추세 기반의 중기 전략 (사용자가 실제 돈으로 똑같이 따라 투자할 실전 미러링 대상이므로 매우 보수적이고 구체적인 근거 필수)",
        "장기": "기업 펀더멘털, 독점력, 장기 성장성 기반의 장기 적립/보유 전략",
    }[strategy]

    prompt = f"""
    너는 '{strategy}' 전담 AI 펀드매니저야.
    전략 성격: {strategy_desc}

    [대상 종목 정보]
    - 종목: {stock_name} ({ticker})
    - 현재 실제 주가: {current_price:,.2f} {currency_unit} (최근 5거래일 등락률: {change_5d:+.2f}%)
    - 현재 보유 수량: {holding_qty}주
    - 현재 가용 예수금: {portfolio['cash']:,.2f} {currency_unit}
    - 최신 뉴스:
    {news_text}

    위 정보를 바탕으로 지금 이 종목에 대해 '매수', '매도', '관망' 중 하나를 결정해 줘.
    (보유 수량이 0주이면 '매도'는 선택하지 마.)

    반드시 아래 JSON 형식으로만 답하고, 다른 설명이나 마크다운 기호는 넣지 마:
    {{
        "action": "매수" 또는 "매도" 또는 "관망",
        "allocation_pct": 10에서 30 사이의 정수 (매수 시 시드 대비 추천 비중 %, 매도/관망이면 0),
        "entry_reason": "진입/청산/관망에 대한 구체적 사유 (실적, 이슈, 추세 등 2~3문장)",
        "target_price": 목표가 숫자 (매수/관망 시 현재가 대비 합리적 목표가, 숫자만),
        "stop_loss_price": 손절가 숫자 (리스크 관리 손절 라인, 숫자만),
        "risk_factors": "이 판단이 틀릴 수 있는 핵심 리스크/반론 1~2가지"
    }}
    """

    raw_text, used_model = call_gemini(prompt, key)
    json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not json_match:
        raise ValueError(f"AI 응답을 JSON으로 해석하지 못했습니다: {raw_text[:200]}")

    decision = json.loads(json_match.group())
    action = decision.get("action", "관망")
    alloc_pct = int(decision.get("allocation_pct", 0))

    qty_traded = 0
    if action == "매수" and portfolio["cash"] >= current_price:
        budget = min(portfolio["cash"], portfolio["seed"] * (max(alloc_pct, 10) / 100.0))
        qty_traded = int(budget // current_price)
        if qty_traded > 0:
            cost = qty_traded * current_price
            portfolio["cash"] -= cost
            prev = portfolio["holdings"].get(ticker, {"name": stock_name, "qty": 0, "avg_price": 0.0})
            total_qty = prev["qty"] + qty_traded
            new_avg = ((prev["qty"] * prev["avg_price"]) + cost) / total_qty
            portfolio["holdings"][ticker] = {"name": stock_name, "qty": total_qty, "avg_price": new_avg}
        else:
            action = "관망 (예수금 부족)"

    elif action == "매도" and holding_qty > 0:
        qty_traded = holding_qty
        proceeds = qty_traded * current_price
        portfolio["cash"] += proceeds
        del portfolio["holdings"][ticker]

    log_entry = {
        "일시": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "전략": strategy,
        "종목": stock_name,
        "티커": ticker,
        "판단": action,
        "단가": round(current_price, 2),
        "수량": qty_traded,
        "비중(%)": alloc_pct if action == "매수" else 0,
        "목표가": decision.get("target_price", 0),
        "손절가": decision.get("stop_loss_price", 0),
        "진입_청산_사유": decision.get("entry_reason", ""),
        "리스크_요인": decision.get("risk_factors", ""),
        "모델": used_model,
        "실전미러링": False,
    }
    st.session_state["sim_data"][market_code]["logs"].insert(0, log_entry)
    return log_entry


# 2. 사이드바: API 키 & 신호 테스트
with st.sidebar:
    st.header("⚙️ 설정 & AI 신호 테스트")
    api_key = st.secrets.get("GEMINI_API_KEY", "") if "GEMINI_API_KEY" in st.secrets else ""
    if not api_key:
        api_key = st.text_input("Gemini API 키 입력", type="password")
    else:
        st.success("API 키 연결됨")

    st.divider()
    if st.button("📡 전체 AI 모델 신호 테스트", use_container_width=True, type="primary"):
        if not api_key:
            st.error("API 키를 먼저 입력해 주세요.")
        else:
            with st.spinner("사용 가능한 모든 제미나이 모델에 신호를 보내는 중..."):
                try:
                    ping_res = run_all_models_ping(api_key)
                    st.session_state["ping_results"] = ping_res
                    working = [r["model"] for r in ping_res if r["status"] == "🟢 성공"]
                    if working:
                        st.session_state["model_priority"] = working
                        st.success(f"총 {len(working)}개 모델 응답 확인! 속도순 적용 완료")
                    else:
                        st.warning("응답한 모델이 없습니다.")
                except Exception as e:
                    st.error(f"테스트 실패: {e}")

    if st.session_state["ping_results"]:
        st.caption("⚡ 응답 속도 순위 (상위 모델부터 자동 사용)")
        for idx, r in enumerate(st.session_state["ping_results"], 1):
            if r["status"] == "🟢 성공":
                st.caption(f"{idx}. 🟢 `{r['model']}` ({r['time']}초)")
    else:
        st.caption("현재 기본 우선순위 사용 중")


def format_price(value: float, currency: str) -> str:
    if currency == "KRW":
        return f"{value:,.0f}원"
    return f"${value:,.2f}"


# 공통 시장 화면 렌더링 함수
def render_market_tab(market_code: str, market_label: str, placeholder: str, currency: str, universe: dict):
    st.subheader(f"🔍 {market_label} 기업 요약 & 실시간 이슈·주가")
    query = st.text_input(placeholder, key=f"{market_code}_search")

    if st.button(f"{market_label} 분석 실행", key=f"{market_code}_btn", type="primary"):
        if not api_key:
            st.error("왼쪽 사이드바에 Gemini API 키를 먼저 입력해 주세요.")
        elif not query:
            st.warning("종목명 또는 티커를 입력해 주세요.")
        else:
            with st.spinner(f"'{query}' 실시간 뉴스·주가 수집 및 AI 분석 중..."):
                news_items = fetch_google_news(query, market_code)
                ticker, hist = fetch_stock_chart(query, market_code)

                if hist is not None and not hist.empty:
                    last_close = hist["Close"].iloc[-1]
                    prev_close = hist["Close"].iloc[-2] if len(hist) > 1 else last_close
                    pct_change = ((last_close - prev_close) / prev_close) * 100
                    st.metric(
                        f"📊 {query} ({ticker}) 최근 종가",
                        format_price(last_close, currency),
                        f"{pct_change:+.2f}%",
                    )
                    st.line_chart(hist["Close"], height=230)

                try:
                    result, used_model = analyze_company(query, market_label, news_items, api_key)
                    st.caption(f"✅ 응답 모델: `{used_model}` | 📰 반영된 실시간 뉴스: {len(news_items)}건")
                    st.markdown(result)
                except Exception as e:
                    st.error(f"분석 중 오류가 발생했습니다:\n{e}")

                if news_items:
                    with st.expander(f"📰 실시간 수집된 뉴스 원문 보기 ({len(news_items)}건)"):
                        for n in news_items:
                            st.markdown(f"- [{n['title']}]({n['link']})  \n  *{n['date']}*")

    st.divider()
    st.subheader(f"🤖 AI 3종 시뮬레이션 ({market_label} 우량주 풀)")

    sim_market = st.session_state["sim_data"][market_code]
    cols = st.columns(3)
    for idx, strat in enumerate(["단타", "중기⭐", "장기"]):
        p = sim_market[strat]
        holdings_val = sum(h["qty"] * h["avg_price"] for h in p["holdings"].values())
        total_val = p["cash"] + holdings_val
        ret_pct = ((total_val - p["seed"]) / p["seed"]) * 100
        label_suffix = " (실전 미러링 대상)" if strat == "중기⭐" else ""
        cols[idx].metric(
            label=f"{strat}{label_suffix}",
            value=format_price(total_val, currency),
            delta=f"{ret_pct:+.2f}% (보유 {len(p['holdings'])}종목)",
        )

    with st.container(border=True):
        st.markdown("#### ⚡ AI 매매 판단 실행 (실제 현재가 + 최신 뉴스 기반)")
        c1, c2, c3 = st.columns([1.2, 1.5, 1])
        sel_strategy = c1.selectbox("전략 선택", ["중기⭐", "단타", "장기"], key=f"{market_code}_strat")
        sel_stock = c2.selectbox("우량주 대상 선택", list(universe.keys()), key=f"{market_code}_stock")
        run_btn = c3.button("🤖 AI 매매 판단 & 기록", key=f"{market_code}_sim_run", type="primary", use_container_width=True)

        if run_btn:
            if not api_key:
                st.error("왼쪽 사이드바에 Gemini API 키를 먼저 입력해 주세요.")
            else:
                with st.spinner(f"[{sel_strategy}] '{sel_stock}' 실제 주가와 뉴스를 분석해 매매 판단 중..."):
                    try:
                        entry = run_ai_simulation_step(
                            market_code, sel_strategy, sel_stock, universe[sel_stock], api_key
                        )
                        st.success(f"✅ 판단 완료: **{entry['판단']}** ({entry['종목']} / {format_price(entry['단가'], currency)})")
                        st.rerun()
                    except Exception as e:
                        st.error(f"시뮬레이션 오류: {e}")

    logs = sim_market["logs"]
    if logs:
        st.markdown("#### ⭐ 상세 매매 브리핑 & 실전 미러링 체크")
        for i, log in enumerate(logs):
            is_mid = log["전략"] == "중기⭐"
            badge = "⭐ [중기 실전 미러링]" if is_mid else f"[{log['전략']}]"
            action_icon = "🟢" if "매수" in log["판단"] else ("🔴" if "매도" in log["판단"] else "⚪")
            price_fmt = format_price(log["단가"], currency)
            target_fmt = format_price(log["목표가"], currency)
            stop_fmt = format_price(log["손절가"], currency)

            with st.expander(f"{action_icon} {badge} {log['종목']} — {log['판단']} ({price_fmt}, {log['일시']})", expanded=(i == 0)):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("실제 기준가", price_fmt)
                m2.metric("추천 비중 / 수량", f"{log['비중(%)']}% ({log['수량']}주)")
                m3.metric("🎯 목표가", target_fmt)
                m4.metric("🛡️ 손절가", stop_fmt)

                st.markdown(f"**📌 진입/청산 근거 (왜 지금인가?):**\n> {log['진입_청산_사유']}")
                st.markdown(f"**⚠️ 리스크 요인 (반론 체크):**\n> {log['리스크_요인']}")

                if is_mid:
                    checked = st.checkbox(
                        "✅ 내 실제 계좌에도 동일하게 따라 투자함 (실전 미러링 완료)",
                        value=log["실전미러링"],
                        key=f"mirror_{market_code}_{i}",
                    )
                    log["실전미러링"] = checked

        df_logs = pd.DataFrame(logs)
        csv_data = df_logs.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label=f"📥 {market_label} AI 매매 일지 CSV 다운로드",
            data=csv_data,
            file_name=f"ai_stock_logs_{market_code}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key=f"dl_{market_code}",
        )
    else:
        st.info("위에서 전략과 우량주를 선택하고 **'🤖 AI 매매 판단 & 기록'** 버튼을 누르면 상세 브리핑이 이곳에 쌓입니다.")


# 3. 최상위 탭 분리 (국장 / 미장)
tab_kr, tab_us = st.tabs(["🇰🇷 국장 (KR)", "🇺🇸 미장 (US)"])

with tab_kr:
    render_market_tab(
        market_code="KR",
        market_label="국장(코스피/코스닥)",
        placeholder="종목명 또는 6자리 코드 입력 (예: 삼성전자, 한화에어로스페이스, 005930)",
        currency="KRW",
        universe=KR_UNIVERSE,
    )

with tab_us:
    render_market_tab(
        market_code="US",
        market_label="미장(나스닥/뉴욕증시)",
        placeholder="영문 티커 또는 기업명 입력 (예: NVDA, AAPL, TSLA)",
        currency="USD",
        universe=US_UNIVERSE,
    )
