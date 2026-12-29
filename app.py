import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st
import yfinance as yf
import pandas as pd
from google import genai

# 1. 앱 기본 설정
st.set_page_config(page_title="나만의 AI 주식 비서", page_icon="📈", layout="wide")

st.title("📈 나만의 AI 주식 분석 & 시뮬레이션")
st.caption("국장(코스피200+코스닥150) / 미장(S&P500+나스닥100) 우량주 기반")

# 기본 우선순위 (신호 테스트 전 초기값)
DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.0-flash",
    "gemini-2.5-pro",
]

# 주요 국장 대표 종목 빠른 매핑 (종목명만 쳐도 차트가 바로 뜨도록 지원)
KR_TICKER_MAP = {
    "삼성전자": "005930.KS", "sk하이닉스": "000660.KS", "하이닉스": "000660.KS",
    "lg에너지솔루션": "373220.KS", "현대차": "005380.KS", "기아": "000270.KS",
    "셀트리온": "068270.KS", "kb금융": "105560.KS", "신한지주": "055550.KS",
    "포스코홀딩스": "005490.KS", "네이버": "035420.KS", "naver": "035420.KS",
    "카카오": "035720.KS", "한화에어로스페이스": "012450.KS", "삼성바이오로직스": "207940.KS",
    "두산에너빌리티": "034020.KS", "hd현대중공업": "329180.KS", "에코프로비엠": "247540.KQ",
    "에코프로": "086520.KQ", "알테오젠": "196170.KQ", "hlb": "028300.KQ",
}

if "model_priority" not in st.session_state:
    st.session_state["model_priority"] = DEFAULT_MODELS
if "ping_results" not in st.session_state:
    st.session_state["ping_results"] = []


# ⭐ 1. 무료 실시간 구글 뉴스 RSS 수집 함수 (429 에러 없음)
def fetch_google_news(query: str, market: str, max_items: int = 6):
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


# ⭐ 2. 실제 주가 & 6개월 차트 데이터 수집 함수 (yfinance)
def fetch_stock_chart(query: str, market: str):
    q_clean = query.strip()
    ticker_symbol = None

    if market == "KR":
        # 6자리 숫자 코드인 경우
        if q_clean.isdigit() and len(q_clean) == 6:
            for suffix in [".KS", ".KQ"]:
                hist = yf.Ticker(q_clean + suffix).history(period="6mo")
                if not hist.empty:
                    return q_clean + suffix, hist
        # 대표 종목 매핑 확인
        mapped = KR_TICKER_MAP.get(q_clean.lower().replace(" ", ""))
        if mapped:
            ticker_symbol = mapped
    else:
        # 미장은 영문 티커(예: NVDA, AAPL) 우선 시도
        if q_clean.isascii():
            ticker_symbol = q_clean.upper()

    # 매핑에 없으면 yfinance 검색 기능 시도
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


# ⭐ 3. 단일 모델 신호(응답 속도) 테스트 함수
def ping_single_model(model_name: str, key: str):
    start = time.time()
    try:
        client = genai.Client(api_key=key)
        client.models.generate_content(model=model_name, contents="hi")
        elapsed = round(time.time() - start, 2)
        return {"model": model_name, "status": "🟢 성공", "time": elapsed}
    except Exception:
        return {"model": model_name, "status": "🔴 실패", "time": 999.0}


# ⭐ 4. 사용 가능한 전체 제미나이 모델 병렬 신호 테스트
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


# ⭐ 5. 제미나이 기업 분석 함수 (수집된 실시간 뉴스를 프롬프트에 직접 주입)
def analyze_company(company_name: str, market_label: str, news_items: list, key: str):
    client = genai.Client(api_key=key)

    if news_items:
        news_text = "\n".join([f"- [{n['date']}] {n['title']}" for n in news_items])
    else:
        news_text = "(수집된 최신 뉴스 없음 - 보유 지식으로 요약)"

    prompt = f"""
    너는 전문 주식 애널리스트야. 사용자가 '{market_label}'의 '{company_name}'에 대해 분석을 요청했어.
    아래 [실시간 수집된 최신 뉴스]를 반드시 반영해서 4가지 항목을 깔끔하게 한국어로 정리해 줘.

    [실시간 수집된 최신 뉴스]
    {news_text}

    [작성 항목]
    1. **기업 한 줄 요약**: 무엇으로 돈을 버는 회사인지 초보자도 이해하기 쉽게
    2. **주력 제품 및 서비스**: 핵심 매출원 2~3가지
    3. **최근 핵심 이슈 (실시간 뉴스 기반)**: 위 뉴스들을 종합해 최근 호재/악재 및 주가 영향 요약
    4. **우량주 체크**: 코스피200/코스닥150(국장) 또는 S&P500/나스닥100(미장) 해당 여부 및 투자 시 주의점
    """

    errors = []
    for model_name in st.session_state["model_priority"]:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            return response.text, model_name
        except Exception as e:
            errors.append(f"[{model_name}] {e}")
            continue

    raise RuntimeError("모든 AI 모델 호출에 실패했습니다:\n" + "\n".join(errors))


# 2. 사이드바: API 키 & 신호 테스트 버튼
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
                        st.warning("응답한 모델이 없습니다. API 키를 확인해 주세요.")
                except Exception as e:
                    st.error(f"테스트 실패: {e}")

    if st.session_state["ping_results"]:
        st.caption("⚡ 응답 속도 순위 (상위 모델부터 자동 사용)")
        for idx, r in enumerate(st.session_state["ping_results"], 1):
            if r["status"] == "🟢 성공":
                st.caption(f"{idx}. 🟢 `{r['model']}` ({r['time']}초)")
    else:
        st.caption("현재 기본 우선순위 사용 중")


# 공통 분석 화면 출력 함수
def render_market_section(market_code: str, market_label: str, placeholder: str, currency: str):
    st.subheader(f"🔍 {market_label} 기업 요약 & 실시간 이슈·주가")
    query = st.text_input(placeholder, key=f"{market_code}_search")

    if st.button(f"{market_label} 분석 실행", key=f"{market_code}_btn", type="primary"):
        if not api_key:
            st.error("왼쪽 사이드바에 Gemini API 키를 먼저 입력해 주세요.")
        elif not query:
            st.warning("종목명 또는 티커를 입력해 주세요.")
        else:
            with st.spinner(f"'{query}' 실시간 뉴스·주가 수집 및 AI 분석 중..."):
                # 1) 실시간 뉴스 수집
                news_items = fetch_google_news(query, market_code)
                # 2) 실제 주가 차트 수집
                ticker, hist = fetch_stock_chart(query, market_code)

                # 주가 & 6개월 차트 출력
                if hist is not None and not hist.empty:
                    last_close = hist["Close"].iloc[-1]
                    prev_close = hist["Close"].iloc[-2] if len(hist) > 1 else last_close
                    pct_change = ((last_close - prev_close) / prev_close) * 100

                    price_str = f"{last_close:,.0f}원" if currency == "KRW" else f"${last_close:,.2f}"
                    st.metric(
                        label=f"📊 {query} ({ticker}) 최근 종가",
                        value=price_str,
                        delta=f"{pct_change:+.2f}%",
                    )
                    st.line_chart(hist["Close"], height=250)
                else:
                    st.caption("💡 차트를 보려면 6자리 종목코드(예: 005930)나 영문 티커(예: NVDA)로 검색해 보세요.")

                # 3) AI 요약 분석 출력
                try:
                    result, used_model = analyze_company(query, market_label, news_items, api_key)
                    st.caption(f"✅ 응답 모델: `{used_model}` | 📰 반영된 실시간 뉴스: {len(news_items)}건")
                    st.markdown(result)
                except Exception as e:
                    st.error(f"분석 중 오류가 발생했습니다:\n{e}")

                # 4) 수집된 실시간 뉴스 원문 링크 펼치기
                if news_items:
                    with st.expander(f"📰 실시간 수집된 뉴스 원문 보기 ({len(news_items)}건)"):
                        for n in news_items:
                            st.markdown(f"- [{n['title']}]({n['link']})  \n  *{n['date']}*")


# 3. 최상위 탭 분리 (국장 / 미장)
tab_kr, tab_us = st.tabs(["🇰🇷 국장 (KR)", "🇺🇸 미장 (US)"])

with tab_kr:
    render_market_section(
        market_code="KR",
        market_label="국장(코스피/코스닥)",
        placeholder="종목명 또는 6자리 코드 입력 (예: 삼성전자, 한화에어로스페이스, 005930)",
        currency="KRW",
    )
    st.divider()
    st.subheader("🤖 AI 3종 시뮬레이션 (단타 / 중기⭐ / 장기)")
    col1, col2, col3 = st.columns(3)
    col1.metric("단타 시뮬레이션", "5,000,000원", "0.0%")
    col2.metric("중기⭐ (실전 미러링)", "10,000,000원", "0.0%")
    col3.metric("장기 시뮬레이션", "10,000,000원", "0.0%")
    st.info("다음 단계에서 실제 매매 판단과 중기⭐ 실전 미러링 상세 브리핑이 이곳에 연결됩니다.")

with tab_us:
    render_market_section(
        market_code="US",
        market_label="미장(나스닥/뉴욕증시)",
        placeholder="영문 티커 또는 기업명 입력 (예: NVDA, AAPL, TSLA)",
        currency="USD",
    )
    st.divider()
    st.subheader("🤖 AI 3종 시뮬레이션 (미장)")
    col1, col2, col3 = st.columns(3)
    col1.metric("단타 시뮬레이션", "$4,000", "0.0%")
    col2.metric("중기⭐ (실전 미러링)", "$7,000", "0.0%")
    col3.metric("장기 시뮬레이션", "$7,000", "0.0%")
