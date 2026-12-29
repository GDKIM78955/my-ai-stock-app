import streamlit as st
from google import genai
from google.genai import types

# 1. 앱 기본 설정
st.set_page_config(page_title="나만의 AI 주식 비서", page_icon="📈", layout="wide")

st.title("📈 나만의 AI 주식 분석 & 시뮬레이션")
st.caption("국장(코스피200+코스닥150) / 미장(S&P500+나스닥100) 우량주 기반")

# ⭐ AI 모델 우선순위 리스트 (위에서부터 순서대로 시도, 실패 시 다음 모델로 자동 전환)
MODEL_PRIORITY = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.0-flash",
    "gemini-2.5-pro",
]

# 2. 사이드바: Gemini API 키 설정
with st.sidebar:
    st.header("⚙️ 설정")
    api_key = st.secrets.get("GEMINI_API_KEY", "") if "GEMINI_API_KEY" in st.secrets else ""
    if not api_key:
        api_key = st.text_input("Gemini API 키 입력", type="password", help="Google AI Studio에서 발급받은 키를 입력하세요.")
    else:
        st.success("API 키가 안전하게 연결되었습니다.")
    
    st.caption("현재 적용된 AI 우선순위:")
    for idx, m in enumerate(MODEL_PRIORITY, 1):
        st.caption(f"{idx}. `{m}`")

# 제미나이 기업 분석 함수 (우선순위 자동 전환 + 실시간 구글 검색)
def analyze_company(company_name: str, market: str, key: str):
    client = genai.Client(api_key=key)
    prompt = f"""
    너는 전문 주식 애널리스트야. 사용자가 '{market}' 시장의 '{company_name}'에 대해 물어봤어.
    최신 웹 검색 정보를 바탕으로 아래 4가지 항목을 깔끔하게 한국어로 정리해 줘.
    
    1. **기업 한 줄 요약**: 무엇으로 돈을 버는 회사인지 초보자도 이해하기 쉽게
    2. **주력 제품 및 서비스**: 핵심 매출원 2~3가지
    3. **최근 핵심 이슈 (최근 1~3개월)**: 주가에 영향을 준 뉴스, 실적, 호재/악재 요약 (날짜 포함)
    4. **우량주 체크**: 코스피200/코스닥150(국장) 또는 S&P500/나스닥100(미장) 해당 여부 및 변동성 주의 여부
    """
    
    errors = []
    for model_name in MODEL_PRIORITY:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())]
                ),
            )
            return response.text, model_name
        except Exception as e:
            errors.append(f"[{model_name}] {e}")
            continue
            
    # 모든 모델이 실패했을 때만 에러 발생
    raise RuntimeError("모든 AI 모델 호출에 실패했습니다:\n" + "\n".join(errors))

# 3. 최상위 탭 분리 (국장 / 미장)
tab_kr, tab_us = st.tabs(["🇰🇷 국장 (KR)", "🇺🇸 미장 (US)"])

# --- 탭 1: 국장 ---
with tab_kr:
    st.subheader("🔍 국장 기업 요약 & 최근 이슈 검색")
    kr_query = st.text_input("종목명을 입력하세요 (예: 삼성전자, 한화에어로스페이스)", key="kr_search")
    
    if st.button("국장 기업 분석 실행", key="kr_btn", type="primary"):
        if not api_key:
            st.error("왼쪽 사이드바에 Gemini API 키를 먼저 입력해 주세요.")
        elif not kr_query:
            st.warning("종목명을 입력해 주세요.")
        else:
            with st.spinner(f"'{kr_query}' 최신 정보를 검색하고 분석 중입니다..."):
                try:
                    result, used_model = analyze_company(kr_query, "한국 증시(코스피/코스닥)", api_key)
                    st.caption(f"✅ 응답 모델: `{used_model}`")
                    st.markdown(result)
                except Exception as e:
                    st.error(f"분석 중 오류가 발생했습니다:\n{e}")

    st.divider()
    st.subheader("🤖 AI 3종 시뮬레이션 (단타 / 중기⭐ / 장기)")
    col1, col2, col3 = st.columns(3)
    col1.metric("단타 시뮬레이션", "5,000,000원", "0.0%")
    col2.metric("중기⭐ (실전 미러링)", "10,000,000원", "0.0%")
    col3.metric("장기 시뮬레이션", "10,000,000원", "0.0%")
    st.info("다음 단계에서 자동 시뮬레이션 매매 엔진과 상세 브리핑 기록이 이곳에 연결됩니다.")

# --- 탭 2: 미장 ---
with tab_us:
    st.subheader("🔍 미국 기업 요약 & 최근 이슈 검색")
    us_query = st.text_input("기업명 또는 티커를 입력하세요 (예: 엔비디아, NVDA, 애플)", key="us_search")
    
    if st.button("미장 기업 분석 실행", key="us_btn", type="primary"):
        if not api_key:
            st.error("왼쪽 사이드바에 Gemini API 키를 먼저 입력해 주세요.")
        elif not us_query:
            st.warning("기업명이나 티커를 입력해 주세요.")
        else:
            with st.spinner(f"'{us_query}' 최신 미국 증시 정보를 검색하고 분석 중입니다..."):
                try:
                    result, used_model = analyze_company(us_query, "미국 증시(나스닥/뉴욕증시)", api_key)
                    st.caption(f"✅ 응답 모델: `{used_model}`")
                    st.markdown(result)
                except Exception as e:
                    st.error(f"분석 중 오류가 발생했습니다:\n{e}")

    st.divider()
    st.subheader("🤖 AI 3종 시뮬레이션 (미장)")
    col1, col2, col3 = st.columns(3)
    col1.metric("단타 시뮬레이션", "$4,000", "0.0%")
    col2.metric("중기⭐ (실전 미러링)", "$7,000", "0.0%")
    col3.metric("장기 시뮬레이션", "$7,000", "0.0%")
