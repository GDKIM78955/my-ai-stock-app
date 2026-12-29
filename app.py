import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st
from google import genai
from google.genai import types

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

if "model_priority" not in st.session_state:
    st.session_state["model_priority"] = DEFAULT_MODELS
if "ping_results" not in st.session_state:
    st.session_state["ping_results"] = []

# ⭐ 단일 모델 신호(응답 속도) 테스트 함수
def ping_single_model(model_name: str, key: str):
    start = time.time()
    try:
        client = genai.Client(api_key=key)
        client.models.generate_content(model=model_name, contents="hi")
        elapsed = round(time.time() - start, 2)
        return {"model": model_name, "status": "🟢 성공", "time": elapsed}
    except Exception:
        return {"model": model_name, "status": "🔴 실패", "time": 999.0}

# ⭐ 사용 가능한 전체 제미나이 모델 병렬 신호 테스트
def run_all_models_ping(key: str):
    client = genai.Client(api_key=key)
    candidates = []
    
    # API 키로 조회 가능한 모든 제미나이 텍스트 모델 수집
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
    # 최대 10개씩 동시에 핑을 날려 몇 초 만에 전체 완료
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(ping_single_model, m, key): m for m in candidates}
        for future in as_completed(futures):
            results.append(future.result())

    # 응답 속도(time)가 빠른 순서대로 정렬
    results.sort(key=lambda x: x["time"])
    return results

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
                    
                    # 성공한 모델만 빠른 순으로 우선순위 자동 교체
                    working = [r["model"] for r in ping_res if r["status"] == "🟢 성공"]
                    if working:
                        st.session_state["model_priority"] = working
                        st.success(f"총 {len(working)}개 모델 응답 확인! 속도순으로 적용되었습니다.")
                    else:
                        st.warning("응답한 모델이 없습니다. API 키나 할당량을 확인해 주세요.")
                except Exception as e:
                    st.error(f"테스트 실패: {e}")

    # 테스트 결과 표시
    if st.session_state["ping_results"]:
        st.caption("⚡ 응답 속도 순위 (상위 모델부터 자동 사용)")
        for idx, r in enumerate(st.session_state["ping_results"], 1):
            if r["status"] == "🟢 성공":
                st.caption(f"{idx}. 🟢 `{r['model']}` ({r['time']}초)")
        
        failed_cnt = sum(1 for r in st.session_state["ping_results"] if r["status"] == "🔴 실패")
        if failed_cnt > 0:
            st.caption(f"(응답 불가/만료 모델 {failed_cnt}개 제외됨)")
    else:
        st.caption("현재 기본 우선순위 사용 중 (신호 테스트 버튼을 눌러보세요)")

# 제미나이 기업 분석 함수 (웹 검색 시도 → 429 할당량 초과 시 일반 모드로 자동 전환)
def analyze_company(company_name: str, market: str, key: str):
    client = genai.Client(api_key=key)
    prompt = f"""
    너는 전문 주식 애널리스트야. 사용자가 '{market}' 시장의 '{company_name}'에 대해 물어봤어.
    아래 4가지 항목을 깔끔하게 한국어로 정리해 줘.
    
    1. **기업 한 줄 요약**: 무엇으로 돈을 버는 회사인지 초보자도 이해하기 쉽게
    2. **주력 제품 및 서비스**: 핵심 매출원 2~3가지
    3. **최근 핵심 이슈**: 주가에 영향을 준 뉴스, 실적, 호재/악재 요약
    4. **우량주 체크**: 코스피200/코스닥150(국장) 또는 S&P500/나스닥100(미장) 해당 여부 및 변동성 주의 여부
    """
    
    errors = []
    # 1차 시도: 실시간 구글 검색 포함 / 2차 시도: 검색 제외(무료 키 안전 모드)
    for use_search in [True, False]:
        for model_name in st.session_state["model_priority"]:
            try:
                config = (
                    types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
                    if use_search else None
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                mode_tag = "🌐 웹 검색 포함" if use_search else "⚡ 기본 지식 모드"
                return response.text, f"{model_name} ({mode_tag})"
            except Exception as e:
                errors.append(f"[{model_name}/검색:{use_search}] {e}")
                continue
                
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
            with st.spinner(f"'{kr_query}' 정보를 분석 중입니다..."):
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
            with st.spinner(f"'{us_query}' 미국 증시 정보를 분석 중입니다..."):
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
