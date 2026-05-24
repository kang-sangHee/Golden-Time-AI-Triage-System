import os
import csv
from datetime import datetime

import streamlit as st
import pandas as pd
import folium
from streamlit_folium import folium_static
from streamlit_geolocation import streamlit_geolocation
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_community.vectorstores import FAISS
from langchain.storage import LocalFileStore
from langchain.embeddings import CacheBackedEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough


# ==============================
# 기본 설정
# ==============================
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    st.error("OPENAI_API_KEY가 설정되지 않았다. .env 파일을 확인해야 한다.")
    st.stop()

os.environ["OPENAI_API_KEY"] = API_KEY

st.set_page_config(
    layout="wide",
    page_title="골든타임 AI 응급도 분류 및 병원 추천 시스템"
)


# ==============================
# LLM 및 RAG 설정
# ==============================
@st.cache_resource
def load_rag_chain():
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.1
    )

    cache_dir = LocalFileStore("./.cache/goldentime/")

    splitter = CharacterTextSplitter.from_tiktoken_encoder(
        separator="\n",
        chunk_size=600,
        chunk_overlap=100,
    )

    loader = UnstructuredFileLoader("./refer.txt")
    docs = loader.load_and_split(text_splitter=splitter)

    embeddings = OpenAIEmbeddings()
    cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
        embeddings,
        cache_dir
    )

    vectorstore = FAISS.from_documents(docs, cached_embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
당신은 응급상황 안내를 돕는 의료 상담 보조 AI이다.

절대 확정 진단을 내리지 않는다.
사용자의 증상을 바탕으로 응급도와 행동요령을 안내한다.
응급처치 내용은 반드시 아래 참고문서(context)를 우선 반영한다.

응급도는 다음 4단계 중 하나로 분류한다.

1. 낮음
- 경미한 증상
- 자가 관찰 가능
- 병원 방문은 필요 시 권고

2. 주의
- 증상이 지속되거나 악화될 수 있음
- 가까운 병원 또는 의원 방문 권고

3. 긴급
- 빠른 진료가 필요함
- 응급실 또는 당일 진료 권고

4. 즉시 119
- 생명 위험 가능성 있음
- 즉시 119 신고 또는 응급실 이동 권고

반드시 아래 형식으로 답변한다.

[응급도]
낮음 / 주의 / 긴급 / 즉시 119 중 하나

[판단 근거]
증상 기반 판단 근거를 간단히 설명

[권장 행동]
사용자가 지금 해야 할 행동

[응급처치 안내]
참고문서 기반 응급처치 내용

[추천 진료과]
적절한 진료과

[주의 문구]
본 답변은 진단이 아니며, 증상이 심하거나 악화되면 즉시 의료기관을 방문해야 함

참고문서:
{context}
"""
            ),
            ("human", "{question}")
        ]
    )

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return chain


# ==============================
# 병원 데이터 로드
# ==============================
@st.cache_data
def load_hospital_data():
    df = pd.read_csv("의료기관통합.csv", index_col=0)

    required_columns = ["기관명", "위도", "경도"]

    for col in required_columns:
        if col not in df.columns:
            st.error(f"의료기관통합.csv 파일에 '{col}' 컬럼이 필요하다.")
            st.stop()

    df = df.dropna(subset=["위도", "경도"])
    return df


# ==============================
# 응급 키워드 기반 1차 위험 감지
# ==============================
def detect_emergency_keyword(text):
    emergency_keywords = [
        "가슴통증", "흉통", "숨쉬기 어렵", "호흡곤란", "의식없음",
        "마비", "한쪽 팔", "한쪽 다리", "말이 어눌", "경련",
        "심한 출혈", "피가 멈추지", "극심한 두통", "쓰러짐",
        "청색증", "질식", "화상", "교통사고", "자살", "약물 과다"
    ]

    for keyword in emergency_keywords:
        if keyword in text.replace(" ", ""):
            return True

    return False


# ==============================
# 상담 기록 저장
# ==============================
def save_chat_log(question, answer, emergency_detected):
    file_path = "chat_logs.csv"
    file_exists = os.path.exists(file_path)

    with open(file_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["시간", "질문", "AI답변", "응급키워드감지"])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            question,
            answer,
            emergency_detected
        ])


# ==============================
# 가까운 병원 필터링
# ==============================
def filter_nearby_hospitals(df, latitude, longitude, threshold=0.05):
    nearby = df.loc[
        (abs(df["위도"] - latitude) < threshold) &
        (abs(df["경도"] - longitude) < threshold)
    ].copy()

    nearby["거리점수"] = (
        abs(nearby["위도"] - latitude) +
        abs(nearby["경도"] - longitude)
    )

    nearby = nearby.sort_values("거리점수").head(10)

    return nearby


# ==============================
# 지도 생성
# ==============================
def create_map(df_hospitals, latitude, longitude):
    m = folium.Map(
        location=[latitude, longitude],
        zoom_start=13
    )

    folium.Marker(
        [latitude, longitude],
        tooltip="내 위치",
        icon=folium.Icon(color="red", icon="user")
    ).add_to(m)

    for _, row in df_hospitals.iterrows():
        popup_text = f"""
        <b>{row['기관명']}</b><br>
        위도: {row['위도']}<br>
        경도: {row['경도']}
        """

        folium.Marker(
            [row["위도"], row["경도"]],
            tooltip=row["기관명"],
            popup=popup_text,
            icon=folium.Icon(color="blue", icon="plus-sign")
        ).add_to(m)

    return m


# ==============================
# 메인 화면
# ==============================
def main():
    st.title("골든타임 AI 응급도 분류 및 병원 추천 시스템")

    st.warning(
        "본 서비스는 의료 진단이 아니라 응급도 안내 및 병원 방문 판단을 돕는 보조 서비스이다. "
        "의식저하, 호흡곤란, 흉통, 마비, 심한 출혈이 있으면 즉시 119에 신고해야 한다."
    )

    chain = load_rag_chain()
    df_hospitals = load_hospital_data()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("1. 증상 입력")

        question = st.text_area(
            "현재 증상을 자세히 입력하세요.",
            placeholder="예: 갑자기 가슴이 답답하고 숨쉬기가 어렵습니다.",
            height=150
        )

        analyze_button = st.button("AI 응급도 분석 시작")

        if analyze_button:
            if not question.strip():
                st.error("증상을 입력해야 한다.")
            else:
                emergency_detected = detect_emergency_keyword(question)

                if emergency_detected:
                    st.error("응급 위험 키워드가 감지되었다. 증상이 심하면 즉시 119에 신고해야 한다.")

                with st.spinner("AI가 증상과 응급도를 분석 중이다."):
                    result = chain.invoke(question)
                    answer = result.content

                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "emergency": emergency_detected
                })

                save_chat_log(question, answer, emergency_detected)

                st.subheader("2. AI 응급도 분석 결과")
                st.write(answer)

    with right_col:
        st.subheader("3. 현재 위치 기반 주변 병원 추천")

        st.write("브라우저에서 위치 정보 사용을 허용해야 주변 병원 추천이 가능하다.")

        location = streamlit_geolocation()

        if location and location.get("latitude") and location.get("longitude"):
            latitude = location["latitude"]
            longitude = location["longitude"]

            st.success(f"현재 위치 확인: 위도 {latitude}, 경도 {longitude}")

            nearby_hospitals = filter_nearby_hospitals(
                df_hospitals,
                latitude,
                longitude,
                threshold=0.08
            )

            if len(nearby_hospitals) == 0:
                st.warning("현재 위치 주변에서 병원을 찾지 못했다. 검색 범위를 넓혀야 한다.")
            else:
                st.write("가까운 병원 TOP 10")

                display_cols = ["기관명", "위도", "경도"]
                st.dataframe(
                    nearby_hospitals[display_cols],
                    use_container_width=True
                )

                hospital_map = create_map(
                    nearby_hospitals,
                    latitude,
                    longitude
                )

                folium_static(hospital_map)

        else:
            st.info("위치 정보가 아직 확인되지 않았다. 위치 접근 권한을 허용해야 한다.")

    st.divider()

    st.subheader("4. 상담 기록")

    if st.session_state.chat_history:
        for idx, chat in enumerate(reversed(st.session_state.chat_history), 1):
            with st.expander(f"상담 기록 {idx}"):
                st.write("질문")
                st.write(chat["question"])

                st.write("AI 답변")
                st.write(chat["answer"])

                if chat["emergency"]:
                    st.error("응급 키워드 감지됨")
                else:
                    st.info("응급 키워드 미감지")
    else:
        st.write("아직 상담 기록이 없다.")


if __name__ == "__main__":
    main()