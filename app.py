from __future__ import annotations

from pathlib import Path
import random
import tempfile
import time
import streamlit as st

from src.predict import (
    IMAGE_EXTS,
    LANDMARKER_PATH,
    MODEL_PATH,
    VIDEO_EXTS,
    load_model_bundle,
    predict_image,
    predict_video,
)

BASE_DIR = Path(__file__).resolve().parent
APP_MODEL_PATH = BASE_DIR / "models" / "rps_clf.joblib"
APP_TASK_PATH = BASE_DIR / "models" / "hand_landmarker.task"

LABEL_KO = {
    "rock": "바위",
    "paper": "보",
    "scissors": "가위",
}

CHOICES = ("rock", "paper", "scissors")

BEATS = {
    "rock": "scissors",
    "paper": "rock",
    "scissors": "paper",
}


def judge_game(user_move: str, ai_move: str) -> tuple[str, str]:
    if user_move == ai_move:
        return "무승부", "비겼습니다."
    if BEATS.get(user_move) == ai_move:
        return "승리", "사용자 승리!"
    return "패배", "AI 승리!"


st.set_page_config(
    page_title="가위바위보 AI 판별기",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# 왼쪽 위 사이드바에 '설정'만 배치
with st.sidebar:
    st.header("설정")
    st.write("분류 모델:", "준비됨" if MODEL_PATH.exists() else "없음")
    st.write("MediaPipe 모델:", "준비됨" if LANDMARKER_PATH.exists() else "없음")
    frame_step = st.slider("영상 프레임 샘플링 간격", min_value=1, max_value=10, value=3)
    wait_seconds = st.slider("결과 대기 시간(초)", min_value=0.0, max_value=3.0, value=1.2, step=0.2)

st.title("가위바위보 AI 판별기")


@st.cache_resource
def get_bundle() -> dict:
    return load_model_bundle(MODEL_PATH)


if not MODEL_PATH.exists() or not LANDMARKER_PATH.exists():
    st.error("필요한 모델 파일이 없습니다. `models/hand_landmarker.task`와 `models/rps_clf.joblib`를 먼저 확인해 주세요.")
    st.stop()

bundle = get_bundle()

uploaded = st.file_uploader(
    "가위·바위·보 사진 또는 영상 파일을 업로드하세요",
    type=sorted(ext.lstrip(".") for ext in (IMAGE_EXTS | VIDEO_EXTS)),
)

if uploaded is None:
    st.info("스마트폰으로 찍은 사진(.jpg, .png)이나 영상(.mp4, .mov)을 올려보세요.")
    st.stop()

suffix = Path(uploaded.name).suffix.lower()

with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    tmp.write(uploaded.getbuffer())
    tmp_path = Path(tmp.name)

try:
    if suffix in IMAGE_EXTS:
        st.image(str(tmp_path), caption=f"업로드한 이미지: {uploaded.name}", use_container_width=True)
        with st.spinner("손 관절 추출 및 판별 중..."):
            result = predict_image(tmp_path, bundle=bundle)
        if wait_seconds > 0:
            with st.spinner("AI가 선택을 고민 중입니다..."):
                time.sleep(wait_seconds)

        if not result["detected"]:
            st.warning("손이 감지되지 않았습니다. 손 전체가 보이게 다시 촬영해 보세요.")
        else:
            label = result["label"]
            label_kr = LABEL_KO.get(label, label)
            conf = result["confidence"]
            ai_move = random.choice(CHOICES)
            outcome_title, outcome_msg = judge_game(label, ai_move)

            c1, c2, c3 = st.columns(3)
            c1.metric("사용자 선택", f"{label_kr} ({label})")
            c2.metric("AI 선택", f"{LABEL_KO[ai_move]} ({ai_move})")
            c3.metric("승패", outcome_title)
            st.caption(outcome_msg)

            probs = result.get("probs", {})
            chart_col, conf_col = st.columns([3, 1])
            with chart_col:
                st.subheader("클래스별 확률")
                if probs:
                    chart_data = {LABEL_KO.get(k, k): v for k, v in probs.items()}
                    st.bar_chart(chart_data)
            with conf_col:
                st.metric("확신도", f"{conf * 100:.1f}%")

    elif suffix in VIDEO_EXTS:
        st.video(str(tmp_path))
        with st.spinner("영상을 프레임 단위로 분석 중..."):
            result = predict_video(tmp_path, frame_step=frame_step, bundle=bundle)
        if wait_seconds > 0:
            with st.spinner("AI가 선택을 고민 중입니다..."):
                time.sleep(wait_seconds)

        if not result["detected"]:
            st.warning("영상에서 손이 감지되지 않았습니다. 샘플링 간격을 줄이거나 다시 촬영해 보세요.")
        else:
            label = result["label"]
            label_kr = LABEL_KO.get(label, label)
            mean_conf = result["mean_confidence"]
            ai_move = random.choice(CHOICES)
            outcome_title, outcome_msg = judge_game(label, ai_move)

            c1, c2, c3 = st.columns(3)
            c1.metric("사용자 선택", f"{label_kr} ({label})")
            c2.metric("AI 선택", f"{LABEL_KO[ai_move]} ({ai_move})")
            c3.metric("승패", outcome_title)
            st.caption(f"{outcome_msg} · 감지 프레임: {result['detected_frames']} / {result['sampled_frames']}")

            counts = result.get("counts", {})
            chart_col, conf_col = st.columns([3, 1])
            with chart_col:
                st.subheader("프레임별 판정 분포")
                if counts:
                    chart_data = {LABEL_KO.get(k, k): v for k, v in counts.items()}
                    st.bar_chart(chart_data)
            with conf_col:
                st.metric("확신도", f"{mean_conf * 100:.1f}%")
finally:
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)