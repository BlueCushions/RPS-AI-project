from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

import urllib.request
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_hand_landmarker(task_path: Path) -> Path:
    task_path = Path(task_path)
    if not task_path.exists():
        task_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, task_path)
    return task_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "rps_clf.joblib"
LANDMARKER_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(
            f"학습된 모델이 없습니다: {model_path}\n"
            "먼저 python src/train_model.py 를 실행해 주세요."
        )
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("모델 번들 형식이 올바르지 않습니다.")
    return bundle


def create_image_landmarker(model_path: Path = LANDMARKER_PATH) -> mp.tasks.vision.HandLandmarker:
    resolved_path = ensure_hand_landmarker(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"MediaPipe 모델 파일이 없습니다: {resolved_path}")

    base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_path))
    running_mode = mp.tasks.vision.RunningMode.IMAGE
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def extract_features_from_bgr(
    bgr_frame: np.ndarray,
    landmarker: mp.tasks.vision.HandLandmarker,
    feature_cols: list[str],
) -> pd.DataFrame | None:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    hand = result.hand_landmarks[0]
    coords: list[float] = []
    for lm in hand:
        coords.extend([float(lm.x), float(lm.y), float(lm.z)])

    if len(feature_cols) == len(coords):
        return pd.DataFrame([coords], columns=feature_cols)

    # 학습 시 피처 열 구성이 달랐을 경우를 대비한 방어
    row = {col: 0.0 for col in feature_cols}
    default_cols = []
    for i in range(21):
        default_cols.extend([f"x{i}", f"y{i}", f"z{i}"])
    for col, val in zip(default_cols, coords):
        if col in row:
            row[col] = val
    return pd.DataFrame([row], columns=feature_cols)


def predict_image(image_path: Path, bundle: dict | None = None) -> dict:
    bundle = bundle or load_model_bundle()
    model = bundle["model"]
    feature_cols = bundle.get("feature_cols", [])

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"이미지를 열 수 없습니다: {image_path}")

    with create_image_landmarker() as landmarker:
        features = extract_features_from_bgr(frame, landmarker, feature_cols)

    if features is None:
        return {"detected": False, "label": None, "confidence": 0.0, "probs": {}}

    pred_label = str(model.predict(features)[0])
    probs: dict[str, float] = {}
    confidence = 1.0

    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(features)[0]
        classes = [str(c) for c in model.classes_]
        probs = {cls: float(p) for cls, p in zip(classes, raw_probs)}
        confidence = probs.get(pred_label, max(probs.values()))

    return {
        "detected": True,
        "label": pred_label,
        "confidence": confidence,
        "probs": probs,
    }


def predict_video(video_path: Path, frame_step: int = 3, bundle: dict | None = None) -> dict:
    bundle = bundle or load_model_bundle()
    model = bundle["model"]
    feature_cols = bundle.get("feature_cols", [])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {video_path}")

    predictions: list[str] = []
    confidences: list[float] = []
    total_sampled = 0
    frame_idx = 0

    with create_image_landmarker() as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_step == 0:
                total_sampled += 1
                features = extract_features_from_bgr(frame, landmarker, feature_cols)
                if features is not None:
                    pred_label = str(model.predict(features)[0])
                    predictions.append(pred_label)
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(features)[0]
                        confidences.append(float(np.max(probs)))

            frame_idx += 1

    cap.release()

    if not predictions:
        return {
            "detected": False,
            "label": None,
            "sampled_frames": total_sampled,
            "detected_frames": 0,
            "counts": {},
            "mean_confidence": 0.0,
        }

    counts = dict(Counter(predictions))
    majority_label = Counter(predictions).most_common(1)[0][0]
    mean_conf = float(np.mean(confidences)) if confidences else 0.0

    return {
        "detected": True,
        "label": majority_label,
        "sampled_frames": total_sampled,
        "detected_frames": len(predictions),
        "counts": counts,
        "mean_confidence": mean_conf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="가위바위보 이미지/영상 예측")
    parser.add_argument("input_path", type=Path, help="테스트할 이미지 또는 영상 경로")
    parser.add_argument("--frame-step", type=int, default=3, help="영상 샘플링 간격")
    args = parser.parse_args()

    ext = args.input_path.suffix.lower()
    if ext in IMAGE_EXTS:
        result = predict_image(args.input_path)
    elif ext in VIDEO_EXTS:
        result = predict_video(args.input_path, frame_step=args.frame_step)
    else:
        raise ValueError(f"지원하지 않는 파일 형식입니다: {ext}")

    print(result)


if __name__ == "__main__":
    main()