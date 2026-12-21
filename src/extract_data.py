from pathlib import Path
import csv
import cv2
import mediapipe as mp


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_ROOT / "data" / "raw_videos"
OUTPUT_CSV = PROJECT_ROOT / "data" / "landmarks.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
LABELS = ("rock", "paper", "scissors")


def infer_label(filename: str) -> str | None:
    lower = filename.lower()
    for label in LABELS:
        if lower.startswith(label):
            return label
    return None


def build_header() -> list[str]:
    cols = []
    for i in range(21):
        cols.extend([f"x{i}", f"y{i}", f"z{i}"])
    cols.extend(["label", "video_name", "frame_idx"])
    return cols


def create_landmarker() -> mp.tasks.vision.HandLandmarker:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {MODEL_PATH}\n"
            "models/hand_landmarker.task 파일을 먼저 내려받아 주세요."
        )

    BaseOptions = mp.tasks.BaseOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


def extract_all(frame_step: int = 2) -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in VIDEO_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        print(f"영상이 없습니다. {VIDEO_DIR} 에 rock_/paper_/scissors_ 영상을 넣어주세요.")
        return

    rows_saved = 0
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(build_header())

        for video_path in videos:
            label = infer_label(video_path.name)
            if label is None:
                print(f"[건너뜀] 라벨 접두사 없음: {video_path.name}")
                continue

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"[오류] 영상 열기 실패: {video_path.name}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_idx = 0
            video_rows = 0
            last_timestamp_ms = -1

            with create_landmarker() as landmarker:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    if frame_idx % frame_step == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        timestamp_ms = int((frame_idx / fps) * 1000)
                        if timestamp_ms <= last_timestamp_ms:
                            timestamp_ms = last_timestamp_ms + 1
                        last_timestamp_ms = timestamp_ms

                        result = landmarker.detect_for_video(mp_image, timestamp_ms)
                        if result.hand_landmarks:
                            hand = result.hand_landmarks[0]
                            coords = []
                            for lm in hand:
                                coords.extend([lm.x, lm.y, lm.z])
                            writer.writerow(coords + [label, video_path.name, frame_idx])
                            video_rows += 1

                    frame_idx += 1

            cap.release()
            rows_saved += video_rows
            print(f"[완료] {video_path.name} ({label}): {video_rows}개 프레임 저장")


if __name__ == "__main__":
    extract_all(frame_step=2)