from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "data" / "landmarks.csv"
MODEL_OUT = PROJECT_ROOT / "models" / "rps_clf.joblib"

META_COLS = {"label", "video_name", "frame_idx"}


def main() -> None:
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {DATA_CSV}")

    df = pd.read_csv(DATA_CSV)
    assert isinstance(df, pd.DataFrame)
    if "label" not in df.columns:
        raise ValueError("CSV에 'label' 컬럼이 없습니다.")

    feature_cols = [c for c in df.columns if c not in META_COLS]
    if len(feature_cols) != 63:
        print(f"[참고] 좌표 피처 개수가 {len(feature_cols)}개입니다 (기대값: 63).")

    # 결측치 방어
    before_len = len(df)
    df = df.dropna(subset=feature_cols + ["label"]).reset_index(drop=True)
    if len(df) < before_len:
        print(f"[안내] 결측치 {before_len - len(df)}행을 제거했습니다.")

    X = df[feature_cols]
    y = df["label"].astype(str)

    # 클래스별 최소 샘플 수 확인
    min_class_count = y.value_counts().min()
    if min_class_count < 2:
        raise ValueError("클래스당 최소 2개 이상의 샘플이 필요합니다.")

    # 1. Stratified K-Fold 교차검증 (데이터가 적을 때 전체 경향 확인용)
    n_splits = min(5, int(min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_pipeline = Pipeline([
        ("rf", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ))
    ])
    cv_scores = cross_val_score(cv_pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"[CV {n_splits}-Fold 정확도] 평균: {cv_scores.mean():.4f} (std: {cv_scores.std():.4f})")

    # 2. Train / Test 분할 평가
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    labels = sorted(y.unique())

    print(f"\n[Test 정확도] {accuracy_score(y_test, y_pred):.4f}")
    print("\n[Confusion Matrix] 행=실제, 열=예측", labels)
    print(confusion_matrix(y_test, y_pred, labels=labels))
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, labels=labels, digits=4))

    # 3. 전체 데이터로 재학습 후 저장 (웹/추론용)
    final_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "feature_cols": feature_cols,
        "classes": list(final_model.classes_),
    }
    joblib.dump(bundle, MODEL_OUT)
    print(f"\n[저장 완료] {MODEL_OUT}")


if __name__ == "__main__":
    main()