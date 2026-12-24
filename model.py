import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
FEATURES = ["attendance", "internal", "assignment", "study_hours", "previous"]


def generate(n=1500, seed=42):
    rng = np.random.default_rng(seed)
    ability = rng.normal(65, 15, n)
    df = pd.DataFrame({
        "attendance": np.clip(ability + 10 + rng.normal(0, 10, n), 0, 100),
        "internal": np.clip(ability + rng.normal(0, 8, n), 0, 100),
        "assignment": np.clip(ability + 8 + rng.normal(0, 12, n), 0, 100),
        "study_hours": np.clip((ability - 20) / 12 + rng.normal(0, 1, n), 0, 16),
        "previous": np.clip(ability + rng.normal(0, 8, n), 0, 100),
    }).round(1)

    score = (0.20 * df.attendance + 0.25 * df.internal + 0.15 * df.assignment
             + 0.15 * np.minimum(df.study_hours / 6 * 100, 100)
             + 0.25 * df.previous + rng.normal(0, 3, n))
    # Extra penalty for very low attendance
    score -= np.where(df.attendance < 60, 5 + (60 - df.attendance) * 0.5, 0)

    df["result"] = np.select([score < 50, score < 68],
                             ["Fail", "Needs Improvement"], default="Pass")
    return df


def main():
    df = generate()
    df.to_csv(HERE / "students.csv", index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df.result, test_size=0.2, stratify=df.result, random_state=42)
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, pred), 3))
    print("Classes:", list(model.classes_))
    print(confusion_matrix(y_test, pred, labels=model.classes_))
    print(classification_report(y_test, pred))
    for name, value in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]):
        print(f"{name:12s} {value:.3f}")

    bundle = {"model": model,
              "pass_avg": df[df.result == "Pass"][FEATURES].mean().round(1).to_dict()}
    with open(HERE / "model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("Saved model.pkl and students.csv")


if __name__ == "__main__":
    main()