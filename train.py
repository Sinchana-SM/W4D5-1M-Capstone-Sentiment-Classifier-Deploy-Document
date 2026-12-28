"""Compare Logistic Regression and Random Forest on movie review sentiment."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

from data import load_reviews

SEED = 42
REPORTS = Path("reports")


def build_models() -> dict:
    """The vectorizer is inside each pipeline, so it is fitted on training folds only."""
    classifiers = {
        "logistic_regression": LogisticRegression(C=10, max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    }
    return {name: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), clf)
        for name, clf in classifiers.items()}


def main():
    texts, labels = load_reviews()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=SEED)

    REPORTS.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("w4d5-sentiment")

    fig, roc_ax = plt.subplots(figsize=(6, 5))
    results, report, best = {}, "", None
    for name, model in build_models().items():
        # Choose the model by cross-validation so the test set stays unseen.
        cv_f1 = cross_val_score(model, X_train, y_train, cv=5, scoring="f1").mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "cv_f1": cv_f1,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        results[name] = metrics
        text = classification_report(y_test, pred, target_names=["negative", "positive"])
        print(f"\n=== {name} ===\n{text}")
        report += f"=== {name} ===\n{text}\n"

        disp = ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=["negative", "positive"], cmap="Blues")
        disp.ax_.set_title(name)
        disp.figure_.savefig(REPORTS / f"confusion_{name}.png", dpi=120, bbox_inches="tight")
        plt.close(disp.figure_)
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=roc_ax)

        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_metrics(metrics)
        if best is None or cv_f1 > results[best[0]]["cv_f1"]:
            best = (name, model)

    roc_ax.plot([0, 1], [0, 1], "k--", label="chance")
    roc_ax.legend()
    roc_ax.set_title("ROC curve (test set)")
    fig.savefig(REPORTS / "roc_curve.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    keys = list(next(iter(results.values())))
    table = "| model | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1) + "\n"
    for name, m in results.items():
        table += f"| {name} | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |\n"
    print(table)
    (REPORTS / "comparison.md").write_text(table)
    (REPORTS / "classification_report.txt").write_text(report)
    joblib.dump({"name": best[0], "model": best[1]}, "models/model.joblib")
    print(f"Saved best model: {best[0]}")


if __name__ == "__main__":
    main()
