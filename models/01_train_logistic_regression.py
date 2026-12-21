from pathlib import Path
import json
import time

import joblib
import pandas as pd
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class LogisticRegressionModel:
    """Train and evaluate a Logistic Regression model for the aging NLP project."""

    def __init__(self):
        # The project folder is one level above the models folder.
        self.project_dir = Path(__file__).resolve().parents[1]

        self.feature_dir = self.project_dir / "data" / "features" / "tfidf"
        self.model_dir = self.project_dir / "outputs" / "models"
        self.result_dir = self.project_dir / "outputs" / "results" / "logistic_regression"

        self.target_column = "subject_clean"

        self.X_train = None
        self.X_validation = None
        self.y_train = None
        self.y_validation = None
        self.model = None
        self.predictions = None
        self.class_names = None
        self.metrics = None

    def load_data(self):
        """Load the TF-IDF matrices and their matching labels."""
        required_files = [
            "X_train.npz",
            "X_validation.npz",
            "y_train.csv",
            "y_validation.csv",
            "tfidf_vectorizer.joblib",
        ]

        for filename in required_files:
            path = self.feature_dir / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"File not found: {path}\n"
                    "Run preprocess/04_feature_extraction.py first."
                )

        self.X_train = load_npz(self.feature_dir / "X_train.npz")
        self.X_validation = load_npz(self.feature_dir / "X_validation.npz")

        train_labels = pd.read_csv(
            self.feature_dir / "y_train.csv",
            encoding="utf-8-sig",
        )
        validation_labels = pd.read_csv(
            self.feature_dir / "y_validation.csv",
            encoding="utf-8-sig",
        )

        for name, labels in [
            ("y_train.csv", train_labels),
            ("y_validation.csv", validation_labels),
        ]:
            if self.target_column not in labels.columns:
                raise ValueError(
                    f"Column '{self.target_column}' is missing in {name}."
                )

            if labels[self.target_column].isna().any():
                raise ValueError(f"Missing labels found in {name}.")

        self.y_train = train_labels[self.target_column].astype(str).str.strip()
        self.y_validation = validation_labels[self.target_column].astype(str).str.strip()

        if self.y_train.eq("").any() or self.y_validation.eq("").any():
            raise ValueError("Empty labels found in training or validation data.")

        # Check that feature rows and labels have matching lengths.
        if self.X_train.shape[0] != len(self.y_train):
            raise ValueError("Training feature and label counts do not match.")

        if self.X_validation.shape[0] != len(self.y_validation):
            raise ValueError("Validation feature and label counts do not match.")

        # Train and validation matrices must have the same feature columns.
        if self.X_train.shape[1] != self.X_validation.shape[1]:
            raise ValueError("Train and validation feature dimensions do not match.")

        self.class_names = sorted(self.y_train.unique().tolist())
        unknown_labels = sorted(set(self.y_validation.unique()) - set(self.class_names))

        if unknown_labels:
            raise ValueError(
                f"Validation contains labels missing from training: {unknown_labels}"
            )

        print("========== DATASETS LOADED ==========")
        print("Training samples:", self.X_train.shape[0])
        print("Validation samples:", self.X_validation.shape[0])
        print("Number of features:", self.X_train.shape[1])
        print("Number of classes:", len(self.class_names))
        print("Classes:", self.class_names)

    def train_model(self):
        """Train Logistic Regression using the training feature matrix."""
        self.model = LogisticRegression(
            alpha=1.0,
            solver="lbfgs",
            max_iter=3000,
            random_state=42,
        )

        start_time = time.perf_counter()
        self.model.fit(self.X_train, self.y_train)
        self.training_seconds = time.perf_counter() - start_time

        print("\n========== MODEL TRAINED ==========")
        print("Model: Logistic Regression")
        print("Alpha:", self.model.alpha)
        print("Solver:", self.model.solver)
        print("Maximum iterations:", self.model.max_iter)
        print(f"Training time: {self.training_seconds:.2f} seconds")

    def evaluate_model(self):
        """Evaluate the trained model using the validation set only."""
        self.predictions = self.model.predict(self.X_validation)

        accuracy = accuracy_score(self.y_validation, self.predictions)
        precision = precision_score(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
            average="macro",
            zero_division=0,
        )
        recall = recall_score(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
            average="macro",
            zero_division=0,
        )
        macro_f1 = f1_score(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
            average="macro",
            zero_division=0,
        )
        weighted_f1 = f1_score(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
            average="weighted",
            zero_division=0,
        )

        self.metrics = {
            "accuracy": float(accuracy),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
        }

        print("\n========== VALIDATION RESULTS ==========")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall: {recall:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                self.y_validation,
                self.predictions,
                labels=self.class_names,
                zero_division=0,
            )
        )

    def save_results(self):
        """Save the trained model and validation reports."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)

        # Save the classifier. The TF-IDF vectorizer is already saved in data/features/tfidf.
        model_path = self.model_dir / "logistic_regression_model.joblib"
        joblib.dump(self.model, model_path)

        # Save per-class precision, recall, and F1 scores.
        report = classification_report(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(
            self.result_dir / "classification_report.csv",
            encoding="utf-8-sig",
        )

        # Save the confusion matrix.
        matrix = confusion_matrix(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
        )
        matrix_df = pd.DataFrame(
            matrix,
            index=self.class_names,
            columns=self.class_names,
        )
        matrix_df.index.name = "Actual"
        matrix_df.columns.name = "Predicted"
        matrix_df.to_csv(
            self.result_dir / "confusion_matrix.csv",
            encoding="utf-8-sig",
        )

        # Save the main evaluation results and model settings.
        summary = {
            "model": "Logistic Regression",
            "training_samples": int(self.X_train.shape[0]),
            "validation_samples": int(self.X_validation.shape[0]),
            "number_of_features": int(self.X_train.shape[1]),
            "number_of_classes": int(len(self.class_names)),
            "classes": self.class_names,
            "parameters": {
                "alpha": self.model.alpha,
                "solver": self.model.solver,
                "max_iter": self.model.max_iter,
                "random_state": 42,
            },
            "metrics": self.metrics,
            "training_seconds": float(self.training_seconds),
            "test_set_used": False,
            "vectorizer_path": "data/features/tfidf/tfidf_vectorizer.joblib",
        }

        with open(
            self.result_dir / "logistic_regression_summary.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        print("\n========== FILES SAVED ==========")
        print("Model:", model_path)
        print("Results:", self.result_dir)
        print("Test set used: No")

    def run(self):
        self.load_data()
        self.train_model()
        self.evaluate_model()
        self.save_results()


if __name__ == "__main__":
    logistic_regression = LogisticRegressionModel()
    logistic_regression.run()
