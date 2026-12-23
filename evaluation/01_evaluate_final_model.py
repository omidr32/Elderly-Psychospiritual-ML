from pathlib import Path
import json
import time

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class FinalModelEvaluation:
    """Evaluate the selected Linear SVM pipeline on the untouched test set."""

    def __init__(self):
        # The project folder is one level above the evaluation folder.
        self.project_dir = Path(__file__).resolve().parents[1]

        self.split_dir = self.project_dir / "data" / "splits"
        self.model_path = (
            self.project_dir
            / "outputs"
            / "models"
            / "linear_svm_optimized_pipeline.joblib"
        )
        self.result_dir = (
            self.project_dir / "outputs" / "results" / "final_evaluation"
        )

        self.text_column = "answer_clean"
        self.target_column = "subject_clean"
        self.group_column = "persona_id"

        self.model = None
        self.test_df = None
        self.X_test = None
        self.y_test = None
        self.predictions = None
        self.class_names = None
        self.metrics = None

    def load_data(self):
        """Load the selected pipeline and the test data."""
        train_path = self.split_dir / "train.csv"
        validation_path = self.split_dir / "validation.csv"
        test_path = self.split_dir / "test.csv"

        required_paths = [train_path, validation_path, test_path, self.model_path]

        for path in required_paths:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        # Read the split files to verify that personas are separated.
        train_df = pd.read_csv(train_path, encoding="utf-8-sig")
        validation_df = pd.read_csv(validation_path, encoding="utf-8-sig")
        self.test_df = pd.read_csv(test_path, encoding="utf-8-sig")

        required_test_columns = [
            self.text_column,
            self.target_column,
            self.group_column,
        ]

        for column in required_test_columns:
            if column not in self.test_df.columns:
                raise ValueError(f"Column '{column}' is missing in test.csv.")

        for name, data in [
            ("train.csv", train_df),
            ("validation.csv", validation_df),
        ]:
            if self.group_column not in data.columns:
                raise ValueError(
                    f"Column '{self.group_column}' is missing in {name}."
                )

        if self.test_df[required_test_columns].isna().any().any():
            raise ValueError("Missing values found in required test.csv columns.")

        for name, data in [
            ("train.csv", train_df),
            ("validation.csv", validation_df),
        ]:
            if data[self.group_column].isna().any():
                raise ValueError(f"Missing persona IDs found in {name}.")

        self.X_test = self.test_df[self.text_column].astype(str).str.strip()
        self.y_test = self.test_df[self.target_column].astype(str).str.strip()

        if self.X_test.eq("").any() or self.y_test.eq("").any():
            raise ValueError("Empty test texts or labels were found.")

        # Verify that no persona appears in more than one split.
        train_personas = set(train_df[self.group_column])
        validation_personas = set(validation_df[self.group_column])
        test_personas = set(self.test_df[self.group_column])

        if train_personas & validation_personas:
            raise ValueError("Persona leakage detected between train and validation.")

        if train_personas & test_personas:
            raise ValueError("Persona leakage detected between train and test.")

        if validation_personas & test_personas:
            raise ValueError("Persona leakage detected between validation and test.")

        # Load the complete pipeline: TF-IDF + Linear SVM.
        self.model = joblib.load(self.model_path)

        if not hasattr(self.model, "named_steps"):
            raise TypeError("The saved model is not a scikit-learn Pipeline.")

        if "tfidf" not in self.model.named_steps:
            raise ValueError("The saved pipeline does not contain a 'tfidf' step.")

        if "classifier" not in self.model.named_steps:
            raise ValueError("The saved pipeline does not contain a 'classifier' step.")

        classifier = self.model.named_steps["classifier"]

        if not hasattr(classifier, "classes_"):
            raise ValueError("The saved classifier has not been fitted.")

        self.class_names = [str(label) for label in classifier.classes_]

        unknown_labels = sorted(set(self.y_test.unique()) - set(self.class_names))
        if unknown_labels:
            raise ValueError(
                f"Test contains labels not known by the model: {unknown_labels}"
            )

        print("========== TEST DATA LOADED ==========")
        print("Test samples:", len(self.X_test))
        print("Test personas:", len(test_personas))
        print("Number of classes:", len(self.class_names))
        print("Classes:", self.class_names)
        print("Persona leakage check: PASSED")
        print("Model:", self.model_path)

    def evaluate_model(self):
        """Predict test labels and calculate final evaluation metrics."""
        # Prediction time includes TF-IDF transformation and classification.
        start_time = time.perf_counter()
        self.predictions = self.model.predict(self.X_test)
        self.prediction_seconds = time.perf_counter() - start_time

        accuracy = accuracy_score(self.y_test, self.predictions)

        precision = precision_score(
            self.y_test,
            self.predictions,
            labels=self.class_names,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            self.y_test,
            self.predictions,
            labels=self.class_names,
            average="macro",
            zero_division=0,
        )

        macro_f1 = f1_score(
            self.y_test,
            self.predictions,
            labels=self.class_names,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            self.y_test,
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

        print("\n========== FINAL TEST RESULTS ==========")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro Precision: {precision:.4f}")
        print(f"Macro Recall: {recall:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Prediction time: {self.prediction_seconds:.4f} seconds")
        print(
            "Average time per sample: "
            f"{(self.prediction_seconds / len(self.X_test)) * 1000:.4f} ms"
        )

        print("\nClassification Report:")
        print(
            classification_report(
                self.y_test,
                self.predictions,
                labels=self.class_names,
                zero_division=0,
            )
        )

    def save_results(self):
        """Save the final test report, confusion matrix, and predictions."""
        self.result_dir.mkdir(parents=True, exist_ok=True)

        # Save per-class precision, recall, and F1 scores.
        report = classification_report(
            self.y_test,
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
            self.y_test,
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

        # Save row-level predictions for later error analysis.
        predictions_df = pd.DataFrame(
            {
                "test_row_index": range(len(self.test_df)),
                "persona_id": self.test_df[self.group_column].values,
                "actual_label": self.y_test.values,
                "predicted_label": self.predictions,
                "correct": self.y_test.values == self.predictions,
            }
        )
        predictions_df.to_csv(
            self.result_dir / "test_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

        classifier = self.model.named_steps["classifier"]
        vectorizer = self.model.named_steps["tfidf"]

        summary = {
            "model": "Linear SVM with TF-IDF Pipeline",
            "model_path": str(self.model_path),
            "parameters": {
                "C": float(classifier.C),
                "max_iter": int(classifier.max_iter),
                "dual": classifier.dual,
            },
            "tfidf_vocabulary_size": int(len(vectorizer.vocabulary_)),
            "test_samples": int(len(self.X_test)),
            "test_personas": int(self.test_df[self.group_column].nunique()),
            "number_of_classes": int(len(self.class_names)),
            "classes": self.class_names,
            "metrics": self.metrics,
            "prediction_seconds": float(self.prediction_seconds),
            "average_prediction_ms_per_sample": float(
                (self.prediction_seconds / len(self.X_test)) * 1000
            ),
            "test_set_used": True,
            "test_used_for_training_or_tuning": False,
        }

        with open(
            self.result_dir / "final_test_summary.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        print("\n========== FILES SAVED ==========")
        print("Results:", self.result_dir)
        print("Test set used for final evaluation: Yes")
        print("Test set used for training or tuning: No")

    def run(self):
        self.load_data()
        self.evaluate_model()
        self.save_results()


if __name__ == "__main__":
    evaluation = FinalModelEvaluation()
    evaluation.run()
