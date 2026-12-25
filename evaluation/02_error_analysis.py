from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


class ErrorAnalysis:
    """Analyze saved test predictions without retraining the model."""

    def __init__(self):
        self.project_dir = Path(__file__).resolve().parents[1]
        self.test_path = self.project_dir / "data" / "splits" / "test.csv"
        self.predictions_path = (
            self.project_dir / "outputs" / "results"
            / "final_evaluation" / "test_predictions.csv"
        )
        self.output_dir = (
            self.project_dir / "outputs" / "results" / "error_analysis"
        )

        self.text_column = "answer_clean"
        self.target_column = "subject_clean"
        self.group_column = "persona_id"

    def load_data(self):
        """Load test rows and the predictions generated in final evaluation."""
        for path in [self.test_path, self.predictions_path]:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        test_df = pd.read_csv(self.test_path, encoding="utf-8-sig")
        predictions_df = pd.read_csv(
            self.predictions_path, encoding="utf-8-sig"
        )

        test_columns = [
            self.text_column, self.target_column, self.group_column
        ]
        prediction_columns = [
            "test_row_index", "persona_id", "actual_label", "predicted_label"
        ]

        for column in test_columns:
            if column not in test_df.columns:
                raise ValueError(f"Column '{column}' is missing in test.csv.")

        for column in prediction_columns:
            if column not in predictions_df.columns:
                raise ValueError(
                    f"Column '{column}' is missing in test_predictions.csv."
                )

        if len(test_df) != len(predictions_df):
            raise ValueError(
                "Test row count does not match the saved prediction count."
            )

        if predictions_df["test_row_index"].isna().any():
            raise ValueError("Missing test row indices found.")

        if predictions_df["test_row_index"].duplicated().any():
            raise ValueError("Duplicate test row indices found.")

        test_df = test_df.reset_index(drop=True).copy()
        test_df["test_row_index"] = range(len(test_df))

        # Match each prediction to the exact original test row.
        self.data = predictions_df.merge(
            test_df[
                ["test_row_index"] + test_columns
            ],
            on="test_row_index",
            how="inner",
            validate="one_to_one",
            suffixes=("_prediction", "_test"),
        ).sort_values("test_row_index")

        if len(self.data) != len(test_df):
            raise ValueError("Some test rows could not be matched.")

        actual_match = (
            self.data["actual_label"].astype(str)
            == self.data[self.target_column].astype(str)
        )
        persona_match = (
            self.data["persona_id_prediction"].astype(str)
            == self.data[f"{self.group_column}_test"].astype(str)
        )

        if not actual_match.all():
            raise ValueError("Saved actual labels do not match test.csv row order.")
        if not persona_match.all():
            raise ValueError("Saved persona IDs do not match test.csv row order.")

        self.data["correct"] = (
            self.data["actual_label"].astype(str)
            == self.data["predicted_label"].astype(str)
        )
        self.data["text_length_chars"] = (
            self.data[self.text_column].astype(str).str.len()
        )
        self.data["word_count"] = (
            self.data[self.text_column].astype(str).str.split().str.len()
        )
        self.class_names = sorted(self.data["actual_label"].astype(str).unique())

        print("========== ERROR ANALYSIS DATA LOADED ==========")
        print("Test samples:", len(self.data))
        print("Test personas:", self.data[f"{self.group_column}_test"].nunique())
        print("Number of classes:", len(self.class_names))
        print("Prediction-to-test row matching: PASSED")

    def analyze_errors(self):
        """Summarize incorrect predictions and class-level performance."""
        total = len(self.data)
        correct_count = int(self.data["correct"].sum())
        error_count = total - correct_count

        errors = self.data.loc[~self.data["correct"]].copy()
        self.errors = errors.rename(
            columns={f"{self.group_column}_test": self.group_column}
        )[
            [
                "test_row_index", self.group_column,
                "actual_label", "predicted_label",
                "text_length_chars", "word_count", self.text_column,
            ]
        ]

        if error_count:
            self.confusion_pairs = (
                self.errors.groupby(["actual_label", "predicted_label"])
                .size()
                .reset_index(name="error_count")
                .sort_values("error_count", ascending=False)
            )
        else:
            self.confusion_pairs = pd.DataFrame(
                columns=["actual_label", "predicted_label", "error_count"]
            )

        precision, recall, f1, support = precision_recall_fscore_support(
            self.data["actual_label"],
            self.data["predicted_label"],
            labels=self.class_names,
            average=None,
            zero_division=0,
        )

        class_rows = []
        for i, label in enumerate(self.class_names):
            actual_rows = self.data["actual_label"] == label
            class_errors = int((~self.data.loc[actual_rows, "correct"]).sum())
            class_rows.append({
                "class": label,
                "support": int(support[i]),
                "correct": int(support[i]) - class_errors,
                "misclassified": class_errors,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1_score": float(f1[i]),
            })

        self.class_summary = pd.DataFrame(class_rows)
        self.summary = {
            "total_test_samples": int(total),
            "correct_predictions": correct_count,
            "incorrect_predictions": error_count,
            "accuracy": float(correct_count / total),
            "number_of_test_personas": int(
                self.data[f"{self.group_column}_test"].nunique()
            ),
            "number_of_classes": int(len(self.class_names)),
            "test_used_for_descriptive_error_analysis": True,
            "model_retrained_or_tuned": False,
            "top_confusion_pairs": self.confusion_pairs.head(10).to_dict(
                orient="records"
            ),
        }

        print("\n========== ERROR ANALYSIS SUMMARY ==========")
        print("Total test samples:", total)
        print("Correct predictions:", correct_count)
        print("Incorrect predictions:", error_count)
        print(f"Accuracy: {self.summary['accuracy']:.4f}")

        print("\n========== ERRORS BY CLASS ==========")
        print(self.class_summary[
            ["class", "support", "correct", "misclassified", "f1_score"]
        ].to_string(index=False))

        print("\n========== MOST COMMON CONFUSION PAIRS ==========")
        if self.confusion_pairs.empty:
            print("No classification errors found.")
        else:
            print(self.confusion_pairs.to_string(index=False))

    def save_results(self):
        """Save the error analysis reports."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.errors.to_csv(
            self.output_dir / "misclassified_samples.csv",
            index=False, encoding="utf-8-sig",
        )
        self.confusion_pairs.to_csv(
            self.output_dir / "confusion_pairs.csv",
            index=False, encoding="utf-8-sig",
        )
        self.class_summary.to_csv(
            self.output_dir / "class_error_summary.csv",
            index=False, encoding="utf-8-sig",
        )

        with open(
            self.output_dir / "error_analysis_summary.json",
            "w", encoding="utf-8",
        ) as file:
            json.dump(self.summary, file, ensure_ascii=False, indent=2)

        print("\n========== FILES SAVED ==========")
        print("Results:", self.output_dir)
        print("Model training or tuning: Not performed")

    def run(self):
        self.load_data()
        self.analyze_errors()
        self.save_results()


if __name__ == "__main__":
    analysis = ErrorAnalysis()
    analysis.run()
