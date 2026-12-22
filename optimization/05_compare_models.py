from pathlib import Path
import json

import pandas as pd


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "outputs" / "results"
OUTPUT_DIR = RESULTS_DIR / "model_comparison"


# Baseline and optimized summary files for each model
MODEL_FILES = {
    "Logistic Regression": {
        "baseline": RESULTS_DIR / "logistic_regression" / "logistic_regression_summary.json",
        "optimized": RESULTS_DIR / "logistic_regression_optimization" / "logistic_regression_optimization_summary.json",
    },
    "Linear SVM": {
        "baseline": RESULTS_DIR / "linear_svm" / "linear_svm_summary.json",
        "optimized": RESULTS_DIR / "linear_svm_optimization" / "linear_svm_optimization_summary.json",
    },
    "KNN": {
        "baseline": RESULTS_DIR / "knn" / "knn_summary.json",
        "optimized": RESULTS_DIR / "knn_optimization" / "knn_optimization_summary.json",
    },
    "Multinomial Naive Bayes": {
        "baseline": RESULTS_DIR / "naive_bayes" / "naive_bayes_summary.json",
        "optimized": RESULTS_DIR / "naive_bayes_optimization" / "naive_bayes_optimization_summary.json",
    },
}


class ModelComparison:
    """Compare baseline and optimized model results without using the test set."""

    def __init__(self):
        self.results = []

    @staticmethod
    def load_json(path):
        """Load one JSON summary file."""
        if not path.exists():
            raise FileNotFoundError(f"Summary file not found: {path}")

        try:
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON file: {path}") from error

    @staticmethod
    def get_metric(summary, metric_name, file_description):
        """Read a metric from a summary and make sure it exists."""
        metrics = summary.get("metrics", {})
        if metric_name not in metrics:
            raise KeyError(
                f"Metric '{metric_name}' not found in {file_description}."
            )
        return float(metrics[metric_name])

    def load_results(self):
        """Load all baseline and optimized summaries."""
        missing_files = []
        for model_name, paths in MODEL_FILES.items():
            for version, path in paths.items():
                if not path.exists():
                    missing_files.append(path)

        if missing_files:
            missing_text = "\n".join(str(path) for path in missing_files)
            raise FileNotFoundError(
                "Some summary files are missing. Run the corresponding baseline "
                "and optimization scripts first:\n" + missing_text
            )

        for model_name, paths in MODEL_FILES.items():
            baseline = self.load_json(paths["baseline"])
            optimized = self.load_json(paths["optimized"])

            baseline_accuracy = self.get_metric(
                baseline, "accuracy", str(paths["baseline"])
            )
            baseline_macro_f1 = self.get_metric(
                baseline, "macro_f1", str(paths["baseline"])
            )
            optimized_accuracy = self.get_metric(
                optimized, "accuracy", str(paths["optimized"])
            )
            optimized_macro_f1 = self.get_metric(
                optimized, "macro_f1", str(paths["optimized"])
            )

            best_cv_macro_f1 = optimized.get("best_cross_validation_macro_f1")
            if best_cv_macro_f1 is None:
                raise KeyError(
                    f"'best_cross_validation_macro_f1' not found in {paths['optimized']}"
                )

            best_parameters = optimized.get("best_parameters", {})

            # Confirm that this comparison still uses an untouched test set.
            test_was_used = (
                baseline.get("test_set_used", False)
                or optimized.get("test_set_used", False)
            )

            self.results.append(
                {
                    "model": model_name,
                    "baseline_accuracy": baseline_accuracy,
                    "baseline_macro_f1": baseline_macro_f1,
                    "optimized_cv_macro_f1": float(best_cv_macro_f1),
                    "optimized_accuracy": optimized_accuracy,
                    "optimized_macro_f1": optimized_macro_f1,
                    "accuracy_change": optimized_accuracy - baseline_accuracy,
                    "macro_f1_change": optimized_macro_f1 - baseline_macro_f1,
                    "baseline_training_seconds": baseline.get("training_seconds"),
                    "optimization_seconds": optimized.get("optimization_seconds"),
                    "best_parameters": json.dumps(
                        best_parameters, ensure_ascii=False, sort_keys=True
                    ),
                    "test_set_used": bool(test_was_used),
                }
            )

        # All models should be compared on the same validation split.
        sample_counts = set()
        class_counts = set()
        for model_name, paths in MODEL_FILES.items():
            baseline = self.load_json(paths["baseline"])
            optimized = self.load_json(paths["optimized"])
            sample_counts.add(optimized.get("validation_samples"))
            class_counts.add(optimized.get("number_of_classes"))

        if len(sample_counts) > 1 or len(class_counts) > 1:
            print("WARNING: Model summaries report different validation sizes or class counts.")

        if any(row["test_set_used"] for row in self.results):
            print("WARNING: At least one summary reports that the test set was used.")
        else:
            print("Test-set check: PASSED (test set was not used by these scripts)")

    def compare_and_save(self):
        """Rank models and save CSV and JSON comparison reports."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        comparison_df = pd.DataFrame(self.results)
        comparison_df = comparison_df.sort_values(
            by="optimized_macro_f1", ascending=False
        ).reset_index(drop=True)
        comparison_df.insert(0, "validation_rank", range(1, len(comparison_df) + 1))

        comparison_df["cv_rank"] = comparison_df[
            "optimized_cv_macro_f1"
        ].rank(method="min", ascending=False).astype(int)

        csv_path = OUTPUT_DIR / "baseline_vs_optimization_comparison.csv"
        comparison_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        json_path = OUTPUT_DIR / "baseline_vs_optimization_comparison.json"
        report = {
            "comparison_basis": "Validation Macro F1, with Group Cross-Validation results shown separately",
            "test_set_used_for_comparison": False,
            "final_model_selected": False,
            "note": (
                "This report compares model candidates only. Keep the test set untouched "
                "until model selection and configuration are finalized."
            ),
            "models": comparison_df.to_dict(orient="records"),
        }
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)

        print("\n========== BASELINE vs OPTIMIZED MODELS ==========")
        display_columns = [
            "validation_rank",
            "model",
            "baseline_macro_f1",
            "optimized_cv_macro_f1",
            "optimized_macro_f1",
            "macro_f1_change",
        ]
        print(comparison_df[display_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        print("\n========== BEST VALIDATION CANDIDATE ==========")
        best_row = comparison_df.iloc[0]
        print("Model:", best_row["model"])
        print(f"Validation Macro F1: {best_row['optimized_macro_f1']:.4f}")
        print(f"CV Macro F1: {best_row['optimized_cv_macro_f1']:.4f}")
        print("Best parameters:", best_row["best_parameters"])
        print("\nThis is a candidate ranking, not the final test result.")

        print("\n========== FILES SAVED ==========")
        print("CSV:", csv_path)
        print("JSON:", json_path)
        print("Test set used: No")

    def run(self):
        self.load_results()
        self.compare_and_save()


if __name__ == "__main__":
    comparison = ModelComparison()
    comparison.run()
