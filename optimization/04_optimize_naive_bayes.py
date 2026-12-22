from pathlib import Path
import json
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB


class NaiveBayesOptimization:
    """Optimize Naive bayes with TF-IDF and group-aware cross-validation."""

    def __init__(self):
        self.project_dir = Path(__file__).resolve().parents[1]

        self.split_dir = self.project_dir / "data" / "splits"
        self.model_dir = self.project_dir / "outputs" / "models"
        self.result_dir = (
            self.project_dir / "outputs" / "results" / "naive_bayes_optimization"
        )

        self.text_column = "answer_clean"
        self.target_column = "subject_clean"
        self.group_column = "persona_id"

        self.X_train = None
        self.X_validation = None
        self.y_train = None
        self.y_validation = None
        self.groups = None
        self.class_names = None
        self.search = None
        self.best_model = None
        self.predictions = None
        self.metrics = None

    def load_data(self):
        """Load raw cleaned text, labels, and training persona IDs."""
        train_path = self.split_dir / "train.csv"
        validation_path = self.split_dir / "validation.csv"

        for path in [train_path, validation_path]:
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")

        train_df = pd.read_csv(train_path, encoding="utf-8-sig")
        validation_df = pd.read_csv(validation_path, encoding="utf-8-sig")

        train_required = [
            self.text_column,
            self.target_column,
            self.group_column,
        ]
        validation_required = [
            self.text_column,
            self.target_column,
            self.group_column,
        ]
        
        for column in train_required:
            if column not in train_df.columns:
                raise ValueError(f"Column '{column}' is missing in train.csv.")

        for column in validation_required:
            if column not in validation_df.columns:
                raise ValueError(
                    f"Column '{column}' is missing in validation.csv."
                )

        if train_df[train_required].isna().any().any():
            raise ValueError("Missing values found in required train.csv columns.")

        if validation_df[validation_required].isna().any().any():
            raise ValueError(
                "Missing values found in required validation.csv columns."
            )

        self.X_train = train_df[self.text_column].astype(str).str.strip()
        self.X_validation = (
            validation_df[self.text_column].astype(str).str.strip()
        )
        self.y_train = train_df[self.target_column].astype(str).str.strip()
        self.y_validation = (
            validation_df[self.target_column].astype(str).str.strip()
        )
        self.groups = train_df[self.group_column]

        validation_groups = set(validation_df[self.group_column])
        train_groups = set(self.groups)

        if train_groups & validation_groups:
            raise ValueError(
                "Persona leakage detected between train and validation!"
            )

        print("Train/validation persona leakage check: PASSED")
        
        if (
            self.X_train.eq("").any()
            or self.X_validation.eq("").any()
            or self.y_train.eq("").any()
            or self.y_validation.eq("").any()
        ):
            raise ValueError("Empty text or labels found in train/validation data.")

        if self.groups.isna().any():
            raise ValueError("Missing persona IDs found in train.csv.")

        if len(self.X_train) != len(self.y_train) or len(self.X_train) != len(self.groups):
            raise ValueError("Training texts, labels, and persona IDs do not match.")

        if len(self.X_validation) != len(self.y_validation):
            raise ValueError("Validation texts and labels do not match.")

        self.class_names = sorted(self.y_train.unique().tolist())
        unknown_labels = sorted(
            set(self.y_validation.unique()) - set(self.class_names)
        )
        if unknown_labels:
            raise ValueError(
                f"Validation contains labels missing from training: {unknown_labels}"
            )

        print("========== DATASETS LOADED ==========")
        print("Training samples:", len(self.X_train))
        print("Validation samples:", len(self.X_validation))
        print("Number of training personas:", self.groups.nunique())
        print("Number of classes:", len(self.class_names))
        print("Classes:", self.class_names)
        print("Input: cleaned raw text (answer_clean)")

    def optimize_model(self):
        """Find the best alpha with fold-specific TF-IDF and grouped cross-validation."""
        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )
        cv_splits = list(
            cv.split(self.X_train, self.y_train, groups=self.groups)
        )

        # Confirm that no persona is shared between train and validation folds.
        for fold_number, (train_indices, valid_indices) in enumerate(cv_splits, 1):
            fold_train_groups = set(self.groups.iloc[train_indices])
            fold_valid_groups = set(self.groups.iloc[valid_indices])
            if fold_train_groups & fold_valid_groups:
                raise ValueError(
                    f"Persona leakage detected in CV fold {fold_number}."
                )

        # TF-IDF is fitted separately inside each CV training fold.
        pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        token_pattern=r"(?u)\b[\w\u200c]{2,}\b",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        max_features=50000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    MultinomialNB(),
                ),
            ]
        )

        parameter_grid = {
            "classifier__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        }

        self.search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=cv_splits,
            n_jobs=1,
            refit=True,
            return_train_score=True,
        )

        print("\n========== HYPERPARAMETER OPTIMIZATION ==========")
        print("Model: Naive Bayes with TF-IDF Pipeline")
        print("Cross-validation: 5-fold StratifiedGroupKFold")
        print("Scoring: Macro F1")
        print("alpha values:", parameter_grid["classifier__alpha"])
        print("TF-IDF: fitted separately inside each training fold")

        start_time = time.perf_counter()
        self.search.fit(self.X_train, self.y_train)
        self.optimization_seconds = time.perf_counter() - start_time

        self.best_model = self.search.best_estimator_

        print("\n========== BEST PARAMETERS ==========")
        print("Best parameters:", self.search.best_params_)
        print(f"Best CV Macro F1: {self.search.best_score_:.4f}")
        print(f"Optimization time: {self.optimization_seconds:.2f} seconds")
        print(
            "Vocabulary size after refit:",
            len(self.best_model.named_steps["tfidf"].vocabulary_),
        )

    def evaluate_model(self):
        """Evaluate the selected pipeline on validation text."""
        self.predictions = self.best_model.predict(self.X_validation)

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
        """Save the optimized pipeline and evaluation reports."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)

        # Save both TF-IDF and Logistic Regression together as one pipeline.
        model_path = self.model_dir / "naive_bayes_optimized_pipeline.joblib"
        joblib.dump(self.best_model, model_path)

        cv_results = pd.DataFrame(self.search.cv_results_)
        cv_results = cv_results.sort_values("rank_test_score")
        cv_results.to_csv(
            self.result_dir / "grid_search_results.csv",
            index=False,
            encoding="utf-8-sig",
        )

        report = classification_report(
            self.y_validation,
            self.predictions,
            labels=self.class_names,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report).transpose().to_csv(
            self.result_dir / "classification_report.csv",
            encoding="utf-8-sig",
        )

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

        vocabulary_size = len(
            self.best_model.named_steps["tfidf"].vocabulary_
        )

        summary = {
            "model": "Naive Bayes",
            "best_parameters": self.search.best_params_,
            "best_cross_validation_macro_f1": float(self.search.best_score_),
            "metrics": self.metrics,
            "training_samples": int(len(self.X_train)),
            "validation_samples": int(len(self.X_validation)),
            "vocabulary_size_after_refit": int(vocabulary_size),
            "number_of_classes": int(len(self.class_names)),
            "number_of_cv_folds": 5,
            "cv_method": "StratifiedGroupKFold",
            "group_column": self.group_column,
            "optimization_seconds": float(self.optimization_seconds),
            "tfidf_fitted_inside_each_cv_fold": True,
            "test_set_used": False,
        }

        with open(
            self.result_dir / "naive_bayes_optimization_summary.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        print("\n========== FILES SAVED ==========")
        print("Pipeline:", model_path)
        print("Results:", self.result_dir)
        print("Test set used: No")

    def run(self):
        self.load_data()
        self.optimize_model()
        self.evaluate_model()
        self.save_results()


if __name__ == "__main__":
    optimization = NaiveBayesOptimization()
    optimization.run()
