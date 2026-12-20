from pathlib import Path
import json

import joblib
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_DIR / "data" / "splits"
OUTPUT_DIR = PROJECT_DIR / "data" / "features" / "tfidf"

TEXT_COLUMN = "answer_clean"
TARGET_COLUMN = "subject_clean"
GROUP_COLUMN = "persona_id"


class FeatureExtractionModel:
    """Convert Persian answers into TF-IDF feature matrices."""

    def __init__(self):
        self.train_df = None
        self.validation_df = None
        self.test_df = None
        self.vectorizer = None

    def load_data(self):
        """Read the three datasets created in Stage 3."""
        train_path = SPLIT_DIR / "train.csv"
        validation_path = SPLIT_DIR / "validation.csv"
        test_path = SPLIT_DIR / "test.csv"

        for path in [train_path, validation_path, test_path]:
            if not path.exists():
                raise FileNotFoundError(
                    f"File not found: {path}\n"
                    "Run preprocess/03_split_dataset.py first."
                )

        self.train_df = pd.read_csv(train_path, encoding="utf-8-sig")
        self.validation_df = pd.read_csv(validation_path, encoding="utf-8-sig")
        self.test_df = pd.read_csv(test_path, encoding="utf-8-sig")

        required_columns = [TEXT_COLUMN, TARGET_COLUMN, GROUP_COLUMN]

        for name, data in [
            ("train", self.train_df),
            ("validation", self.validation_df),
            ("test", self.test_df),
        ]:
            for column in required_columns:
                if column not in data.columns:
                    raise ValueError(f"Column '{column}' is missing in {name}.csv")

            if data[required_columns].isna().any().any():
                raise ValueError(f"Missing values found in {name}.csv")

            if data[TEXT_COLUMN].astype(str).str.strip().eq("").any():
                raise ValueError(f"Empty answers found in {name}.csv")

        # Check that no persona appears in more than one split.
        train_personas = set(self.train_df[GROUP_COLUMN])
        validation_personas = set(self.validation_df[GROUP_COLUMN])
        test_personas = set(self.test_df[GROUP_COLUMN])

        if (
            train_personas & validation_personas
            or train_personas & test_personas
            or validation_personas & test_personas
        ):
            raise ValueError("Persona leakage detected between data splits!")

        print("========== DATASETS LOADED ==========")
        print("Training samples:", len(self.train_df))
        print("Validation samples:", len(self.validation_df))
        print("Testing samples:", len(self.test_df))
        print("Persona leakage check: PASSED")

    def extract_features(self):
        """Fit TF-IDF only on training text and transform validation/test text."""
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[\w\u200c]{2,}\b",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=50000,
            sublinear_tf=True,
        )

        # Learn the vocabulary and IDF weights from training data only.
        self.X_train = self.vectorizer.fit_transform(
            self.train_df[TEXT_COLUMN].astype(str)
        )

        # Use the same learned vocabulary and weights for the other datasets.
        self.X_validation = self.vectorizer.transform(
            self.validation_df[TEXT_COLUMN].astype(str)
        )

        self.X_test = self.vectorizer.transform(
            self.test_df[TEXT_COLUMN].astype(str)
        )

        self.y_train = self.train_df[TARGET_COLUMN].astype(str)
        self.y_validation = self.validation_df[TARGET_COLUMN].astype(str)
        self.y_test = self.test_df[TARGET_COLUMN].astype(str)

    def save_features(self):
        """Save sparse matrices, labels, vectorizer and a short report."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Save feature matrices in sparse format to reduce disk usage.
        save_npz(OUTPUT_DIR / "X_train.npz", self.X_train)
        save_npz(OUTPUT_DIR / "X_validation.npz", self.X_validation)
        save_npz(OUTPUT_DIR / "X_test.npz", self.X_test)

        # Save labels in the same row order as their feature matrices.
        self.y_train.to_frame(name=TARGET_COLUMN).to_csv(
            OUTPUT_DIR / "y_train.csv", index=False, encoding="utf-8-sig"
        )
        self.y_validation.to_frame(name=TARGET_COLUMN).to_csv(
            OUTPUT_DIR / "y_validation.csv", index=False, encoding="utf-8-sig"
        )
        self.y_test.to_frame(name=TARGET_COLUMN).to_csv(
            OUTPUT_DIR / "y_test.csv", index=False, encoding="utf-8-sig"
        )

        # Save the fitted vectorizer for future predictions.
        joblib.dump(self.vectorizer, OUTPUT_DIR / "tfidf_vectorizer.joblib")

        # Save the vocabulary and corresponding IDF values for inspection.
        vocabulary = pd.DataFrame({
            "feature": self.vectorizer.get_feature_names_out(),
            "idf": self.vectorizer.idf_,
        })
        vocabulary.to_csv(
            OUTPUT_DIR / "tfidf_vocabulary.csv",
            index=False,
            encoding="utf-8-sig",
        )

        summary = {
            "training_shape": list(self.X_train.shape),
            "validation_shape": list(self.X_validation.shape),
            "testing_shape": list(self.X_test.shape),
            "vocabulary_size": int(len(self.vectorizer.vocabulary_)),
            "training_nonzero_values": int(self.X_train.nnz),
            "validation_nonzero_values": int(self.X_validation.nnz),
            "testing_nonzero_values": int(self.X_test.nnz),
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_df": 0.95,
            "max_features": 50000,
            "sublinear_tf": True,
            "token_pattern": r"(?u)\b[\w\u200c]{2,}\b",
            "fitted_on": "training data only",
        }

        with open(OUTPUT_DIR / "feature_extraction_summary.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, ensure_ascii=False, indent=2)

        print("\n========== TF-IDF SUMMARY ==========")
        print("Training matrix:", self.X_train.shape)
        print("Validation matrix:", self.X_validation.shape)
        print("Testing matrix:", self.X_test.shape)
        print("Vocabulary size:", len(self.vectorizer.vocabulary_))
        print("TF-IDF fitted on training data only: YES")
        print("Files saved to:", OUTPUT_DIR)

    def run(self):
        self.load_data()
        self.extract_features()
        self.save_features()


if __name__ == "__main__":
    feature_extraction = FeatureExtractionModel()
    feature_extraction.run()
