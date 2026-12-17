from pathlib import Path
import json
import re
import unicodedata
import pandas as pd


class PreProcessingModel:
    """Clean the Persian aging-interview dataset."""

    def __init__(self, dataset_path=None):
        # Project folder is one level above the preprocess folder.
        self.project_dir = Path(__file__).resolve().parents[1]
        self.output_dir = self.project_dir / "data" / "processed"

        if dataset_path is None:
            dataset_path = self.project_dir / "data" / "raw" / "interviews.csv"

        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        self.df = pd.read_csv(self.dataset_path, encoding="utf-8-sig", low_memory=False)
        self.df.columns = [str(col).replace("\ufeff", "").strip() for col in self.df.columns]

        print("Original Dataset Shape:", self.df.shape)

        self.required_columns = [
            "interview_id", "interaction_id", "persona_id", "question_id",
            "interview_iteration", "question_type", "subject", "question",
            "answer", "turn_number",
        ]

        missing_columns = [col for col in self.required_columns if col not in self.df.columns]
        if missing_columns:
            raise ValueError(f"Missing columns: {missing_columns}")

    @staticmethod
    def normalize_persian_text(text):
        """Standardize common Persian/Arabic character variants and spaces."""
        if pd.isna(text):
            return ""

        text = unicodedata.normalize("NFC", str(text))
        text = text.translate(str.maketrans({
            "ي": "ی", "ى": "ی", "ك": "ک",
            "إ": "ا", "أ": "ا", "ٱ": "ا",
            "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳",
            "٤": "۴", "٥": "۵", "٦": "۶", "٧": "۷",
            "٨": "۸", "٩": "۹", "ـ": "",
        }))

        # Remove diacritics, but keep Persian half-space (\u200c).
        text = re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
        text = text.replace("\u200e", " ").replace("\u200f", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def clean_data(self):
        df = self.df.copy()
        original_rows = len(df)
        exact_duplicates = int(df.duplicated().sum())

        # Keep a report of repeated interaction IDs; do not delete them automatically.
        interaction_ids = df["interaction_id"].astype("string").str.strip()
        duplicate_id_mask = (
            interaction_ids.notna()
            & interaction_ids.ne("")
            & interaction_ids.duplicated(keep=False)
        )
        duplicate_interactions = df.loc[duplicate_id_mask].copy()

        # Remove the general starter question because it is not one of the 9 target classes.
        df["subject"] = df["subject"].astype("string").str.strip()
        df["question_id"] = df["question_id"].astype("string").str.strip()
        starter_mask = (
            df["subject"].str.casefold().eq("starter").fillna(False)
            | df["question_id"].str.casefold().eq("starter").fillna(False)
        )
        starter_rows = int(starter_mask.sum())
        df = df.loc[~starter_mask].copy()

        # Rows without text, label, or persona ID cannot be used for this task.
        answer = df["answer"].astype("string")
        subject = df["subject"].astype("string")
        persona = df["persona_id"].astype("string").str.strip()
        valid_rows = (
            answer.notna() & answer.str.strip().ne("")
            & subject.notna() & subject.str.strip().ne("")
            & persona.notna() & persona.ne("")
        )
        missing_rows = int((~valid_rows).sum())
        df = df.loc[valid_rows].copy()

        # Remove only completely identical rows, not merely similar answers.
        duplicate_rows_to_remove = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()

        # Preserve the original answer and create a normalized version.
        df["answer_raw"] = df["answer"].astype(str)
        df["answer_clean"] = df["answer_raw"].apply(self.normalize_persian_text)
        df["subject_clean"] = df["subject"].astype(str).str.strip()

        # Remove a text only if it becomes empty after normalization.
        empty_after_normalization = df["answer_clean"].eq("")
        df = df.loc[~empty_after_normalization].copy()

        # Simple text statistics for later analysis.
        df["answer_char_length"] = df["answer_clean"].str.len()
        df["answer_word_count"] = df["answer_clean"].str.split().str.len()

        self.df_clean = df.reset_index(drop=True)
        self.summary = {
            "source_file": str(self.dataset_path),
            "raw_rows": int(original_rows),
            "raw_columns": int(len(self.df.columns)),
            "exact_duplicate_rows_in_raw": exact_duplicates,
            "duplicate_interaction_id_rows_for_review": int(len(duplicate_interactions)),
            "starter_rows_removed": starter_rows,
            "rows_removed_for_missing_values": missing_rows,
            "exact_duplicate_rows_removed": duplicate_rows_to_remove,
            "clean_rows": int(len(self.df_clean)),
            "unique_personas": int(self.df_clean["persona_id"].nunique()),
            "unique_interviews": int(self.df_clean["interview_id"].nunique()),
            "number_of_classes": int(self.df_clean["subject_clean"].nunique()),
        }

        self.duplicate_interactions = duplicate_interactions
        return self.df_clean

    def save_data(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.df_clean.to_csv(
            self.output_dir / "interviews_cleaned.csv",
            index=False,
            encoding="utf-8-sig",
        )

        before_counts = self.df["subject"].fillna("<MISSING>").value_counts().rename_axis("subject").reset_index(name="count")
        after_counts = self.df_clean["subject_clean"].value_counts().rename_axis("subject").reset_index(name="count")

        before_counts.to_csv(self.output_dir / "subject_counts_before.csv", index=False, encoding="utf-8-sig")
        after_counts.to_csv(self.output_dir / "subject_counts_after.csv", index=False, encoding="utf-8-sig")

        with open(self.output_dir / "preprocessing_summary.json", "w", encoding="utf-8") as file:
            json.dump(self.summary, file, ensure_ascii=False, indent=2)

        if len(self.duplicate_interactions) > 0:
            self.duplicate_interactions.to_csv(
                self.output_dir / "duplicate_interaction_ids_review.csv",
                index=False,
                encoding="utf-8-sig",
            )

        print("\n========== PREPROCESSING SUMMARY ==========")
        for key, value in self.summary.items():
            print(f"{key}: {value}")
        print("\nClass distribution after cleaning:")
        print(after_counts.to_string(index=False))
        print("\nFiles saved to:", self.output_dir)


if __name__ == "__main__":
    preprocessing = PreProcessingModel()
    preprocessing.clean_data()
    preprocessing.save_data()
