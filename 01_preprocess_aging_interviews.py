"""Stage 1 preprocessing for the Iranian Elderly Psycho-Spiritual Interviews dataset.

Expected folder layout:
project/
  01_preprocess_aging_interviews.py
  data/
    raw/
      interviews.csv
      personas.csv       # optional for this stage
    processed/           # created automatically

This script audits and cleans the interview table only. It deliberately does NOT
split train/test data or fit TF-IDF; those steps must happen after the label and
group structure have been inspected.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INTERVIEWS_PATH = RAW_DIR / "interviews.csv"
PERSONAS_PATH = RAW_DIR / "personas.csv"  # optional; not merged into text model

REQUIRED_COLUMNS = {
    "interview_id",
    "interaction_id",
    "persona_id",
    "question_id",
    "interview_iteration",
    "question_type",
    "subject",
    "question",
    "answer",
    "turn_number",
}

# Normalize common Arabic/Persian character variants while preserving meaning.
CHAR_TRANSLATION = str.maketrans({
    "ي": "ی",  # Arabic yeh -> Persian yeh
    "ى": "ی",  # alef maksura -> Persian yeh
    "ك": "ک",  # Arabic kaf -> Persian kaf
    "ؤ": "ؤ",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
    "٠": "۰", "١": "۱", "٢": "۲", "٣": "۳", "٤": "۴",
    "٥": "۵", "٦": "۶", "٧": "۷", "٨": "۸", "٩": "۹",
    "ـ": "",  # tatweel
})

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
MULTIPLE_SPACES = re.compile(r"\s+")


def normalize_persian_text(value: object) -> str:
    """Apply conservative Persian normalization; do not remove stopwords/punctuation."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFC", str(value))
    text = text.translate(CHAR_TRANSLATION)
    text = ARABIC_DIACRITICS.sub("", text)
    # Keep ZWNJ ( نیم‌فاصله ) because it is meaningful in Persian orthography.
    text = text.replace("\u200e", " ").replace("\u200f", " ")
    text = MULTIPLE_SPACES.sub(" ", text).strip()
    return text


def read_csv_safely(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"فایل پیدا نشد: {path}\n"
            "فایل interviews.csv را در پوشه data/raw قرار بده."
        )
    # utf-8-sig also handles a possible UTF-8 BOM.
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = read_csv_safely(INTERVIEWS_PATH)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        print("خطا: ستون‌های مورد انتظار پیدا نشدند:", missing_columns)
        print("ستون‌های موجود:", list(df.columns))
        return 2

    raw_rows = len(df)
    exact_duplicate_rows = int(df.duplicated().sum())
    duplicate_interaction_ids = 0
    # Count duplicate non-empty interaction IDs without removing them automatically.
    interaction_ids = df["interaction_id"].dropna().astype(str).str.strip()
    duplicate_interaction_ids = int(interaction_ids.duplicated(keep=False).sum())

    # Preserve the raw labels for audit; trim only accidental surrounding spaces.
    df["subject"] = df["subject"].astype("string").str.strip()
    df["question_id"] = df["question_id"].astype("string").str.strip()
    df["persona_id"] = df["persona_id"].astype("string").str.strip()

    subject_counts_before = (
        df["subject"].fillna("<MISSING>").value_counts(dropna=False).rename_axis("subject").reset_index(name="count")
    )

    starter_mask = (
        df["subject"].str.casefold().eq("starter").fillna(False)
        | df["question_id"].str.casefold().eq("starter").fillna(False)
    )
    starter_rows = int(starter_mask.sum())
    cleaned = df.loc[~starter_mask].copy()

    # Remove records that cannot be used for supervised text classification.
    before_required = len(cleaned)
    answer_text = cleaned["answer"].astype("string")
    subject_text = cleaned["subject"].astype("string")
    persona_text = cleaned["persona_id"].astype("string")
    valid_mask = (
        answer_text.notna()
        & answer_text.str.strip().ne("")
        & subject_text.notna()
        & subject_text.str.strip().ne("")
        & persona_text.notna()
        & persona_text.str.strip().ne("")
    )
    missing_required_rows = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()

    # Drop only fully identical rows. Repeated answer text alone is NOT enough
    # to delete a row; separate interview turns can legitimately look alike.
    exact_duplicates_after_filter = int(cleaned.duplicated().sum())
    if exact_duplicates_after_filter:
        cleaned = cleaned.drop_duplicates().copy()

    cleaned["answer_raw"] = cleaned["answer"].astype(str)
    cleaned["answer_clean"] = cleaned["answer_raw"].map(normalize_persian_text)
    cleaned["subject_clean"] = cleaned["subject"].astype(str).str.strip()
    cleaned["answer_char_length"] = cleaned["answer_clean"].str.len()
    cleaned["answer_word_count"] = cleaned["answer_clean"].str.split().str.len()

    # Keep the original answer column and original identifiers for traceability.
    output_columns = list(df.columns) + [
        "answer_raw", "answer_clean", "subject_clean",
        "answer_char_length", "answer_word_count",
    ]
    # Remove any duplicates from the output column list while preserving order.
    output_columns = list(dict.fromkeys(output_columns))
    cleaned = cleaned[output_columns]

    subject_counts_after = (
        cleaned["subject_clean"].value_counts(dropna=False).rename_axis("subject").reset_index(name="count")
    )
    persona_counts = cleaned.groupby("persona_id", dropna=False).size()

    summary = {
        "source_file": str(INTERVIEWS_PATH),
        "raw_rows": int(raw_rows),
        "raw_columns": int(len(df.columns)),
        "exact_duplicate_rows_in_raw": int(exact_duplicate_rows),
        "duplicate_nonempty_interaction_id_rows_in_raw": int(duplicate_interaction_ids),
        "starter_rows_removed": int(starter_rows),
        "rows_removed_for_missing_answer_subject_or_persona_id": int(missing_required_rows),
        "exact_duplicate_rows_removed_after_filter": int(exact_duplicates_after_filter),
        "clean_rows": int(len(cleaned)),
        "unique_personas_in_clean_data": int(cleaned["persona_id"].nunique()),
        "unique_interviews_in_clean_data": int(cleaned["interview_id"].nunique()),
        "unique_subject_labels": int(cleaned["subject_clean"].nunique()),
        "subject_labels": sorted(cleaned["subject_clean"].dropna().unique().tolist()),
        "answer_word_count_min": int(cleaned["answer_word_count"].min()) if len(cleaned) else 0,
        "answer_word_count_median": float(cleaned["answer_word_count"].median()) if len(cleaned) else 0,
        "answer_word_count_max": int(cleaned["answer_word_count"].max()) if len(cleaned) else 0,
        "personas_with_one_or_fewer_rows": int((persona_counts <= 1).sum()),
        "note": "No stopword removal, stemming, lemmatization, train/test split, or vectorization was performed.",
    }

    cleaned.to_csv(PROCESSED_DIR / "interviews_cleaned.csv", index=False, encoding="utf-8-sig")
    subject_counts_before.to_csv(PROCESSED_DIR / "subject_counts_before.csv", index=False, encoding="utf-8-sig")
    subject_counts_after.to_csv(PROCESSED_DIR / "subject_counts_after.csv", index=False, encoding="utf-8-sig")
    with (PROCESSED_DIR / "preprocessing_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Export suspicious repeated interaction IDs for manual inspection.
    duplicate_id_mask = df["interaction_id"].notna() & df["interaction_id"].astype(str).str.strip().ne("")
    duplicate_id_mask &= df["interaction_id"].duplicated(keep=False)
    if duplicate_id_mask.any():
        df.loc[duplicate_id_mask].sort_values("interaction_id").to_csv(
            PROCESSED_DIR / "duplicate_interaction_ids_review.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("\n========== PREPROCESSING SUMMARY ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\n========== SUBJECT COUNTS AFTER CLEANING ==========")
    print(subject_counts_after.to_string(index=False))
    print("\nFiles saved to:", PROCESSED_DIR)
    print("Next: inspect class balance and group-level split by persona_id; do not split rows randomly.")

    if PERSONAS_PATH.exists():
        personas = read_csv_safely(PERSONAS_PATH)
        print(f"\npersonas.csv found: {len(personas)} rows; it was intentionally not merged into the text-classification table.")
    else:
        print("\npersonas.csv not found (optional for this text-classification preprocessing stage).")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"خطا هنگام پیش‌پردازش: {exc}", file=sys.stderr)
        raise
