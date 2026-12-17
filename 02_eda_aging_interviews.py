"""Stage 2: Exploratory Data Analysis (EDA) for Persian aging interviews.

Expected project layout:
AgingNLP/
  01_preprocess_aging_interviews.py
  02_eda_aging_interviews.py
  data/
    processed/
      interviews_cleaned.csv
    eda/                  # created automatically

This script performs descriptive analysis only. It does NOT modify the
processed dataset, split the data, fit TF-IDF, or train any model.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
EDA_DIR = BASE_DIR / "data" / "eda"
DATA_PATH = PROCESSED_DIR / "interviews_cleaned.csv"

REQUIRED_COLUMNS = {
    "persona_id",
    "interview_id",
    "subject_clean",
    "answer_clean",
}

# Keep Persian half-spaces inside words when counting tokens.
TOKEN_PATTERN = re.compile(r"[آ-ی]+(?:\u200c[آ-ی]+)*")
ZWNJ = "\u200c"


def load_processed_data(path: Path) -> pd.DataFrame:
    """Load the cleaned CSV and verify that the columns needed for EDA exist."""
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}\n"
            "Run 01_preprocess_aging_interviews.py first."
        )

    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(column).replace("\ufeff", "").strip() for column in df.columns]

    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {list(df.columns)}"
        )

    # These are temporary in-memory conversions; the source CSV is not changed.
    df["subject_clean"] = df["subject_clean"].astype("string").str.strip()
    df["answer_clean"] = df["answer_clean"].fillna("").astype(str)
    df["persona_id"] = df["persona_id"].astype("string").str.strip()
    df["interview_id"] = df["interview_id"].astype("string").str.strip()

    return df


def save_bar_chart(labels, values, title: str, ylabel: str, output_path: Path) -> None:
    """Save a simple bar chart using readable English labels."""
    display_labels = [str(label).replace("_", " ").title() for label in labels]

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(display_labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Category")
    ax.tick_params(axis="x", labelrotation=35)
    ax.bar_label(bars, padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_processed_data(DATA_PATH)

    print("========== EDA: DATASET OVERVIEW ==========")
    print("Dataset shape:", df.shape)
    print("Unique personas:", df["persona_id"].nunique())
    print("Unique interviews:", df["interview_id"].nunique())
    print("Unique classes:", df["subject_clean"].nunique())

    # 1. Basic validity checks
    missing_answers = int(df["answer_clean"].str.strip().eq("").sum())
    missing_labels = int(df["subject_clean"].isna().sum())
    starter_remaining = int(
        df["subject_clean"].fillna("").str.casefold().eq("starter").sum()
    )

    print("\n========== BASIC DATA CHECKS ==========")
    print("Empty cleaned answers:", missing_answers)
    print("Missing labels:", missing_labels)
    print("Starter labels remaining:", starter_remaining)

    # 2. Class distribution
    class_counts = (
        df["subject_clean"]
        .value_counts(dropna=False)
        .rename_axis("subject")
        .reset_index(name="count")
    )
    class_counts["percentage"] = (
        class_counts["count"] / len(df) * 100
    ).round(2)
    class_counts.to_csv(
        EDA_DIR / "class_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== CLASS DISTRIBUTION ==========")
    print(class_counts.to_string(index=False))

    save_bar_chart(
        class_counts["subject"].tolist(),
        class_counts["count"].tolist(),
        "Number of Responses per Subject",
        "Number of responses",
        EDA_DIR / "01_class_distribution.png",
    )

    # 3. Text length analysis (recomputed from answer_clean for consistency)
    df["word_count_eda"] = df["answer_clean"].str.split().str.len()
    df["char_count_eda"] = df["answer_clean"].str.len()

    word_stats = df["word_count_eda"].describe(
        percentiles=[0.25, 0.50, 0.75]
    )
    char_stats = df["char_count_eda"].describe(
        percentiles=[0.25, 0.50, 0.75]
    )

    length_by_class = (
        df.groupby("subject_clean")["word_count_eda"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
        .rename(columns={"subject_clean": "subject"})
    )
    length_by_class.to_csv(
        EDA_DIR / "text_length_by_class.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== WORD COUNT SUMMARY ==========")
    print(word_stats.to_string())
    print("\n========== CHARACTER COUNT SUMMARY ==========")
    print(char_stats.to_string())
    print("\n========== WORD COUNT BY CLASS ==========")
    print(length_by_class.round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["word_count_eda"], bins=25, edgecolor="black")
    ax.axvline(df["word_count_eda"].mean(), linestyle="--", label="Mean")
    ax.axvline(df["word_count_eda"].median(), linestyle=":", label="Median")
    ax.set_title("Distribution of Answer Word Counts")
    ax.set_xlabel("Number of words")
    ax.set_ylabel("Number of responses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EDA_DIR / "02_word_count_distribution.png", dpi=160)
    plt.close(fig)

    save_bar_chart(
        length_by_class["subject"].tolist(),
        length_by_class["median"].round(2).tolist(),
        "Median Answer Length by Subject",
        "Median number of words",
        EDA_DIR / "03_median_word_count_by_class.png",
    )

    # 4. Persona-level structure: essential before group-aware splitting
    persona_class_matrix = pd.crosstab(
        df["persona_id"],
        df["subject_clean"],
    ).sort_index()

    class_names = sorted(df["subject_clean"].dropna().unique().tolist())
    persona_class_matrix = persona_class_matrix.reindex(
        columns=class_names,
        fill_value=0,
    )
    persona_class_matrix.to_csv(
        EDA_DIR / "persona_subject_matrix.csv",
        encoding="utf-8-sig",
    )

    persona_summary = (
        df.groupby("persona_id")
        .agg(
            response_count=("answer_clean", "size"),
            interview_count=("interview_id", "nunique"),
            subject_count=("subject_clean", "nunique"),
        )
        .reset_index()
    )
    persona_summary["missing_subject_count"] = (
        len(class_names) - persona_summary["subject_count"]
    )
    persona_summary.to_csv(
        EDA_DIR / "persona_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    interview_summary = (
        df.groupby("interview_id")
        .agg(
            persona_count=("persona_id", "nunique"),
            response_count=("answer_clean", "size"),
            subject_count=("subject_clean", "nunique"),
        )
        .reset_index()
    )
    interview_summary.to_csv(
        EDA_DIR / "interview_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== PERSONA-LEVEL SUMMARY ==========")
    print("Personas:", len(persona_summary))
    print(
        "Responses per persona (min / median / max):",
        int(persona_summary["response_count"].min()),
        float(persona_summary["response_count"].median()),
        int(persona_summary["response_count"].max()),
    )
    print(
        "Personas containing all classes:",
        int((persona_class_matrix.gt(0).all(axis=1)).sum()),
    )
    print(
        "Minimum and maximum samples in persona-class cells:",
        int(persona_class_matrix.min().min()),
        int(persona_class_matrix.max().max()),
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    image = ax.imshow(persona_class_matrix.values, aspect="auto")
    ax.set_title("Number of Responses per Persona and Subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Persona index (sorted)")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(
        [name.replace("_", " ").title() for name in class_names],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    fig.colorbar(image, ax=ax, label="Number of responses")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "04_persona_subject_heatmap.png", dpi=160)
    plt.close(fig)

    # 5. Duplicate normalized answer inspection; do not delete automatically
    text_group_stats = (
        df.groupby("answer_clean")
        .agg(
            row_count=("subject_clean", "size"),
            subject_count=("subject_clean", "nunique"),
            persona_count=("persona_id", "nunique"),
        )
        .reset_index()
    )
    duplicate_text_groups = text_group_stats[
        text_group_stats["row_count"] > 1
    ].copy()
    conflicting_texts = text_group_stats[
        text_group_stats["subject_count"] > 1
    ].copy()

    duplicate_text_groups.to_csv(
        EDA_DIR / "repeated_texts_review.csv",
        index=False,
        encoding="utf-8-sig",
    )
    conflicting_texts.to_csv(
        EDA_DIR / "conflicting_label_texts_review.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== REPEATED TEXT CHECK ==========")
    print("Repeated normalized text groups:", len(duplicate_text_groups))
    print("Identical texts with different labels:", len(conflicting_texts))

    # 6. Most frequent Persian words (for inspection only; no stopwords removed)
    token_counter: Counter[str] = Counter()
    for answer in df["answer_clean"]:
        tokens = TOKEN_PATTERN.findall(answer)
        tokens = [
            token for token in tokens
            if len(token.replace(ZWNJ, "")) > 1
        ]
        token_counter.update(tokens)

    top_words = pd.DataFrame(
        token_counter.most_common(50),
        columns=["word", "frequency"],
    )
    top_words.to_csv(
        EDA_DIR / "top_50_words.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== TOP 20 WORDS (RAW FREQUENCY) ==========")
    print(top_words.head(20).to_string(index=False))

    # 7. Optional structural distribution of question types
    if "question_type" in df.columns:
        question_type_counts = (
            df["question_type"]
            .fillna("<MISSING>")
            .value_counts(dropna=False)
            .rename_axis("question_type")
            .reset_index(name="count")
        )
        question_type_counts.to_csv(
            EDA_DIR / "question_type_distribution.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # 8. Save a compact EDA report
    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "number_of_classes": int(df["subject_clean"].nunique()),
        "class_counts_min": int(class_counts["count"].min()),
        "class_counts_max": int(class_counts["count"].max()),
        "number_of_personas": int(df["persona_id"].nunique()),
        "number_of_interviews": int(df["interview_id"].nunique()),
        "personas_with_all_classes": int(persona_class_matrix.gt(0).all(axis=1).sum()),
        "responses_per_persona_min": int(persona_summary["response_count"].min()),
        "responses_per_persona_median": float(persona_summary["response_count"].median()),
        "responses_per_persona_max": int(persona_summary["response_count"].max()),
        "word_count_mean": float(word_stats["mean"]),
        "word_count_median": float(word_stats["50%"]),
        "word_count_min": int(word_stats["min"]),
        "word_count_max": int(word_stats["max"]),
        "repeated_normalized_text_groups": int(len(duplicate_text_groups)),
        "identical_text_groups_with_conflicting_labels": int(len(conflicting_texts)),
        "empty_answers": missing_answers,
        "missing_labels": missing_labels,
        "starter_labels_remaining": starter_remaining,
        "note": "EDA only. No rows were removed, no text vectorization was fitted, and no train/validation/test split was created.",
    }

    with (EDA_DIR / "eda_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n========== EDA SUMMARY ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nEDA files saved to:", EDA_DIR)
    print("Next: inspect these results, then create a persona-level train/validation/test split.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"EDA failed: {exc}")
        raise
