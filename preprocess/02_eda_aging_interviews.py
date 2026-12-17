from pathlib import Path
from collections import Counter
import json
import re

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "interviews_cleaned.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "eda"

# Extract Persian words and keep half-spaces inside words.
TOKEN_PATTERN = re.compile(r"[آ-ی]+(?:\u200c[آ-ی]+)*")


# Read the cleaned dataset.
if not DATA_PATH.exists():
    raise FileNotFoundError("Run 01_preprocess_aging_interviews.py first.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

print("========== DATASET OVERVIEW ==========")
print("Dataset shape:", df.shape)
print("Personas:", df["persona_id"].nunique())
print("Interviews:", df["interview_id"].nunique())
print("Classes:", df["subject_clean"].nunique())

# 1. Check empty values and remaining starter labels.
print("\n========== DATA CHECKS ==========")
print("Empty answers:", df["answer_clean"].fillna("").str.strip().eq("").sum())
print("Missing labels:", df["subject_clean"].isna().sum())
print("Starter remaining:", df["subject_clean"].fillna("").str.casefold().eq("starter").sum())

# 2. Count the samples in each class.
class_counts = df["subject_clean"].value_counts().rename_axis("subject").reset_index(name="count")
class_counts["percentage"] = (class_counts["count"] / len(df) * 100).round(2)
class_counts.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False, encoding="utf-8-sig")
print("\n========== CLASS DISTRIBUTION ==========")
print(class_counts.to_string(index=False))

plt.figure(figsize=(13, 6))
plt.bar(class_counts["subject"], class_counts["count"])
plt.title("Number of Responses per Subject")
plt.ylabel("Number of responses")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=160)
plt.close()

# 3. Analyze answer length.
df["word_count"] = df["answer_clean"].str.split().str.len()
df["char_count"] = df["answer_clean"].str.len()

print("\n========== WORD COUNT ==========")
print(df["word_count"].describe())
print("\n========== CHARACTER COUNT ==========")
print(df["char_count"].describe())

length_by_class = df.groupby("subject_clean")["word_count"].agg(
    ["count", "mean", "median", "std", "min", "max"]
).reset_index()
length_by_class.to_csv(OUTPUT_DIR / "text_length_by_class.csv", index=False, encoding="utf-8-sig")

plt.figure(figsize=(9, 5))
plt.hist(df["word_count"], bins=25, edgecolor="black")
plt.axvline(df["word_count"].mean(), linestyle="--", label="Mean")
plt.axvline(df["word_count"].median(), linestyle=":", label="Median")
plt.title("Distribution of Answer Word Counts")
plt.xlabel("Number of words")
plt.ylabel("Number of responses")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_word_count_distribution.png", dpi=160)
plt.close()

plt.figure(figsize=(13, 6))
plt.bar(length_by_class["subject_clean"], length_by_class["median"])
plt.title("Median Answer Length by Subject")
plt.ylabel("Median number of words")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_median_word_count_by_class.png", dpi=160)
plt.close()

# 4. Check how many answers each persona has in each class.
persona_class = pd.crosstab(df["persona_id"], df["subject_clean"])
persona_class.to_csv(OUTPUT_DIR / "persona_subject_matrix.csv", encoding="utf-8-sig")

persona_summary = df.groupby("persona_id").agg(
    response_count=("answer_clean", "size"),
    interview_count=("interview_id", "nunique"),
    subject_count=("subject_clean", "nunique"),
).reset_index()
persona_summary.to_csv(OUTPUT_DIR / "persona_summary.csv", index=False, encoding="utf-8-sig")

print("\n========== PERSONA SUMMARY ==========")
print("Personas:", len(persona_summary))
print("Responses per persona (min / median / max):",
      persona_summary["response_count"].min(),
      persona_summary["response_count"].median(),
      persona_summary["response_count"].max())
print("Personas with all classes:", (persona_class.gt(0).all(axis=1)).sum())

plt.figure(figsize=(12, 8))
plt.imshow(persona_class.values, aspect="auto")
plt.title("Responses per Persona and Subject")
plt.xlabel("Subject")
plt.ylabel("Persona")
plt.xticks(range(len(persona_class.columns)), persona_class.columns, rotation=45, ha="right")
plt.colorbar(label="Number of responses")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_persona_subject_heatmap.png", dpi=160)
plt.close()

# 5. Find repeated answers and identical answers with different labels.
text_groups = df.groupby("answer_clean").agg(
    row_count=("subject_clean", "size"),
    subject_count=("subject_clean", "nunique"),
    persona_count=("persona_id", "nunique"),
).reset_index()

repeated_texts = text_groups[text_groups["row_count"] > 1]
conflicting_texts = text_groups[text_groups["subject_count"] > 1]
repeated_texts.to_csv(OUTPUT_DIR / "repeated_texts_review.csv", index=False, encoding="utf-8-sig")
conflicting_texts.to_csv(OUTPUT_DIR / "conflicting_label_texts_review.csv", index=False, encoding="utf-8-sig")

print("\n========== REPEATED TEXTS ==========")
print("Repeated text groups:", len(repeated_texts))
print("Same text with different labels:", len(conflicting_texts))

# 6. Count the 50 most frequent Persian words (without stopword removal).
word_counter = Counter()
for answer in df["answer_clean"].fillna(""):
    words = TOKEN_PATTERN.findall(answer)
    words = [word for word in words if len(word.replace("\u200c", "")) > 1]
    word_counter.update(words)

top_words = pd.DataFrame(word_counter.most_common(50), columns=["word", "frequency"])
top_words.to_csv(OUTPUT_DIR / "top_50_words.csv", index=False, encoding="utf-8-sig")
print("\n========== TOP 20 WORDS ==========")
print(top_words.head(20).to_string(index=False))

# 7. Count main questions and follow-up questions.
if "question_type" in df.columns:
    question_counts = df["question_type"].value_counts(dropna=False).rename_axis("question_type").reset_index(name="count")
    question_counts.to_csv(OUTPUT_DIR / "question_type_distribution.csv", index=False, encoding="utf-8-sig")

# 8. Save a short report.
summary = {
    "rows": int(len(df)),
    "classes": int(df["subject_clean"].nunique()),
    "personas": int(df["persona_id"].nunique()),
    "interviews": int(df["interview_id"].nunique()),
    "class_count_min": int(class_counts["count"].min()),
    "class_count_max": int(class_counts["count"].max()),
    "word_count_mean": float(df["word_count"].mean()),
    "word_count_median": float(df["word_count"].median()),
    "repeated_text_groups": int(len(repeated_texts)),
    "conflicting_text_groups": int(len(conflicting_texts)),
    "personas_with_all_classes": int(persona_class.gt(0).all(axis=1).sum()),
}

with open(OUTPUT_DIR / "eda_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

print("\n========== EDA SUMMARY ==========")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nEDA files saved to:", OUTPUT_DIR)
