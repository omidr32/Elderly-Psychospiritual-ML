from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "processed" / "interviews_cleaned.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "splits"

GROUP_COLUMN = "persona_id"
TARGET_COLUMN = "subject_clean"


# 1. Read the cleaned dataset.
if not DATA_PATH.exists():
    raise FileNotFoundError("Run 01_preprocess_aging_interviews.py first.")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

# 2. Check that the required columns and values exist.
required_columns = [GROUP_COLUMN, TARGET_COLUMN, "answer_clean"]
for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column not found: {column}")
    df[column] = df[column].astype("string").str.strip()

empty_values = df[required_columns].isna().any(axis=1)
for column in required_columns:
    empty_values = empty_values | df[column].eq("").fillna(False)

if empty_values.any():
    raise ValueError("Missing or empty persona, label, or answer found. Run preprocessing first.")

if df[TARGET_COLUMN].str.casefold().eq("starter").any():
    raise ValueError("Starter label still exists. Run preprocessing again.")

print("========== DATASET ==========")
print("Rows:", len(df))
print("Personas:", df[GROUP_COLUMN].nunique())
print("Classes:", df[TARGET_COLUMN].nunique())

# 3. Check how many samples each persona has in each class.
class_names = sorted(df[TARGET_COLUMN].unique())
persona_class_counts = pd.crosstab(df[GROUP_COLUMN], df[TARGET_COLUMN])
persona_class_counts = persona_class_counts.reindex(columns=class_names, fill_value=0)

print("\nSamples per persona in each class:")
print("Minimum:", int(persona_class_counts.min().min()))
print("Maximum:", int(persona_class_counts.max().max()))

# 4. First split: 70% of personas for training, 30% for holdout.
first_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
train_index, holdout_index = next(
    first_split.split(df, groups=df[GROUP_COLUMN])
)

train_df = df.iloc[train_index].copy()
holdout_df = df.iloc[holdout_index].copy()

# 5. Second split: divide the remaining personas equally into validation and test.
second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=43)
validation_index, test_index = next(
    second_split.split(holdout_df, groups=holdout_df[GROUP_COLUMN])
)

validation_df = holdout_df.iloc[validation_index].copy()
test_df = holdout_df.iloc[test_index].copy()

# 6. Check that a persona is not shared between the three sets.
train_personas = set(train_df[GROUP_COLUMN])
validation_personas = set(validation_df[GROUP_COLUMN])
test_personas = set(test_df[GROUP_COLUMN])

if train_personas & validation_personas or train_personas & test_personas or validation_personas & test_personas:
    raise ValueError("Persona leakage detected!")

# Check that all rows were assigned exactly once.
if len(train_df) + len(validation_df) + len(test_df) != len(df):
    raise ValueError("Some rows are missing or duplicated in the split.")

# 7. Save the three datasets.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
validation_df.to_csv(OUTPUT_DIR / "validation.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False, encoding="utf-8-sig")

# Save which set each persona belongs to.
assignments = []
for name, personas in [
    ("train", train_personas),
    ("validation", validation_personas),
    ("test", test_personas),
]:
    for persona in sorted(personas):
        assignments.append({"persona_id": persona, "split": name})

pd.DataFrame(assignments).to_csv(
    OUTPUT_DIR / "persona_split_assignment.csv",
    index=False,
    encoding="utf-8-sig",
)

# 8. Print class counts and save a summary.
summary = {"total_rows": int(len(df)), "splits": {}}

print("\n========== SPLIT SUMMARY ==========")
for name, part in [
    ("train", train_df),
    ("validation", validation_df),
    ("test", test_df),
]:
    counts = part[TARGET_COLUMN].value_counts().reindex(class_names, fill_value=0)
    print(f"\n{name.upper()}")
    print("Rows:", len(part))
    print("Personas:", part[GROUP_COLUMN].nunique())
    print("Class counts:")
    print(counts.to_string())

    summary["splits"][name] = {
        "rows": int(len(part)),
        "personas": int(part[GROUP_COLUMN].nunique()),
        "class_counts": {label: int(count) for label, count in counts.items()},
    }

summary["persona_overlap"] = {
    "train_validation": len(train_personas & validation_personas),
    "train_test": len(train_personas & test_personas),
    "validation_test": len(validation_personas & test_personas),
}
summary["all_rows_assigned"] = len(train_df) + len(validation_df) + len(test_df) == len(df)

with open(OUTPUT_DIR / "split_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, ensure_ascii=False, indent=2)

if summary["persona_overlap"]["train_validation"] > 0:
    raise ValueError("Personas overlap between train and validation!")

if summary["persona_overlap"]["train_test"] > 0:
    raise ValueError("Personas overlap between train and test!")

if summary["persona_overlap"]["validation_test"] > 0:
    raise ValueError("Personas overlap between validation and test!")

if not summary["all_rows_assigned"]:
    raise ValueError("Some rows were not assigned correctly!")

print("\nPersona leakage check: PASSED")
print("All rows assigned: PASSED")
print("Files saved to:", OUTPUT_DIR)
print("Next: fit TF-IDF on training data only.")
