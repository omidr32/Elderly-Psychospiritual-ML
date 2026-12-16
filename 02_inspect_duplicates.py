import pandas as pd
from pathlib import Path

# Read original dataset
path = Path("data/raw/interviews.csv")
df = pd.read_csv(path)

# Normalize interaction IDs
interaction_ids = (
    df["interaction_id"]
    .astype("string")
    .str.strip()
)

# Find duplicate non-empty interaction IDs
valid_ids = interaction_ids.notna() & interaction_ids.ne("")

duplicate_mask = (
    valid_ids
    & interaction_ids.duplicated(keep=False)
)

duplicates = df.loc[duplicate_mask].copy()

print("========== DUPLICATE INTERACTIONS ==========")

print(
    duplicates[
        [
            "interview_id",
            "interaction_id",
            "persona_id",
            "question_id",
            "question_type",
            "subject",
            "turn_number",
            "question",
            "answer",
        ]
    ].to_string(index=False)
)

# Inspect Starter distribution
starter = df[
    df["subject"]
    .astype("string")
    .str.strip()
    .str.casefold()
    .eq("starter")
]

print("\n========== STARTER DISTRIBUTION ==========")

print(
    starter.groupby(
        ["question_id", "question_type"],
        dropna=False
    ).size()
)

# Count Starter rows per interview
print("\n========== STARTER PER INTERVIEW ==========")

print(
    starter.groupby("interview_id")
    .size()
    .value_counts()
    .sort_index()
)
