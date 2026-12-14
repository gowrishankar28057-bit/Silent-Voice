import pandas as pd

path = "adaption/pose_features_to_posture.csv"

df = pd.read_csv(path)

print("\n--- DATASET INFORMATION ---")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Column names:", df.columns.tolist())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- LABEL DISTRIBUTION ---")
for col in ["label", "posture", "completion", "target"]:
    if col in df.columns:
        print(f"\nColumn: {col}")
        print(df[col].value_counts().head(10))

print("\n--- SAMPLE DATA ---")
print(df.head(3))

# Export a representative random sample
sample = df.sample(
    n=min(300, len(df)),
    random_state=42
)

sample.to_csv("adaption_sample.csv", index=False)

print("\nSample exported successfully!")
