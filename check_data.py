from datasets import load_dataset

ds = load_dataset("LehighMkt/sephora_reviews")
print(ds)  # shows the splits and column names

df = ds["train"].to_pandas()
text_cols = df.select_dtypes(include="object").columns
mask = df[text_cols].apply(
    lambda col: col.str.contains("foundation", case=False, na=False)
).any(axis=1)

print("Total rows:", len(df))
print("Rows mentioning foundation:", mask.sum())
print(df[mask].head(10))
