from datasets import load_dataset, concatenate_datasets

ds = load_dataset("LehighMkt/sephora_reviews")
df = concatenate_datasets([ds["train"], ds["test"]]).to_pandas()

shade_words = r"\b(shade|shades|orange|pink|ashy|gray|grey|undertone|too light|too dark|oxidiz|match|matched|yellow)"
found = df["text"].str.contains("foundation", case=False, na=False)
shade = df["text"].str.contains(shade_words, case=False, na=False, regex=True)

print("All reviews:", len(df))
print("Mention foundation:", found.sum())
print("Mention shade words:", shade.sum())
print("Foundation AND shade words:", (found & shade).sum())
print("Products in foundation+shade reviews:", df[found & shade]["cq_id"].nunique())

print("\n--- 5 sample reviews ---")
for t in df[found & shade]["text"].sample(5, random_state=1):
    print("-", t[:300], "\n")
