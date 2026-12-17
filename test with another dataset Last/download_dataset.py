from datasets import load_from_disk, concatenate_datasets , load_dataset

# 1. Download dataset
ds = load_dataset("Dricz/515k-Hotel-Reviews-In-Europe")

ds.save_to_disk("./my_dataset")

dataset = load_from_disk("./my_dataset")

# 2. Display available splits
print("Available splits:", list(dataset.keys()))

# 3. Combine all splits into one dataset
full_dataset = concatenate_datasets([
    dataset[split] for split in dataset.keys()
])

# 4. Convert to Pandas DataFrame
df = full_dataset.to_pandas()

# 5. Save as CSV
df.to_csv(
    "hotel_reviews.csv",
    index=False,
    encoding="utf-8-sig"
)