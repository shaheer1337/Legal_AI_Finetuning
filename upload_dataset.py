"""
Dataset Upload and Management Script

This script handles uploading and updating datasets to the HuggingFace Hub.
It converts local chat format data into HuggingFace Dataset format and
uploads it to a public repository for use in training and evaluation.

Key Features:
- Converts JSON chat format to HuggingFace Dataset format
- Maintains 80/20 train/test split
- Adds metadata columns (source, jurisdiction)
- Environment-based HuggingFace authentication
- Updates existing datasets on the Hub

Input Requirements:
- ord-qa.txt: Local JSON file with chat format data
- HF_TOKEN environment variable set
- HuggingFace account with write permissions

Output:
- Updates the 'shpatti/ord-qa' dataset on HuggingFace Hub
- Creates train and test splits with metadata

Usage:
    1. Set HF_TOKEN environment variable
    2. Ensure ord-qa.txt exists in the current directory
    3. Run: python upload_dataset.py
"""

import json
import os
from datasets import load_dataset, Dataset, DatasetDict
from huggingface_hub import login

print("Starting dataset update process...")

# Login to Hugging Face
token = os.environ.get("HF_TOKEN")
if token:
    login(token=token)
    print("Successfully logged in to Hugging Face")
else:
    print("HF_TOKEN environment variable not set. Please set it before running this script.")
    exit(1)

# Load the data from your new chat format file
print("Loading new chat format data from ord-qa.txt...")
with open("ord-qa.txt", "r") as f:
    data = json.load(f)

# Extract the chat format messages
chat_data = data["dataset"]
metadata = data["metadata"]

# Convert to a format suitable for Dataset class
train_items = []
test_items = []

# Since we're maintaining the original 80/20 split, let's calculate the split point
split_point = int(len(chat_data) * 0.8)
for i, item in enumerate(chat_data):
    if i < split_point:
        train_items.append({"messages": item["messages"]})
    else:
        test_items.append({"messages": item["messages"]})

# Create the datasets
train_dataset = Dataset.from_list(train_items)
test_dataset = Dataset.from_list(test_items)

print(f"Created {len(train_dataset)} training examples and {len(test_dataset)} test examples")

# Create the dataset dictionary
dataset_dict = DatasetDict({
    "train": train_dataset,
    "test": test_dataset
})

# Add metadata columns
for split in dataset_dict:
    dataset_dict[split] = dataset_dict[split].add_column(
        "source", [metadata["source"]] * len(dataset_dict[split])
    )
    dataset_dict[split] = dataset_dict[split].add_column(
        "jurisdiction", [metadata["jurisdiction"]] * len(dataset_dict[split])
    )

# Push to Hugging Face Hub, updating the existing dataset
dataset_dict.push_to_hub("shpatti/ord-qa")
print("Dataset updated successfully on 'shpatti/ord-qa'")
print("You can now use it with: dataset = load_dataset('shpatti/ord-qa')")