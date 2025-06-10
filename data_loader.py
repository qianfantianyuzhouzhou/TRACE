import os
import json
import datasets
from datasets import load_dataset, Dataset, concatenate_datasets

MATH500_DATASET_DIR = "/home/lijiakun25/models/datasets/MATH/test.jsonl"

def load_data(data_name,data_path):
    if os.path.exists(data_path) and data_path.endswith(".jsonl"):
        examples = datasets.load_dataset("json", data_files={"test": data_path})["test"]
    else:
        if data_name == "math":
            examples = examples = datasets.load_dataset("json", data_files={"test": MATH500_DATASET_DIR})["test"]
        else:
            raise NotImplementedError(data_name)
    return examples
