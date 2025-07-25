import os
import json
import datasets
from datasets import load_dataset, Dataset, concatenate_datasets

MATH500_DATASET_DIR = "/home/lijiakun25/models/datasets/math500/test.jsonl"
AIME24_DATASET_DIR = "/home/lijiakun25/models/datasets/AIME24/aime_2024_problems.parquet"
AIME25_DATASET_DIR = "/home/lijiakun25/models/datasets/AIME25/aime2025.jsonl"

def load_data(data_name,data_path):
    if os.path.exists(data_path) and data_path.endswith(".jsonl"):
        examples = datasets.load_dataset("json", data_files={"test": data_path})["test"]
    elif os.path.exists(data_path) and data_path.endswith(".parquet"):
        examples = datasets.load_dataset("parquet", data_files={"test": data_path})["test"]
    else:
        print(f"data path {data_path} not exists, please check again and we'll load data from default path")
        if data_name == "math":
            examples = datasets.load_dataset("json", data_files={"test": MATH500_DATASET_DIR})["test"]
        elif data_name == "aime24":
            examples = datasets.load_dataset("parquet", data_files={"test": AIME24_DATASET_DIR})["test"]
        elif data_name == "aime25":
            examples = datasets.load_dataset("json", data_files={"test": AIME25_DATASET_DIR})["test"]
        else:
            raise NotImplementedError(data_name)
    return examples
