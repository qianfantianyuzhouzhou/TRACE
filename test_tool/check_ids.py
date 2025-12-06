import json

path = "/home/lijiakun25/math-inference/llm_output/olympiadbench_maths_en/Qwen3-8b/split_steps.jsonl"

# 1. 收集文件中已有的 tree_id
existing_ids = set()

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        if "tree_id" in obj[0]:
            existing_ids.add(int(obj[0]["tree_id"]))

# 2. 目标 ID 范围
target_ids = set(range(0, 675))  # 0 到 674

# 3. 查找缺失的 ID
missing_ids = sorted(target_ids - existing_ids)

print("Missing tree_id count:", len(missing_ids))
print("Missing tree_ids:")
print(missing_ids)
