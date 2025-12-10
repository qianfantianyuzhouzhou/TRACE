import json

file1 = "/home/lijiakun25/deer/DEER/outputs/gemini-2.5-flash-nothinking/olympiadbench/greedy_p0.95_ratio0.9_len32000_temperature0.0_run_time1_no_thinking0_rep0_points1_policyavg1_1_200.jsonl"
file2 = "/home/lijiakun25/deer/DEER/outputs/gemini-2.5-flash-nothinking/olympiadbench/greedy_p0.95_ratio0.9_len32000_temperature0.0_run_time1_no_thinking0_rep0_points1_policyavg1.jsonl"
output = "/home/lijiakun25/deer/DEER/outputs/gemini-2.5-flash-nothinking/olympiadbench/output.jsonl"

all_data = []

# 读取前 200 条
with open(file1, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            all_data.append(json.loads(line))

# 读取后 475 条
with open(file2, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            all_data.append(json.loads(line))

print(f"Total merged items: {len(all_data)}")  # 应该是 200 + 475 = 675

# 写入新文件
with open(output, "w", encoding="utf-8") as f:
    for item in all_data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Merged file saved to:", output)
