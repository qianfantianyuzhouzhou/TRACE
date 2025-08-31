import json

# 假设这是您的 states 列表（包含一些可能带有特殊字符的内容）
states = [
    "第一步：准备材料，包括面粉、糖和鸡蛋。",
    "第二步：混合搅拌，注意要\"均匀\"搅拌。",  # 这里包含双引号
    "第三步：在180°C下烘烤30分钟。",  # 这里包含特殊符号
    "第四步：完成后，撒上糖粉装饰。"
]

# 您的原始代码
step_dict = []
for i, s in enumerate(states):
    if not s:
        raise ValueError(f"states[{i}] is empty.")
    else:
        step_dict.append({"step": i+1, "content": s})

expand_node_states = ""
expand_node_split_step = ""
for state in states:
    expand_node_states += state
for step in step_dict:
    # 使用json.dumps确保特殊字符被正确处理
    expand_node_split_step += json.dumps(step, ensure_ascii=False) + '\n'

# 打印结果
print("=== expand_node_states ===")
print(expand_node_states)
print("\n" + "="*50 + "\n")

print("=== expand_node_split_step ===")
print(expand_node_split_step)
print("="*50)

# 也可以查看每个单独的JSON对象
print("\n=== 解析每个JSON对象 ===")
for line in expand_node_split_step.strip().split('\n'):
    parsed = json.loads(line)
    print(f"步骤 {parsed['step']}: {parsed['content']}")