pred_str = "*** We can get the question's Final Answer: \boxed{2}, \boxed{3}, \boxed{4}."

parts = []
i = 0
key = "boxed"
L = len(key)

while True:
    k = pred_str.find(key, i)
    if k == -1:
        break

    ans = pred_str[k + L:]
    if not ans:
        i = k + L
        continue

    if ans[0] == "{":
        # 原有的栈逻辑，扩展为多次提取
        stack = 1
        a_chars = []
        j = 1  # 从 '{' 后第一个字符开始
        while j < len(ans) and stack > 0:
            c = ans[j]
            if c == "{":
                stack += 1
                a_chars.append(c)
            elif c == "}":
                stack -= 1
                if stack == 0:
                    j += 1  # 吃掉闭合花括号
                    break
                a_chars.append(c)
            else:
                a_chars.append(c)
            j += 1
        a = "".join(a_chars).strip()
        if a:
            parts.append(a)
        # 移动主指针，继续找下一个 boxed
        i = k + L + j
    else:
        # 沿用你原来的无花括号分支：截到下一个 $
        end = ans.find("$")
        if end == -1:
            end = len(ans)
        a = ans[:end].strip()
        if a:
            parts.append(a)
        i = k + L + end
pred = ",".join(parts)
print(pred)
print("aaa")