import multiprocessing

def funcs(param):
    return param * param

if __name__ == "__main__":
    testlist = [1,2,3,4,5,6,7]
    with multiprocessing.Pool(processes=2) as np:
        result1 = np.map_async(funcs,testlist)
        result2 = np.map(funcs,testlist)
    print(result1)
    print(result2)


    # with Pool(processes=4) as pool:  # 可并行的进程数
    #     # 获取所有任务结果
    #     with tqdm(total=len(samples), desc="Evaluate") as progress_bar:
    #         for sample in samples:
    #             try:
    #                 result = pool.apply_async(math_equal_process, args=(param,)).get(timeout=timeout_length)
    #                 scores.append(result)
    #             except multiprocessing.TimeoutError:
    #                 print("Timeout occurred")
    #                 scores.append(False)
    #                 timeout_cnt += 1
    #             except Exception as e:
    #                 print("Error:", e)
    #                 scores.append(False)
    #             progress_bar.update(1)