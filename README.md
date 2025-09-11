test 主要测试不同prompt对划分think的影响

test2 主要测试\n\n  + We can get the question's Final Answer: \\boxed对划分think的影响test

test3 主要在test2的基础上对confidence进行测试

test4 主要是测试通过few-shot让强模型对弱模型的完整输出进行划分

test5 主要是对test4保存的数据进行confidence和续写acc测试

test6 主要是原模型对自己输出的部分结果进行划分

test7 在测试流式输出 + We can get the question's Final Answer: \\boxed是否可以作为替代

test7_para_accuracy 主要是测试在test7的最高confidence上进行切分，续写和原来的准确率比较是否下降。
