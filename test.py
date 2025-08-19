# import multiprocessing

# def funcs(param):
#     return param * param

# if __name__ == "__main__":
#     testlist = [1,2,3,4,5,6,7]
#     with multiprocessing.Pool(processes=2) as np:
#         result1 = np.map_async(funcs,testlist)
#         result2 = np.map(funcs,testlist)
#     print(result1)
#     print(result2)

from sympy import isprime
import math

def is_composite_bigint(n: int) -> bool:
    return n > 1 and not isprime(n)

if __name__ == "__main__":
    a = 93348
    for i in range(a):
        if a % i == 0:
            print("True")
    print("False")
    
