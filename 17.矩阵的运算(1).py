import numpy as np

#生成两个基数组
a = np.arange(4).reshape(2,2)
b = a.copy()

#矩阵的运算
#加减乘除(求逆)
#加减 ->对应元素加减

#矩阵的乘法【点乘】
#a * b
a1 = a.dot(b)
a2 = np.dot(a,b)


#矩阵求逆
"""
inv():
并不是所有的矩阵都有逆;
即使你没有逆，给你一个逆【伪逆】
"""
a3 = np.linalg.inv(a)

a4 = a.dot([[-1.5,  0.5],
       [ 1. ,  0. ]])
print(a4)