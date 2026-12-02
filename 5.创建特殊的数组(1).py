import numpy as np
#创建全为0的数组
a = np.zeros(5)
b = np.zeros((2,2))#(2,2)np.zeros((2,2))#zeros只能接受1个参数，
c = np.zeros((3,2,2))
print(a,'\n',b,'\n',c)
#创建全为1的数组
d = np.ones(5)
e = np.ones((2,2))
f = np.ones((2,2,2))
print(d,'\n',e,'\n',f)
#创建全为2的数组   矩阵中全部填充指定的数据
g = np.full((2,2,2), 5)
"""
(2,2,2)  → 创建什么形状
5        → 每个位置填什么
"""
print(g)
#小补充
h = np.eye(5,7)
print(h)





































