import numpy as np

array1 = np.random.normal(size = (3,3))
print(array1)

#一些函数
#求方差
print(array1.var())

#求标准差
a = array1.std()

#求均值
b = array1.mean()

#求和
c = array1.sum()

#求中位数
#array1.median()
d = np.median(array1)

#求和运算
#对矩阵的行求和
e = array1.sum(axis=1)
#对矩阵的列进行求和
f = array1.sum(axis=0)


















































