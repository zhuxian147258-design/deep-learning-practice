#array(数组) ->模拟了矩阵
#对大量的数据进行分析，python存储大量的数据是如何存储？？？  列表  字典  行？？
# 数据进行计算   列表  字典？？   numpy ：可以将数据存储为矩阵的格式。

import numpy as np#导入numpy  as np
#一维数组
list1 = [1,2,3,4,5] #python自带的列表数据类型
print(list1)
v = np.array(list1)#将参数转换位矩阵   int('32')  str(13)
print(v)

#二维数组[多个一维数组构成]
m = np.array([list1,list1,list1])
print(m)


#三维数组[多个二维数组构成]
z = np.array([[list1,list1,list1],[list1,list1,list1],[list1,list1,list1]])
print(z)

z = np.array([m,m,m])
#更高维的

y = np.array([z,z,z])

"""
数组的基本属性
"""
#一维数组
a = v.shape #查询数组的形状
b = v.ndim  #查询数组的维度
c = v.size  #查询数组中数据个数
print(type(v))
print(a)
print(b)
print(c)
d = v.dtype #查询数组中的元素类型，int8, int16, int32, int64: 表示不同长度的有符号整数。
# uint8, uint16, uint32, uint64: 表示不同长度的无符号整数。
# float16, float32, float64 (float 是 float64 的简写): 表示不同精度的浮点数。
# complex64, complex128 (complex 是 complex128 的简写): 表示复数，其中64和128表示复数的实部和虚部的位数。
# bool: 布尔类型，可以存储True或False。
# str_: 表示定长字符串，可以通过添加数字来指定字符串的长度，如 'S10' 表示长度为10的字符串。
# object: 表示Python对象类型，可以用来存储任意Python对象。
#二维数组
"""
a = m.shape#是描绘m矩阵的形状
b = m.ndim#表示数据的维度  2
c = m.size
print(type(m))
d = m.dtype
#三维数组
z.shape
z.ndim
z.size
type(z)
z.dtype
"""







