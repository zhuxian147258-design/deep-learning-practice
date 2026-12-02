import numpy as np

list1 = [1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8]#
v = np.array(list1)
print(v)

#一维变二维[-1表示自己计算]【返回一个改变后的矩阵】
# a.reshape(newshape, order='C')
# a：要重新形状的数组。
# newshape：一个整数或者元组，用于定义新的形状。
# order：可选参数，指定元素在数组中的读取顺序。'C'意味着按行，'F'意味着按列，'A'意味着原顺序，'K'意味着元素在内存中的出现顺序。
r1 = v.reshape(4,4)
120
r1 = v.reshape(4,-1)#-1表示任意。
print(r1)
r1.ndim


#一维变三维
r2 = v.reshape(1,-1,2)
print(r2)


#二维变三维
r3 = r1.reshape(2,2,4)
print(r3)

#resize()【不返回计算结果】【直接修改原始矩阵】
# r4 = v.resize(2,4)
#print(r4)
r4 = v.resize(4,4)#直接会修改原始数据到相应的维度
print(v)






















































