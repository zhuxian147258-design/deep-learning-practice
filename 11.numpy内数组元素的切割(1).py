import numpy as np

array1 = np.arange(16).reshape(4,4)
print(array1)

#水平切割
a = np.hsplit(array1,2)#其中第2个参数  2表示将矩阵array1进行2等份切分

b = np.split(array1,2,axis=1)

#垂直切割
c = np.vsplit(array1,2)#
d = np.split(array1,2,axis=0)

#强制切割
#水平切割
e = np.array_split(array1,3,axis=1)

#垂直切割
f = np.array_split(array1,3,axis=0)


###########################################
array1 = np.arange(25).reshape(5,5)
print(array1)

g = np.array_split(array1,3,axis=1)

h = np.array_split(array1,3,axis=0)













































