import numpy as np

array1 = np.arange(48).reshape(2,4,6)
print(array1)

#选取某个元素
#首先确定选取哪一个二维数组
a = array1[1,0,0]

#选取某行元素
b = array1[0,1,:]

#选取某些行元素
c = array1[0,1:3,:]
d = array1[0,[1,3],:]

#选取某列
e = array1[1,:,1]

#选取某些列
f = array1[1,:,1:4]
g = array1[1,:,[1,4]]

#修改
array1[1,0,0]=100
print(array1)


v = np.array([array1,array1,array1,array1])
a= v[2,1,2: ,1:3]
print(a)











































