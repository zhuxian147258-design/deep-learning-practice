import numpy as np

array1 = np.arange(24).reshape(4,6)#array数据 .reshape()
print(array1)

#选取某个元素
a = array1[1,4]#第2行第5列

#选取某行元素
b = array1[3,:] #逗号是用分隔 行和列。

#选取某些行
c = array1[0:2,:]
d = array1[[0,2],:]#如果不是获取连续的行，[]

#选取某列
e = array1[:,3]

#选取某些列
f = array1[:,0:3]
g = array1[:,[0,3]]
print(a)
print(b)
print(c)
print(d)
print(e)
print(f)
print(g)

#修改元素
#修改某个元素
array1[1,4] = 100
print(array1)

#修改某行元素
array1[3,:] = 100
print(array1)
array1[[0,2],:] = 50
print(array1)












































