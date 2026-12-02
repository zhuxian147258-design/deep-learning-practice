import numpy as np

array1 = np.arange(1,9,1)
print(array1)

#选取某个元素
a = array1[1]

#选取某些元素
b = array1[[1,3,5]]

#切片(左闭右开)
c = array1[0:6]
print(a,b,c)
#修改某个元素
print(array1)
array1[0] = 10

#批量修改某些元素
array1[[1,3,5]] =20
print(array1)

array1[0:6] = 100
print(array1)







































