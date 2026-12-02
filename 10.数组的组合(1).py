import numpy as np

#生成基数组
array1 = np.arange(9).reshape(3,3)
array2 = 2*array1
print(array1)
print(array2)

#水平组合
a3 = np.hstack((array1,array2))
a4 = np.hstack((array2,array1))
a5 = np.hstack((array1,array2,array1))

a6 = np.concatenate((array1,array2),axis=1)#连接
#axis表示连接的方向
#垂直组合
a7 = np.vstack((array2,array1))

a8 = np.concatenate((array1,array2),axis=0)
print('a3', a3)
print('a4', a4)
print('a5', a5)
print('a6', a6)
print('a7', a7)
print('a8', a8)




































