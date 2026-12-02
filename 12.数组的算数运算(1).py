import numpy as np

array1 = np.arange(1,5,1).reshape(2,2)
array2 = 2*array1
print(array1)
print(array2)

#数组的加法【对应位置的元素求和】
print(array1 + array2)#前提 矩阵shape必须一致

#数组的减法[对应位置元素相减]
print(array1 - array2)

#数组的乘法【对应位置相乘】
print(array1 * array2)

#数组的除法[对应位置相除]
print(array1 / array2)

#数组的取余(%)
print(array2 % array1)

#数组的取整
print(array1 // array2)








































































