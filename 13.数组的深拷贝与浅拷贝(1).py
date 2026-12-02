import numpy as np

array1 = np.array([1,2,3])
#赋值
array2 = array1

#更改array2的元素的值
array2[0] = 100
print(array2)
print("#####################")
print(array1)

#浅拷贝
array3 = array1.copy()
array3[0] = 10
print(array3)
print("##################")
print(array1)
















































