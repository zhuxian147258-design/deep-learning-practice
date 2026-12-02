# numpy.loadtxt()：从文本文件中加载数据。这个函数假定文件中的每一行都有相同数量的值，并将这些值分隔开。
# 你可以使用 delimiter 参数指定分隔符，如逗号、制表符等。例如：
import numpy as np
data = np.loadtxt('datingTestSet2.txt', delimiter='\t')
print(data)


#将数组保存到txt文件中
import numpy as np
array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])# 创建一个 NumPy 数组
np.savetxt('array.txt', array)# 使用 savetxt() 将数组保存到文本文件中
