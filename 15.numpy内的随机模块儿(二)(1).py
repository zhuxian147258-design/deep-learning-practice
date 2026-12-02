import numpy as np

"""
rand() ->(0,1)之间的随机浮点数
"""
#np.random.seed(100)
r1 = np.random.rand()
print(r1)

"""
normal() ->生成一些符合正态分布的数据
N~(0,1)
numpy.random.normal(loc=0.0, scale=1.0, size=None)  
参数说明：
loc：正态分布的均值（期望值），决定了分布的中心位置，默认值为 0.0
scale：正态分布的标准差，决定了分布的离散程度，默认值为 1.0
size：输出数组的形状，可以是整数（表示一维数组长度）或元组（表示多维数组形状），默认值为 None（返回单个值）
"""
r2 = np.random.normal()
print(r2)


#################################
#生成随机数矩阵

r3 = np.random.randint(0,10,size=(5,5))
print(r3)

r4 = np.random.rand(5,5)
print(r4)

r5 = np.random.normal(5,10,size=(5,5))
print(r5)




