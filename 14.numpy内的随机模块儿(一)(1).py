import random

import numpy as np
import matplotlib.pyplot as plt
"""
randint(start,end):
产生一个随机整数
(0,10) ->左闭右开的区间
"""

#随机种子random
np.random.seed(1000)#random  矩阵类型随机，1、只能来管理numpy中的随机值2、随机种子只能对下面的随机函数产生1次种子效果

r1 = np.random.randint(0,10)#
print(r1)

#
a = []
for i in range(100):
    a0 = np.random.randint(0,10)
    a.append(a0)
print(a)
plt.hist(a,color='r')#绘制直方图，
plt.show()







































