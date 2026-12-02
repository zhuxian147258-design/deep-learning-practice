import pandas as pd
import numpy as np

fill_methods = ["中位数", "众数", "平均值", "线性回归", "随机森林", "缺失值删除"]

for method in fill_methods:
    train_file = f"训练数据_{method}填充.csv"
    test_file = f"测试数据_{method}填充.csv"
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    print(f"\n===== {method} =====")
    print("训练集形状:", train.shape)
    print("测试集形状:", test.shape)
    print("训练集缺失值总数:", train.isnull().sum().sum())
    print("测试集缺失值总数:", test.isnull().sum().sum())
    # 检查非数值列
    non_numeric_train = train.drop("矿物类型", axis=1).select_dtypes(exclude=['float64', 'int64']).columns.tolist()
    non_numeric_test = test.drop("矿物类型", axis=1).select_dtypes(exclude=['float64', 'int64']).columns.tolist()
    if non_numeric_train:
        print("训练集非数值列:", non_numeric_train)
    if non_numeric_test:
        print("测试集非数值列:", non_numeric_test)
    print("训练集类别分布:", train["矿物类型"].value_counts().to_dict())
    print("测试集类别分布:", test["矿物类型"].value_counts().to_dict())