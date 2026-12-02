import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

def mode_method(data):
    fill_values = data.apply(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
    return data.fillna(fill_values)

def mode_train_fill(train_data,train_label):
    data = pd.concat([train_data, train_label], axis=1)
    data = data.reset_index(drop=True)
    A = data[data['矿物类型'] == 0]
    B = data[data['矿物类型'] == 1]
    C = data[data['矿物类型'] == 2]
    D = data[data['矿物类型'] == 3]

    A = mode_method(A)
    B = mode_method(B)
    C = mode_method(C)
    D = mode_method(D)

    df_filled = pd.concat([A, B, C, D])
    df_filled = df_filled.reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


def mode_test_method(train_data, test_data):
    fill_values = train_data.apply(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
    return test_data.fillna(fill_values)


def mode_test_fill(train_data,train_label, test_data,test_label):
    train_data_all = pd.concat([train_data, train_label], axis=1)
    train_data_all = train_data_all.reset_index(drop=True)
    test_data_all = pd.concat([test_data, test_label], axis=1)
    test_data_all = test_data_all.reset_index(drop=True)

    A_train = train_data_all[train_data_all['矿物类型'] == 0]
    B_train = train_data_all[train_data_all['矿物类型'] == 1]
    C_train = train_data_all[train_data_all['矿物类型'] == 2]
    D_train = train_data_all[train_data_all['矿物类型'] == 3]

    A_test = test_data_all[test_data_all['矿物类型'] == 0]
    B_test = test_data_all[test_data_all['矿物类型'] == 1]
    C_test = test_data_all[test_data_all['矿物类型'] == 2]
    D_test = test_data_all[test_data_all['矿物类型'] == 3]

    A = mode_test_method(A_train,A_test)
    B = mode_test_method(B_train,B_test)
    C = mode_test_method(C_train,C_test)
    D = mode_test_method(D_train,D_test)

    df_filled = pd.concat([A, B, C, D])
    df_filled = df_filled.reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


def lr_fill_single_col(df, target_col):
    df = df.copy()
    other_cols = [c for c in df.columns if c != target_col]
    if df[target_col].notna().sum() == df.shape[0]:
        return df
    valid_cnt = df[target_col].notna().sum()
    if valid_cnt < 5:
        mv = df[target_col].mode()
        if len(mv) > 0:
            df[target_col] = df[target_col].fillna(mv.iloc[0])
        return df

    train_mask = df[target_col].notna()
    train_df = df.loc[train_mask].dropna(subset=other_cols)
    pred_mask = df[target_col].isna()
    pred_df = df.loc[pred_mask].dropna(subset=other_cols)

    if len(train_df) > 0 and len(pred_df) > 0:
        lr = LinearRegression()
        lr.fit(train_df[other_cols], df.loc[train_df.index, target_col])
        df.loc[pred_df.index, target_col] = lr.predict(pred_df[other_cols])

    mv = df[target_col].mode()
    if len(mv) > 0:
        df[target_col] = df[target_col].fillna(mv.iloc[0])
    return df


def lr_train_fill(train_data,train_label):
    data = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    res_list = []
    for cls in [0, 1, 2, 3]:
        group_df = data[data['矿物类型'] == cls].copy()
        for col in train_data.columns:
            group_df = lr_fill_single_col(group_df, col)
        res_list.append(group_df)
    df_filled = pd.concat(res_list).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']


def lr_test_fill(train_data, train_label, test_data, test_label):
    train_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    test_all = pd.concat([test_data, test_label], axis=1).reset_index(drop=True)
    res_list = []
    for cls in [0,1,2,3]:
        tr_group = train_all[train_all['矿物类型'] == cls].copy()
        te_group = test_all[test_all['矿物类型'] == cls].copy()
        for col in train_data.columns:
            other_cols = [c for c in train_data.columns if c != col]
            tr_valid = tr_group[tr_group[col].notna()].dropna(subset=other_cols)
            if len(tr_valid) >=5:
                lr = LinearRegression()
                lr.fit(tr_valid[other_cols], tr_valid[col])
                pred_mask = te_group[col].isna() & te_group[other_cols].notna().all(axis=1)
                if np.any(pred_mask):
                    pred_idx = te_group.loc[pred_mask].index
                    te_group.loc[pred_idx, col] = lr.predict(te_group.loc[pred_idx, other_cols])
            m_val = tr_group[col].mode()
            if len(m_val)>0:
                te_group[col] = te_group[col].fillna(m_val.iloc[0])
        res_list.append(te_group)
    df_filled = pd.concat(res_list).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']

"""------------------------------线性回归算法实现训练数据集、测试数据集的填充-------------------------------------------"""
def lr_train_fill(train_data, train_label):
    """徒用线性回归填充训练数据集中的缺失值，主要是基于这样一个思想:特征和目标变量之间存在一定的关系，因此可以利用这种关系对缺失的特征进行预测。
    以下是使用线性填充缺失值的一般步骤
    1、首先，确定哪些特征包含缺失值。
    2、对于包含缺失值的特征，将其作为目标变量，而其他特征(可以包括原始的目标变量)作为输入特征。注意，如果多个特征都有缺失值,
        通常建议按照缺失值的数量从小到大进行处理。因为缺失值较少的特征对预测的要求较低，准确性可能更高。
    3、在处理某个特征的缺失值时，将该特征中的已知值(即非缺失值)作为训练集，而缺失值作为需要预测的目标。此时，其他特征的相应值作为输入特征。
    4、使用线性回归模型进行训练，并对缺失值进行预测。
    5、将预测得到的值填充到原始数据中的相应位置。
    6、重复上述步骤，直到处理完所有包含缺失值的特征。
    需要注意的是，使用线性回归填充缺失值时，可能会受到横型选择和过拟合等因素的影响。因此，在实际应用中，建议对数据进行适当的预处理，
        如特征选择、异常值处理等，以提高填充的准确性和稳定性。同时，也可以使用交叉验证等方法来评估填充的效果。
    """
    train_data_all = pd.concat([train_data, train_label], axis=1)
    train_data_all = train_data_all.reset_index(drop=True)
    train_data_X = train_data_all.drop('矿物类型', axis=1)
    null_num = train_data_X.isna().sum()    #年个特称在字敬海的数
    null_num_sorted = null_num.sort_values(ascending=True)  # 将空数据的类别从小到大进行排序

    filling_feature = []
    for i in null_num_sorted.index:
        filling_feature.append(i)
        if null_num_sorted[i] != 0:

            X = train_data_X[filling_feature].drop(i ,axis=1)
            y = train_data_X[i]


            row_numbers_mg_null = train_data_X[train_data_X[i].isnull()].index.tolist()
            X_train = X.drop(row_numbers_mg_null)
            y_train = y.drop(row_numbers_mg_null)
            X_test = X.iloc[row_numbers_mg_null]
            regr = LinearRegression()
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)
            train_data_X.loc[row_numbers_mg_null, i] = y_pred
            print('完成训练数据集中的‘{}’列数据的填充'.format(i))
    return train_data_X,train_data_all.矿物类型

def rf_test_fill(train_data, train_label, test_data, test_label):

    train_data_all = pd.concat([train_data, train_label], axis=1)
    train_data_all = train_data_all.reset_index(drop=True)

    test_data_all = pd.concat([test_data, test_label], axis=1)
    test_data_all = test_data_all.reset_index(drop=True)

    train_data_X = train_data_all.drop('矿物类型', axis=1)
    test_data_X = test_data_all.drop('矿物类型', axis=1)
    test_label_series = test_data_all['矿物类型']

    null_num = train_data_X.isna().sum()
    null_num_sorted = null_num.sort_values(ascending=True)

    filling_feature = []
    for i in null_num_sorted.index:
        filling_feature.append(i)
        if null_num_sorted[i] != 0:
            X_train = train_data_X[filling_feature].drop(i ,axis=1)
            y_train = train_data_X[i]
            X_test = test_data_X[filling_feature].drop(i ,axis=1)
            row_numbers_mg_null = test_data_X[test_data_X[i].isnull()].index.tolist()
            X_test = X_test.iloc[row_numbers_mg_null]

            regr = RandomForestRegressor(n_estimators=100, random_state=42)
            regr.fit(X_train, y_train)
            y_pred = regr.predict(X_test)
            test_data_X.loc[row_numbers_mg_null, i] = y_pred
            print('完成测试数据集中的‘{}’列数据的填充'.format(i))
    return test_data_X, test_label_series


# ===================== 调用代码，放在文件最末尾 =====================
if __name__ == "__main__":
    # 1. 读取你的训练集CSV（换成你自己的文件名/路径）
    df = pd.read_csv("CCA删除缺失_训练集.csv")

    # 2. 拆分特征和标签
    train_label = df[["矿物类型"]]          # 标签列
    train_data = df.drop(columns=["矿物类型"])  # 特征列

    # 3. 调用线性回归填充函数
    filled_X, filled_y = lr_train_fill(train_data, train_label)

    # 4. 合并并保存填充后的结果
    result = pd.concat([filled_X, filled_y], axis=1)
    result.to_csv("线性回归填充结果.csv", index=False, encoding="utf-8-sig")
    print("填充完成，已保存为 线性回归填充结果.csv")

    # 1.读取训练集
    df_train = pd.read_csv("CCA删除缺失_训练集.csv")
    train_label = df_train[["矿物类型"]]
    train_data = df_train.drop(columns=["矿物类型"])

    # 2.读取测试集【你原来缺失这一段！！】
    df_test = pd.read_csv("CCA删除缺失_测试集.csv")
    test_label = df_test[["矿物类型"]]
    test_data = df_test.drop(columns=["矿物类型"])

    # 训练集线性回归填充
    filled_X, filled_y = lr_train_fill(train_data, train_label)
    result_train = pd.concat([filled_X, filled_y], axis=1)
    result_train.to_csv("线性回归填充结果_训练集.csv", index=False, encoding="utf-8-sig")
    print("训练集线性回归填充完成")

    # 调用随机森林填充测试集
    filled_test_X, filled_test_y = rf_test_fill(train_data, train_label, test_data, test_label)
    result_test = pd.concat([filled_test_X, filled_test_y], axis=1)
    result_test.to_csv("随机森林填充_测试集.csv", index=False, encoding="utf-8-sig")
    print("测试集随机森林填充完成")
