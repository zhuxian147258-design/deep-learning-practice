import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# ==================【填充函数全部写在最前面】====================
'''----------------众数填充----------------'''
def mode_method(data):
    fill_values = data.apply(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else None)
    return data.fillna(fill_values)

def mode_train_fill(train_data, train_label):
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

def mode_test_fill(train_data, train_label, test_data, test_label):
    train_data_all = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    test_data_all = pd.concat([test_data, test_label], axis=1).reset_index(drop=True)
    A_train = train_data_all[train_data_all['矿物类型'] == 0]
    B_train = train_data_all[train_data_all['矿物类型'] == 1]
    C_train = train_data_all[train_data_all['矿物类型'] == 2]
    D_train = train_data_all[train_data_all['矿物类型'] == 3]
    A_test = test_data_all[test_data_all['矿物类型'] == 0]
    B_test = test_data_all[test_data_all['矿物类型'] == 1]
    C_test = test_data_all[test_data_all['矿物类型'] == 2]
    D_test = test_data_all[test_data_all['矿物类型'] == 3]
    A = mode_test_method(A_train, A_test)
    B = mode_test_method(B_train, B_test)
    C = mode_test_method(C_train, C_test)
    D = mode_test_method(D_train, D_test)
    df_filled = pd.concat([A, B, C, D]).reset_index(drop=True)
    return df_filled.drop('矿物类型', axis=1), df_filled['矿物类型']

'''----------------均值填充----------------'''
def mean_train_fill(train_data, train_label):
    data = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    parts = []
    for cls in [0,1,2,3]:
        g = data[data['矿物类型']==cls].copy()
        fill_v = g.mean(numeric_only=True)
        g = g.fillna(fill_v)
        parts.append(g)
    df_filled = pd.concat(parts).reset_index(drop=True)
    return df_filled.drop('矿物类型',axis=1), df_filled['矿物类型']

def mean_test_fill(train_data,train_label,test_data,test_label):
    tr_all = pd.concat([train_data,train_label],axis=1).reset_index(drop=True)
    te_all = pd.concat([test_data,test_label],axis=1).reset_index(drop=True)
    parts=[]
    for cls in [0,1,2,3]:
        tr_g = tr_all[tr_all['矿物类型']==cls]
        te_g = te_all[te_all['矿物类型']==cls].copy()
        fill_v = tr_g.mean(numeric_only=True)
        te_g = te_g.fillna(fill_v)
        parts.append(te_g)
    df_filled = pd.concat(parts).reset_index(drop=True)
    return df_filled.drop('矿物类型',axis=1), df_filled['矿物类型']

'''----------------中位数填充----------------'''
def median_train_fill(train_data, train_label):
    data = pd.concat([train_data, train_label], axis=1).reset_index(drop=True)
    parts = []
    for cls in [0,1,2,3]:
        g = data[data['矿物类型']==cls].copy()
        fill_v = g.median(numeric_only=True)
        g = g.fillna(fill_v)
        parts.append(g)
    df_filled = pd.concat(parts).reset_index(drop=True)
    return df_filled.drop('矿物类型',axis=1), df_filled['矿物类型']

def median_test_fill(train_data,train_label,test_data,test_label):
    tr_all = pd.concat([train_data,train_label],axis=1).reset_index(drop=True)
    te_all = pd.concat([test_data,test_label],axis=1).reset_index(drop=True)
    parts=[]
    for cls in [0,1,2,3]:
        tr_g = tr_all[tr_all['矿物类型']==cls]
        te_g = te_all[te_all['矿物类型']==cls].copy()
        fill_v = tr_g.median(numeric_only=True)
        te_g = te_g.fillna(fill_v)
        parts.append(te_g)
    df_filled = pd.concat(parts).reset_index(drop=True)
    return df_filled.drop('矿物类型',axis=1), df_filled['矿物类型']

'''----------------CCA行删除（全部为空直接删除样本）----------------'''
def cca_fill(X_train,y_train,X_test,y_test):
    tr_df = pd.concat([X_train,y_train],axis=1).dropna(axis=0,how='any').reset_index(drop=True)
    te_df = pd.concat([X_test,y_test],axis=1).dropna(axis=0,how='any').reset_index(drop=True)
    return tr_df.drop('矿物类型', axis=1), tr_df['矿物类型'], te_df.drop('矿物类型', axis=1), te_df['矿物类型']

'''----------------随机森林迭代填充（IterativeImputer，模拟随机森林填充）----------------'''
def rf_train_fill(train_data,train_label):
    df = pd.concat([train_data,train_label],axis=1).reset_index(drop=True)
    imp = IterativeImputer(random_state=42 ,max_iter=50,tol=1e-3)
    arr = imp.fit_transform(df)
    new_df = pd.DataFrame(arr, columns=df.columns)
    y_out = new_df['矿物类型'].astype(int)
    X_out = new_df.drop('矿物类型', axis=1)
    return X_out, y_out

def rf_test_fill(train_data,train_label,test_data,test_label):
    tr_df = pd.concat([train_data,train_label],axis=1).reset_index(drop=True)
    te_df = pd.concat([test_data,test_label],axis=1).reset_index(drop=True)
    imp = IterativeImputer(random_state=42 ,max_iter=50,tol=1e-3)
    imp.fit(tr_df)
    arr = imp.transform(te_df)
    new_df = pd.DataFrame(arr, columns=te_df.columns)
    y_out = new_df['矿物类型'].astype(int)
    X_out = new_df.drop('矿物类型', axis=1)
    return X_out, y_out

# ==================【主程序开始】====================
data = pd.read_excel('矿物数据.xlsx')
data = data[data['矿物类型'] != 'E' ]
null_num = data.isnull()
null_total = null_num.sum()
print("\n====原始数据缺失统计====")
print(null_total)

X_whole = data.drop('矿物类型',axis=1).drop('序号',axis=1)
y_whole=data.矿物类型

label_dict={"A":0,"B":1,"C":2,"D":3}
encoded_labels = [label_dict[label] for label in y_whole]
Y_whole = pd.Series(encoded_labels,name = '矿物类型')

for column_name in X_whole.columns:
    X_whole[column_name] = pd.to_numeric(X_whole[column_name], errors='coerce')

X_train,X_test,y_train,y_test = train_test_split(
    X_whole,Y_whole,test_size=0.2,random_state=42,stratify=Y_whole
)

# ==========1.CCA删除缺失==========
Xtr_cca,ytr_cca,Xte_cca,yte_cca = cca_fill(X_train,y_train,X_test,y_test)
pd.concat([Xtr_cca,ytr_cca],axis=1).to_csv("CCA删除缺失_训练集.csv",index=False,encoding='utf‑8‑sig')
pd.concat([Xte_cca,yte_cca],axis=1).to_csv("CCA删除缺失_测试集.csv",index=False,encoding='utf‑8‑sig')

# ==========2.均值填充==========
Xtr_mean,ytr_mean = mean_train_fill(X_train,y_train)
Xte_mean,yte_mean = mean_test_fill(X_train,y_train,X_test,y_test)
pd.concat([Xtr_mean,ytr_mean],axis=1).to_csv("均值填充_训练集.csv",index=False,encoding='utf‑8‑sig')
pd.concat([Xte_mean,yte_mean],axis=1).to_csv("均值填充_测试集.csv",index=False,encoding='utf‑8‑sig')

# ==========3.中位数填充==========
Xtr_med,ytr_med = median_train_fill(X_train,y_train)
Xte_med,yte_med = median_test_fill(X_train,y_train,X_test,y_test)
pd.concat([Xtr_med,ytr_med],axis=1).to_csv("中位数填充_训练集.csv",index=False,encoding='utf‑8‑sig')
pd.concat([Xte_med,yte_med],axis=1).to_csv("中位数填充_测试集.csv",index=False,encoding='utf‑8‑sig')

# ==========4.众数填充==========
Xtr_mode,ytr_mode = mode_train_fill(X_train,y_train)
Xte_mode,yte_mode = mode_test_fill(X_train,y_train,X_test,y_test)
pd.concat([Xtr_mode,ytr_mode],axis=1).to_csv("众数填充_训练集.csv",index=False,encoding='utf‑8‑sig')
pd.concat([Xte_mode,yte_mode],axis=1).to_csv("众数填充_测试集.csv",index=False,encoding='utf‑8‑sig')

# ==========5.随机森林迭代填充==========
Xtr_rf,ytr_rf = rf_train_fill(X_train,y_train)
Xte_rf,yte_rf = rf_test_fill(X_train,y_train,X_test,y_test)
pd.concat([Xtr_rf,ytr_rf],axis=1).to_csv("随机森林填充_训练集.csv",index=False,encoding='utf‑8‑sig')
pd.concat([Xte_rf,yte_rf],axis=1).to_csv("随机森林填充_测试集.csv",index=False,encoding='utf‑8‑sig')
