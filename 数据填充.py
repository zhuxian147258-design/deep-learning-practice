import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# ================== 1. 读取数据 ==================
print("正在读取 Excel 文件...")
df = pd.read_excel("矿物数据.xlsx", sheet_name=0)

# 删除“序号”列
if "序号" in df.columns:
    df = df.drop("序号", axis=1)

# 将特殊字符（如 "/", 空格等）转换为 NaN
df = df.replace(["/", " ", ""], np.nan)

# 强制将特征列转换为数值类型，无法转换的变为 NaN
feature_cols = [col for col in df.columns if col != "矿物类型"]
for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 确保“矿物类型”列为字符串
df["矿物类型"] = df["矿物类型"].astype(str)

print(f"原始数据形状: {df.shape}")
print(f"各矿物类型样本数:\n{df['矿物类型'].value_counts()}")

# ================== 2. 划分训练集和测试集（考虑稀有类别） ==================
X = df.drop("矿物类型", axis=1)
y = df["矿物类型"]

# 检查是否有样本数少于2的类别，将它们全部放入训练集
rare_classes = [cls for cls in y.value_counts()[y.value_counts() < 2].index.tolist()]
if rare_classes:
    print(f"检测到稀有类别: {rare_classes}，将全部放入训练集。")

# 先分离稀有类别样本
if rare_classes:
    rare_mask = y.isin(rare_classes)
    X_rare = X[rare_mask]
    y_rare = y[rare_mask]
    X_common = X[~rare_mask]
    y_common = y[~rare_mask]
else:
    X_common, y_common = X, y
    X_rare, y_rare = pd.DataFrame(), pd.Series(dtype=object)

# 对常见类别进行分层划分
if len(X_common) > 0:
    X_train_common, X_test_common, y_train_common, y_test_common = train_test_split(
        X_common, y_common, test_size=0.2, random_state=42, stratify=y_common
    )
else:
    X_train_common, X_test_common, y_train_common, y_test_common = pd.DataFrame(), pd.DataFrame(), pd.Series(), pd.Series()

# 合并稀有类别到训练集
X_train = pd.concat([X_train_common, X_rare], axis=0) if len(X_rare) > 0 else X_train_common
y_train = pd.concat([y_train_common, y_rare], axis=0) if len(y_rare) > 0 else y_train_common
X_test = X_test_common
y_test = y_test_common

train_full = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
test_full = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)

print(f"训练集样本数: {len(train_full)}")
print(f"测试集样本数: {len(test_full)}")
print(f"训练集各类别分布:\n{train_full['矿物类型'].value_counts()}")
print(f"测试集各类别分布:\n{test_full['矿物类型'].value_counts()}")


# ================== 3. 定义填充函数 ==================
def mode_fill_train(train_df):
    groups = []
    for cls in train_df["矿物类型"].unique():
        group = train_df[train_df["矿物类型"] == cls].copy()
        for col in group.columns:
            if col != "矿物类型":
                mode_val = group[col].mode()
                if len(mode_val) > 0:
                    group[col] = group[col].fillna(mode_val.iloc[0])
        groups.append(group)
    return pd.concat(groups).reset_index(drop=True)

def mode_fill_test(train_df, test_df):
    test_filled = test_df.copy()
    for cls in train_df["矿物类型"].unique():
        mask = test_filled["矿物类型"] == cls
        if mask.sum() == 0:
            continue
        train_group = train_df[train_df["矿物类型"] == cls]
        for col in test_filled.columns:
            if col != "矿物类型":
                mode_val = train_group[col].mode()
                if len(mode_val) > 0:
                    test_filled.loc[mask, col] = test_filled.loc[mask, col].fillna(mode_val.iloc[0])
    return test_filled

def mean_fill_train(train_df):
    groups = []
    for cls in train_df["矿物类型"].unique():
        group = train_df[train_df["矿物类型"] == cls].copy()
        for col in group.columns:
            if col != "矿物类型":
                group[col] = group[col].fillna(group[col].mean())
        groups.append(group)
    return pd.concat(groups).reset_index(drop=True)

def mean_fill_test(train_df, test_df):
    test_filled = test_df.copy()
    for cls in train_df["矿物类型"].unique():
        mask = test_filled["矿物类型"] == cls
        if mask.sum() == 0:
            continue
        train_group = train_df[train_df["矿物类型"] == cls]
        for col in test_filled.columns:
            if col != "矿物类型":
                mean_val = train_group[col].mean()
                test_filled.loc[mask, col] = test_filled.loc[mask, col].fillna(mean_val)
    return test_filled

def median_fill_train(train_df):
    groups = []
    for cls in train_df["矿物类型"].unique():
        group = train_df[train_df["矿物类型"] == cls].copy()
        for col in group.columns:
            if col != "矿物类型":
                group[col] = group[col].fillna(group[col].median())
        groups.append(group)
    return pd.concat(groups).reset_index(drop=True)

def median_fill_test(train_df, test_df):
    test_filled = test_df.copy()
    for cls in train_df["矿物类型"].unique():
        mask = test_filled["矿物类型"] == cls
        if mask.sum() == 0:
            continue
        train_group = train_df[train_df["矿物类型"] == cls]
        for col in test_filled.columns:
            if col != "矿物类型":
                median_val = train_group[col].median()
                test_filled.loc[mask, col] = test_filled.loc[mask, col].fillna(median_val)
    return test_filled

def dropna_fill(df):
    return df.dropna().reset_index(drop=True)

def lr_fill_train(train_df):
    data_X = train_df.drop("矿物类型", axis=1)
    null_counts = data_X.isna().sum()
    sorted_cols = null_counts[null_counts > 0].sort_values().index.tolist()
    for col in sorted_cols:
        other_cols = [c for c in data_X.columns if c != col]
        train_mask = data_X[col].notna()
        if train_mask.sum() < 2:
            mode_val = data_X[col].mode()
            if len(mode_val) > 0:
                data_X[col] = data_X[col].fillna(mode_val.iloc[0])
            continue
        X_train_lr = data_X.loc[train_mask, other_cols].dropna()
        y_train_lr = data_X.loc[X_train_lr.index, col]
        if len(X_train_lr) < 2:
            mode_val = data_X[col].mode()
            if len(mode_val) > 0:
                data_X[col] = data_X[col].fillna(mode_val.iloc[0])
            continue
        lr = LinearRegression()
        lr.fit(X_train_lr, y_train_lr)
        missing_mask = data_X[col].isna()
        if missing_mask.sum() > 0:
            X_pred = data_X.loc[missing_mask, other_cols].dropna()
            if len(X_pred) > 0:
                pred_vals = lr.predict(X_pred)
                data_X.loc[X_pred.index, col] = pred_vals
        mode_val = data_X[col].mode()
        if len(mode_val) > 0:
            data_X[col] = data_X[col].fillna(mode_val.iloc[0])
    train_filled = pd.concat([data_X, train_df["矿物类型"]], axis=1)
    return train_filled

def lr_fill_test(train_df, test_df):
    test_filled = test_df.copy()
    for cls in train_df["矿物类型"].unique():
        mask = test_filled["矿物类型"] == cls
        if mask.sum() == 0:
            continue
        train_group = train_df[train_df["矿物类型"] == cls]
        for col in test_filled.columns:
            if col == "矿物类型":
                continue
            if test_filled.loc[mask, col].isna().sum() == 0:
                continue
            other_cols = [c for c in test_filled.columns if c not in [col, "矿物类型"]]
            tr_valid = train_group[train_group[col].notna()].dropna(subset=other_cols)
            if len(tr_valid) < 2:
                mode_val = train_group[col].mode()
                if len(mode_val) > 0:
                    test_filled.loc[mask & test_filled[col].isna(), col] = mode_val.iloc[0]
                continue
            lr = LinearRegression()
            lr.fit(tr_valid[other_cols], tr_valid[col])
            pred_mask = mask & test_filled[col].isna() & test_filled[other_cols].notna().all(axis=1)
            if pred_mask.sum() > 0:
                X_pred = test_filled.loc[pred_mask, other_cols]
                pred_vals = lr.predict(X_pred)
                test_filled.loc[pred_mask, col] = pred_vals
            if test_filled.loc[mask, col].isna().sum() > 0:
                mode_val = train_group[col].mode()
                if len(mode_val) > 0:
                    test_filled.loc[mask & test_filled[col].isna(), col] = mode_val.iloc[0]
    return test_filled

def rf_fill_train(train_df):
    data_X = train_df.drop("矿物类型", axis=1)
    null_counts = data_X.isna().sum()
    sorted_cols = null_counts[null_counts > 0].sort_values().index.tolist()
    for col in sorted_cols:
        other_cols = [c for c in data_X.columns if c != col]
        train_mask = data_X[col].notna()
        if train_mask.sum() < 2:
            mode_val = data_X[col].mode()
            if len(mode_val) > 0:
                data_X[col] = data_X[col].fillna(mode_val.iloc[0])
            continue
        X_train_rf = data_X.loc[train_mask, other_cols].dropna()
        y_train_rf = data_X.loc[X_train_rf.index, col]
        if len(X_train_rf) < 2:
            mode_val = data_X[col].mode()
            if len(mode_val) > 0:
                data_X[col] = data_X[col].fillna(mode_val.iloc[0])
            continue
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train_rf, y_train_rf)
        missing_mask = data_X[col].isna()
        if missing_mask.sum() > 0:
            X_pred = data_X.loc[missing_mask, other_cols].dropna()
            if len(X_pred) > 0:
                pred_vals = rf.predict(X_pred)
                data_X.loc[X_pred.index, col] = pred_vals
        mode_val = data_X[col].mode()
        if len(mode_val) > 0:
            data_X[col] = data_X[col].fillna(mode_val.iloc[0])
    train_filled = pd.concat([data_X, train_df["矿物类型"]], axis=1)
    return train_filled

def rf_fill_test(train_df, test_df):
    test_filled = test_df.copy()
    for cls in train_df["矿物类型"].unique():
        mask = test_filled["矿物类型"] == cls
        if mask.sum() == 0:
            continue
        train_group = train_df[train_df["矿物类型"] == cls]
        for col in test_filled.columns:
            if col == "矿物类型":
                continue
            if test_filled.loc[mask, col].isna().sum() == 0:
                continue
            other_cols = [c for c in test_filled.columns if c not in [col, "矿物类型"]]
            tr_valid = train_group[train_group[col].notna()].dropna(subset=other_cols)
            if len(tr_valid) < 2:
                mode_val = train_group[col].mode()
                if len(mode_val) > 0:
                    test_filled.loc[mask & test_filled[col].isna(), col] = mode_val.iloc[0]
                continue
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(tr_valid[other_cols], tr_valid[col])
            pred_mask = mask & test_filled[col].isna() & test_filled[other_cols].notna().all(axis=1)
            if pred_mask.sum() > 0:
                X_pred = test_filled.loc[pred_mask, other_cols]
                pred_vals = rf.predict(X_pred)
                test_filled.loc[pred_mask, col] = pred_vals
            if test_filled.loc[mask, col].isna().sum() > 0:
                mode_val = train_group[col].mode()
                if len(mode_val) > 0:
                    test_filled.loc[mask & test_filled[col].isna(), col] = mode_val.iloc[0]
    return test_filled

# ================== 4. 应用所有填充方法并保存 ==================
methods = [
    ("中位数", median_fill_train, median_fill_test),
    ("众数", mode_fill_train, mode_fill_test),
    ("平均值", mean_fill_train, mean_fill_test),
    ("线性回归", lr_fill_train, lr_fill_test),
    ("随机森林", rf_fill_train, rf_fill_test),
    ("缺失值删除", None, None)
]

print("\n正在处理缺失值删除...")
train_drop = dropna_fill(train_full)
test_drop = dropna_fill(test_full)
train_drop.to_csv("训练数据_缺失值删除填充.csv", index=False, encoding="utf-8-sig")
test_drop.to_csv("测试数据_缺失值删除填充.csv", index=False, encoding="utf-8-sig")
print("已保存：训练数据_缺失值删除填充.csv 和 测试数据_缺失值删除填充.csv")

for name, train_func, test_func in methods:
    if name == "缺失值删除":
        continue
    print(f"\n正在处理 {name} 填充...")
    train_filled = train_func(train_full)
    test_filled = test_func(train_full, test_full)
    train_filled.to_csv(f"训练数据_{name}填充.csv", index=False, encoding="utf-8-sig")
    test_filled.to_csv(f"测试数据_{name}填充.csv", index=False, encoding="utf-8-sig")
    print(f"已保存：训练数据_{name}填充.csv 和 测试数据_{name}填充.csv")

print("\n✅ 所有填充文件已生成！")