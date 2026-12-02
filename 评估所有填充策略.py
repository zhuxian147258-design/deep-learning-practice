import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')


# ---------- 工具函数：清理数据 ----------
def clean_data(df, label_col='矿物类型'):
    """确保特征全是数值，无缺失，标签字符串，返回清理后的DataFrame"""
    df = df.copy()
    X_cols = [c for c in df.columns if c != label_col]
    # 强制转为数值，非数值变为NaN
    for col in X_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    # 填充剩余的NaN（用该列中位数，若全为NaN则用0）
    for col in X_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            if pd.isna(median_val):
                median_val = 0
            df[col] = df[col].fillna(median_val)
    # 确保标签是字符串
    df[label_col] = df[label_col].astype(str)
    return df


# ---------- 兼容 AdaBoost ----------
def get_ada_estimator():
    try:
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=200, learning_rate=1.0, random_state=0
        )
    except TypeError:
        return AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=2),
            n_estimators=200, learning_rate=1.0, random_state=0
        )


# ---------- 主评估函数 ----------
def evaluate_all():
    fill_methods = ["中位数", "众数", "平均值", "线性回归", "随机森林", "缺失值删除"]

    # 从第一个训练文件获取标签编码器（所有文件标签应一致）
    sample = clean_data(pd.read_csv(f"训练数据_{fill_methods[0]}填充.csv"))
    le = LabelEncoder()
    le.fit(sample["矿物类型"])
    print("标签编码映射:", dict(zip(le.classes_, le.transform(le.classes_))))

    # 模型配置
    models = {
        "LR": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                C=1.0, max_iter=1000, penalty='l2',
                solver='lbfgs',
                class_weight='balanced', random_state=42
            ))
        ]),
        "RF": RandomForestClassifier(
            bootstrap=False, max_depth=20, max_features='log2',
            min_samples_leaf=1, min_samples_split=2,
            n_estimators=50, random_state=487, class_weight='balanced'
        ),
        "SVM": Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(kernel='rbf', class_weight='balanced', random_state=42))
        ]),
        "GNB": GaussianNB(),
        "AdaBoost": get_ada_estimator(),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200, max_depth=7, min_child_weight=1,
            gamma=0, subsample=0.6, colsample_bytree=0.8,
            objective='multi:softmax', num_class=len(le.classes_),
            seed=0, eval_metric='mlogloss', use_label_encoder=False
        )
    }

    results = []
    for fill_name in fill_methods:
        train_file = f"训练数据_{fill_name}填充.csv"
        test_file = f"测试数据_{fill_name}填充.csv"
        print(f"\n===== 处理填充: {fill_name} =====")
        for model_name, model in models.items():
            print(f"  模型: {model_name} ...", end=' ', flush=True)
            try:
                # 读取并清理数据
                train = clean_data(pd.read_csv(train_file))
                test = clean_data(pd.read_csv(test_file))
                X_train = train.drop("矿物类型", axis=1)
                y_train = train["矿物类型"]
                X_test = test.drop("矿物类型", axis=1)
                y_test = test["矿物类型"]

                # 标签编码
                y_train_enc = le.transform(y_train)
                y_test_enc = le.transform(y_test)

                if model_name == "XGBoost":
                    model.fit(X_train, y_train_enc)
                    y_pred_enc = model.predict(X_test)
                    y_pred = le.inverse_transform(y_pred_enc)
                    y_true = y_test
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_true = y_test

                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
                rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
                results.append({"填充方法": fill_name, "模型": model_name,
                                "准确率": acc, "精确率": prec, "召回率": rec, "F1": f1})
                print("成功")
            except Exception as e:
                print(f"失败: {e}")
                results.append({"填充方法": fill_name, "模型": model_name,
                                "准确率": np.nan, "精确率": np.nan, "召回率": np.nan, "F1": np.nan})

    df_results = pd.DataFrame(results)
    df_results.to_csv("模型评估汇总_最终版.csv", index=False, encoding="utf-8-sig")
    print("\n评估完成！结果保存为 '模型评估汇总_最终版.csv'")

    # 找出最佳准确率
    best = df_results.dropna(subset=['准确率']).loc[df_results['准确率'].idxmax()]
    print(f"\n🏆 最高准确率: {best['准确率']:.6f} (填充: {best['填充方法']}, 模型: {best['模型']})")


if __name__ == "__main__":
    evaluate_all()