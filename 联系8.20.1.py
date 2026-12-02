import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import fill_data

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

#众数填充
X_train_fill, y_train_fill = fill_data.mode_train_fill(X_train,y_train)
X_test_fill,  y_test_fill  = fill_data.mode_test_fill(X_train,y_train,X_test,y_test)

#标准化
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train_fill)
X_test_std  = scaler.transform(X_test_fill)

X_train_std_df = pd.DataFrame(X_train_std, columns=X_train_fill.columns, index=X_train_fill.index)
X_test_std_df  = pd.DataFrame(X_test_std,  columns=X_test_fill.columns,  index=X_test_fill.index)

print("\n====填充后训练集缺失校验（全部为0才算成功）====")
print(X_train_fill.isnull().sum())
print("\n====标准化之后数据====")
print(X_train_std_df)