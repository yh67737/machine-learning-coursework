import numpy as np
from torchvision import datasets, transforms
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report, roc_auc_score

# 1. 加载本地数据（无需再次下载）
transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(root='./data', train=True, download=False, transform=transform)

# 2. 准备数据
X = train_data.data.numpy().reshape(-1, 28 * 28) / 255.0
y = train_data.targets.numpy()
y_sandal = (y == 5)  # True: Sandal, False: others

# 3. 标准化特征（对SGD很重要）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. 创建 & 训练 SGDClassifier
sgd_clf = SGDClassifier(random_state=42)
sgd_clf.fit(X_scaled, y_sandal)

# 5. 用交叉验证预测
y_pred = cross_val_predict(sgd_clf, X_scaled, y_sandal, cv=3)

# 6. 输出评估结果
print("[Sandal 二元分类器评估结果]")
print(classification_report(y_sandal, y_pred, target_names=["非Sandal", "Sandal"]))
print("ROC AUC:", roc_auc_score(y_sandal, y_pred))
