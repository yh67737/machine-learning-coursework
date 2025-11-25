import numpy as np
from torchvision import datasets, transforms
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

# 1. 加载 Fashion-MNIST 数据
transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(root='./data', train=True, download=False, transform=transform)
X = train_data.data.numpy().reshape(-1, 28 * 28) / 255.0
y = train_data.targets.numpy()
y_shirt = (y == 6)  # Shirt 是类别 6

# 2. 标准化特征（部分分类器需要）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. 分类器列表（带超参数优化）
classifiers = {
    "SGD": SGDClassifier(random_state=42, max_iter=10000, tol=1e-4, loss="log_loss", class_weight="balanced"),
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42)
}

# 4. 评估每个分类器
for name, clf in classifiers.items():
    print(f"\n[{name} 对 Shirt 的分类评估]")

    # SVM & LR 需要标准化，RandomForest 不需要
    X_input = X_scaled if name != "RandomForest" else X

    # 训练模型
    clf.fit(X_input, y_shirt)

    # 交叉验证预测（cv=3）
    y_pred = cross_val_predict(clf, X_input, y_shirt, cv=3)

    # 输出分类报告 & ROC AUC
    print(classification_report(y_shirt, y_pred, target_names=["非Shirt", "Shirt"]))
    print("ROC AUC:", roc_auc_score(y_shirt, y_pred))
