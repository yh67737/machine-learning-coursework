import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from torchvision import datasets, transforms

# 1. 加载 Fashion-MNIST 数据
transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(root='./data', train=True, download=False, transform=transform)

# 2. 使用 10,000 条样本
X = train_data.data.numpy().reshape(-1, 28 * 28)[:10000] / 255.0
y = train_data.targets.numpy()[:10000]

# 3. 标准化数据
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. 扩大 `C` 和 `gamma` 搜索范围
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1],
    'kernel': ['rbf']
}

# 6. GridSearchCV 交叉验证（cv=2）
svm_clf = SVC(decision_function_shape='ovr')
grid_search = GridSearchCV(svm_clf, param_grid, cv=2, verbose=3, n_jobs=-1)
grid_search.fit(X_train, y_train)

# 7. 评估最佳模型
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_val)

# 8. 输出结果
print("\n最佳超参数组合：", grid_search.best_params_)
print("验证集准确率：", accuracy_score(y_val, y_pred))
print("\n分类报告：\n", classification_report(y_val, y_pred))

# 9. 绘制热力图
results = pd.DataFrame(grid_search.cv_results_)
heatmap_data = results.pivot_table(index='param_gamma', columns='param_C', values='mean_test_score')

plt.figure(figsize=(8, 6))
sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu")
plt.title("Grid Search Accuracy Heatmap")
plt.xlabel("C")
plt.ylabel("Gamma")
plt.show()
