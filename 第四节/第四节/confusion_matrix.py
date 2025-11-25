import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm  # 进度条
from torchvision import datasets, transforms
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

# 1. 加载 Fashion-MNIST 数据
transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(root='./data', train=True, download=False, transform=transform)

# 2. 只取部分数据（减少训练时间）
subset_size = 20000  # 取 20,000 个样本
X = train_data.data.numpy().reshape(-1, 28 * 28) / 255.0
y = train_data.targets.numpy()

X = X[:subset_size]
y = y[:subset_size]

# 3. 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. 创建 SGDClassifier
clf = SGDClassifier(random_state=42, max_iter=500, tol=1e-3, warm_start=True)  # warm_start 让它保留前一次训练

# 5. 增量训练 & 进度条
num_epochs = 5  # 训练 5 轮
batch_size = 5000  # 每次训练 5,000 个样本

for epoch in tqdm(range(num_epochs), desc="Training Progress"):  # tqdm 显示进度
    indices = np.random.choice(len(X_scaled), batch_size, replace=False)
    X_batch, y_batch = X_scaled[indices], y[indices]

    clf.partial_fit(X_batch, y_batch, classes=np.unique(y))

# 6. 交叉验证预测（cv=2）
y_pred = cross_val_predict(clf, X_scaled, y, cv=2)

# 7. 计算混淆矩阵
cm = confusion_matrix(y, y_pred)

# 8. 可视化混淆矩阵
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=train_data.classes, yticklabels=train_data.classes)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Fashion-MNIST")
plt.show()

# 9. 输出分类报告
print("多分类分类报告：")
print(classification_report(y, y_pred, target_names=train_data.classes))
