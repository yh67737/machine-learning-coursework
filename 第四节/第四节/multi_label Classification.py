import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm  # 进度条
from torchvision import datasets, transforms
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.multioutput import ClassifierChain

# 1. 加载 Fashion-MNIST 数据（完整 60,000 张）
transform = transforms.ToTensor()
train_data = datasets.FashionMNIST(root='./data', train=True, download=False, transform=transform)

X = train_data.data.numpy().reshape(-1, 28 * 28) / 255.0  # 归一化
y = train_data.targets.numpy()

# 2. 创建两个多标签目标
def get_labels(y):
    """
    生成两个多标签：
    1. 是否是上身服饰（Upper-body）
    2. 是否是衣服（Clothing）
    """
    upper_body = np.isin(y, [0, 2, 3, 4, 6]).astype(int)  # T-shirt, Pullover, Dress, Coat, Shirt
    clothing = np.isin(y, [0, 1, 2, 3, 4, 6]).astype(int)  # 所有服饰（不包含鞋包）
    return np.vstack([upper_body, clothing]).T  # 变成 (60000, 2) 形状

# 3. 标准化特征
y_multi = get_labels(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_multi, test_size=0.2, random_state=42)

# 5. 训练 `ClassifierChain`，使用 `SGDClassifier`
base_clf = SGDClassifier(random_state=42, max_iter=5000, loss='log_loss', tol=1e-3)
chain_clf = ClassifierChain(base_clf, order='random', cv=3)
chain_clf.fit(X_train, y_train)

# 预测测试集
y_pred = chain_clf.predict(X_test)
y_pred = np.round(y_pred).astype(int)

# 统计预测标签分布
print("实际标签统计：")
print("上身服饰：", np.bincount(y_test[:, 0]))
print("衣服：", np.bincount(y_test[:, 1]))

print("\n预测标签统计：")
print("上身服饰：", np.bincount(y_pred[:, 0]))
print("衣服：", np.bincount(y_pred[:, 1]))

# 输出多标签分类报告
print("`ClassifierChain` 多标签分类报告（是否为上身服饰 & 是否为衣服）：")
print(classification_report(y_test, y_pred, target_names=["上身服饰", "衣服"], zero_division=1))
