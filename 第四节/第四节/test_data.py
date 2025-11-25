import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 1. 定义图像转换（转为Tensor并归一化到[0,1]）
transform = transforms.ToTensor()

# 2. 下载并加载训练集和测试集
train_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# 3. 检查数据是否下载成功
print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")

# 4. 显示第一张训练图像和其标签
image, label = train_dataset[0]

plt.imshow(image.squeeze(), cmap='gray')  # squeeze去除1维
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()
