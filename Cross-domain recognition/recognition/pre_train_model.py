import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader
from CNN import CNNWithGRU as CNN
# from CNN import DeeperCNNWithGRU as CNN
from sklearn.metrics import confusion_matrix, accuracy_score
from CNN import ConcatenatedDataset
from CNN import TestDataset
import matplotlib.pyplot as plt
import seaborn as sns  # 用于更好的热图可视化
import torchvision.models as models
from torchvision.models import VGG19_Weights
from torchvision.models import DenseNet121_Weights

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# 定义转换
transform = transforms.Compose([
    transforms.Resize((534, 680)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Create the dataset
dataset = ConcatenatedDataset(
    source_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\source_domain",
    target_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\target_domain",
    augmented_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\augmented_dataset",
    transform=transform
)

# 创建源域和目标域测试集
source_test_dataset = TestDataset(
    data_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\source_domain",
    transform=transform,
    dataset_type="test_dataset_s"
)
# 创建数据加载器
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
source_test_loader = DataLoader(source_test_dataset, batch_size=4, shuffle=True)

num_classes = 15  ###### 更改类别数量  ######
# 自定义模型
model = CNN(num_classes).to(device)
optimizer_supervised = torch.optim.SGD(model.parameters(), lr=0.0001, momentum=0.9, weight_decay=0.001)
criterion_total = torch.nn.CrossEntropyLoss()


# # 使用 weights 参数加载预训练的 VGG19 模型
# model = models.vgg19(weights=VGG19_Weights.IMAGENET1K_V1)  # 加载预训练的权重
# num_ftrs = model.classifier[6].in_features  # 获取最后全连接层的输入特征数
# model.classifier[6] = torch.nn.Linear(num_ftrs, num_classes)  # 替换为新的分类层
# model = model.to(device)
# optimizer_supervised = torch.optim.SGD(model.parameters(), lr=0.0001, momentum=0.9, weight_decay=0.001)
# criterion_total = torch.nn.CrossEntropyLoss()

# # 使用 weights 参数加载预训练的 DenseNet 模型
# model = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)  # 加载预训练的权重，选择 DenseNet121
# num_ftrs = model.classifier.in_features  # 获取最后全连接层的输入特征数
# model.classifier = torch.nn.Linear(num_ftrs, num_classes)  # 替换为新的分类层
# model = model.to(device)
# optimizer_supervised = torch.optim.SGD(model.parameters(), lr=0.0001, momentum=0.9, weight_decay=0.001)
# criterion_total = torch.nn.CrossEntropyLoss()



# 源域数据训练
def train_source(epoch):
    model.train()
    total_correct = 0
    total_samples = 0
    Loss = 0

    for data in dataloader:
        (source_images, source_labels), (target_images, real_labels), (augmented_images, augmented_labels) = data
        source_images, source_labels = source_images.to(device), source_labels.to(device)

        # 源域数据计算有监督损失
        optimizer_supervised.zero_grad()
        outputs_source = model(source_images)
        Loss = criterion_total(outputs_source, source_labels)
        Loss.backward()
        optimizer_supervised.step()


        # 计算准确率
        _, predicted = torch.max(outputs_source, 1)
        correct = (predicted == source_labels).sum().item()
        total_correct += correct
        total_samples += source_labels.size(0)

    train_accuracy = 100 * total_correct / total_samples
    print(f"Epoch [{epoch + 1}/{epochs_supervised}] - supervised: {train_accuracy:.2f}% - Loss: {Loss.item()}")


def test1():
    model.eval()  # 设置为评估模式
    correct = 0
    total = 0

    with torch.no_grad():
        for datas in source_test_loader:
            inputs, labels = datas
            inputs = inputs.to(device)
            labels = labels.to(device)
            output = model(inputs)

            # _代表最大的元素 pre代表索引 索引本质就代表了预测元素值
            _, pre = torch.max(output.data, dim=1)
            total += labels.size(0)
            correct += (pre == labels).sum().item()

        test_accuracy_source = 100 * correct / total
    print('源域测试集准确率：%d %%' % test_accuracy_source)
    return test_accuracy_source

# 混淆矩阵
def test_with_confusion_matrix(data_loader, device):
    model.eval()  # 确保模型在评估模式
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for data in data_loader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())  # 收集预测结果
            all_labels.extend(labels.cpu().numpy())  # 收集真实标签

    accuracy = accuracy_score(all_labels, all_preds)
    return all_labels, all_preds, accuracy
def plot_confusion_matrix(labels, preds, title, accuracy):
    cm = confusion_matrix(labels, preds)
    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm_percentage, annot=True, fmt='.2f', cmap='Blues')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f"{title}\nAccuracy: {accuracy * 100:.2f}%")
    plt.show()


epochs_supervised = 2
best_accuracy = 0.0  # 初始化最佳准确率
source_history = []  # 在循环外部定义，用于记录源域测试准确率
model_initial_state_path = 'E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\recognition\\model state\\R_P_3.pth'
model.load_state_dict(torch.load(model_initial_state_path))
print("已加载最佳模型")
for epoch in range(epochs_supervised):
    # 有监督训练阶段
    train_source(epoch)
    test_accuracy = test1()  # 进行测试
    source_history.append(test_accuracy)
    # 保存最佳的模型参数
    if test_accuracy >= best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(),
                   'E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\recognition\\model state\\R_P_4.pth')
        print(f"已保存最佳模型参数，准确率: {best_accuracy:.2f} %")
# 打印出模型在测试集上的准确率
print(f"最佳模型在源域测试集上的准确率为: {best_accuracy:.2f} %")

true_labels_source, predictions_source, accuracy_source = test_with_confusion_matrix(source_test_loader, device)
plot_confusion_matrix(true_labels_source, predictions_source, "Confusion Matrix for Source Domain", accuracy_source)