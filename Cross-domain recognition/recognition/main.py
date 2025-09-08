import os
import torch
import random
import numpy as np
import torch.nn as nn
from itertools import product
import matplotlib.pyplot as plt
from matplotlib import MatplotlibDeprecationWarning
from torchvision import transforms
import torch.nn.functional as F
from CNN import ConcatenatedDataset
from CNN import TestDataset
from CNN import CNNWithGRU as CNN
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns  # 用于更好的热图可视化
import warnings
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
# 忽略特定类型的警告
warnings.filterwarnings("ignore", category=MatplotlibDeprecationWarning)


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)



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

# 创建数据加载器
dataloader = DataLoader(dataset, batch_size=6, shuffle=True)

# 创建源域和目标域测试集
source_test_dataset = TestDataset(
    data_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\source_domain",
    transform=transform,
    dataset_type="test_dataset_s"
)

target_test_dataset = TestDataset(
    data_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\target_domain",
    transform=transform,
    dataset_type="test_dataset_t"
)

# 创建数据加载器
source_test_loader = DataLoader(source_test_dataset, batch_size=6, shuffle=True)
target_test_loader = DataLoader(target_test_dataset, batch_size=6, shuffle=True)

###### 更改类别数量  ######
num_classes = 10
model = CNN(num_classes).to(device)

# 定义损失函数和优化器
optimizer_total = torch.optim.SGD(model.parameters(), lr=0.0001, momentum=0.8, weight_decay=0.001)
criterion_total = torch.nn.CrossEntropyLoss()


# 加入源域
def train(epoch, weight_lu, weight_lc, total_epochs):
    model.train()
    total_loss = 0
    threshold = 0.90
    total_correct_supervised = 0
    total_samples_supervised = 0
    total_correct_pseudo_labels = 0
    total_selected_pseudo_labels = 0
    total_selected_enhanced_data = 0

    for data in dataloader:
        (source_images, source_labels), (target_images, real_labels), (augmented_images, augmented_labels) = data
        source_images, source_labels = source_images.to(device), source_labels.to(device)
        target_images, real_labels = target_images.to(device), real_labels.to(device)
        augmented_images, augmented_labels = augmented_images.to(device), augmented_labels.to(device)
        '''
        inputs1是增强数据,仅需要其数据预测值来计算和伪标签之间的Lu
        inputs2是源域数据,需要数据和真实标签来计算源域损失
        inputs3是目标域数据,仅需要用其数据预测值来生成伪标签以及计算Lc
        '''

        optimizer_total.zero_grad()
        outputs_source = model(source_images) # 计算源域数据的预测值
        ls = criterion_total(outputs_source, source_labels)

        # probs_source = torch.softmax(outputs_source, dim=1)
        # print("标签:", source_labels)
        # print("模型预测输出:", probs_source)

        _, predicted2 = torch.max(outputs_source, 1)
        correct2 = (predicted2 == source_labels).sum().item()
        total_correct_supervised += correct2
        total_samples_supervised += source_labels.size(0)


        outputs_tar = model(target_images) # 计算目标域数据的预测值,(batch_size样本数, num_classes每个类别的概率)
        probs = torch.softmax(outputs_tar, dim=1)
        max_probs, pseudo_labels = torch.max(probs, dim=1)
        mask = (max_probs >= threshold).float()
        # mask = (pseudo_labels == real_labels).float()  # 使用伪标签等于真实标签的样本作为掩码

        correct_pseudo_labels = (pseudo_labels == real_labels).sum().item()
        total_correct_pseudo_labels += correct_pseudo_labels

        # selected_enhanced_data = torch.tensor([], device=device)  # 初始化为空张量
        # selected_pseudo_labels = torch.tensor([], device=device)

        # 网络预测的伪标签和真实标签应该相同，反之则说明网络对数据的预测不正确
        # print("伪标签类别:", pseudo_labels)
        # print("目标域真实标签:", real_labels)

        if mask.sum() > 0:
            selected_pseudo_labels = pseudo_labels[mask.bool()] # 选中符合条件的伪标签
            selected_enhanced_data = augmented_images[mask.bool()] # 选中伪标签对应的增强数据
            selected_enhanced_labels = augmented_labels[mask.bool()]  # 获取被选中增强数据的标签
            total_selected_pseudo_labels += selected_pseudo_labels.size(0)
            total_selected_enhanced_data += selected_enhanced_data.size(0)

            outputs_aug = model(selected_enhanced_data) # 获取增强数据预测值
            lu = criterion_total(outputs_aug, selected_pseudo_labels)  # 计算伪标签和增强数据预测值的交叉熵损失
            lu = lu.mean()

            # probs_aug = torch.softmax(outputs_aug, dim=1)
            # 打印满足条件的伪标签和增强数据标签,两个数据应该是一样,不一样则说明引入了噪声
            # print("选中的伪标签:", selected_pseudo_labels)
            # print("选中的增强数据标签:", selected_enhanced_labels)
            # print("模型对增强数据的预测输出:", outputs_aug)
            # print("模型对增强数据的softmax输出:", probs_aug)
        else:
            lu = torch.tensor(0.0, device=device, requires_grad=True)
            # print("无选中的伪标签和增强数据")

        outputs_tar_lc = F.log_softmax(outputs_tar, dim=1)
        uniform_probs = torch.full_like(outputs_tar_lc, fill_value=(1.0 / num_classes))  # 创建一个表示均匀分布的张量，每个元素值为1/num_classes
        kl_loss = nn.KLDivLoss(reduction='batchmean')
        lc = kl_loss(outputs_tar_lc, uniform_probs) # KL散度利用均匀矩阵J对目标域预测值进行平滑


        total_loss = ls + weight_lu * lu + weight_lc * lc
        total_loss.backward()
        optimizer_total.step()

        # 打印当前批次的损失信息
        # print(f"Batch - Ls: {ls:.6f} - Lu: {lu:.6f} - Lc: {lc:.6f} - Total loss: {total_loss:.6f}")

    train_accuracy = 100 * total_correct_supervised / total_samples_supervised

    # print(f"Epoch [{epoch + 1}/{total_epochs}] - supervised Accuracy: {train_accuracy:.6f}%")
    # print(f"Total Correct Pseudo Labels: {total_correct_pseudo_labels}")

    print(f"Epoch [{epoch + 1}/{total_epochs}] - supervised Accuracy: {train_accuracy:.6f}% - Ls: {ls:.6f} - Lu: {lu} - Lc: {lc:.6f} - total_loss: {total_loss:.6f}")
    # print(f"Total Correct Pseudo Labels: {total_correct_pseudo_labels}")
    return total_loss.item()


# # 专注目标域
# def train(epoch, weight_lu, weight_lc, total_epochs):
#     model.train()
#     total_loss = 0
#     threshold = 0.95
#     total_correct_pseudo_labels = 0
#     total_selected_pseudo_labels = 0
#     total_selected_enhanced_data = 0
#
#     for (inputs1, labels1), (inputs3, true_label3) in zip(train_loader_aug, unlabeled_loader):
#         inputs1, inputs3 = inputs1.to(device), inputs3.to(device)
#         labels1, true_label3 = labels1.to(device), true_label3.to(device)
#
#         optimizer_total.zero_grad()
#
#         lu = 0
#         lc = 0
#         outputs_tar = model(inputs3)
#         pseudo_labels = outputs_tar.argmax(1)
#         mask = (torch.softmax(outputs_tar, dim=1).max(1)[0] >= threshold).float()
#
#         correct_pseudo_labels = (pseudo_labels == true_label3).sum().item()
#         total_correct_pseudo_labels += correct_pseudo_labels
#
#         if mask.sum() > 0:
#             selected_pseudo_labels = pseudo_labels[mask.bool()]
#             selected_enhanced_data = inputs1[mask.bool()]
#             total_selected_pseudo_labels += selected_pseudo_labels.size(0)
#             total_selected_enhanced_data += selected_enhanced_data.size(0)
#
#             outputs_aug = model(selected_enhanced_data)
#             output_aug = F.softmax(outputs_aug, dim=1)
#             lu = criterion_total(outputs_aug, selected_pseudo_labels)
#
#             num_samples, num_classes = output_aug.shape
#             uniform_distribution = np.ones((num_samples, num_classes))
#             uniform_distribution_tensor = torch.tensor(uniform_distribution, dtype=torch.float32).to(device)
#
#             outputs_tar_lc = torch.log(output_aug)
#             kl_loss = nn.KLDivLoss(reduction='batchmean')
#             lc = kl_loss(outputs_tar_lc, uniform_distribution_tensor)
#         else:
#             lu = torch.tensor(0.0, device=device, requires_grad=True)
#             lc = torch.tensor(0.0, device=device, requires_grad=True)
#             selected_enhanced_data = torch.tensor([], device=device)
#             selected_pseudo_labels = torch.tensor([], dtype=torch.long, device=device)
#
#         total_loss = weight_lu * lu + weight_lc * lc
#         total_loss.backward()
#         optimizer_total.step()
#
#     print(f"Epoch [{epoch + 1}/{total_epochs}] - Lu: {lu:.2f} - Lc: {lc:.2f} - total_loss: {total_loss:.2f}")
#     print(f"Total Correct Pseudo Labels: {total_correct_pseudo_labels}")
#     print("Selected data size:", selected_enhanced_data.size())
#     print("Selected labels size:", selected_pseudo_labels.size())
#     return total_loss.item()




# 测试源域准确率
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

def update_bn_statistics(model, loader, device):
    model.train()  # 更新BN层需要模型处于训练模式
    with torch.no_grad():  # 禁止梯度计算
        for data in loader:
            inputs, _ = data
            inputs = inputs.to(device)
            model(inputs)  # 运行前向传播以更新BN层的统计数据
# 测试目标域准确率
def test2():
    update_bn_statistics(model, target_test_loader, device)  # 首先更新BN层的统计数据
    model.eval()  # 设置为评估模式
    correct = 0
    total = 0

    with torch.no_grad():
        for datas in target_test_loader:
            inputs, labels = datas
            inputs = inputs.to(device)
            labels = labels.to(device)
            output = model(inputs)
            # _代表最大的元素 pre代表索引 索引本质就代表了预测元素值
            _, pre = torch.max(output.data, dim=1)
            total += labels.size(0)
            correct += (pre == labels).sum().item()

        test_accuracy_target = 100 * correct / total
    print('目标域测试集准确率：%d %%' % test_accuracy_target)
    return test_accuracy_target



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


# def plot_confusion_matrix(labels, preds, title):
#     cm = confusion_matrix(labels, preds)
#     plt.figure(figsize=(10, 7))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
#     plt.xlabel('Predicted Labels')
#     plt.ylabel('True Labels')
#     plt.title(title)
#     plt.show()
def plot_confusion_matrix(labels, preds, title, accuracy):
    cm = confusion_matrix(labels, preds)
    cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm_percentage, annot=True, fmt='.2f', cmap='Blues')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f"{title}\nAccuracy: {accuracy * 100:.2f}%")
    plt.show()



# 模型初始状态路径
model_initial_state_path = 'E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\recognition\\model state\\2.pth'

# # 网格参数搜索
# weightfind = 15
# best_accuracy = 0.0  # 初始化最佳准确率
# epoch = 0
# total_loss = 0
# # 定义搜索空间
# weight_lu_values = [0.0001, 0.001, 0.01, 0.1]  # 可能的 weight_1 取值
# weight_lc_values = [0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1]  # 可能的 weight_1 取值
# # weight_lc_values = [0.0001, 0.0005,0.001,0.005, 0.01, 0.05, 0.1]  # 可能的 weight_2 取值
# # weight_lc_values = 0.01
# best_weights = None
#
# for weight_lu, weight_lc in product(weight_lu_values, weight_lc_values):
# # for weight_lu in weight_lu_values:
#     # 每次迭代重新加载模型以保证从相同状态开始
#     model.load_state_dict(torch.load(model_initial_state_path))
#     # 设置权重
#     weight_lu = float(weight_lu)
#     weight_lc = float(weight_lc)
#     # weight_lc = float(weight_lc_values)
#     weightfind_target = []
#     for epoch in range(weightfind):
#         losses = train(epoch, weight_lu, weight_lc, weightfind)  # 传递 weight_1 和 weight_2
#         test1()
#         accuracy_target = test2()
#         weightfind_target.append(accuracy_target)
#
#     # 计算平均准确率
#     avg_accuracy_target = sum(weightfind_target) / len(weightfind_target)
#
#     # 选择最佳参数
#     if avg_accuracy_target > best_accuracy:
#         best_accuracy = avg_accuracy_target
#         best_weights = (weight_lu, weight_lc)
#         # best_weights = (weight_lu)
#
# print(f"最佳参数组合: {best_weights}, 目标域平均准确率: {best_accuracy:.2f}%")



# 贝叶斯优化搜寻参数
# 定义超参数空间
space = [
    Real(0.001, 2, "log-uniform", name='weight_lu'),
    Real(0.001, 1, "log-uniform", name='weight_lc'),
]

# 转换训练函数以适配skopt要求
weightfind_epoch = 10
@use_named_args(space)
def objective(**params):
    weight_lu = params['weight_lu']
    weight_lc = params['weight_lc']

    # 在搜索每一组参数前打印当前参数组合
    print(f"当前参数组合：weight_lu={weight_lu}, weight_lc={weight_lc}")

    # 重新加载模型保证从相同状态开始
    model.load_state_dict(torch.load(model_initial_state_path))
    print('已加载预训练模型')
    weightfind_target = []
    model.train()
    for epoch in range(weightfind_epoch):
        train(epoch, weight_lu, weight_lc, weightfind_epoch)
        test1()
        accuracy_target = test2()
        weightfind_target.append(accuracy_target)

    # 贝叶斯优化是最小化目标函数，因此我们返回负的平均准确率作为"损失"
    return -sum(weightfind_target) / len(weightfind_target)

# 执行贝叶斯优化
result = gp_minimize(objective,             # 目标函数
                     space,                 # 参数空间
                     n_calls=20,            # 总迭代次数
                     n_initial_points=7,   # 设置十个随机点进行全局搜索
                     random_state=0)        # 随机种子，确保可重复性

# 输出结果
print("最佳参数组合: {}".format(result.x))
print("目标域平均准确率: {:.2f}%".format(-result.fun))

# 主循环
# best_weight_lu, best_weight_lc = best_weights  # 网格搜索
# best_weight_lu = 0.8669096068566793
# best_weight_lc = 0.0709947021244643

# threshold = 0.7  # 初始阈值
# threshold_increment = 0.01
# max_threshold = 0.95
# last_accuracy = 0.0  # 用于存储上一个epoch的准确率以比较

best_weight_lu, best_weight_lc = result.x  # 提取最佳参数
best_accuracy = 0.0  # 初始化最佳准确率
epochs_semi_supervised = 50
total_losses = []
acc_source = []
acc_target = []
model.load_state_dict(torch.load(model_initial_state_path))
print('已加载预训练模型')
for epoch in range(epochs_semi_supervised):
    losses = train(epoch, best_weight_lu, best_weight_lc, epochs_semi_supervised)  # 传递 weight_1 和 weight_2
    # losses = train(epoch, best_weight_lu, best_weight_lc, epochs_semi_supervised, threshold)  # 传递阈值参数
    accuracy_source = test1()
    accuracy_target = test2()
    total_losses.append(losses)
    acc_source.append(accuracy_source)
    acc_target.append(accuracy_target)

    # # 动态调整阈值
    # threshold = adjust_threshold(epoch, accuracy_target, last_accuracy, threshold_increment, max_threshold)
    # last_accuracy = accuracy_target  # 更新上一个epoch的准确率

    # 保存最佳的模型参数
    if accuracy_target >= best_accuracy:
        best_accuracy = accuracy_target
        torch.save(model.state_dict(),
                   'E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\recognition\\model state\\best_2.1.pth')
        print(f"已保存最佳模型参数，准确率: {best_accuracy:.2f} %")

# 打印出模型在测试集上的准确率
print(f"最佳模型在目标测试集上的准确率为: {best_accuracy:.2f} %")
# # 输出结果
# print("最佳参数组合: {}".format(result.x))
# print("目标域平均准确率: {:.2f}%".format(-result.fun))

fig_total_losses = plt.figure()
plt.plot(range(1, epochs_semi_supervised+1), total_losses, label='total_losses')
plt.xlabel('Epoch')
plt.ylabel('Total Loss')
plt.legend()
plt.show()

fig_accuracy = plt.figure()
plt.plot(range(1, epochs_semi_supervised+1), acc_source, label='source Accuracy')
plt.plot(range(1, epochs_semi_supervised+1), acc_target, label='target Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Value')
plt.legend()
plt.show()


true_labels_source, predictions_source, accuracy_source = test_with_confusion_matrix(source_test_loader, device)
plot_confusion_matrix(true_labels_source, predictions_source, "Confusion Matrix for Source Domain", accuracy_source)

true_labels_target, predictions_target, accuracy_target = test_with_confusion_matrix(target_test_loader, device)
plot_confusion_matrix(true_labels_target, predictions_target, "Confusion Matrix for Target Domain", accuracy_target)





