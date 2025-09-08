# 导入库文件
import os
import torch
import random
import torch.nn as nn
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader  # 加载数据集
from torchvision import transforms  # 处理图像

torch.cuda.init()


## 加载训练集部分 ##
class ConcatenatedDataset(Dataset):
    def __init__(self, source_dir, target_dir, augmented_dir, transform=None):
        self.source_images, self.source_labels = self.load_images(source_dir, 'train_dataset')
        self.target_images, self.target_labels = self.load_images(target_dir, 'unlabeled_dataset')
        self.augmented_images, self.augmented_labels = self.load_images(augmented_dir, 'gait_train_dataset')
        self.transform = transform

        # 创建索引
        self.source_indices = list(range(len(self.source_images)))
        self.target_indices = list(range(len(self.target_images)))

        # 打乱源数据索引
        random.shuffle(self.source_indices)
        # 确保目标和增强数据索引对齐
        random.shuffle(self.target_indices)

    def load_images(self, directory, dataset_folder):
        images = []
        labels = []
        dataset_dir = os.path.join(directory, dataset_folder)
        for label_dir in sorted(os.listdir(dataset_dir)):
            class_dir = os.path.join(dataset_dir, label_dir)
            for file_name in sorted(os.listdir(class_dir)):
                file_path = os.path.join(class_dir, file_name)
                images.append(file_path)
                labels.append(int(label_dir))  # 存储每个图像对应的类别标签
        return images, labels

    def __len__(self):
        # 确保所有数据集大小相同
        return min(len(self.source_images), len(self.target_images), len(self.augmented_images))

    def __getitem__(self, idx):
        # 使用索引获取图像
        source_idx = self.source_indices[idx]
        target_idx = self.target_indices[idx]
        augmented_idx = self.target_indices[idx]  # 确保目标和增强数据使用相同索引

        source_image = Image.open(self.source_images[source_idx]).convert("RGB")
        target_image = Image.open(self.target_images[target_idx]).convert("RGB")
        augmented_image = Image.open(self.augmented_images[augmented_idx]).convert("RGB")

        source_label = self.source_labels[source_idx]
        target_label = self.target_labels[target_idx]
        augmented_label = self.augmented_labels[augmented_idx]

        # # 打印文件路径和标签
        # print(f"Source: {self.source_images[source_idx]}, Label: {self.source_labels[source_idx]}")
        # print(f"Target: {self.target_images[target_idx]}, Label: {self.target_labels[target_idx]}")
        # print(f"Augmented: {self.augmented_images[augmented_idx]}, Label: {self.augmented_labels[augmented_idx]}")

        if self.transform:
            source_image = self.transform(source_image)
            target_image = self.transform(target_image)
            augmented_image = self.transform(augmented_image)

        return (source_image, source_label), (target_image, target_label), (augmented_image, augmented_label)

# 定义转换
transform = transforms.Compose([
    transforms.Resize((534, 680)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 正式训练数据集
dataset = ConcatenatedDataset(
    source_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\source_domain",
    target_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\target_domain",
    augmented_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\augmented_dataset",
    transform=transform
)

# 走廊数据集
# dataset = ConcatenatedDataset(
#     source_dir="C:\\Users\\TXY\\Desktop\\走廊纯步态\\4F_labn\\source",
#     target_dir="C:\\Users\\TXY\\Desktop\\走廊纯步态\\4F_labn\\target",
#     augmented_dir="C:\\Users\\TXY\\Desktop\\走廊纯步态\\4F_labn\\augmented_dataset",
#     transform=transform
# )


# 纯步态数据集
# dataset = ConcatenatedDataset(
#     source_dir="C:\\Users\\TXY\\Desktop\\NewData\\一跨一\\源：4F\\4F_zz\\source",
#     target_dir="C:\\Users\\TXY\\Desktop\\NewData\\一跨一\\源：4F\\4F_zz\\target",
#     augmented_dir="C:\\Users\\TXY\\Desktop\\NewData\\一跨一\\源：4F\\4F_zz\\augmented_dataset",
#     transform=transform
# )



# 创建数据加载器
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# # 演示获取数据
# for source, target, augmented in dataloader:
#     print("Source Batch Shape:", source[0].shape)
#     print("Target Batch Shape:", target[0].shape)
#     print("Augmented Batch Shape:", augmented[0].shape)
#     break


## 加载测试集 ##

class TestDataset(Dataset):
    def __init__(self, data_dir, transform=None, dataset_type="train"):
        self.data_dir = os.path.join(data_dir, dataset_type)  # 根据类型选择子目录
        self.transform = transform
        self.data = []
        self.load_images()

    def load_images(self):
        for label_dir in sorted(os.listdir(self.data_dir)):
            class_dir = os.path.join(self.data_dir, label_dir)
            for file_name in sorted(os.listdir(class_dir)):
                file_path = os.path.join(class_dir, file_name)
                self.data.append((file_path, int(label_dir)))  # 假设目录名为标签

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path, label = self.data[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # # 打印图像路径和标签
        # print(f"Image Path: {image_path}, Label: {label}")
        return image, label


# 定义转换
transform = transforms.Compose([
    transforms.Resize((534, 680)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 正式训练测试集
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


# 走廊数据集
# source_test_dataset = TestDataset(
#     data_dir="C:\\Users\\TXY\\Desktop\\走廊纯步态\\4F_labn\\source",
#     transform=transform,
#     dataset_type="test_dataset_s"
# )
#
# target_test_dataset = TestDataset(
#     data_dir="C:\\Users\\TXY\\Desktop\\走廊纯步态\\4F_labn\\target",
#     transform=transform,
#     dataset_type="test_dataset_t"
# )

# #纯步态数据集
# source_test_dataset = TestDataset(
#     data_dir="C:\\Users\\TXY\\Desktop\\NewData\\一跨一\\源：4F\\4F_zz\\source",
#     transform=transform,
#     dataset_type="test_dataset_s"
# )
#
# target_test_dataset = TestDataset(
#     data_dir="C:\\Users\\TXY\\Desktop\\NewData\\一跨一\\源：4F\\4F_zz\\target",
#     transform=transform,
#     dataset_type="test_dataset_t"
# )

# 创建数据加载器
source_test_loader = DataLoader(source_test_dataset, batch_size=4, shuffle=True)
target_test_loader = DataLoader(target_test_dataset, batch_size=4, shuffle=True)
# # 演示获取数据
# for images, labels in source_test_loader:
#     print("Source Test Batch Shape:", images.shape)
#     break
#
# for images, labels in target_test_loader:
#     print("Target Test Batch Shape:", images.shape)
#     break

# 打印各数据集大小
print("源域数据数量:", len(dataset.source_images))
print("目标域数据数量:", len(dataset.target_images))
print("增强数据数量:", len(dataset.augmented_images))
print("源域测试数据数量:", len(source_test_dataset))
print("目标域测试数量:", len(target_test_dataset))


# 定义设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


## 网络搭建部分 ##

class CNNWithGRU(nn.Module):
    def __init__(self, num_classes):
        super(CNNWithGRU, self).__init__()

        self.conv1 = nn.Sequential(  # 定义了一个卷积层，输入通道为3，卷积核大小为5*5，步长为1，填充为2；然后输入批归一化进行归一化处理；之后进入2*2最大池化层
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),  # 批归一化对卷积层输出进行批归一化处理，故归一化层的参数数量必须与卷积层输出通道数一致
            nn.MaxPool2d(kernel_size=2)
        )
        self.flatten = nn.Flatten()  # 定义一个展平层，将三维的特征图展平成C×H×W长度的一维向量
        self.fc1 = nn.Linear(32 * 267 * 340, 256) # 线性全连接层将输入的展平层向量大小映射为一个128维的特征向量
        self.fc2 = nn.Linear(256, 128)
        # self.fc3 = nn.Linear(hidden_size2, out_features=num_classes2)
        self.fc3 = nn.Linear(128, out_features=num_classes)
        self.ReLU = nn.ReLU()
        self.gru = nn.GRU(input_size=128, hidden_size=128, num_layers=2, batch_first=True)
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.5)
        self.dropout3 = nn.Dropout(0.5)
        self.to(device)


    def forward(self, x):
        x = self.conv1(x)
        x = self.ReLU(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.ReLU(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.ReLU(x)
        x = self.dropout2(x)
        x = x.view(x.size(0), -1, 128)
        gru_output, _ = self.gru(x)
        gru_output_last = gru_output[:, -1, :] # 选择最后一个时间步的隐藏状态
        x = self.dropout3(gru_output_last)
        output = self.fc3(x)
        return output

# class DeeperCNNWithGRU(nn.Module):
#     def __init__(self, num_classes):
#         super(DeeperCNNWithGRU, self).__init__()
#
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=1, padding=2),
#             nn.BatchNorm2d(32),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2)
#         )
#         self.conv2 = nn.Sequential(
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2)
#         )
#         self.conv3 = nn.Sequential(
#             nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2),
#             nn.BatchNorm2d(128),
#             nn.ReLU(),
#             nn.MaxPool2d(kernel_size=2)
#         )
#
#         self.flatten = nn.Flatten()
#         self.fc1 = nn.Linear(718080, 512)  # 根据前面卷积层输出的尺寸调整这里的输入大小
#         self.fc2 = nn.Linear(512, 256)
#         self.fc3 = nn.Linear(256, 128)
#         self.fc4 = nn.Linear(128, num_classes)
#
#         self.gru = nn.GRU(input_size=128, hidden_size=128, num_layers=3, batch_first=True)  # 增加GRU的层数
#
#         self.dropout1 = nn.Dropout(0.5)
#         self.dropout2 = nn.Dropout(0.5)
#         self.dropout3 = nn.Dropout(0.5)
#         self.dropout4 = nn.Dropout(0.5)
#
#     def forward(self, x):
#         x = self.conv1(x)
#         x = self.conv2(x)
#         x = self.conv3(x)
#         x = self.flatten(x)
#         x = self.fc1(x)
#         x = F.relu(x)
#         x = self.dropout1(x)
#         x = self.fc2(x)
#         x = F.relu(x)
#         x = self.dropout2(x)
#         x = self.fc3(x)
#         x = F.relu(x)
#         x = self.dropout3(x)
#         x = x.view(x.size(0), -1, 128)
#         gru_output, _ = self.gru(x)
#         gru_output_last = gru_output[:, -1, :]  # 选择最后一个时间步的隐藏状态
#         x = self.dropout4(gru_output_last)
#         output = self.fc4(x)
#         return output
