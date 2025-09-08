from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import numpy as np
import matplotlib.pyplot as plt
import torch
import seaborn as sns
import os
from torchvision import models
from PIL import Image
from torchvision import transforms
from CNN import ConcatenatedDataset
from torchvision.models import resnet18, ResNet18_Weights
from scipy.spatial.distance import jensenshannon
from sklearn.preprocessing import StandardScaler
from matplotlib.font_manager import FontProperties

# Set environment variable for MKL
os.environ["OMP_NUM_THREADS"] = "2"


# 加载预训练的 ResNet18 模型
model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model.eval()  # 设置为评估模式

# 定义图像的转换操作
transform = transforms.Compose([
    transforms.Resize((534, 680)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# 初始化数据集
dataset = ConcatenatedDataset(
    source_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\source_domain",
    target_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\target_domain",
    augmented_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\augmented_dataset",
    transform=transform
)

# 从数据集中提取源域和目标域的图像路径
sample_source = dataset.source_images
sample_target = dataset.target_images

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)  # 将模型转移到正确的设备上

# 定义特征提取函数
def extract_features(image_paths):
    # 确保模型在不计算梯度的环境下运行
    with torch.no_grad():
        features = []
        for path in image_paths:
            image = Image.open(path).convert('RGB')
            image = transform(image).unsqueeze(0)  # 添加批次维度
            if torch.cuda.is_available():
                image = image.cuda()  # 如果有CUDA，使用GPU处理
            output = model(image)
            features.append(output.cpu().numpy())  # 存储特征并转换为NumPy数组
        return np.vstack(features)  # 将特征列表堆叠为一个数组

# 假设 extract_features 已经定义并返回numpy数组
# 提取特征
source_features = extract_features(sample_source)
target_features = extract_features(sample_target)



def calculate_js_divergence(source_features, target_features):
    # 计算两个域在特征空间中的分布
    source_hist, _ = np.histogram(source_features, bins=50, range=(source_features.min(), source_features.max()),
                                  density=True)
    target_hist, _ = np.histogram(target_features, bins=50, range=(target_features.min(), target_features.max()),
                                  density=True)

    # 计算 Jensen-Shannon divergence
    js_divergence = jensenshannon(source_hist, target_hist)
    return js_divergence

js_div = calculate_js_divergence(source_features.flatten(), target_features.flatten())
print(f"Jensen-Shannon Divergence: {js_div}")


# 合并特征用于聚类
features = np.vstack((source_features, target_features))

# 应用K-means聚类
kmeans = KMeans(n_clusters=2, random_state=0).fit(features)

# 使用t-SNE进行降维以可视化
tsne = TSNE(n_components=2, perplexity=50, n_iter=1000, learning_rate=200)
tsne_results = tsne.fit_transform(features)

# 可视化
fig = plt.figure(figsize=(10, 5))
plt.scatter(tsne_results[:len(source_features), 0], tsne_results[:len(source_features), 1], c='#D77071', alpha=0.7,label='E1', marker='^')   # 源域
plt.scatter(tsne_results[len(source_features):, 0], tsne_results[len(source_features):, 1], c='#6888F5', alpha=0.7,label='E2')   # 目标域
# plt.title('t-SNE Visualization of Clustering')
plt.grid(color='gray', linestyle='-', linewidth=0.5, alpha=0.3)

# # 取消x轴和y轴的刻度
# plt.gca().set_xticks([])  # 取消x轴刻度
# plt.gca().set_yticks([])  # 取消y轴刻度
# 仅取消x轴和y轴的刻度值
plt.gca().set_xticklabels([])  # 取消x轴刻度值
plt.gca().set_yticklabels([])  # 取消y轴刻度值
# 设置刻度线向内
plt.gca().tick_params(direction='in', length=2, width=0.5, colors='black')

# 设置字体属性
font = FontProperties()
font.set_size('10')  # 字体大小
font.set_family('Times New Roman')  # 字体类型
# font.set_style('italic')  # 字体风格
# font.set_weight('bold')  # 字体粗细

# 应用字体属性到图例
plt.legend(prop=font)
# 保存图形为SVG
fig.savefig("E2E1.svg", format='svg')
plt.show()

'''
绘制密度散点图
'''
# # 创建一个绘图
# fig, ax = plt.subplots(figsize=(10, 5))
#
# # 绘制密度图
# sns.kdeplot(x=tsne_results[:len(source_features), 0], y=tsne_results[:len(source_features), 1],
#             cmap="Blues", fill=True, thresh=0, levels=100, alpha=0.7, label='E1', ax=ax)
# sns.kdeplot(x=tsne_results[len(source_features):, 0], y=tsne_results[len(source_features):, 1],
#             cmap="Reds", fill=True, thresh=0, levels=100, alpha=0.7, label='E2', ax=ax)
#
# # 设置图例和标题等
# ax.set_title('t-SNE Density Visualization of Clustering')
# font = FontProperties()
# font.set_size('10')  # 字体大小
# font.set_family('Times New Roman')  # 字体类型
# ax.legend(prop=font)
#
# # 保存图形为SVG
# fig.savefig("density_output.svg", format='svg')
# plt.show()

#
# def plot_feature_histograms(source_images, target_images):
#     # 计算平均像素值
#     source_means = torch.stack([img.mean() for img in source_images]).numpy()
#     target_means = torch.stack([img.mean() for img in target_images]).numpy()
#
#     plt.figure(figsize=(10, 6))
#     plt.hist(source_means, bins=30, alpha=0.5, label='Source Domain', color='red')
#     plt.hist(target_means, bins=30, alpha=0.5, label='Target Domain', color='blue')
#     plt.title('Comparison of Average Pixel Intensity')
#     plt.xlabel('Average Pixel Intensity')
#     plt.ylabel('Frequency')
#     plt.legend()
#     plt.show()
#
# # 提取平均像素值并绘制直方图
# # 注意：我们需要转换提取的特征回到图像域，这需要您根据实际情况调整
# plot_feature_histograms(torch.tensor(source_features), torch.tensor(target_features))

# def plot_feature_histograms(dataset):
#     source_features, target_features = [], []
#
#     for img_path in dataset.source_images:
#         img = Image.open(img_path).convert("RGB")
#         if dataset.transform:
#             img = dataset.transform(img)
#         source_features.append(torch.mean(img).item())
#
#     for img_path in dataset.target_images:
#         img = Image.open(img_path).convert("RGB")
#         if dataset.transform:
#             img = dataset.transform(img)
#         target_features.append(torch.mean(img).item())
#
#     plt.figure(figsize=(10, 6))
#     plt.hist(source_features, bins=30, alpha=0.5, label='Source Domain', color='red')
#     plt.hist(target_features, bins=30, alpha=0.5, label='Target Domain', color='blue')
#     plt.title('Comparison of Average Pixel Intensity')
#     plt.xlabel('Average Pixel Intensity')
#     plt.ylabel('Frequency')
#     plt.legend()
#     plt.show()
#
# plot_feature_histograms(dataset)




# # 加载预训练的 ResNet18 模型
# model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
# model.eval()  # 设置为评估模式
#
# # 定义图像的转换操作
# transform = transforms.Compose([
#     transforms.Resize((534, 680)),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# ])
#
# # 初始化数据集
# dataset = ConcatenatedDataset(
#     source_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\source_domain",
#     target_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\target_domain",
#     augmented_dir="E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\dateset\\gait\\augmented_dataset",
#     transform=transform
# )
#
# # 从数据集中提取源域和目标域的图像路径
# sample_source = dataset.source_images
# sample_target = dataset.target_images
#
# def extract_features(image_paths):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)
#     features = []
#     for path in image_paths:
#         image = Image.open(path).convert('RGB')
#         image = transform(image).unsqueeze(0)
#         if torch.cuda.is_available():
#             image = image.cuda()
#         with torch.no_grad():
#             output = model(image)
#         features.append(output.cpu().numpy())
#     return np.vstack(features)
#
# # 提取特征
# source_features = extract_features(sample_source)
# target_features = extract_features(sample_target)
#
# def calculate_js_divergence(source_features, target_features):
#     # 计算两个域在特征空间中的分布
#     source_hist, _ = np.histogram(source_features, bins=50, range=(source_features.min(), source_features.max()), density=True)
#     target_hist, _ = np.histogram(target_features, bins=50, range=(target_features.min(), target_features.max()), density=True)
#
#     # 计算 Jensen-Shannon divergence
#     js_divergence = jensenshannon(source_hist, target_hist)
#     return js_divergence
#
# js_div = calculate_js_divergence(source_features.flatten(), target_features.flatten())
# print(f"Jensen-Shannon Divergence: {js_div}")
#
# # 合并特征用于聚类
# features = np.vstack((source_features, target_features))
#
# # 使用t-SNE进行降维以可视化
# tsne = TSNE(n_components=2, perplexity=50, n_iter=1000, learning_rate=200)
# tsne_results = tsne.fit_transform(features)
#
# # 可视化
# fig, ax = plt.subplots(figsize=(10, 5))
# scatter_source = ax.scatter(tsne_results[:len(source_features), 0], tsne_results[:len(source_features), 1], c='red', label='E1', picker=True)
# scatter_target = ax.scatter(tsne_results[len(source_features):, 0], tsne_results[len(source_features):, 1], c='blue', label='E3', picker=True)
# ax.set_title('t-SNE Visualization of Clustering')
# ax.legend()
# # 保存图形为SVG
# fig.savefig("output.svg", format='svg')
#
# # 定义鼠标悬停事件处理函数
# annot = ax.annotate("", xy=(0, 0), xytext=(20, 20),
#                     textcoords="offset points",
#                     bbox=dict(boxstyle="round", fc="w"),
#                     arrowprops=dict(arrowstyle="->"))
# annot.set_visible(False)
#
# def update_annot(ind, scatter, texts):
#     pos = scatter.get_offsets()[ind["ind"][0]]
#     annot.xy = pos
#     text = "{}".format(" ".join([texts[n] for n in ind["ind"]]))
#     annot.set_text(text)
#     annot.get_bbox_patch().set_alpha(0.4)
#
# def hover(event):
#     vis = annot.get_visible()
#     if event.inaxes == ax:
#         cont_source, ind_source = scatter_source.contains(event)
#         cont_target, ind_target = scatter_target.contains(event)
#         if cont_source:
#             update_annot(ind_source, scatter_source, [os.path.basename(txt) for txt in sample_source])
#             annot.set_visible(True)
#             fig.canvas.draw_idle()
#         elif cont_target:
#             update_annot(ind_target, scatter_target, [os.path.basename(txt) for txt in sample_target])
#             annot.set_visible(True)
#             fig.canvas.draw_idle()
#         else:
#             if vis:
#                 annot.set_visible(False)
#                 fig.canvas.draw_idle()
#
# fig.canvas.mpl_connect("motion_notify_event", hover)
#
# plt.show()
#
# def plot_feature_histograms(dataset):
#     source_features, target_features = [], []  # 确保是两个列表
#
#     for img_path in dataset.source_images:
#         img = Image.open(img_path).convert("RGB")
#         if dataset.transform:
#             img = dataset.transform(img)
#         source_features.append(torch.mean(img).item())
#
#     for img_path in dataset.target_images:
#         img = Image.open(img_path).convert("RGB")
#         if dataset.transform:
#             img = dataset.transform(img)
#         target_features.append(torch.mean(img).item())
#
#     plt.figure(figsize=(10, 6))
#     plt.hist(source_features, bins=30, alpha=0.5, label='E2', color='red')
#     plt.hist(target_features, bins=30, alpha=0.5, label='E1', color='blue')
#     plt.title('Comparison of Average Pixel Intensity')
#     plt.xlabel('Average Pixel Intensity')
#     plt.ylabel('Frequency')
#     plt.legend()
#     plt.show()
#
# plot_feature_histograms(dataset)




