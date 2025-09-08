import cv2
import os
import numpy as np

# 设置文件夹路径
input_image_folder = 'E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\enhance\\input pictures'
output_noisy_folder = 'E:\\PyCharm2020\\PyCharm 2020.1\\Paper reproduction\\enhance\\output noisy pictures'

# 创建输出含噪声文件夹
if not os.path.exists(output_noisy_folder):
    os.makedirs(output_noisy_folder)

# 函数：向图像添加高斯噪声
def add_gaussian_noise(image, mean=0, std=50):
    '''
    向图像添加高斯噪声
    :param image: 原始图像
    :param mean: 噪声的均值
    :param std: 噪声的标准差
    :return: 带噪声的图像
    '''
    gaussian = np.random.normal(mean, std, image.shape)
    noisy_image = image + gaussian
    noisy_image = np.clip(noisy_image, 0, 255)  # 限制像素值必须在0-255之间
    return noisy_image.astype('uint8')

# 遍历要处理的图像文件夹中的图像
for filename in os.listdir(input_image_folder):
    if filename.endswith(".jpg"):  # 假设图像文件都是.jpg格式
        # 构建当前图像的完整路径
        current_image_path = os.path.join(input_image_folder, filename)

        # 读取当前图像
        current_image = cv2.imread(current_image_path)

        # 添加高斯噪声
        noisy_image = add_gaussian_noise(current_image)

        # 构建输出带噪声图像的文件名
        output_noisy_path = os.path.join(output_noisy_folder, f'{filename}_noisy.jpg')

        # 保存带噪声的图像
        cv2.imwrite(output_noisy_path, noisy_image)

        # 打印完成消息
        print(f"{filename} 噪声已添加并保存")

print("所有图像噪声添加完成")