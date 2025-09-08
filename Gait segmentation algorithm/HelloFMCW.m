%% 参数配置
clc;
clear all;
close all;
c=3e8; % 光速
fc=77e9; % 载波频率，目前设备为77GHz
lamda=c/fc;
Tf=67e-3;% 一帧信号的持续时间
SFrequency_Slope=57.984e12;% 频率斜率
Sample_Rate=6.2e6;% 采样率
ADC_Samples=256;% 拟数字转换器（ADC）的采样点数
chirpNumbers=255;% 扫描周期数
Toc = Tf/chirpNumbers;% 一个Chirp的时间
frameNumbers=120;% 帧数
nTx=4;% 接收天线
deltaF=(ADC_Samples/Sample_Rate)*SFrequency_Slope; % 带宽
vres=lamda/(4*Tf);% 多普勒分辨率
Range_Solution=c/(2*deltaF); % 距离分辨率
MAXRange = Range_Solution * ADC_Samples / 2; % 最大可分辨距离
%% 多普勒谱图
% A = NTxRawdata(ADC_Samples,chirpNumbers,frameNumbers,'120F(1).bin',1);% 1根发射天线
% B = doppler(A, ADC_Samples,  Tf, vres, Range_Solution); 
% Adaptive_Segmentation(B, Tf, vres, ADC_Samples, Toc);
%% 一致性循环切割
% 指定文件夹路径
folder_path = '.bin文件的路径';

% 获取文件夹中的所有.bin文件列表
file_list = dir(fullfile(folder_path, '*.bin'));

% 循环处理每个文件 
for file_idx = 1:length(file_list)
    % 构建当前文件的完整路径
    current_file_path = fullfile(folder_path, file_list(file_idx).name);
    % 使用NTxRawdata处理当前文件
    A = NTxRawdata(ADC_Samples, chirpNumbers, frameNumbers, current_file_path, 1);
    current_file_name = file_list(file_idx).name;
    B = doppler(A, ADC_Samples,  Tf, vres, current_file_name);
    Adaptive_Segmentation(B, Tf, vres, ADC_Samples, Toc);
end