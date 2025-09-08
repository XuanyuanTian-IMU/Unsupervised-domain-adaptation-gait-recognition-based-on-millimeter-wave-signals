function[gait] = Adaptive_Segmentation(B, Tf, vres, ADC_Samples, Toc)
%% 矩阵加载
M3 = B;
%% 计时
seg_times = zeros(1, 1);  % 存每次分割耗时
tic;  % 开始计时

M3=M3/max(max(M3));
M3(M3<0.006)=0; % 将能量残余消除的阈值0.006
% 初始化存储每列最大能量点的位置的矩阵
Max = zeros(size(M3));
[maxValues, maxIndices] = max(M3);

for i = 1: size(M3, 2)
    Max(maxIndices(i), i) = maxValues(i);
end
%% 最高能量点绘图
[xN,yN]=size(Max);
doppler_MEP =  vres*linspace(-xN/2,xN/2,xN);
time_MEP = Tf*linspace(0,yN,yN)/ADC_Samples;
[row, col] = find(Max);

figure;
mesh(time_MEP, doppler_MEP, Max);
view(2);
xlabel('Time/s');
ylabel('Doppler/Hz');
title('最大能量点');
xlim([1, time_MEP(1,end)]);
ylim([doppler_MEP(1), -doppler_MEP(1)]);

figure;
scatter(time_MEP(col), doppler_MEP(row), 1, 'r', 'filled');
xlabel('Time/s');
ylabel('Doppler/Hz');
title('能量点散点图');
xlim([0, time_MEP(1,end)]);
ylim([doppler_MEP(1), -doppler_MEP(1)]);

%% 拟合曲线
X = time_MEP(col);  % 输入特征
Y = doppler_MEP(row);  % 输出目标
% 将数据组合成矩阵
data = [X(:), zeros(size(X(:)))];  % 第二列初始化为0
% 选择K近邻的数量
k = 40;
% 训练K近邻模型
knnModel = fitcknn(data, Y, 'NumNeighbors', k);
% 预测曲线上的点并且存在fitdata中
fitTime = linspace(min(X), max(X), 400)'; 
fitData = [fitTime, predict(knnModel, [fitTime, zeros(size(fitTime))])];
% 对fitdata中的多普勒信息进行SG平滑处理
smoothedDoppler = sgolayfilt(fitData(:, 2), 30, 121);



%% 切割点寻找 - 先找波峰波谷，再用斜率筛选
% 设定斜率范围
% positive_slope_threshold_1 = 0;   % 正斜率下限
% positive_slope_threshold_2 = 10;   % 正斜率上限
% negative_slope_threshold_1 = -10;   % 负斜率下限
% negative_slope_threshold_2 = 0;   % 负斜率上限
% 设置波峰正负斜率的阈值范围(间隔1点时[0.69,1.72],[-1.79，-0.59]；间隔2点时[0.45,1.15],[-1.20,-0.39])
positive_slope_threshold_1 = 0.69;   % 正斜率下限
positive_slope_threshold_2 = 1.72;   % 正斜率上限
negative_slope_threshold_1 = -1.79;   % 负斜率下限
negative_slope_threshold_2 = -0.59;   % 负斜率上限
% 设置波谷的正负斜率阈值范围
left_slope_threshold_lower = 0;   % 左侧斜率下限（负斜率）
left_slope_threshold_upper = 10;   % 左侧斜率上限（负斜率）
right_slope_threshold_lower = 0;  % 右侧斜率下限（正斜率）
right_slope_threshold_upper = 10;  % 右侧斜率上限（正斜率）

[~, locs_pks] = findpeaks(smoothedDoppler);
[~, locs_valleys] = findpeaks(-smoothedDoppler);

% 初始化筛选后的索引
peakIndices = [];
valleyIndices = [];

% 处理波峰
for i = 1:length(locs_pks)
    peak_idx = locs_pks(i);
    
    % 计算左侧和右侧斜率
    if peak_idx > 2 && peak_idx < length(smoothedDoppler)-2  % 确保不越界
        slope_left = (smoothedDoppler(peak_idx) - smoothedDoppler(peak_idx-3)) / ...
                     (fitTime(peak_idx) - fitTime(peak_idx-2));
        slope_right = (smoothedDoppler(peak_idx+3) - smoothedDoppler(peak_idx)) / ...
                      (fitTime(peak_idx+2) - fitTime(peak_idx));
%           % 输出每个波峰的左右斜率
%         fprintf('Peak %d: Left Slope = %.3f, Right Slope = %.3f\n', peak_idx, slope_left, slope_right);
        
        % 绝对值处理，因为只关心斜率大小
%         slope_left = abs(slope_left);
%         slope_right = abs(slope_right);
        
        % 仅保留左侧斜率为正、右侧斜率为负，且都在阈值范围内的波峰
        if (slope_left > positive_slope_threshold_1 && slope_left < positive_slope_threshold_2) && ...
           (slope_right > negative_slope_threshold_1 && slope_right < negative_slope_threshold_2)
            peakIndices = [peakIndices; peak_idx];
        end
    end
end

% 处理波谷
for i = 1:length(locs_valleys)
    valley_idx = locs_valleys(i);
    
    % 计算左侧和右侧斜率
    if valley_idx > 2 && valley_idx < length(smoothedDoppler)-2  % 确保不越界
        slope_left = (smoothedDoppler(valley_idx) - smoothedDoppler(valley_idx-2)) / ...
                     (fitTime(valley_idx) - fitTime(valley_idx-2));
        slope_right = (smoothedDoppler(valley_idx+3) - smoothedDoppler(valley_idx)) / ...
                      (fitTime(valley_idx+2) - fitTime(valley_idx));
%          % 输出每个波谷的左右斜率
%         fprintf('Valley %d: Left Slope = %.3f, Right Slope = %.3f\n', valley_idx, slope_left, slope_right);
        
        % 绝对值处理：注意左侧斜率应为负值，右侧斜率应为正值
        slope_left = abs(slope_left);   % 这里保留了负值信息，但是通过阈值来确保是负斜率
        slope_right = abs(slope_right); % 这里保留了正值信息，但是通过阈值来确保是正斜率
        
        % 仅保留左右斜率都在范围内的波谷
        if (slope_left > left_slope_threshold_lower && slope_left < left_slope_threshold_upper) && ...
           (slope_right > right_slope_threshold_lower && slope_right < right_slope_threshold_upper)
            valleyIndices = [valleyIndices; valley_idx];
        end
    end
end
%% 标准差阈值
% start_index = peakIndices(1);  % 从第一个波峰开始
% peak_counter = 1;  % 波峰计数器
std_threshold = 0.05;  % DTW相似性阈值
length_threshold = 10;  % 这个值根据你的数据需要调整

function valid_cycles = check_valid_cycle(period, next_periods, std_threshold, length_threshold, i)
    % 计算当前周期的均值和标准差
    period_mean = mean(period);
    period_std = std(period);
    fprintf('第%d个周期的均值差异为：%.4f, 标准差差异为：%.4f\n', i, period_mean, period_std);
    % 用于保存各周期差异的数组
    period_std_values = [];  
    mean_diff_values = [];
    std_diff_values = [];
    length_diff_values = [];
    
    for k = 1:length(next_periods)
        % 计算下一个周期的均值和标准差
        next_period = next_periods{k};
        next_period_mean = mean(next_period);
        next_period_std = std(next_period);
        
        % 计算与当前周期均值的差异
        mean_diff = abs(period_mean - next_period_mean);
        std_diff = abs(period_std - next_period_std);
        
        % 计算周期长度的差异
        length_diff = abs(length(period) - length(next_period));
        
        % 输出均值和标准差差异，以及周期长度差异
        fprintf('第%d个周期与第%d个周期的均值差异为：%.4f, 标准差差异为：%.4f, 周期长度差异为：%.4f\n', i, i+k, mean_diff, std_diff, length_diff);
        
        % 保存当前周期的标准差值以及其他差异
        period_std_values = [period_std_values, next_period_std];  % 将每个周期的标准差存入数组
        mean_diff_values = [mean_diff_values, mean_diff];  % 将每个周期的均值差异存入数组
        std_diff_values = [std_diff_values, std_diff];  % 将每个周期的标准差差异存入数组
        length_diff_values = [length_diff_values, length_diff];  % 将每个周期的长度差异存入数组
    end
    if all(std_diff_values < std_threshold)
        fprintf('该周期为合格周期');
        valid_cycles = 1;  % 设置为有效周期
    else
        fprintf('该周期为不合格周期');
        valid_cycles = 0;
    end
end


% 遍历所有可能的周期
for i = 1:length(peakIndices)-3  % 遍历每个周期，直到倒数第三个波峰
    % 判断是否可以访问到下一个周期的数据
    if i+4 > length(peakIndices)
        break;  % 如果索引超出范围，退出循环
    end
    
    % 取出当前周期和下一个周期的数据
    period1 = fitTime(peakIndices(i):peakIndices(i+1));  % 第一个周期，period1是一个向量，包含了peakIndices(i):peakIndices(i+1)之间的所有数据点
    period2 = fitTime(peakIndices(i+1):peakIndices(i+2));  % 第二个周期
    period3 = fitTime(peakIndices(i+2):peakIndices(i+3));  % 第三个周期
    period4 = fitTime(peakIndices(i+3):peakIndices(i+4));  % 第四个周期
    
    fprintf('第一个周期的长度: %d\n', length(period1));
    fprintf('第二个周期的长度: %d\n', length(period2));
    fprintf('第三个周期的长度: %d\n', length(period3));
    fprintf('第四个周期的长度: %d\n', length(period4));
    
    % 创建一个包含后续三个周期的cell数组
    next_periods = {period2, period3, period4};
    
    % 检查当前周期是否合格
    fprintf('正在比较周期 %d 与后续周期的相似度:\n', i);
    flag = check_valid_cycle(period1, next_periods, std_threshold, length_threshold, i);

    % 如果当前周期有效，则记录起始点并退出循环
    if flag == 1  % 如果返回的是true，表示周期有效
        fprintf('找到有效周期，起始点为：%d\n', peakIndices(i));  % 输出当前周期的起始点，即波峰位置
        peak_counter = i;  % 当前波峰是第几个
        break;  % 找到合适的起始点后退出循环
    end
end


%% 分割点确定
start_index = peakIndices(i);  % 从第一个波峰开始
% 输出当前是第几个峰值点
disp(['当前是第 ' num2str(peak_counter) ' 个峰值点。']);
% 查找最终确定下来的峰值点在原始峰值列表中的位置
final_peak_index = find(peakIndices == start_index);

% 将最终确定的峰值点的索引赋值给num_point
num_point = final_peak_index;

% 输出最终确定下来的峰值点是第几个
disp(['最终确定下来的峰值点是第 ' num2str(num_point) ' 个。']);

% SegPeakIndices = startPeakIndex;

% 绘制散点、K近邻拟合曲线和SG平滑曲线
figure;
scatter(X, Y, 1, 'r', 'filled');
hold on;
plot(fitData(:, 1), fitData(:, 2), 'b-', 'LineWidth', 2);
plot(fitTime, smoothedDoppler, 'g-', 'LineWidth', 2);
scatter(fitTime(peakIndices), smoothedDoppler(peakIndices), 20, 'k', 'filled');  % 标记波峰点
scatter(fitTime(valleyIndices), smoothedDoppler(valleyIndices), 20, 'k', 'filled');  % 标记波谷点
scatter(fitTime(SegPeakIndices), smoothedDoppler(SegPeakIndices), 20, 'r', 'filled');  % 标记切割点
xlabel('Time/s');
ylabel('Doppler/Hz');
title('K近邻拟合曲线和SG平滑曲线');
xlim([0, time_MEP(1,end)]);
ylim([doppler_MEP(1), -doppler_MEP(1)]);
legend('散点', 'K近邻拟合曲线', 'SG平滑曲线', '导数接近零的波峰点', '导数接近零的波谷点', '切割点');
hold off;

%% 散点位置寻找
origin_point = peakIndices(num_point);
origin_col = fitTime(origin_point); % fitTime向量中提取与seg_1索引相对应的列索引，目前的索引是乘时长的索引
origin_row = smoothedDoppler(origin_point); % fitTime向量中提取与seg_1索引相对应的行索引
disp(['origin_col:', num2str(origin_col)]);
disp(['origin_row:', num2str(origin_row)]);

% 计算目标列索引与所有列索引的差值
col3_diff = abs(X - origin_col);

% 找到差值的绝对值最小的位置
closest_col3_index = find(col3_diff == min(col3_diff));

% 获取最接近的散点坐标
segpoint_X = X(closest_col3_index);
segpoint_Y = Y(closest_col3_index);
disp(['segpoint_X: ' num2str(segpoint_X)]);
disp(['segpoint_Y: ' num2str(segpoint_Y)]);
% 在原始散点中查找匹配的索引
index_of_segpoint = find(X == segpoint_X & Y == segpoint_Y);
disp(['segpoint 位于原始散点中的第 ' num2str(index_of_segpoint) ' 个点。']);


% 绘制原始散点图
figure;
scatter(X, Y, 1, 'r', 'filled');
hold on;
scatter(fitTime(SegPeakIndices), smoothedDoppler(SegPeakIndices), 20, 'r', 'filled');  % 标记切割点
scatter(segpoint3_X, segpoint3_Y, 20, 'b', 'filled'); % 标注原始切割点
hold off;
xlabel('Time/s');
ylabel('Doppler/Hz');
title('原始散点图与最近点标注');
xlim([0, time_MEP(1,end)]);
ylim([doppler_MEP(1), -doppler_MEP(1)]);


%% 规律性分割
rows_to_extract_1 = 501:670; % 上半
% 第一段步态 
% 限制矩阵在这两个索引之间的图案 3秒是11418个chirp
start_index_1 = round(segpoint_X / Toc); %Toc=0.00026275
end_index_1 = start_index_1 + 11418;
subMatrix_1 = M3(rows_to_extract_1, start_index_1:end_index_1);
% subMatrix = M3(:, 1:start_index);
% disp(['subMatrix_1:', num2str(size(subMatrix_1, 1)),'*', num2str(size(subMatrix_1, 2))]);
% disp(['start_index_1:', num2str(start_index_1)]);

[xS,yS]=size(subMatrix_1);
doppler_seg =  vres*linspace(-xS/2,xS/2,xS);
time_seg = Tf*linspace(0,yS,yS)/ADC_Samples;

% 绘制图像
figure;
colormap(jet); 
mesh(time_seg, doppler_seg, abs(subMatrix_1));
view(2); % 2D视图
% xlabel('Time/s');
% ylabel('Doppler/Hz');
% title('第一个分割图');
xlim([0, time_seg(1,end)]);
ylim([min(doppler_MEP), max(doppler_MEP)]);
axis equal;
% 取消绘制X轴和Y轴的刻度线
set(gca, 'XTick', [], 'YTick', []);
% 指定文件夹和文件名 
folder_path = '第一个子谱图输出路径';
file_name = sprintf('%s_%d.jpg', current_file_name, 1); % 拼接文件名
% 保存图像到指定文件夹
saveas(gcf, fullfile(folder_path, file_name));
close(gcf);

% 第二段步态
target_index_2 = (end_index_1 + 1902) * Toc; % 找到拟合曲线上0.5s后的目标列索引
% disp(['target_index_2:', num2str(target_index_2)]);
% 计算与目标列索引的差值
columnDifferences_2 = abs(X - target_index_2);
% 找到差值的绝对值最小的位置
closestColumnIndex_2 = columnDifferences_2 == min(columnDifferences_2);
% 获取到最近的原始散点X坐标
nearestX_2 = X(closestColumnIndex_2);
% disp(['nearestX:', num2str(nearestX_2)]);
% 计算与目标列索引的差值
differences_2 = abs(fitTime(peakIndices) - nearestX_2);
% 找到差值的最小位置
closestPeakIndex_2 = find(differences_2 == min(differences_2));
% 获取最接近点的坐标
nearestPeakTime_2 = fitTime(peakIndices(closestPeakIndex_2));
nearestPeakDoppler_2 = smoothedDoppler(peakIndices(closestPeakIndex_2));
disp(['第二个峰值点横坐标:', num2str(nearestPeakTime_2)]);
disp(['第二个峰值点纵坐标:', num2str(nearestPeakDoppler_2)]);
% 计算目标列索引与所有列索引的差值
second_col_diff = abs(X - nearestPeakTime_2);
% 找到差值的绝对值最小的位置
closest_second_col_diff = second_col_diff == min(second_col_diff);
% 获取最接近散点的坐标
segpoint_second_X = X(closest_second_col_diff);
start_index_2 = round(segpoint_second_X / Toc); %Toc=0.00026275
end_index_2 = start_index_2 + 11418;
subMatrix_2 = M3(rows_to_extract_1, start_index_2:end_index_2);
% disp(['start_index_2:', num2str(start_index_2)]);
% disp(['subMatrix_2:', num2str(size(subMatrix_2, 1)),'*', num2str(size(subMatrix_2, 2))]);

[xS,yS]=size(subMatrix_2);
doppler_seg =  vres*linspace(-xS/2,xS/2,xS);
time_seg = Tf*linspace(0,yS,yS)/ADC_Samples;

% 绘制图像
figure;
colormap(jet); 
mesh(time_seg, doppler_seg, abs(subMatrix_2));
view(2); % 2D视图
% xlabel('Time/s');
% ylabel('Doppler/Hz');
% title('第二个分割图');
xlim([0, time_seg(1,end)]);
ylim([min(doppler_MEP), max(doppler_MEP)]);
axis equal;
% 取消绘制X轴和Y轴的刻度线
set(gca, 'XTick', [], 'YTick', []);
% 指定文件夹和文件名
folder_path = '第二个子谱图的路径';
file_name = sprintf('%s_%d.jpg', current_file_name, 2); % 拼接文件名
% 保存图像到指定文件夹
saveas(gcf, fullfile(folder_path, file_name));
close(gcf);

% 第三段步态
target_index_3 = (end_index_2 + 1902) * Toc; % 找到拟合曲线上0.5s后的目标列索引
disp(['target_index_3:', num2str(target_index_3)]);
% 计算与目标列索引的差值
columnDifferences_3 = abs(X - target_index_3);
% 找到差值的绝对值最小的位置
closestColumnIndex_3 = columnDifferences_3 == min(columnDifferences_3);
% 获取到最近的原始散点X坐标
nearestX_3 = X(closestColumnIndex_3);
disp(['nearestX:', num2str(nearestX_3)]);
% 计算与目标列索引的差值
differences_3 = abs(fitTime(peakIndices) - nearestX_3);
% 找到差值的最小位置
closestPeakIndex_3 = find(differences_3 == min(differences_3));
% 获取最接近点的坐标
nearestPeakTime_3 = fitTime(peakIndices(closestPeakIndex_3));
nearestPeakDoppler_3 = smoothedDoppler(peakIndices(closestPeakIndex_3));
disp(['第三个峰值点横坐标:', num2str(nearestPeakTime_3)]);
disp(['第三个峰值点纵坐标:', num2str(nearestPeakDoppler_3)]);
% 计算目标列索引与所有列索引的差值
third_col_diff = abs(X - nearestPeakTime_3);
% 找到差值的绝对值最小的位置
closest_third_col_diff = third_col_diff == min(third_col_diff);
% 获取最接近散点的坐标
segpoint_third_X = X(closest_third_col_diff);
start_index_3 = round(segpoint_third_X / Toc); %Toc=0.00026275
end_index_3 = start_index_3 + 11418;
subMatrix_3 = M3(rows_to_extract_1, start_index_3:end_index_3);
% disp(['start_index_3:', num2str(start_index_3)]);
disp(['subMatrix_3:', num2str(size(subMatrix_3, 1)),'*', num2str(size(subMatrix_3, 2))]);
[xS,yS]=size(subMatrix_3);
doppler_seg =  vres*linspace(-xS/2,xS/2,xS);
time_seg = Tf*linspace(0,yS,yS)/ADC_Samples;

% 绘制图像
figure;
colormap(jet); 
mesh(time_seg, doppler_seg, abs(subMatrix_3));
view(2); % 2D视图
% xlabel('Time/s');
% ylabel('Doppler/Hz');
% title('第三个分割图');
xlim([0, time_seg(1,end)]);
ylim([min(doppler_MEP), max(doppler_MEP)]);
axis equal;
% 取消绘制X轴和Y轴的刻度线
set(gca, 'XTick', [], 'YTick', []);
% 指定文件夹和文件名
folder_path = '第三段子谱图的保存路径'; 
file_name = sprintf('%s_%d.png', current_file_name, 3); % 拼接文件名
% 保存图像到指定文件夹
saveas(gcf, fullfile(folder_path, file_name));
close(gcf);
seg_times(1) = toc;   % 记录第二段耗时

%% 统计平均分割耗时
disp('一致性分割分割耗时:');
disp(seg_times);

gait = subMatrix_1;
end
