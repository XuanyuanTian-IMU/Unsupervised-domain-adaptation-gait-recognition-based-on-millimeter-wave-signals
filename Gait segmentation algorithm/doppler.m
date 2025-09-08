function [DP]=doppler(A, ADC_Samples,  Tf, vres, current_file_name)
    D = 2 * ADC_Samples - 1;
    Rawdata= A;
    kStep = 6;
    periodicity=67/(1e3);
    numChirpPerFrame = 255;
    T=periodicity/(numChirpPerFrame);%一个chirp的实际时间
    Range_FFT=[];
    M3=[];
    M5=[];
    M6=[];
for i=1:kStep:(size(Rawdata,2)-D)%目的是确保在循环中取到的数据块不会越界，即不会超过矩阵的列数。
    a=Rawdata(:,i+(0:(D-1)));
    win_range = hamming(size(a, 1));   
    a = (a).*(win_range*ones(1,size(a, 2)));%将子集数据与汉明窗口相乘。
    
%     disp('Matrix a size:');
%     disp(size(a));  % 输出矩阵a的维度256   511
    
    m1=size(a,1);
    m2=size(a,2);
    Range_FFT=fft(a); % 获得距离维FFT，FFT默认是从列维度进行
    
%     disp('Matrix Range_FFT size:');
%     disp(size(Range_FFT));  % 输出矩阵Range_FFT的维度   256   511
    
    Range_FFT_tf = Range_FFT.';
    
%     disp('Matrix Range_FFT_tf size:');
%     disp(size(Range_FFT_tf));  % 输出矩阵Range_FFT_tf的维度   511   256
    
    % M2=M2(floor(InitLoc/(Range_Solution))-5:floor(InitLoc/(Range_Solution))+10,:);
    %雷达信号处理中，可能会关注特定距离范围内的目标信息。
    % 通过选择频谱中的特定行，可以在频域上更精细地关注或过滤感兴趣的信号分量。     
    % M2 = M2(:,2:end) - M2(:,1:end-1); MTI消除零频率
    filteredRange_tf = zeros(size(Range_FFT_tf));
    Fs = 1/T; % 采样频率
    passbandFreqAnalog = 70; % 截止频率
    filterOrder = 2;  % 阶数越高，滤波器的陡峭度越高,能够更强烈地削弱不需要的频率成分
    passbandFreqDigital = passbandFreqAnalog / (Fs/2); % 归一化截止频率
    [b, a] = butter(filterOrder, passbandFreqDigital, 'high');
    
    for k = 1:size(Range_FFT_tf, 2)
        filteredRange_tf(:,k) = filter(b,a,Range_FFT_tf(:,k));
    end
    win_doppler = hamming(size(filteredRange_tf, 1));   
    filteredRange_tf = (filteredRange_tf).*(win_doppler*ones(1,size(filteredRange_tf, 2)));
    % 滤波数据dopplerFFT
    ButterDop_FFT=fftshift(fft(filteredRange_tf,2*m2), 1);
    
%     disp('Matrix ButterDop_FFT size:');
%     disp(size(ButterDop_FFT));  % 输出矩阵ButterDop_FFT的维度        1022         256

    %  range=linspace(0,m1*Range_Solution,My);
    ButterDop_FFT = abs(ButterDop_FFT);
    ButterDop_FFT=ButterDop_FFT-mean(mean(ButterDop_FFT));                                                                             
    M3(:,i)=sum(ButterDop_FFT,2);
    
%     disp('Matrix M3 size:');
%     disp(size(M3));  % 输出矩阵M3的维度
    
    % 原始数据dopplerFFT
    win = hamming(size(Range_FFT_tf, 1));   
    Range_FFT_tf = (Range_FFT_tf).*(win*ones(1,size(Range_FFT_tf, 2)));
    Doppler_FFT = fftshift(fft(Range_FFT_tf, 2*m2), 1);
    Doppler_FFT = abs(Doppler_FFT);
    Doppler_FFT=Doppler_FFT-mean(mean(Doppler_FFT));                                                                             
    M5(:,i)=sum(Doppler_FFT,2);
end

% 保存矩阵到文件
save('M3.mat', 'M3');
M6 = M3;
%% 滤波前矩阵设置
[xN,yN]=size(M5);
doppler_M5 =  vres*linspace(-xN/2,xN/2,xN);
time_M5 = Tf*linspace(0,yN,yN)/ADC_Samples;
M5(M5<0)=0;
M5=M5/max(max(M5));
M5=M5-mean(mean(M5));
%% 滤波后矩阵设置
[Mm,Nn]=size(M3);
% disp(['M3的大小为: ' num2str(Mm) ' 行, ' num2str(Nn) ' 列']);
doppler=  vres*linspace(-Mm/2,Mm/2,Mm);
time=Tf*linspace(0,Nn,Nn)/ADC_Samples;
M3(M3<0)=0;
M3=M3/max(max(M3));
M3=M3-mean(mean(M3));
%% 原始图像
figure;
mesh(time_M5, doppler_M5, abs(M5));
colormap(jet); 
view(2);
% xlabel('Time/s');
% ylabel('Doppler/Hz');
% title('滤波前的频谱图');
xlim([0, time_M5(1,end)]);
ylim([doppler_M5(1), -doppler_M5(1)]);
set(gca, 'XTick', [], 'YTick', []);
axis equal;
axis tight;
% 指定文件夹和文件名 
folder_path = 'XXX\XXX\XXX'; %更改为自己所需文件目录
file_name = sprintf('%s_%d.png', current_file_name, 1); % 拼接文件名
% 保存图像到指定文件夹
disp('保存滤波前谱图');
saveas(gcf, fullfile(folder_path, file_name));
close(gcf);

% 绘制滤波后的结果
figure;
mesh(time, doppler, abs(M3));
colormap(jet); 
view(2);
% xlabel('Time/s');
% ylabel('Doppler/Hz');
% title('高通滤波后的多普勒谱');
xlim([0, time(1,end)]);
ylim([doppler(1), -doppler(1)]);
set(gca, 'XTick', [], 'YTick', []);
axis equal;
axis tight;
% 指定文件夹和文件名 
folder_path = 'C:\Users\TXY\Desktop\小论文\步态分割代码\hello'; %更改为自己所需文件目录
file_name = sprintf('%s.png', 'ini'); % 拼接文件名
% 保存图像到指定文件夹
disp('保存滤波后谱图');
saveas(gcf, fullfile(folder_path, file_name));
close(gcf);

DP=M6;
end

