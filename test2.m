clear;
clc;
load features.mat;

% 每个人 每个通道内进行实验
for c = 1 : 5
    X = [];
    Y = [];
    for s = 1 : 27
        X = [X;[features{s,c}.tsmfe , features{s,c}.hwfe , features{s,c}.fe]];
        Y = [Y;LABELS{s,c};];
    end
    r(:,c) = svm_sequential_cv2(X,Y,27)*100;
end
% % 通道名称
channelNames = {'AF3', 'T7', 'Pz', 'T8', 'AF4'};

% 初始化结果存储单元格数组
results = cell(27, 3);

for i = 1:27
    % 获取第 i 个人 5 个通道的数据
    personData = r(i, :);
    % 找出最大值所在索引
    [maxValue, maxIndex] = max(personData);
    % 计算准确率（这里假设数据本身是类似准确率的数值，直接取最大值对应的作为最佳通道准确率 ）
    accuracy = maxValue;
    % 存储结果，S 编号、准确率、通道名称
    results{i, 1} = sprintf('S%d', i);
    results{i, 2} = sprintf('%.2f%%', accuracy);
    results{i, 3} = channelNames{maxIndex};
end