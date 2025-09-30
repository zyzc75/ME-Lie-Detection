clear;
clc;
load features.mat;

% 定义要分析的通道（1、3、5号通道）
selectedChannels = [1, 3, 5];
% 通道名称
channelNames = {'AF3', 'T7', 'Pz', 'T8', 'AF4'};
selectedChannelNames = channelNames(selectedChannels);

% 生成所有可能的两两组合（1&3, 1&5, 3&5）
combinations = nchoosek(selectedChannels, 2);
numCombinations = size(combinations, 1);
combinationNames = cell(numCombinations, 1);

% % 为每个组合创建名称（如"AF3+Pz"）
% for i = 1:numCombinations
%     combinationNames{i} = [selectedChannelNames(i(1)) '+' selectedChannelNames(i(2))];
% end

% 初始化结果存储：27个人 × 3种组合（每次留一个人作为测试集）
r = zeros(27, numCombinations);

% 对每种通道组合进行实验
for comb = 1 : numCombinations
    % 获取当前组合的两个通道
    c1 = combinations(comb, 1);
    c2 = combinations(comb, 2);
    
    % 合并所有被试者的这两个通道的特征
    X = [];
    Y = [];
    for s = 1 : 27
        % 每个通道的特征：tsmfe + hwfe + fe
        feat1 = [features{s,c1}.tsmfe, features{s,c1}.hwfe, features{s,c1}.fe];
        feat2 = [features{s,c2}.tsmfe, features{s,c2}.hwfe, features{s,c2}.fe];
        
        % 合并两个通道的特征（横向拼接）
        combinedFeat = [feat1, feat2];
        
        % 累积所有被试者的数据
        X = [X; combinedFeat];
        Y = [Y; LABELS{s,c1}];  % 假设两个通道标签相同
    end
    
    % 进行留一法交叉验证（27折，每次留1人作为测试集）
    % 结果存储在对应列，每行代表对应被试者作为测试集时的准确率
    r(:, comb) = svm_sequential_cv2(X, Y, 27) * 100;
    fprintf('已完成通道组合 %s 的分析\n', combinationNames{comb});
end

% 初始化结果存储单元格数组
% 列：被试者编号、各组合准确率、个人最佳组合
results = cell(28, numCombinations + 2);

% 填充表头
results{1, 1} = '被试者';
for comb = 1:numCombinations
    results{1, comb + 1} = combinationNames{comb};
end
results{1, numCombinations + 2} = '个人最佳组合';

% 填充每个被试者作为测试集时的结果
for i = 1:27
    results{i + 1, 1} = sprintf('S%d', i);
    
    % 填充各组合准确率
    for comb = 1:numCombinations
        results{i + 1, comb + 1} = sprintf('%.2f%%', r(i, comb));
    end
    
    % 找出该被试者作为测试集时的最佳组合
    [maxValue, maxIndex] = max(r(i, :));
    results{i + 1, numCombinations + 2} = combinationNames{maxIndex};
end

% 计算每种组合的平均准确率
meanAccuracy = mean(r, 1);

% % 添加平均结果行
% results{28, 1} = '平均值';
% for comb = 1:numCombinations
%     results{28, comb + 1} = sprintf('%.2f%%', meanAccuracy(comb));
% end
% results{28, numCombinations + 2} = '';

% 显示结果表格
fprintf('各被试者作为测试集时，不同通道组合的分类准确率：\n\n');
for i = 1:size(results, 1)
    for j = 1:size(results, 2)
        fprintf('%-20s', results{i, j});
    end
    fprintf('\n');
    % 在标题行后添加分隔线
    if i == 1
        fprintf(repmat('-', 1, 20 * size(results, 2)));
        fprintf('\n');
    end
end

% 统计各组合成为个人最佳的次数
bestCombCount = zeros(1, numCombinations);
for i = 1:27
    for comb = 1:numCombinations
        if strcmp(results{i + 1, numCombinations + 2}, combinationNames{comb})
            bestCombCount(comb) = bestCombCount(comb) + 1;
        end
    end
end

% 显示统计结果
fprintf('\n各通道组合成为个人最佳的次数：\n');
for comb = 1:numCombinations
    fprintf('%s: %d次 (%.1f%%)\n', combinationNames{comb}, ...
        bestCombCount(comb), (bestCombCount(comb)/27)*100);
end

% 找出平均准确率最高的组合
[maxMean, bestCombIndex] = max(meanAccuracy);
fprintf('\n平均准确率最高的通道组合是：%s，平均准确率为：%.2f%%\n', ...
    combinationNames{bestCombIndex}, maxMean);
