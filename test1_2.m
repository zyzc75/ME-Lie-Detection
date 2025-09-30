% clear;
% clc;
load features.mat;

% 定义要分析的通道（1、3、5号通道）
selectedChannels = [1, 3, 5];
% 通道名称（只保留选中的通道）
channelNames = {'T7','AF3','PZ','AF4','T8'};
selectedChannelNames = channelNames(selectedChannels);

% 生成所有可能的两两组合（1&3, 1&5, 3&5）
combinations = nchoosek(selectedChannels, 2);
numCombinations = size(combinations, 1);
combinationNames = cell(numCombinations, 1);
% 
% % 为每个组合创建名称（如"AF3+Pz"）
% for i = 1:numCombinations
%     combinationNames{i} = [selectedChannelNames{i(1)} '+' selectedChannelNames{i(2)}];
% end

% 初始化结果存储：27个人 × 3种组合
r = zeros(27, numCombinations);

% 对每个被试者，计算每种通道组合的分类效果
for s = 1 : 27
    % 对每种通道组合进行分析
    for comb = 1 : numCombinations
        % 获取当前组合的两个通道
        c1 = combinations(comb, 1);
        c2 = combinations(comb, 2);
        
        % 组合两个通道的特征
        % 每个通道的特征：tsmfe + hwfe + fe
        feat1 = [features{s,c1}.tsmfe, features{s,c1}.hwfe, features{s,c1}.fe];
        feat2 = [features{s,c2}.tsmfe, features{s,c2}.hwfe, features{s,c2}.fe];
        
        % 合并两个通道的特征（横向拼接）
        X = [feat1, feat2];
        
        % 标签使用第一个通道的标签（假设两个通道标签相同）
        Y = LABELS{s,c1};
        
        % 进行SVM 50折交叉验证
        r(s, comb) = svm_sequential_cv(X, Y, 10);
    end
    % 显示进度
    fprintf('已完成被试者 %d / 27 的分析\n', s);
end

% 初始化结果存储单元格数组
results = cell(27, numCombinations + 1); 

% 第一列存储被试者编号
for i = 1:27
    results{i, 1} = sprintf('S%d', i);
end

% 填充每个组合的准确率结果
for comb = 1:numCombinations
    % 列标题
    results{1, comb + 1} = combinationNames{comb};
    
    % 填充每个被试者的结果
    for i = 1:27
        accuracy = r(i, comb) * 100;
        results{i + 1, comb + 1} = sprintf('%.2f%%', accuracy);
    end
end

% 计算每种组合的平均准确率
meanAccuracy = mean(r, 1) * 100;

% 添加平均结果行
results{30, 1} = '平均值';
for comb = 1:numCombinations
    results{30, comb + 1} = sprintf('%.2f%%', meanAccuracy(comb));
end

% 显示结果
fprintf('各被试者在不同通道组合下的分类准确率：\n\n');
for i = 1:size(results, 1)
    % 打印行内容
    for j = 1:size(results, 2)
        fprintf('%-15s', results{i, j});
    end
    fprintf('\n');
    % 在标题行后添加分隔线
    if i == 1
        fprintf(repmat('-', 1, 15 * size(results, 2)));
        fprintf('\n');
    end
end

% 找出整体最佳的通道组合
[maxMean, bestCombIndex] = max(meanAccuracy);
fprintf('\n最佳通道组合是：%s，平均准确率为：%.2f%%\n', ...
    combinationNames{bestCombIndex}, maxMean);
