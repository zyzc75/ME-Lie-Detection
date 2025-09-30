function [fuzzy_en, phi] = FuzzyEntropy(data, m, r, n)
% FuzzyEntropy 计算模糊熵
%
% 输入:
%   data - 一维时间序列行向量或列向量
%   m    - 嵌入维数 (e.g., 2)
%   r    - 容忍度参数 (e.g., 0.2*std(data))
%   n    - 模糊因子 (e.g., 2)
%
% 输出:
%   fuzzy_en - 模糊熵值
%   phi      - [phi(m), phi(m+1)] 用于计算的中间值

    % 数据预处理
    data = data(:); % 确保数据为列向量
    N = length(data);
    
    % 检查数据长度是否足够
    if N < m + 1
        error('数据长度不足，需要至少 %d 个数据点', m + 1);
    end
    
    % 计算phi(m)和phi(m+1)
    phi = zeros(1, 2);
    
    for j = 1:2
        current_m = m + j - 1;
        
        % 相空间重构
        patterns = zeros(N - current_m + 1, current_m);
        for i = 1:(N - current_m + 1)
            patterns(i, :) = data(i:i + current_m - 1)';
        end
        
        % 计算模糊隶属度和phi值
        phi(j) = calculate_phi(patterns, r, n);
    end
    
    % 计算模糊熵
    if phi(1) == 0 || phi(2) == 0
        fuzzy_en = 0;
    else
        fuzzy_en = log(phi(1)) - log(phi(2));
    end
end

function phi = calculate_phi(patterns, r, n)
% 计算phi值
    [num_patterns, pattern_length] = size(patterns);
    
    % 计算所有模式对之间的最大距离
    phi_sum = 0;
    
    for i = 1:num_patterns
        % 计算当前模式与所有其他模式的相似度
        similarity_sum = 0;
        
        for j = 1:num_patterns
            if i ~= j
                % 计算两个模式之间的最大距离
                max_dist = max(abs(patterns(i, :) - patterns(j, :)));
                
                % 计算模糊隶属度
                similarity = exp(-((max_dist / r) ^ n));
                similarity_sum = similarity_sum + similarity;
            end
        end
        
        phi_sum = phi_sum + similarity_sum;
    end
    
    % 计算平均值
    phi = phi_sum / (num_patterns * (num_patterns - 1));
end