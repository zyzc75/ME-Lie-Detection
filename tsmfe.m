function tsmfe_vector = TSMFE(data, m, r, n, k_max)
% TSMFE 计算时移多尺度模糊熵
%
% 输入:
%   data   - 一维时间序列行向量或列向量
%   m      - 用于模糊熵计算的嵌入维数 (e.g., 2)
%   r      - 容忍度参数 (e.g., 0.2*std(data))
%   n      - 模糊因子 (e.g., 2)
%   k_max  - 最大的时间间隔(尺度)因子 (e.g., 10)
%
% 输出:
%   tsmfe_vector - 一个包含各时间间隔下平均模糊熵值的行向量

    tsmfe_vector = zeros(1, k_max);

    % 外层循环：遍历每个时间间隔k
    for k = 1:k_max
        entropies_for_k = zeros(1, k);
        % 内层循环：为当前k创建k个时移子序列
        for j = 1:k
            % 创建时移子序列
            sub_sequence = data(j:k:end);
            
            % 确保子序列长度足够进行模糊熵计算
            if length(sub_sequence) > m + 1
                try
                    % 计算子序列的模糊熵
                    entropies_for_k(j) = FuzzyEntropy(sub_sequence, m, r, n);
                catch
                    % 如果计算失败，设为0
                    entropies_for_k(j) = 0;
                end
            else
                entropies_for_k(j) = 0; % 长度不足，无法计算
            end
        end
        
        % 对当前k的所有时移子序列的熵值取平均
        tsmfe_vector(k) = mean(entropies_for_k);
    end
end