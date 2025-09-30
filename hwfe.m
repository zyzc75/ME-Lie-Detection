function hwfe_vector = HWFE(data, m, r, n, wavelet_name, level)
% HWFE 计算基于离散小波变换的层次模糊熵
%
% 输入:
%   data         - 一维时间序列行向量或列向量
%   m            - 用于模糊熵计算的嵌入维数 (e.g., 2)
%   r            - 容忍度参数 (e.g., 0.2*std(data))
%   n            - 模糊因子 (e.g., 2)
%   wavelet_name - 小波基名称, 字符串类型 (e.g., 'db4', 'sym8')
%   level        - 小波分解的层数 (e.g., 4)
%
% 输出:
%   hwfe_vector - 一个包含各频带模糊熵值的行向量
%                 格式: [FE(A_L), FE(D_L), FE(D_{L-1}), ..., FE(D_1)]
%                 其中L是分解层数level

    % 1. 使用DWT进行多层分解
    [C, L] = wavedec(data, level, wavelet_name);

    % 2. 重构各层系数对应的子频带信号并计算模糊熵
    % 初始化输出向量
    hwfe_vector = zeros(1, level + 1);

    % 计算最后一层近似系数(低频)的模糊熵
    try
        approx_signal = wrcoef('a', C, L, wavelet_name, level);
        % 为重构信号重新计算容忍度参数
        r_approx = r * std(approx_signal) / std(data);
        hwfe_vector(1) = FuzzyEntropy(approx_signal, m, r_approx, n);
    catch
        hwfe_vector(1) = 0;
    end

    % 循环计算各层细节系数(高频)的模糊熵
    for i = 1:level
        try
            detail_signal = wrcoef('d', C, L, wavelet_name, i);
            % 为重构信号重新计算容忍度参数
            r_detail = r * std(detail_signal) / std(data);
            % 向量的顺序是 D_L, D_{L-1}, ..., D_1
            hwfe_vector(1 + (level - i) + 1) = FuzzyEntropy(detail_signal, m, r_detail, n);
        catch
            hwfe_vector(1 + (level - i) + 1) = 0;
        end
    end
end