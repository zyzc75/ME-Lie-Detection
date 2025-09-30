function [accuracy, confusionMat, predictedLabels, trueLabels] = svm_sequential_cv(X, Y, num_folds)

if nargin < 2
    error('需要至少两个输入参数: X 和 Y。');
end

if nargin < 3
    num_folds = 10; % 默认折数为 10
end

if ~isscalar(num_folds) || ~isnumeric(num_folds) || num_folds < 2 || mod(num_folds, 1) ~= 0
    error('num_folds 必须是一个大于等于 2 的整数。');
end

if ~ismatrix(X) || isempty(X)
    error('X 必须是一个非空的矩阵。');
end

if ~iscolumn(Y) || isempty(Y) || size(Y, 1) ~= size(X, 1)
    error('Y 必须是一个列向量，且其行数必须与 X 的行数相同。');
end

num_samples = size(X, 1);
unique_labels = unique(Y);
num_classes = length(unique_labels);

if num_classes < 2
    error('标签 Y 必须至少包含两个不同的类别，才能进行分类。');
end

if num_samples < num_folds
    error('样本数量 (%d) 必须大于或等于折数 (%d)。', num_samples, num_folds);
end

fprintf('正在进行 %d 折顺序交叉验证 (样本数: %d, 特征数: %d, 类别数: %d)...\n', ...
        num_folds, num_samples, size(X, 2), num_classes);

% 计算每折测试集的样本数量
samples_per_fold = floor(num_samples / num_folds);
% 剩余的样本数量 (会分配给前面几折)
remainder_samples = mod(num_samples, num_folds);

% 初始化存储结果的变量
fold_accuracies = zeros(1, num_folds);
all_predicted_labels = [];
all_true_labels = [];

% 初始化总混淆矩阵
label_map = containers.Map(unique_labels, 1:num_classes);
total_confusion_mat = zeros(num_classes, num_classes);

current_start_idx = 1;

for i = 1:num_folds
    % 计算当前折叠的测试集大小
    current_fold_size = samples_per_fold;
    if i <= remainder_samples
        current_fold_size = current_fold_size + 1; % 将剩余样本分配给前几折
    end

    % 定义测试集索引
    test_idx = current_start_idx : (current_start_idx + current_fold_size - 1);

    % 定义训练集索引
    train_idx = setdiff(1:num_samples, test_idx);

    X_train = X(train_idx, :);
    Y_train = Y(train_idx);
    X_test = X(test_idx, :);
    Y_test = Y(test_idx);

    % --- SVM 模型训练 ---
    try
        if num_classes == 2 % 二分类
            svm_model = fitcsvm(X_train, Y_train,KernelFunction="rbf");
             % svm_model = fitcdiscr(X_train, Y_train);
        else % 多分类 (使用 fitcecoc)
            % t = templateSVM('KernelFunction', 'linear', 'Standardize', true);
            % svm_model = fitcecoc(X_train, Y_train, 'Learners', t);
        end

    catch ME
        error('SVM 模型训练失败：%s。请检查您的数据或 MATLAB 版本。', ME.message);
    end

    % --- 模型预测 ---
    [predicted_labels, ~] = predict(svm_model, X_test);

    % 存储当前折叠的预测和真实标签
    all_predicted_labels = [all_predicted_labels; predicted_labels]; %#ok<AGROW>
    all_true_labels = [all_true_labels; Y_test]; %#ok<AGROW>

    % 计算当前折叠的准确率
    correct_predictions = sum(predicted_labels == Y_test);
    fold_accuracies(i) = correct_predictions / length(Y_test);

    % 更新总混淆矩阵
    current_true_indices = cell2mat(values(label_map, num2cell(Y_test)));
    current_predicted_indices = cell2mat(values(label_map, num2cell(predicted_labels)));
    
    % Check for empty inputs to confusionmat if a fold is too small or classes are missing
    if ~isempty(current_true_indices) && ~isempty(current_predicted_indices)
        current_fold_confusion = confusionmat(current_true_indices, current_predicted_indices, ...
                                              'Order', 1:num_classes);
        total_confusion_mat = total_confusion_mat + current_fold_confusion;
    else
        warning('折叠 %d 的测试集为空或某些类别缺失，跳过混淆矩阵更新。', i);
    end

    fprintf('折叠 %d/%d - 测试样本: %d-%d (共 %d 个) - 准确率: %.4f\n', ...
            i, num_folds, test_idx(1), test_idx(end), length(test_idx), fold_accuracies(i));
            
    % 更新下一个折叠的起始索引
    current_start_idx = current_start_idx + current_fold_size;
end

% 计算平均准确率
accuracy = mean(fold_accuracies);

% 返回混淆矩阵 (保持索引表示)
confusionMat = total_confusion_mat;

% 返回所有预测和真实标签
predictedLabels = all_predicted_labels;
trueLabels = all_true_labels;

fprintf('\n%d 折顺序交叉验证完成。\n', num_folds);
fprintf('平均准确率: %.4f\n', accuracy);
fprintf('总混淆矩阵:\n');
% 打印混淆矩阵并显示类别标签
if ~isempty(unique_labels)
    fprintf('%10s', '');
    for k = 1:num_classes
        fprintf('%10s', char(string(unique_labels(k)))); % 打印预测标签
    end
    fprintf('\n');
    for r = 1:num_classes
        fprintf('%10s', char(string(unique_labels(r)))); % 打印真实标签
        for c = 1:num_classes
            fprintf('%10d', confusionMat(r, c));
        end
        fprintf('\n');
    end
else
    disp(confusionMat);
end

end