import numpy as np
import mne
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 1. 加载BCI数据集（BNCI 2014-001：右手/左手/脚/舌运动想象）
dataset = BNCI2014001()  # 该数据集含9名被试，4类MI任务
paradigm = MotorImagery(n_classes=2,  # 简化为二分类（如左手 vs 右手）以适配标准SVM
                        fmin=8, fmax=30,  # 8–30 Hz 带通滤波（mu/beta频段）
                        events=['left_hand', 'right_hand'])

# 2. 获取单个被试的原始EEG数据（示例：被试1）
subject = 1
X, labels, meta = paradigm.get_data(dataset=dataset, subjects=[subject])

# 3. 数据预处理：使用MNE进行基础滤波与重参考（可选）
# 将numpy数组转为MNE Raw对象以便标准化处理
info = mne.create_info(ch_names=list(X.columns), sfreq=250, ch_types='eeg')
raw_list = []
for i in range(len(X)):
    # X.iloc[i] 是第i个trial的DataFrame，需转为 (n_ch, n_times) 数组
    data = X.iloc[i].values.T  # 假设X是Trial × Channel × Time结构，实际中需reshape
    # 注：moabb返回的X通常是 (n_trials, n_channels, n_samples)，此处简化示意
    # 实际使用中建议直接用 paradigm.get_data(...).reshape(...) 或调用 moabb.utils
raw = mne.io.RawArray(data, info)
raw.set_eeg_reference('average')  # 平均参考
raw.filter(8, 30, fir_design='firwin')  # 8–30 Hz 带通滤波
raw_list.append(raw)

# ⚠️ 注意：moabb v0.6+ 返回的是 numpy.ndarray (n_trials, n_channels, n_times)
# 因此更推荐以下简洁方式（跳过Raw转换，直接数值处理）：
# X = X.astype(np.float64)  # 确保浮点精度
# X = mne.filter.filter_data(X, sfreq=250, l_freq=8, h_freq=30, verbose=False)

# 4. 特征提取：使用方差作为简单时域特征（或可替换为CSP、PSD、Hjorth等）
# 这里采用每通道信号方差（代表能量活跃度），形成 (n_trials, n_channels) 特征矩阵
X_features = np.var(X, axis=2)  # shape: (n_trials, n_channels)

# 5. 构建SVM分类流水线（含标准化 + SVM）
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # SVM对量纲敏感，必须标准化
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True))
])

# 6. 划分训练/测试集（按trial随机划分，保持类别平衡）
X_train, X_test, y_train, y_test = train_test_split(
    X_features, labels, test_size=0.3, stratify=labels, random_state=42
)

# 7. 训练并评估SVM分类器
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

# 8. 输出性能报告
print("=== SVM 分类结果（BNCI2014001 - Subject 1, Left vs Right Hand）===")
print(f"测试集准确率: {pipeline.score(X_test, y_test):.4f}")
print("\n详细分类报告:")
print(classification_report(y_test, y_pred))

# 可选：交叉验证评估（5折）
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X_features, labels, cv=cv, scoring='accuracy')
print(f"\n5折交叉验证平均准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")