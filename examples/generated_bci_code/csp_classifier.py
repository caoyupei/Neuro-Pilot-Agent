import numpy as np
import mne
from mne.decoding import CSP
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from moabb.datasets import BNCI2014001  # 标准MI-BCI数据集（如BNCI 2014-001）
from moabb.paradigms import MotorImagery
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子以保证可复现性
np.random.seed(42)

# 1. 加载MI-BCI数据集（使用MOABB标准流程）
print("正在加载BNCI2014001数据集（右手 vs 左手运动想象）...")
dataset = BNCI2014001()  # 包含9名被试，4类MI，此处我们选取两类（左手/右手）
paradigm = MotorImagery(
    n_classes=2,  # 仅使用两类：左手（class 1）和右手（class 2）
    events=['left_hand', 'right_hand'],
    tmin=0, tmax=3,  # 提取0–3秒（cue后运动想象时段）
    fmin=8, fmax=32,  # 经典MI频段（μ波8–13Hz + β波13–30Hz）
    resample=128  # 重采样至128 Hz便于处理
)

# 加载单个被试（subject 1）的数据用于演示（可扩展为多被试）
subjects = [1]
X, y, metadata = paradigm.get_data(dataset=dataset, subjects=subjects)

# X: (n_trials, n_channels, n_times), y: (n_trials,)
print(f"数据形状: {X.shape}, 标签形状: {y.shape}, 类别: {np.unique(y)}")

# 2. 构建MNE Raw对象以便后续预处理与CSP
ch_names = [f'EEG_{i+1}' for i in range(X.shape[1])]
info = mne.create_info(ch_names, sfreq=paradigm.resample, ch_types='eeg')
raw_list = []
for i in range(len(X)):
    raw = mne.io.RawArray(X[i][np.newaxis, ...], info)
    raw_list.append(raw)
raw = mne.concatenate_raws(raw_list)

# 可选：应用简单滤波（带通8–32Hz已由paradigm内置，此处再确认）
raw.filter(8., 32., fir_design='firwin')

# 3. 使用CSP提取空间特征（设定6对空间滤波器 → 12维特征）
csp = CSP(n_components=6, reg=None, log=True, norm_trace=False)  # 输出6对成分 → 12维向量

# 4. 构建完整分类流水线（CSP + 标准化 + SVM）
pipeline = Pipeline([
    ('csp', csp),
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42))
])

# 5. 划分训练/测试集（按trial划分，保持时间独立性）
X_csp = csp.fit_transform(X, y)  # 手动提取CSP特征用于可视化或调试
X_train, X_test, y_train, y_test = train_test_split(
    X_csp, y, test_size=0.3, stratify=y, random_state=42
)

# 6. 训练并评估模型
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

# 7. 输出分类结果
print("\n=== CSP + SVM 分类结果 ===")
print(f"测试准确率: {pipeline.score(X_test, y_test):.4f}")
print("\n详细分类报告:")
print(classification_report(y_test, y_pred))

# 8. 绘制混淆矩阵
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Left Hand', 'Right Hand'],
            yticklabels=['Left Hand', 'Right Hand'])
plt.title('Confusion Matrix (CSP+SVM)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()

# 9. （可选）可视化CSP空间滤波器（第一对成分）
if hasattr(csp, 'filters_') and csp.filters_.shape[0] >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # 第一主成分（最大类间方差）
    plot_topomap(csp.filters_[0], info, axes=axes[0], show=False, 
                 title='CSP Filter 1 (Max Variance Ratio)')
    # 最后主成分（最小类间方差）
    plot_topomap(csp.filters_[-1], info, axes=axes[1], show=False, 
                 title='CSP Filter Last (Min Variance Ratio)')
    plt.suptitle('CSP Spatial Filters (Topographic Maps)', fontsize=14)
    plt.tight_layout()
    plt.show()

# 10. （可选）交叉验证评估（5折）
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
print(f"\n5折交叉验证准确率: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")