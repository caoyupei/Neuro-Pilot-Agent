import numpy as np
import mne
from mne import io
from mne.preprocessing import ICA, compute_proj_ecg, compute_proj_eog
from mne.decoding import CSP
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from moabb.datasets import BNCI2014001  # Motor Imagery dataset
from moabb.evaluations import WithinSessionEvaluation
from moabb.paradigms import MotorImagery

# 设置中文字体支持（可选）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_preprocess_data():
    """加载并预处理EEG数据：使用MOABB加载BNCI2014001（MI）数据集"""
    print("【步骤1】数据采集与加载...")
    # 加载标准Motor Imagery数据集（右手 vs 左手）
    dataset = BNCI2014001()
    paradigm = MotorImagery(n_classes=2, events=['left_hand', 'right_hand'])
    
    # 获取单个被试的原始数据（示例：被试1）
    subjects = dataset.subject_list[:1]  # 仅用1个被试快速演示
    X, y, metadata = paradigm.get_data(dataset, subjects=subjects)
    
    # 转换为MNE Raw对象以便后续处理
    ch_names = [f'EEG_{i+1}' for i in range(X.shape[1])]
    info = mne.create_info(ch_names, sfreq=250, ch_types='eeg')
    raw = mne.io.RawArray(X[0].T, info)  # 取第一个trial做示意（实际应批量处理）
    
    print(f"原始数据形状: {X.shape} (trials × channels × samples)")
    print(f"标签分布: {np.bincount(y)}")
    
    return X, y, raw

def preprocess_eeg(raw):
    """【步骤2】数据预处理：滤波、重参考、伪迹去除"""
    print("【步骤2】数据预处理...")
    
    # 1. 带通滤波（1–40 Hz）
    raw.filter(1., 40., fir_design='firwin')
    
    # 2. 重参考（平均参考）
    raw.set_eeg_reference('average', projection=False)
    
    # 3. 使用ICA去除眼电/心电伪迹（简化版，实际需交互选择成分）
    ica = ICA(n_components=15, random_state=42, max_iter='auto')
    ica.fit(raw)
    
    # 自动检测EOG相关成分（简化策略）
    eog_indices, _ = ica.find_bads_eog(raw, threshold=2.5)
    if eog_indices:
        ica.exclude = eog_indices
    
    # 应用ICA去噪
    raw_clean = ica.apply(raw.copy())
    
    return raw_clean

def extract_features_csp(X, y):
    """【步骤3】特征提取：FBCSP（滤波器组CSP + 频带划分）"""
    print("【步骤3】FBCSP特征提取...")
    
    # 定义多个频带（模拟滤波器组）
    freq_bands = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
    features_all = []
    
    for fmin, fmax in freq_bands:
        # 对每个频带带通滤波
        X_band = mne.filter.filter_data(X, sfreq=250, l_freq=fmin, h_freq=fmax, 
                                        method='fir', verbose=False)
        
        # CSP空间滤波（保留6个成分）
        csp = CSP(n_components=6, reg='ledoit_wolf', log=True, norm_trace=False)
        X_csp = csp.fit_transform(X_band, y)
        
        # 拼接各频带特征（log-variance）
        features_all.append(X_csp)
    
    # 沿特征维度拼接所有频带结果
    X_features = np.hstack(features_all)
    print(f"FBCSP特征维度: {X_features.shape}")
    
    return X_features

def train_and_evaluate(X_features, y):
    """【步骤4】机器学习建模与评估"""
    print("【步骤4】模型训练与交叉验证...")
    
    # 构建完整pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42))
    ])
    
    # 分层K折交叉验证（5折）
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_features, y, cv=cv, scoring='accuracy')
    
    # 训练最终模型并输出详细报告
    pipeline.fit(X_features, y)
    y_pred = pipeline.predict(X_features)
    
    print(f"\n【性能评估】5折CV准确率: {scores.mean():.4f} ± {scores.std():.4f}")
    print("\n分类报告:")
    print(classification_report(y, y_pred))
    
    # 混淆矩阵可视化
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['左手想象', '右手想象'], 
                yticklabels=['左手想象', '右手想象'])
    plt.title('混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.show()
    
    return pipeline

def generate_feedback(y_true, y_pred):
    """【步骤5】反馈生成（模拟闭环）"""
    print("【步骤5】反馈生成（模拟）...")
    n_correct = np.sum(y_true == y_pred)
    accuracy = n_correct / len(y_true)
    
    if accuracy > 0.8:
        feedback = "✅ 系统识别准确！继续专注想象动作。"
    elif accuracy > 0.6:
        feedback = "⚠️ 识别基本正确，请保持放松和专注。"
    else:
        feedback = "❌ 识别置信度较低，请检查电极接触或尝试更清晰的运动想象。"
    
    print(f"实时反馈: {feedback}")
    print(f"当前会话准确率: {accuracy:.2%}")

def main():
    """完整BCI流程主函数：Data Acquisition → Preprocessing → Feature Extraction → ML → Feedback"""
    print("=" * 60)
    print("🧠 启动标准BCI全流程（Motor Imagery范式）")
    print("=" * 60)
    
    # 步骤1：数据采集与加载
    X, y, raw_orig = load_and_preprocess_data()
    
    # 步骤2：预处理（对每个trial独立处理，此处简化为单trial示范）
    # 实际中应在分段后对每个epoch进行预处理
    epochs = mne.EpochsArray(X, mne.create_info(X.shape[1], 250, 'eeg'), 
                             tmin=0, event_id={'left': 1, 'right': 2})
    epochs.load_data()
    epochs.filter(1, 40)
    epochs.set_eeg_reference('average')
    
    # 提取epochs数据用于特征工程
    X_epochs = epochs.get_data()  # shape: (n_epochs, n_chans, n_times)
    
    # 步骤3：FBCSP特征提取
    X_features = extract_features_csp(X_epochs, y)
    
    # 步骤4：训练与评估
    model = train_and_evaluate(X_features, y)
    
    # 步骤5：生成反馈
    y_pred_final = model.predict(X_features)
    generate_feedback(y, y_pred_final)
    
    print("\n✅ BCI全流程执行完毕。")

if __name__ == "__main__":
    main()