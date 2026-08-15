import numpy as np
import mne
from mne.filter import filter_data
from mne.decoding import CSP
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
from sklearn.model_selection import StratifiedKFold
from scipy.signal import butter, filtfilt

def apply_bandpass_filter(data, sfreq, freq_bands):
    """
    对EEG数据应用多频带带通滤波（Filter Bank）
    freq_bands: list of tuples, e.g., [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]
    返回：(n_bands, n_trials, n_channels, n_times)
    """
    filtered_data = []
    for low, high in freq_bands:
        # 使用MNE的filter_data进行零相位带通滤波
        band_data = filter_data(data, sfreq, low, high, method='iir', verbose=False)
        filtered_data.append(band_data)
    return np.stack(filtered_data, axis=0)  # shape: (n_bands, n_trials, n_ch, n_t)

def extract_csp_features_per_band(filtered_data, labels, n_components=6):
    """
    对每个频带分别提取CSP特征（使用mne.decoding.CSP）
    filtered_data: (n_bands, n_trials, n_channels, n_times)
    返回：(n_trials, n_bands * n_components * 2) 特征向量（对数方差 + 差分对数方差）
    """
    all_features = []
    n_bands, n_trials, n_ch, n_t = filtered_data.shape
    
    for b in range(n_bands):
        # 构造MNE Epochs对象（模拟单频带epochs）
        info = mne.create_info(ch_names=[f'ch_{i}' for i in range(n_ch)], sfreq=sfreq, ch_types='eeg')
        epochs_data = filtered_data[b]  # (n_trials, n_ch, n_t)
        # 标签需为一维数组
        epochs = mne.EpochsArray(epochs_data, info, events=np.zeros((n_trials, 3), dtype=int), tmin=0, verbose=False)
        
        # 初始化CSP（保留前n_components和后n_components，共2*n_components个投影）
        csp = CSP(n_components=n_components, reg='ledoit_wolf', log=True, norm_trace=False)
        # 训练CSP（注意：需传入epochs和标签）
        X_csp = csp.fit_transform(epochs, labels)
        # X_csp shape: (n_trials, 2*n_components) —— log-variance features
        all_features.append(X_csp)
    
    # 拼接所有频带特征：(n_trials, n_bands * 2*n_components)
    return np.hstack(all_features)

def fbcsp_pipeline(X, y, sfreq, freq_bands=None, n_csp=6, k_best=20):
    """
    完整FBCSP流水线：
      1. 多频带滤波（Filter Bank）
      2. 各频带CSP特征提取
      3. 特征拼接 + 标准化
      4. 基于ANOVA的特征选择（SelectKBest）
    返回：处理后的特征矩阵 (n_trials, k_best)
    """
    if freq_bands is None:
        # 标准FBCSP频带（μ/β节律）：4–8, 8–12, 12–16, 16–20, 20–24 Hz
        freq_bands = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]
    
    # 步骤1：多频带滤波
    print(f"Applying filter bank with {len(freq_bands)} bands: {freq_bands}")
    filtered = apply_bandpass_filter(X, sfreq, freq_bands)  # (n_bands, n_trials, n_ch, n_t)
    
    # 步骤2：各频带CSP特征提取
    print("Extracting CSP features per band...")
    X_fbcsp = extract_csp_features_per_band(filtered, y, n_components=n_csp)
    
    # 步骤3：标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_fbcsp)
    
    # 步骤4：ANOVA特征选择（保留k_best最具判别性的特征）
    selector = SelectKBest(score_func=f_classif, k=k_best)
    X_selected = selector.fit_transform(X_scaled, y)
    
    return X_selected

# 示例用法（可直接运行验证）
if __name__ == "__main__":
    # 加载BNCI2014001数据集（仅subject 1，2 runs，motor imagery paradigm）
    dataset = BNCI2014001()
    paradigm = MotorImagery(events=['left_hand', 'right_hand'], n_classes=2)
    subjects = [1]
    
    print("Loading EEG data...")
    X, y, metadata = paradigm.get_data(dataset, subjects)
    # X: (n_trials, n_channels, n_times), y: (n_trials,)
    sfreq = dataset.get_sampling_rate()
    
    # 验证数据形状
    print(f"Data shape: {X.shape}, labels shape: {y.shape}, sfreq: {sfreq} Hz")
    
    # 执行FBCSP特征提取
    X_fbcsp = fbcsp_pipeline(X, y, sfreq=sfreq, n_csp=6, k_best=20)
    print(f"FBCSP feature shape: {X_fbcsp.shape}")
    
    # 可选：交叉验证准备（示例）
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in cv.split(X_fbcsp, y):
        X_train, X_test = X_fbcsp[train_idx], X_fbcsp[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"CV fold: train={X_train.shape}, test={X_test.shape}")
        break  # 仅展示第一折
    
    print("✅ FBCSP feature extraction completed.")