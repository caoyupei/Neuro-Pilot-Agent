import numpy as np
import mne
from mne.decoding import CSP
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from scipy.signal import butter, filtfilt
from typing import List, Tuple, Optional

def bandpass_filter(data: np.ndarray, 
                     sfreq: float, 
                     l_freq: float, 
                     h_freq: float,
                     order: int = 5) -> np.ndarray:
    """
    对多通道EEG数据进行零相位带通滤波（巴特沃斯滤波器）
    
    Parameters:
    -----------
    data : np.ndarray, shape (n_channels, n_samples)
        输入的EEG数据（通道 × 时间点）
    sfreq : float
        采样频率（Hz）
    l_freq, h_freq : float
        带通滤波的低频和高频截止频率（Hz）
    order : int
        滤波器阶数
    
    Returns:
    --------
    filtered_data : np.ndarray, shape (n_channels, n_samples)
        滤波后的数据
    """
    nyq = 0.5 * sfreq
    low = l_freq / nyq
    high = h_freq / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=-1)

def create_filter_bank(fbands: List[Tuple[float, float]], 
                       sfreq: float, 
                       data: np.ndarray) -> List[np.ndarray]:
    """
    构建滤波器组：对原始EEG数据应用多个带通滤波器
    
    Parameters:
    -----------
    fbands : list of tuples
        频带列表，例如 [(4, 8), (8, 12), (12, 16), ..., (32, 40)]
    sfreq : float
        采样频率
    data : np.ndarray, shape (n_channels, n_samples)
        原始EEG数据
    
    Returns:
    --------
    filtered_signals : list of np.ndarray
        每个元素为对应频带滤波后的数据 (n_channels, n_samples)
    """
    filtered_signals = []
    for l_freq, h_freq in fbands:
        filtered = bandpass_filter(data, sfreq, l_freq, h_freq)
        filtered_signals.append(filtered)
    return filtered_signals

def extract_csp_features_per_band(filtered_data: np.ndarray,
                                  labels: np.ndarray,
                                  n_components: int = 6,
                                  reg: Optional[str] = 'ledoit_wolf') -> np.ndarray:
    """
    对单个频带滤波后的数据提取CSP特征（方差比特征）
    
    Parameters:
    -----------
    filtered_data : np.ndarray, shape (n_channels, n_samples)
        单频带滤波后数据（需按trial组织，即三维：[n_trials, n_channels, n_times]）
    labels : np.ndarray, shape (n_trials,)
        每个trial对应的类别标签（如 0/1）
    n_components : int
        CSP投影维度（通常取前k和后k个成分，共2k维）
    reg : str or None
        协方差矩阵正则化方法（提升小样本稳定性）
    
    Returns:
    --------
    features : np.ndarray, shape (n_trials, 2*n_components)
        每个trial的CSP特征向量（log-variance）
    """
    # 初始化CSP（注意：mne.CSP要求输入为 [n_trials, n_channels, n_times]）
    csp = CSP(n_components=n_components, reg=reg, log=True, norm_trace=False)
    # 拟合并转换
    features = csp.fit_transform(filtered_data, labels)
    return features

def fb_csp_pipeline(epochs: mne.Epochs,
                     fbands: Optional[List[Tuple[float, float]]] = None,
                     n_csp_components: int = 4,
                     k_best: int = 20,
                     sfreq: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    完整的FBCSP特征提取流水线（含滤波器组 + 多频带CSP + 特征选择）
    
    Parameters:
    -----------
    epochs : mne.Epochs
        预处理好的epoch数据（含标签）
    fbands : list of tuples, default=None
        频带范围列表；若为None，则使用经典MI频段：[(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40)]
    n_csp_components : int
        每个频带CSP保留的成分对数（即每个频带输出 2*n_csp_components 维特征）
    k_best : int
        最终选择的Top-K最具判别性的特征数（经F检验筛选）
    sfreq : float, optional
        采样率；若为None则从epochs.info中自动获取
    
    Returns:
    --------
    X_fb_csp : np.ndarray, shape (n_trials, k_best)
        FBCSP最终特征矩阵
    y : np.ndarray, shape (n_trials,)
        对应标签向量
    """
    if fbands is None:
        fbands = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40)]
    
    sfreq = sfreq or epochs.info['sfreq']
    X = epochs.get_data()  # shape: (n_trials, n_channels, n_times)
    y = epochs.events[:, -1]  # 取事件最后一列作为标签（假设已编码为0/1）

    # 步骤1：构建滤波器组 → 得到多个频带数据 [n_trials, n_ch, n_times] 列表
    all_band_features = []
    for l_freq, h_freq in fbands:
        # 对每个trial分别滤波（避免跨trial混叠）
        filtered_trials = np.array([
            bandpass_filter(trial, sfreq, l_freq, h_freq) for trial in X
        ])  # shape: (n_trials, n_channels, n_times)
        
        # 步骤2：对当前频带提取CSP特征
        csp_features = extract_csp_features_per_band(
            filtered_trials, y, n_components=n_csp_components
        )  # shape: (n_trials, 2*n_csp_components)
        all_band_features.append(csp_features)
    
    # 步骤3：拼接所有频带CSP特征 → shape: (n_trials, len(fbands) * 2 * n_csp_components)
    X_concatenated = np.hstack(all_band_features)
    
    # 步骤4：特征选择（基于F统计量的单变量选择）
    selector = SelectKBest(score_func=f_classif, k=k_best)
    X_selected = selector.fit_transform(X_concatenated, y)
    
    return X_selected, y

# 示例用法（可取消注释用于测试）
"""
# 示例：假设有MNE Epochs对象（如来自MOABB或自定义加载）
# from moabb.datasets import BNCI2014001
# dataset = BNCI2014001()
# subject = 1
# sessions = dataset._get_single_subject_data(subject)
# raw = sessions['0train']['0'].load_data().pick_types(eeg=True)
# events, _ = mne.events_from_annotations(raw)
# epochs = mne.Epochs(raw, events, tmin=-1, tmax=4, baseline=None, preload=True)
# 
# X_fb, y_fb = fb_csp_pipeline(epochs, fbands=[(8,12), (12,16), (16,20)], n_csp_components=3, k_best=12)
# print("FBCSP特征维度:", X_fb.shape)
"""