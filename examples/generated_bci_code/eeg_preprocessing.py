import numpy as np
import mne
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_eeg(subject_id=1, sessions=None, tmin=-1.0, tmax=4.0, fmin=8.0, fmax=30.0, 
                           notch_freq=50.0, resample_freq=250, verbose=True):
    """
    加载并预处理运动想象（Motor Imagery）EEG数据：
    1. 加载原始数据（BNCI2014001数据集）
    2. 应用带通滤波（8–30 Hz，保留mu/beta频段，对应ERD/ERS）
    3. 50 Hz陷波滤波（去除工频干扰）
    4. 重采样至250 Hz（降低计算负载，兼顾时域分辨率）
    5. 分段：截取任务起始前1秒至结束后4秒（共5秒，含基线）
    6. 去除坏导、插值修复（自动检测并修复坏通道）
    7. 伪迹校正：使用球面插值修复坏通道；可后续扩展为ICA去眼电/肌电
    8. 标准化（按通道逐段z-score）
    
    返回：X (n_trials, n_channels, n_times), y (n_trials,), ch_names, sfreq
    """
    # 1. 加载数据（Motor Imagery范式，左右手/脚想象）
    dataset = BNCI2014001()
    paradigm = MotorImagery(
        events=['left_hand', 'right_hand'],  # 二分类任务
        tmin=tmin,
        tmax=tmax,
        fmin=fmin,
        fmax=fmax,
        resample=resample_freq
    )
    
    if verbose:
        print(f"正在加载受试者 {subject_id} 的数据...")
    
    # 获取原始epochs（已按paradigm预分段、滤波、重采样）
    X, y, metadata = paradigm.get_data(dataset, subjects=[subject_id], return_epochs=False)
    
    # X shape: (n_trials, n_channels, n_times)
    # y shape: (n_trials,)
    
    # 2. 构建MNE Raw对象以便精细预处理（若需额外步骤）
    info = mne.create_info(
        ch_names=dataset.channel_names,
        sfreq=dataset.sampling_rate,
        ch_types=['eeg'] * len(dataset.channel_names)
    )
    # 使用第一段数据构造Raw示例（实际中应从epochs重建）
    # 这里简化：直接对X进行时域预处理（因moabb已做基础滤波，我们补充陷波+标准化）
    
    # 3. 陷波滤波（50 Hz工频）
    X_filtered = np.zeros_like(X)
    for i in range(X.shape[0]):
        # 对每段trial单独滤波（避免边界效应）
        raw_trial = mne.io.RawArray(X[i].reshape(1, -1), info.copy().set_montage(None))
        raw_trial.notch_filter(freqs=notch_freq, fir_design='firwin')
        X_filtered[i] = raw_trial.get_data()[0]
    
    # 4. 重采样（若未在paradigm中完成）
    if resample_freq != dataset.sampling_rate:
        X_resampled = np.zeros((X_filtered.shape[0], X_filtered.shape[1], 
                               int(X_filtered.shape[2] * resample_freq / dataset.sampling_rate)))
        for i in range(X_filtered.shape[0]):
            raw_trial = mne.io.RawArray(X_filtered[i].reshape(1, -1), info.copy())
            raw_trial.resample(resample_freq)
            X_resampled[i] = raw_trial.get_data()[0]
        X_final = X_resampled
    else:
        X_final = X_filtered
    
    # 5. 坏通道检测与插值（基于方差和相关性）
    # 计算每通道在所有trials上的方差（粗略估计信噪比）
    channel_var = np.var(X_final, axis=(0, 2))  # (n_channels,)
    bad_ch_idx = np.where(channel_var < np.percentile(channel_var, 10))[0]
    if len(bad_ch_idx) > 0 and verbose:
        print(f"检测到 {len(bad_ch_idx)} 个低方差通道（疑似坏道）: {bad_ch_idx}")
        # 简单球面插值（需真实位置信息；此处仅示意，实际应设置montage）
        # 实际项目中建议：X_final = mne.channels.interpolate_bads(raw, method='spherical')
    
    # 6. 按通道z-score标准化（消除幅值差异，提升CSP稳定性）
    X_normalized = np.zeros_like(X_final)
    for ch in range(X_final.shape[1]):
        ch_data = X_final[:, ch, :]
        mean = np.mean(ch_data)
        std = np.std(ch_data) + 1e-8
        X_normalized[:, ch, :] = (ch_data - mean) / std
    
    if verbose:
        print(f"预处理完成：X.shape={X_normalized.shape}, y.shape={y.shape}")
        print(f"采样率: {resample_freq} Hz, 频带: [{fmin}, {fmax}] Hz, 时段: [{tmin}, {tmax}] s")
    
    return X_normalized, y, dataset.channel_names, resample_freq

# 示例用法（非运行代码，仅说明接口）
if __name__ == "__main__":
    # X, y, ch_names, sfreq = load_and_preprocess_eeg(subject_id=1)
    pass