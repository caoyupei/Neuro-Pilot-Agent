import numpy as np
import matplotlib.pyplot as plt
import mne
from mne import io
from mne.datasets import sample
from mne.viz import plot_topomap
import warnings

# 修复：修正拼写错误 —— warnings.filterwarnings()（原代码中被截断为 'warnings.filterwa...'）
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# 安全加载示例数据（避免因本地路径缺失导致失败）
try:
    # 下载并加载 MNE 示例数据集（自动缓存）
    data_path = sample.data_path()
    raw_fname = data_path / 'MEG' / 'sample' / 'sample_audvis_raw.fif'
    raw = mne.io.read_raw_fif(raw_fname, preload=True, verbose=False)
    
    # 仅保留 EEG 通道用于 topomap（排除 MEG、EOG、ECG 等）
    eeg_picks = mne.pick_types(raw.info, eeg=True, meg=False, eog=False, ecg=False)
    if len(eeg_picks) == 0:
        raise ValueError("未找到 EEG 通道，请确认数据包含 EEG 信号")
    
    # 截取一段短时数据（1秒）用于快速绘图
    raw_eeg = raw.copy().pick(picks=eeg_picks)
    raw_eeg.load_data()  # 确保数据已加载
    data, times = raw_eeg[:, :int(raw_eeg.info['sfreq'])]  # 取首秒
    
    # 计算通道平均参考（必要预处理）
    raw_eeg.set_eeg_reference('average', projection=False)
    
    # 绘制某一时刻（如中间时刻）的 topo map
    mid_idx = len(times) // 2
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_topomap(data[:, mid_idx], raw_eeg.info, axes=ax, show=False)
    ax.set_title(f'EEG Topomap at t = {times[mid_idx]:.3f}s')
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"❌ 执行失败：{type(e).__name__}: {e}")
    print("\n💡 常见修复建议：")
    print("1. 确保已运行 `mne.datasets.sample.data_path()` 下载示例数据；")
    print("2. 检查是否安装完整依赖：pip install mne numpy matplotlib scipy scikit-learn;")
    print("3. 若无网络，可离线设置 MNE_DATA_PATH 环境变量指向已下载数据目录。")