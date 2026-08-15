import numpy as np
import matplotlib.pyplot as plt
import mne
from mne.viz import plot_topomap
import seaborn as sns

# 设置中文字体支持（可选，避免中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_eeg_raw(raw, n_channels=10, title="原始EEG信号"):
    """
    可视化原始EEG信号的时序图（前n_channels通道）
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    raw.plot(n_channels=n_channels, scalings='auto', show=False, axes=ax)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_power_spectral_density(raw, fmin=1, fmax=50, title="功率谱密度 (PSD)"):
    """
    绘制各通道平均功率谱密度（PSD）
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    raw.compute_psd(fmin=fmin, fmax=fmax).plot(axes=ax, show=False)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_topographic_maps(epochs, bands=None, title_prefix="脑地形图"):
    """
    绘制指定频段（如theta, alpha, beta）的脑地形图（topomap）
    epochs: mne.Epochs 对象
    bands: dict, 如 {'theta': [4, 8], 'alpha': [8, 13], 'beta': [13, 30]}
    """
    if bands is None:
        bands = {'alpha': [8, 13], 'beta': [13, 30]}

    # 计算每个频段的平均功率（使用 Welch 方法）
    for band_name, (fmin, fmax) in bands.items():
        psds, freqs = mne.time_frequency.psd_welch(epochs, fmin=fmin, fmax=fmax, n_fft=2048)
        psd_mean = psds.mean(axis=0)  # 平均所有epoch

        # 绘制topomap
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        plot_topomap(psd_mean, epochs.info, axes=ax, show=False, 
                     cmap='plasma', contours=0)
        ax.set_title(f"{title_prefix} — {band_name.upper()}频段 ({fmin}-{fmax} Hz)", 
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.show()

def plot_class_distribution(labels, class_names=None):
    """
    绘制类别分布直方图（适用于分类任务标签）
    """
    if class_names is not None:
        labels_mapped = [class_names[l] for l in labels]
    else:
        labels_mapped = labels

    plt.figure(figsize=(8, 5))
    sns.countplot(x=labels_mapped)
    plt.title("实验条件/类别分布", fontsize=14, fontweight='bold')
    plt.xlabel("类别")
    plt.ylabel("样本数量")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

def plot_csp_patterns(csp, info, title="CSP空间滤波器模式"):
    """
    可视化CSP空间模式（patterns），反映各电极对判别特征的贡献
    csp: 训练好的 mne.decoding.CSP 实例
    info: mne.Info 对象（含电极位置）
    """
    patterns = csp.patterns_.T  # shape: (n_channels, n_components)
    # 取第一个和最后一个CSP成分（最具判别性的两个）
    if patterns.shape[1] >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        plot_topomap(patterns[:, 0], info, axes=axes[0], show=False, 
                     cmap='RdBu_r', contours=0, sensors=True)
        plot_topomap(patterns[:, -1], info, axes=axes[1], show=False, 
                     cmap='RdBu_r', contours=0, sensors=True)
        axes[0].set_title("CSP Component 1（最大类间方差）", fontsize=11)
        axes[1].set_title("CSP Component N（最小类间方差）", fontsize=11)
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    else:
        print("CSP组件数不足，无法绘制双侧模式图。")

def plot_confusion_matrix(y_true, y_pred, class_names=None, title="混淆矩阵"):
    """
    绘制混淆矩阵热力图
    """
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names or np.unique(y_true),
                yticklabels=class_names or np.unique(y_true))
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    plt.tight_layout()
    plt.show()
```