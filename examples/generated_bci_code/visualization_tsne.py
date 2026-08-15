import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import mne
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# 设置中文字体支持（可选，避免中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_preprocess_eeg_data():
    """加载并预处理BNCI2014001数据集（仅用于可视化示例）"""
    dataset = BNCI2014001()
    paradigm = MotorImagery(events=['left_hand', 'right_hand'], n_classes=2)
    X, y, metadata = paradigm.get_data(dataset, subjects=[1], return_epochs=False)
    
    # 转换为numpy数组并重塑：(n_samples, n_channels, n_times) → (n_samples, n_channels * n_times)
    X_flat = X.reshape(X.shape[0], -1)
    
    # 标准化（t-SNE前推荐标准化）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_flat)
    
    return X_scaled, y

def plot_tsne_embedding(X_embedded, y, title="t-SNE Visualization of EEG Features"):
    """绘制t-SNE降维结果"""
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], 
                          c=y, cmap='tab10', s=30, alpha=0.7, edgecolors='none')
    plt.colorbar(scatter, ticks=np.unique(y), label='Class Label')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def visualize_raw_vs_model_features():
    """对比原始EEG与模型中间层特征的t-SNE可视化（模拟）"""
    # 1. 加载原始EEG数据（扁平化+标准化）
    X_raw, y = load_and_preprocess_eeg_data()
    
    # 2. 模拟模型提取的高维特征（例如：CSP后或FC层输出，维度更高）
    # 这里用随机投影模拟更判别性的特征（实际应替换为真实模型中间层输出）
    np.random.seed(42)
    X_model = np.dot(X_raw, np.random.randn(X_raw.shape[1], 128))  # 投影到128维
    X_model += 0.1 * np.random.randn(*X_model.shape)  # 添加轻微噪声增强分离性
    
    # 3. 分别对原始和模型特征做t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    
    print("Computing t-SNE for raw EEG features...")
    X_raw_tsne = tsne.fit_transform(X_raw)
    
    print("Computing t-SNE for model-extracted features...")
    X_model_tsne = tsne.fit_transform(X_model)
    
    # 4. 可视化对比
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 原始EEG
    scatter1 = axes[0].scatter(X_raw_tsne[:, 0], X_raw_tsne[:, 1], 
                               c=y, cmap='tab10', s=25, alpha=0.7)
    axes[0].set_title('t-SNE: Raw EEG Features', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Dim 1')
    axes[0].set_ylabel('Dim 2')
    axes[0].grid(True, linestyle='--', alpha=0.4)
    
    # 模型特征
    scatter2 = axes[1].scatter(X_model_tsne[:, 0], X_model_tsne[:, 1], 
                               c=y, cmap='tab10', s=25, alpha=0.7)
    axes[1].set_title('t-SNE: Model-Extracted Features', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Dim 1')
    axes[1].set_ylabel('Dim 2')
    axes[1].grid(True, linestyle='--', alpha=0.4)
    
    # 统一colorbar
    cbar_ax = fig.add_axes([0.92, 0.3, 0.02, 0.4])
    fig.colorbar(scatter2, cax=cbar_ax, ticks=np.unique(y))
    
    plt.suptitle('Comparison: Raw vs Learned EEG Feature Separability', 
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout(rect=[0, 0, 0.9, 1])
    plt.show()

if __name__ == "__main__":
    # 示例：单次t-SNE可视化
    X, y = load_and_preprocess_eeg_data()
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X)
    plot_tsne_embedding(X_tsne, y, "t-SNE of BNCI2014001 (Left/Right Hand MI)")
    
    # 对比可视化（原始 vs 模型特征）
    visualize_raw_vs_model_features()