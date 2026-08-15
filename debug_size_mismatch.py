import numpy as np
import mne
from mne.decoding import CSP
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def check_tensor_shapes(X, y, model_type="sklearn"):
    """
    检查输入数据形状，诊断 size mismatch 常见原因
    """
    print("=== 数据形状诊断 ===")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    if len(X.shape) == 3:
        # EEG 数据常见格式：(n_trials, n_channels, n_times)
        print(f"→ EEG 格式检测：{X.shape[0]} trials × {X.shape[1]} channels × {X.shape[2]} time points")
    elif len(X.shape) == 2:
        # 特征矩阵格式：(n_samples, n_features)
        print(f"→ 特征矩阵格式：{X.shape[0]} samples × {X.shape[1]} features")
    
    if model_type == "pytorch":
        # PyTorch 要求：batch_size × input_features（全连接层）或 batch_size × channels × sequence（CNN/RNN）
        if len(X.shape) == 3:
            print("⚠️  PyTorch 注意：3D EEG 数据需展平或使用 CNN/LSTM")
            print("   → 展平示例：X.reshape(X.shape[0], -1)")
            print("   → 或保持3D用于Conv1D：(batch, channels, time)")
    
    print()

def fix_size_mismatch_for_sklearn(X, y):
    """
    解决 sklearn 的 size mismatch（如维度不匹配、标签长度不一致）
    """
    # 确保 X 是 2D，y 是 1D
    if len(X.shape) > 2:
        print("🔧 自动展平 X 为 2D (n_samples, n_features)...")
        X = X.reshape(X.shape[0], -1)
    
    if len(y.shape) > 1:
        print("🔧 自动展平 y 为 1D...")
        y = y.ravel()
    
    # 检查样本数一致性
    assert X.shape[0] == len(y), f"❌ 样本数不匹配：X有{X.shape[0]}个样本，y有{len(y)}个标签"
    
    return X, y

def fix_size_mismatch_for_pytorch(X, y, batch_size=32):
    """
    解决 PyTorch 的 size mismatch（如 Linear 层输入维度不匹配）
    """
    # 确保 X 和 y 是 torch.Tensor
    if not isinstance(X, torch.Tensor):
        X = torch.FloatTensor(X)
    if not isinstance(y, torch.Tensor):
        y = torch.LongTensor(y) if y.dtype in [np.int64, np.int32] else torch.FloatTensor(y)
    
    # 对于全连接网络：X 必须是 (N, D)，y 是 (N,)
    if len(X.shape) == 3:
        print("🔧 PyTorch FC 层：展平 EEG 时间维度 → (n_trials, n_channels * n_times)")
        X = X.reshape(X.shape[0], -1)
    
    # 创建 DataLoader
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 验证第一个 batch
    for xb, yb in dataloader:
        print(f"✅ DataLoader 输出形状：X={xb.shape}, y={yb.shape}")
        break
    
    return dataloader

# 示例用法（模拟真实 BCI 流程）
if __name__ == "__main__":
    # 模拟生成一个小型 EEG 数据集（2类，10 trials，8 channels，100 time points）
    np.random.seed(42)
    n_trials, n_ch, n_times = 10, 8, 100
    X = np.random.randn(n_trials, n_ch, n_times)
    y = np.random.randint(0, 2, n_trials)  # 二分类标签
    
    print("🎯 原始数据:")
    check_tensor_shapes(X, y, model_type="sklearn")
    
    # ✅ 场景1：sklearn CSP + SVM
    print("🔧 场景1：修复 sklearn 输入...")
    X_flat, y_flat = fix_size_mismatch_for_sklearn(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_flat, y_flat, test_size=0.3, random_state=42)
    
    csp = CSP(n_components=4, reg='ledoit_wolf')
    X_train_csp = csp.fit_transform(X_train, y_train)
    X_test_csp = csp.transform(X_test)
    
    clf = SVC()
    clf.fit(X_train_csp, y_train)
    pred = clf.predict(X_test_csp)
    print("✅ sklearn pipeline 运行成功！")
    
    # ✅ 场景2：PyTorch 全连接网络
    print("\n🔧 场景2：修复 PyTorch 输入...")
    dataloader = fix_size_mismatch_for_pytorch(X, y)
    
    # 构建简单网络验证输入兼容性
    class SimpleFC(nn.Module):
        def __init__(self, input_dim, num_classes=2):
            super().__init__()
            self.fc = nn.Linear(input_dim, num_classes)
        def forward(self, x):
            return self.fc(x)
    
    model = SimpleFC(input_dim=X_flat.shape[1])
    print(f"✅ PyTorch 模型输入维度: {X_flat.shape[1]} → 输出维度: 2")
    
    print("\n💡 常见 size mismatch 原因总结：")
    print("• sklearn: X 必须是 (n_samples, n_features)，y 是 (n_samples,)")  
    print("• PyTorch Linear: 输入必须是 2D (batch, features)，不能是 3D EEG 原始格式")
    print("• PyTorch Conv1D: 输入应为 (batch, channels, time)，注意 channel 维度位置")
    print("• 标签类型：分类任务用 LongTensor，回归用 FloatTensor")
    print("• DataLoader batch 内部自动对齐，但原始 X/y 必须等长")