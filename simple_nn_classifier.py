import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import mne
import moabb
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子确保可复现性
torch.manual_seed(42)
np.random.seed(42)

# 1. 加载数据（使用小样本以加快调试）
dataset = BNCI2014001()
paradigm = MotorImagery(events=['left_hand', 'right_hand'], n_sessions=1)
X, y, metadata = paradigm.get_data(dataset, subjects=[1])

# 2. 数据预处理：滤波、重采样、标准化
X = X.astype(np.float32)  # 确保 float32 类型以兼容 PyTorch
sfreq = dataset.sampling_rate
raw = mne.io.RawArray(X.T, mne.create_info(ch_names=X.shape[0], sfreq=sfreq, ch_types='eeg'))
raw.filter(7., 30., fir_design='firwin')  # 7-30Hz 带通滤波（mu/beta band）
X_filtered = raw.get_data().T  # (n_samples, n_channels)

# 3. 提取固定长度片段（例如每个 trial 截取 1s，即 250 个采样点）
n_samples_per_trial = int(1 * sfreq)  # 1秒
X_segments = []
y_segments = []
for i in range(len(y)):
    # 取 trial 中间 1 秒（避免边缘效应）
    start = (X_filtered.shape[0] // len(y)) * i + int(0.5 * sfreq)
    end = start + n_samples_per_trial
    if end <= (X_filtered.shape[0] // len(y)) * (i + 1):
        X_segments.append(X_filtered[start:end].T)  # (n_channels, n_times)
        y_segments.append(y[i])
X_segments = np.array(X_segments)  # (n_trials, n_channels, n_times)
y_segments = np.array(y_segments)

# 4. 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_segments, y_segments, test_size=0.2, stratify=y_segments, random_state=42
)

# 5. 标准化（按通道独立标准化）
scaler = StandardScaler()
n_trials, n_ch, n_t = X_train.shape
X_train_flat = X_train.reshape(-1, n_t)
X_test_flat = X_test.reshape(-1, n_t)
X_train_scaled = scaler.fit_transform(X_train_flat).reshape(X_train.shape)
X_test_scaled = scaler.transform(X_test_flat).reshape(X_test.shape)

# 6. 转换为 PyTorch 张量
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# 构建 Dataset 和 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 7. 定义简单 CNN 分类器（适用于 EEG 时间序列）
class SimpleEEGNet(nn.Module):
    def __init__(self, n_channels, n_times, n_classes):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool = nn.AdaptiveAvgPool1d(10)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(32 * 10, 64)
        self.fc2 = nn.Linear(64, n_classes)
        
    def forward(self, x):
        # x: (batch, n_channels, n_times)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# 初始化模型、损失函数和优化器
model = SimpleEEGNet(n_channels=n_ch, n_times=n_t, n_classes=len(np.unique(y_segments)))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 8. 训练循环
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
criterion.to(device)

n_epochs = 10
for epoch in range(n_epochs):
    model.train()
    running_loss = 0.0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {running_loss/len(train_loader):.4f}")

# 9. 测试评估
model.eval()
y_pred = []
with torch.no_grad():
    for X_batch, _ in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        _, preds = torch.max(outputs, 1)
        y_pred.extend(preds.cpu().numpy())

# 输出分类报告
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 可选：混淆矩阵热力图
import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()