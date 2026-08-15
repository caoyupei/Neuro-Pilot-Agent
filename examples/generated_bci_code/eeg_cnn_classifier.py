import numpy as np
import mne
import moabb
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
from moabb.evaluations import WithinSessionEvaluation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
import tensorflow as tf

# 设置随机种子以确保可复现性
tf.random.set_seed(42)
np.random.seed(42)

# 1. 加载BCI数据集（BNCI 2014-001，含左手/右手/双脚/舌头运动想象）
dataset = BNCI2014001()
paradigm = MotorImagery(events=['left_hand', 'right_hand'], n_classes=2)  # 二分类：左手 vs 右手
X, y, metadata = paradigm.get_data(dataset, subjects=[1])  # 仅加载受试者1用于演示

# 2. 数据预处理：转换为MNE Epochs对象并重采样
sfreq = 250  # 原始采样率
ch_names = ['Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'PO8', 'Oz']
montage = make_standard_montage('standard_1005')
info = mne.create_info(ch_names, sfreq=sfreq, ch_types='eeg')
info.set_montage(montage)

# 构造Epochs（假设每个trial为3秒，从cue后0.5–3.5s截取）
tmin, tmax = 0.5, 3.5
epochs = mne.EpochsArray(X, info, tmin=tmin, baseline=None)
epochs.pick_channels(ch_names)  # 仅保留指定电极
epochs.resample(128)  # 降采样至128 Hz以降低计算量
X_clean = epochs.get_data()  # shape: (n_trials, n_channels, n_times)

# 3. 标签编码与划分训练/测试集
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

# 划分数据集（保持时间序列完整性，不打乱trial顺序）
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_cat, test_size=0.2, stratify=y_encoded, random_state=42
)

# 4. CNN模型构建（适配EEG 2D输入：[n_channels, n_times] → 添加batch维度后为 [N, C, T, 1]）
# 转换为 (N, C, T, 1) 格式（通道优先，符合TensorFlow默认）
X_train = X_train[..., np.newaxis]  # shape: (n_train, n_ch, n_time, 1)
X_test = X_test[..., np.newaxis]

model = Sequential([
    # 第一卷积块
    Conv2D(32, (1, 16), activation='relu', input_shape=X_train.shape[1:], padding='same'),
    BatchNormalization(),
    MaxPooling2D((1, 4)),
    Dropout(0.2),
    
    # 第二卷积块
    Conv2D(64, (1, 8), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((1, 4)),
    Dropout(0.3),
    
    # 第三卷积块
    Conv2D(128, (1, 4), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((1, 2)),
    Dropout(0.4),
    
    # 分类头
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(y_cat.shape[1], activation='softmax')  # 二分类输出
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# 5. 训练模型
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=50,
    validation_data=(X_test, y_test),
    verbose=1
)

# 6. 评估
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# 可选：绘制训练曲线
import matplotlib.pyplot as plt
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()