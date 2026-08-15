# 💻 Agent 自主生成 BCI 算法示例库 (Generated BCI Code Examples)

本目录包含 **Neuro-Pilot Agent** 在实际运行与评估中，基于文献知识库、经过沙盒执行与 **Self-Correction 自反思修复** 后自主生成的完整、可执行 Python 脑机接口（BCI）算法代码。

---

## 📂 代码清单与分类

### 1. 经典空间滤波与特征提取 (Spatial Filtering)
- [`csp_classifier.py`](csp_classifier.py): 基于 MNE 与 Scikit-learn 的共空间模式（CSP + SVM）运动想象分类流水线。
- [`fbcsp_feature_extraction.py`](fbcsp_feature_extraction.py): 滤波器组共空间模式（Filter Bank CSP）多频带特征提取实现。
- [`fb_csp_feature_extraction.py`](fb_csp_feature_extraction.py): 频带划分与多通道协方差矩阵计算。

### 2. 脑电数据加载与信号预处理 (Loading & Preprocessing)
- [`eeg_data_loading.py`](eeg_data_loading.py): 基于 `mne.io` 与 `moabb` 标准数据集加载（BNCI 2014-001 等）。
- [`eeg_preprocessing.py`](eeg_preprocessing.py): 带通滤波（4-40Hz）、50Hz 陷波、基线校正与 Epoch 提取。
- [`bci_full_pipeline.py`](bci_full_pipeline.py): 从原始数据加载、滤波分段到特征分类的端到端全流程。
- [`complete_bci_pipeline.py`](complete_bci_pipeline.py): 包含完整异常捕获与日志记录的标准 BCI 流水线。

### 3. 机器学习与深度学习分类器 (Classifiers)
- [`svm_classifier.py`](svm_classifier.py): 支持向量机（SVM / RBF 核）脑电解码分类器。
- [`svm_cross_validation.py`](svm_cross_validation.py): 5 折分层交叉验证（Stratified K-Fold）评估。
- [`eeg_cnn_classifier.py`](eeg_cnn_classifier.py): 基于 PyTorch 的 EEG 深度卷积神经网络（CNN）运动想象分类模型。
- [`simple_nn_classifier.py`](simple_nn_classifier.py): 全连接神经网络（MLP）脑电解码模型。

### 4. 脑电可视化与调试 (Visualization & Debugging)
- [`eeg_visualization.py`](eeg_visualization.py): PSD 功率谱密度曲线与 Topomap 脑地形图绘制。
- [`visualization_tsne.py`](visualization_tsne.py): CSP 特征降维与 t-SNE 二维流形可视化散点图。
- [`eeg_topomap_debug.py`](eeg_topomap_debug.py): Agent 在自愈反思修复通道电极坐标对齐问题时生成的诊断脚本。
- [`debug_size_mismatch.py`](debug_size_mismatch.py): Agent 针对特征维度不匹配问题进行 shape 对齐修复的代码。
