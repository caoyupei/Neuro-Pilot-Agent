import numpy as np
import mne
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, cohen_kappa_score
import warnings
warnings.filterwarnings('ignore')

# 加载运动想象数据集（BNCI 2014-001，含右手/左手/脚/舌四类MI任务）
dataset = BNCI2014001()
paradigm = MotorImagery(events=['left_hand', 'right_hand'], tmin=0, tmax=3)

# 获取单个被试的原始数据（以被试1为例）
subjects = dataset.subject_list[:1]  # 仅用第1位被试演示
X, y, metadata = paradigm.get_data(dataset, subjects=subjects)

# 构建SVM分类器流水线：标准化 + SVM（RBF核）
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42))
])

# 设置10折分层交叉验证（StratifiedKFold确保每折类别比例一致）
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# 执行交叉验证，返回每折的准确率
scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')

# 输出交叉验证结果
print(f"10-fold CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
print(f"Accuracy per fold: {scores}")

# 可选：额外计算Kappa系数（更鲁棒的评估指标）
def kappa_scorer(estimator, X, y):
    y_pred = estimator.predict(X)
    return cohen_kappa_score(y, y_pred)

kappa_scores = cross_val_score(pipeline, X, y, cv=cv, scoring=kappa_scorer)
print(f"10-fold CV Kappa: {kappa_scores.mean():.4f} ± {kappa_scores.std():.4f}")