import numpy as np
import mne
from moabb.datasets import BNCI2014001, PhysionetMI  # 常用公开BCI数据集
from moabb.paradigms import MotorImagery
import warnings
warnings.filterwarnings('ignore')

def load_eeg_data(dataset_name='BNCI2014001', subject_id=1, sessions=None, runs=None):
    """
    加载标准BCI公开数据集（支持MOABB格式）
    
    Parameters:
    -----------
    dataset_name : str
        数据集名称，支持 'BNCI2014001'（4类MI，9被试）或 'PhysionetMI'（2类MI，109被试）
    subject_id : int
        被试编号（从1开始）
    sessions : list or None
        指定加载的session索引（如 [0] 表示第一个session）
    runs : list or None
        指定加载的run索引（如 [0, 1] 表示前两个run）
    
    Returns:
    --------
    raw_list : list of mne.io.Raw
        加载的原始EEG数据列表（每个元素为一个mne.Raw对象）
    """
    # 初始化数据集对象
    if dataset_name == 'BNCI2014001':
        dataset = BNCI2014001()
    elif dataset_name == 'PhysionetMI':
        dataset = PhysionetMI()
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}。仅支持 'BNCI2014001' 或 'PhysionetMI'")
    
    # 获取指定被试的原始数据（MOABB返回Raw对象列表）
    raw_list = dataset.get_data(subjects=[subject_id])
    
    # raw_list 结构：{subject_id: {session_id: {run_id: mne.Raw}}}
    # 展平为 Raw 对象列表
    flattened_raws = []
    for subj_data in raw_list.values():
        for session_data in subj_data.values():
            for run_data in session_data.values():
                flattened_raws.append(run_data)
    
    # 按用户指定的sessions/runs筛选（若提供）
    if sessions is not None or runs is not None:
        # 注意：MOABB中session/run索引需按实际键名处理，此处简化为取前N个
        if sessions is not None:
            flattened_raws = [flattened_raws[i] for i in sessions if i < len(flattened_raws)]
        if runs is not None:
            # 实际应用中runs对应不同trial块，此处保持全部（因MOABB已按run组织）
            pass
    
    print(f"✅ 成功加载 {dataset_name} 被试 {subject_id} 的 {len(flattened_raws)} 个原始数据段")
    return flattened_raws


def load_custom_edf(filepath):
    """
    加载自定义EDF格式EEG文件（常见于临床/实验采集）
    
    Parameters:
    -----------
    filepath : str
        .edf 或 .edf+ 文件路径
    
    Returns:
    --------
    raw : mne.io.Raw
        MNE Raw对象，包含完整EEG信号与通道信息
    """
    try:
        raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
        print(f"✅ 成功加载EDF文件: {filepath}")
        print(f"   通道数: {len(raw.ch_names)}, 采样率: {raw.info['sfreq']} Hz, 时长: {int(raw.n_times / raw.info['sfreq'])} 秒")
        return raw
    except Exception as e:
        raise IOError(f"❌ 加载EDF文件失败: {filepath}\n{e}")


def load_sample_data():
    """
    快速加载MNE内置示例EEG数据（用于调试/演示）
    
    Returns:
    --------
    raw : mne.io.Raw
        示例脑电数据（含EOG、ECG伪迹通道）
    """
    sample_data_folder = mne.datasets.sample.data_path()
    sample_data_raw_file = sample_data_folder / 'MEG' / 'sample' / 'sample_audvis_raw.fif'
    raw = mne.io.read_raw_fif(sample_data_raw_file, preload=True, verbose=False)
    # 仅保留EEG通道用于BCI流程演示
    raw.pick_types(eeg=True, eog=False, ecg=False, stim=False)
    print("✅ 已加载MNE示例EEG数据（仅EEG通道）")
    return raw


# 示例用法（取消注释可直接运行测试）
if __name__ == "__main__":
    # 方式1：加载公开BCI数据集（需提前运行 `moabb.datasets.download()`）
    # raws = load_eeg_data(dataset_name='BNCI2014001', subject_id=1)

    # 方式2：加载本地EDF文件（替换为你的实际路径）
    # raws = [load_custom_edf("path/to/your/file.edf")]

    # 方式3：加载内置示例数据（无需下载，立即可用）
    raws = [load_sample_data()]

    # 查看第一个数据段基本信息
    if raws:
        raw = raws[0]
        print(f"\n📊 数据概览:")
        print(f"   通道: {raw.ch_names[:5]}{'...' if len(raw.ch_names) > 5 else ''}")
        print(f"   形状: {raw.get_data().shape}")
        print(f"   时间范围: {raw.times[0]:.2f}s – {raw.times[-1]:.2f}s")