FROM python:3.10-slim

# 安装 BCI 相关依赖
RUN pip install --no-cache-dir \
    mne \
    moabb \
    numpy \
    scipy \
    scikit-learn \
    pandas \
    matplotlib

# 创建非 root 用户
RUN useradd -m -u 1000 sandbox
USER sandbox
WORKDIR /home/sandbox

# 设置资源限制
ENV PYTHONUNBUFFERED=1
