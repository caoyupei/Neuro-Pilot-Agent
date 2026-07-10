# ============================================================================
# Neuro-Pilot 应用 Dockerfile
# ============================================================================
#
# 构建镜像：
#   docker build -t neuro-pilot:latest .
#
# 运行容器：
#   docker run -p 8501:8501 --env-file .env neuro-pilot:latest
#
# 多阶段构建说明：
#   Stage 1 (builder) — 安装依赖，缓存 pip 包
#   Stage 2 (runtime) — 只复制运行时需要的文件，镜像更小
# ============================================================================

# ---- Stage 1: 构建阶段 ----
FROM python:3.10-slim AS builder

WORKDIR /build

# 安装系统依赖（PyMuPDF 需要）
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# 先复制依赖文件，利用 Docker 缓存层
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- Stage 2: 运行阶段 ----
FROM python:3.10-slim AS runtime

WORKDIR /app

# 安装运行时系统依赖
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# 从 builder 阶段复制已安装的 Python 包
COPY --from=builder /install /usr/local

# 创建非 root 用户（安全最佳实践）
RUN groupadd -r neuro && useradd -r -g neuro -d /app -s /sbin/nologin neuro

# 复制项目文件
COPY config/ config/
COPY src/ src/
COPY scripts/ scripts/
COPY main.py .
COPY pyproject.toml .

# 创建数据目录
RUN mkdir -p data/chroma_db knowledge_base/papers_selected

# 设置文件权限
RUN chown -R neuro:neuro /app

# 切换到非 root 用户
USER neuro

# 暴露 Streamlit 端口
EXPOSE 8501

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8501/_stcore/health')" || exit 1

# 启动 Streamlit 应用
CMD ["python", "-m", "streamlit", "run", "src/ui/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
