# =============================================================================
# GenAI Agricultural Decision Support System - Dockerfile
# =============================================================================
# Multi-stage build for optimized production deployment
# Stage 1: Base image with system dependencies
# Stage 2: Python environment with dependencies
# Stage 3: Application deployment
# =============================================================================

# =============================================================================
# STAGE 1: Base System Setup
# =============================================================================
FROM ubuntu:22.04 as base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    # Python and pip
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3-venv \
    # System utilities
    curl \
    wget \
    git \
    unzip \
    # Scientific computing dependencies
    build-essential \
    cmake \
    pkg-config \
    # Graphics and visualization dependencies
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    # Additional libraries for ML/AI
    libblas-dev \
    liblapack-dev \
    libatlas-base-dev \
    gfortran \
    # Clean up
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser

# =============================================================================
# STAGE 2: Python Environment Setup
# =============================================================================
FROM base as python-deps

# Set Python version
ENV PYTHON_VERSION=3.10
ENV PYTHONPATH=/app

# Upgrade pip and install wheel
RUN python3 -m pip install --upgrade pip setuptools wheel

# Copy requirements file
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Install additional production dependencies
RUN pip3 install --no-cache-dir \
    gunicorn \
    uvicorn \
    python-multipart \
    # Monitoring and logging
    prometheus-client \
    structlog \
    # Security
    cryptography \
    # Performance
    uvloop \
    # Development tools (optional, can be removed for production)
    black \
    flake8 \
    pytest

# =============================================================================
# STAGE 3: Application Deployment
# =============================================================================
FROM python-deps as production

# Set production environment variables
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_ENABLE_CORS=false
ENV STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV STREAMLIT_SERVER_MAX_UPLOAD_SIZE=200
ENV STREAMLIT_SERVER_FILE_WATCHER_TYPE=poll

# Create application directories
RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/data/synthetic \
    /app/models \
    /app/logs \
    /app/reports \
    /app/cache

# Copy application code
COPY . /app/

# Set proper permissions
RUN chown -R appuser:appuser /app \
    && chmod -R 755 /app

# Switch to non-root user
USER appuser

# Create health check script
RUN echo '#!/bin/bash\n\
curl -f http://localhost:8501/_stcore/health || exit 1' > /app/healthcheck.sh \
    && chmod +x /app/healthcheck.sh

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD /app/healthcheck.sh

# Default command to run Streamlit
CMD ["streamlit", "run", "dashboard/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=true", \
     "--browser.gatherUsageStats=false", \
     "--server.maxUploadSize=200", \
     "--server.fileWatcherType=poll"]

# =============================================================================
# STAGE 4: Development Environment (Optional)
# =============================================================================
FROM python-deps as development

# Set development environment variables
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=false
ENV STREAMLIT_SERVER_ENABLE_CORS=true
ENV STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=true
ENV STREAMLIT_SERVER_MAX_UPLOAD_SIZE=200
ENV STREAMLIT_SERVER_FILE_WATCHER_TYPE=auto

# Install development dependencies
RUN pip3 install --no-cache-dir \
    jupyter \
    ipython \
    ipykernel \
    notebook \
    # Testing
    pytest \
    pytest-cov \
    pytest-mock \
    # Code quality
    black \
    flake8 \
    isort \
    mypy \
    # Documentation
    sphinx \
    sphinx-rtd-theme \
    # Debugging
    ipdb \
    # Monitoring
    memory-profiler \
    line-profiler

# Create application directories
RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/data/synthetic \
    /app/models \
    /app/logs \
    /app/reports \
    /app/cache \
    /app/notebooks

# Copy application code
COPY . /app/

# Set proper permissions
RUN chown -R appuser:appuser /app \
    && chmod -R 755 /app

# Switch to non-root user
USER appuser

# Expose ports for development
EXPOSE 8501 8888

# Development command with auto-reload
CMD ["streamlit", "run", "dashboard/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=false", \
     "--server.enableCORS=true", \
     "--server.enableXsrfProtection=false", \
     "--browser.gatherUsageStats=true", \
     "--server.maxUploadSize=200", \
     "--server.fileWatcherType=auto"]

# =============================================================================
# STAGE 5: GPU Support (Optional)
# =============================================================================
FROM nvidia/cuda:11.8-devel-ubuntu22.04 as gpu

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3-venv \
    curl \
    wget \
    git \
    unzip \
    build-essential \
    cmake \
    pkg-config \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libblas-dev \
    liblapack-dev \
    libatlas-base-dev \
    gfortran \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Upgrade pip and install PyTorch with CUDA support
RUN python3 -m pip install --upgrade pip setuptools wheel

# Copy requirements file
COPY requirements.txt /app/requirements.txt

# Install PyTorch with CUDA support first
RUN pip3 install --no-cache-dir \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
RUN pip3 install --no-cache-dir -r requirements.txt

# Install production dependencies
RUN pip3 install --no-cache-dir \
    gunicorn \
    uvicorn \
    python-multipart \
    prometheus-client \
    structlog \
    cryptography \
    uvloop

# Create application directories
RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/data/synthetic \
    /app/models \
    /app/logs \
    /app/reports \
    /app/cache

# Copy application code
COPY . /app/

# Set proper permissions
RUN chown -R appuser:appuser /app \
    && chmod -R 755 /app

# Switch to non-root user
USER appuser

# Create health check script
RUN echo '#!/bin/bash\n\
curl -f http://localhost:8501/_stcore/health || exit 1' > /app/healthcheck.sh \
    && chmod +x /app/healthcheck.sh

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD /app/healthcheck.sh

# GPU-enabled command
CMD ["streamlit", "run", "dashboard/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=true", \
     "--browser.gatherUsageStats=false", \
     "--server.maxUploadSize=200", \
     "--server.fileWatcherType=poll"]

# =============================================================================
# STAGE 6: Lightweight Production (Alpine-based)
# =============================================================================
FROM python:3.10-alpine as alpine-production

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apk add --no-cache \
    build-base \
    linux-headers \
    curl \
    git \
    # Graphics dependencies
    mesa-gl \
    mesa-dri-gallium \
    # Scientific computing
    openblas-dev \
    lapack-dev \
    gfortran

# Create non-root user
RUN addgroup -g 1000 appuser && \
    adduser -D -s /bin/sh -u 1000 -G appuser appuser

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Copy requirements file
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install production dependencies
RUN pip install --no-cache-dir \
    gunicorn \
    uvicorn \
    python-multipart \
    prometheus-client \
    structlog

# Create application directories
RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/data/synthetic \
    /app/models \
    /app/logs \
    /app/reports \
    /app/cache

# Copy application code
COPY . /app/

# Set proper permissions
RUN chown -R appuser:appuser /app \
    && chmod -R 755 /app

# Switch to non-root user
USER appuser

# Create health check script
RUN echo '#!/bin/sh\n\
wget --quiet --tries=1 --spider http://localhost:8501/_stcore/health || exit 1' > /app/healthcheck.sh \
    && chmod +x /app/healthcheck.sh

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD /app/healthcheck.sh

# Lightweight production command
CMD ["streamlit", "run", "dashboard/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.enableCORS=false", \
     "--server.enableXsrfProtection=true", \
     "--browser.gatherUsageStats=false", \
     "--server.maxUploadSize=200", \
     "--server.fileWatcherType=poll"]

# =============================================================================
# METADATA
# =============================================================================
LABEL maintainer="GenAI Agricultural System Team <support@genai-agricultural.com>"
LABEL version="1.0.0"
LABEL description="GenAI Agricultural Decision Support System with Streamlit"
LABEL org.opencontainers.image.title="GenAI Agricultural System"
LABEL org.opencontainers.image.description="AI-Powered Agricultural Simulation & Optimization Platform"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.authors="GenAI Agricultural System Team"
LABEL org.opencontainers.image.url="https://github.com/yourusername/genai-agricultural-system"
LABEL org.opencontainers.image.source="https://github.com/yourusername/genai-agricultural-system"
LABEL org.opencontainers.image.licenses="MIT" 