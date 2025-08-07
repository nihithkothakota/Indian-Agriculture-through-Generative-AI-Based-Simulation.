# 🐳 GenAI Agricultural System - Deployment Guide

This guide covers deploying the GenAI Agricultural Decision Support System using Docker and Docker Compose for various environments.

## 📋 Table of Contents

- [🚀 Quick Start](#-quick-start)
- [🐳 Docker Deployment](#-docker-deployment)
- [⚙️ Environment Configurations](#️-environment-configurations)
- [🔧 Production Deployment](#-production-deployment)
- [🛠️ Development Setup](#️-development-setup)
- [🎮 GPU Support](#-gpu-support)
- [📊 Monitoring](#-monitoring)
- [🔒 Security](#-security)
- [📈 Scaling](#-scaling)
- [🚨 Troubleshooting](#-troubleshooting)

## 🚀 Quick Start

### Prerequisites
- Docker Engine 20.10+
- Docker Compose 2.0+
- 4GB+ RAM (8GB+ recommended)
- 10GB+ disk space

### Basic Deployment
```bash
# Clone the repository
git clone https://github.com/yourusername/genai-agricultural-system.git
cd genai-agricultural-system

# Build and run the application
docker-compose up -d

# Access the application
open http://localhost:8501
```

## 🐳 Docker Deployment

### Single Container Deployment
```bash
# Build the production image
docker build -t genai-agricultural:latest .

# Run the container
docker run -d \
  --name genai-app \
  -p 8501:8501 \
  -v genai-data:/app/data \
  -v genai-models:/app/models \
  genai-agricultural:latest
```

### Multi-Stage Build Options

The Dockerfile includes multiple build targets for different use cases:

#### 1. Production (Default)
```bash
docker build -t genai-agricultural:prod --target production .
```

#### 2. Development
```bash
docker build -t genai-agricultural:dev --target development .
```

#### 3. GPU Support
```bash
docker build -t genai-agricultural:gpu --target gpu .
```

#### 4. Lightweight (Alpine)
```bash
docker build -t genai-agricultural:lightweight --target alpine-production .
```

## ⚙️ Environment Configurations

### Docker Compose Profiles

The `docker-compose.yml` includes different profiles for various deployment scenarios:

#### Production Deployment
```bash
# Full production stack with monitoring
docker-compose --profile production --profile monitoring up -d

# Production with database and cache
docker-compose --profile production up -d
```

#### Development Environment
```bash
# Development with hot-reload
docker-compose --profile development up -d
```

#### GPU-Enabled Deployment
```bash
# GPU support for ML models
docker-compose --profile gpu up -d
```

#### Lightweight Deployment
```bash
# Minimal resource usage
docker-compose --profile lightweight up -d
```

### Environment Variables

Create a `.env` file for custom configuration:

```bash
# Application Configuration
MODEL_TYPE=xgboost
LATENT_DIM=32
HIDDEN_DIM=128
REPORT_TEMPLATE=comprehensive
PAGE_SIZE=A4

# Database Configuration
DATABASE_URL=postgresql://genai_user:genai_password@postgres:5432/genai_agricultural

# Redis Configuration
REDIS_URL=redis://redis:6379/0

# Monitoring Configuration
PROMETHEUS_ENABLED=true
GRAFANA_ENABLED=true

# Security Configuration
SECRET_KEY=your-secret-key-here
DEBUG=false
```

## 🔧 Production Deployment

### Full Production Stack
```bash
# Deploy with all production services
docker-compose --profile production --profile monitoring up -d

# Services included:
# - genai-app (main application)
# - nginx (reverse proxy)
# - redis (caching)
# - postgres (database)
# - prometheus (monitoring)
# - grafana (dashboards)
```

### Production Configuration

#### 1. Nginx Reverse Proxy
Create `nginx/nginx.conf`:
```nginx
events {
    worker_connections 1024;
}

http {
    upstream streamlit {
        server genai-app:8501;
    }

    server {
        listen 80;
        server_name your-domain.com;

        location / {
            proxy_pass http://streamlit;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
    }
}
```

#### 2. SSL Configuration
```bash
# Generate SSL certificates
mkdir -p nginx/ssl
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
    -keyout nginx/ssl/nginx.key \
    -out nginx/ssl/nginx.crt
```

#### 3. Database Initialization
Create `sql/init.sql`:
```sql
-- Create database schema
CREATE TABLE IF NOT EXISTS simulations (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255),
    parameters JSONB,
    results JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS models (
    id SERIAL PRIMARY KEY,
    model_type VARCHAR(100),
    model_path VARCHAR(500),
    accuracy FLOAT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Resource Limits
```yaml
# In docker-compose.yml
deploy:
  resources:
    limits:
      memory: 4G
      cpus: '2.0'
    reservations:
      memory: 2G
      cpus: '1.0'
```

## 🛠️ Development Setup

### Development Environment
```bash
# Start development environment
docker-compose --profile development up -d

# Access services:
# - Streamlit: http://localhost:8501
# - Jupyter: http://localhost:8888
```

### Development Features
- **Hot Reload**: Code changes automatically restart the application
- **Debug Mode**: Enhanced logging and error reporting
- **Jupyter Notebooks**: Interactive development environment
- **Volume Mounting**: Direct code editing from host

### Development Workflow
```bash
# 1. Start development environment
docker-compose --profile development up -d

# 2. Make code changes (automatically reflected)

# 3. Run tests
docker exec genai-agricultural-dev pytest tests/

# 4. Format code
docker exec genai-agricultural-dev black .
docker exec genai-agricultural-dev flake8 .

# 5. Build production image
docker build -t genai-agricultural:latest --target production .
```

## 🎮 GPU Support

### Prerequisites
- NVIDIA GPU with CUDA support
- NVIDIA Docker runtime
- CUDA 11.8+ drivers

### GPU Deployment
```bash
# Install NVIDIA Docker runtime
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Deploy with GPU support
docker-compose --profile gpu up -d
```

### GPU Configuration
```yaml
# In docker-compose.yml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

### Verify GPU Access
```bash
# Check GPU availability
docker exec genai-agricultural-gpu nvidia-smi

# Test PyTorch GPU support
docker exec genai-agricultural-gpu python -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU count: {torch.cuda.device_count()}')
"
```

## 📊 Monitoring

### Prometheus Configuration
Create `monitoring/prometheus.yml`:
```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'genai-app'
    static_configs:
      - targets: ['genai-app:8501']
    metrics_path: '/metrics'
    scrape_interval: 5s

  - job_name: 'redis'
    static_configs:
      - targets: ['redis:6379']

  - job_name: 'postgres'
    static_configs:
      - targets: ['postgres:5432']
```

### Grafana Dashboards
Create `monitoring/grafana/dashboards/dashboard.json`:
```json
{
  "dashboard": {
    "title": "GenAI Agricultural System",
    "panels": [
      {
        "title": "Application Metrics",
        "type": "graph",
        "targets": [
          {
            "expr": "streamlit_requests_total",
            "legendFormat": "Total Requests"
          }
        ]
      }
    ]
  }
}
```

### Monitoring Deployment
```bash
# Deploy with monitoring
docker-compose --profile monitoring up -d

# Access monitoring:
# - Prometheus: http://localhost:9090
# - Grafana: http://localhost:3000 (admin/admin)
```

## 🔒 Security

### Security Best Practices

#### 1. Non-Root User
```dockerfile
# Already configured in Dockerfile
RUN groupadd -r appuser && useradd -r -g appuser appuser
USER appuser
```

#### 2. Secrets Management
```bash
# Create secrets
echo "your-secret-key" | docker secret create genai_secret_key -

# Use in docker-compose.yml
secrets:
  - genai_secret_key
```

#### 3. Network Security
```yaml
# Isolated networks
networks:
  genai-network:
    driver: bridge
    internal: true  # No external access
```

#### 4. Resource Limits
```yaml
# Prevent resource exhaustion
deploy:
  resources:
    limits:
      memory: 4G
      cpus: '2.0'
```

### SSL/TLS Configuration
```nginx
# HTTPS configuration
server {
    listen 443 ssl;
    ssl_certificate /etc/nginx/ssl/nginx.crt;
    ssl_certificate_key /etc/nginx/ssl/nginx.key;
    
    # Security headers
    add_header Strict-Transport-Security "max-age=31536000" always;
    add_header X-Frame-Options DENY;
    add_header X-Content-Type-Options nosniff;
}
```

## 📈 Scaling

### Horizontal Scaling
```bash
# Scale the application
docker-compose up -d --scale genai-app=3

# Load balancer configuration
upstream streamlit {
    server genai-app:8501;
    server genai-app_2:8501;
    server genai-app_3:8501;
}
```

### Vertical Scaling
```yaml
# Increase resources
deploy:
  resources:
    limits:
      memory: 8G
      cpus: '4.0'
    reservations:
      memory: 4G
      cpus: '2.0'
```

### Database Scaling
```yaml
# PostgreSQL with replication
postgres-master:
  image: postgres:15-alpine
  environment:
    POSTGRES_DB: genai_agricultural
    POSTGRES_USER: genai_user
    POSTGRES_PASSWORD: genai_password

postgres-replica:
  image: postgres:15-alpine
  environment:
    POSTGRES_DB: genai_agricultural
    POSTGRES_USER: genai_user
    POSTGRES_PASSWORD: genai_password
  depends_on:
    - postgres-master
```

## 🚨 Troubleshooting

### Common Issues

#### 1. Port Already in Use
```bash
# Check port usage
sudo lsof -i :8501

# Kill process or change port
docker-compose up -d -p 8502:8501
```

#### 2. Memory Issues
```bash
# Check container memory usage
docker stats

# Increase memory limits
docker-compose up -d --scale genai-app=1
```

#### 3. GPU Not Available
```bash
# Check NVIDIA Docker installation
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu22.04 nvidia-smi

# Verify PyTorch GPU support
docker exec genai-agricultural-gpu python -c "import torch; print(torch.cuda.is_available())"
```

#### 4. Database Connection Issues
```bash
# Check database status
docker-compose logs postgres

# Reset database
docker-compose down -v
docker-compose up -d postgres
```

### Logs and Debugging
```bash
# View application logs
docker-compose logs -f genai-app

# Access container shell
docker exec -it genai-agricultural-app /bin/bash

# Check health status
docker-compose ps
```

### Performance Optimization
```bash
# Monitor resource usage
docker stats

# Optimize image size
docker build --target production --no-cache .

# Clean up unused resources
docker system prune -a
```

## 📚 Additional Resources

### Useful Commands
```bash
# Build and push to registry
docker build -t your-registry/genai-agricultural:latest .
docker push your-registry/genai-agricultural:latest

# Backup data
docker run --rm -v genai-data:/data -v $(pwd):/backup alpine tar czf /backup/data-backup.tar.gz -C /data .

# Restore data
docker run --rm -v genai-data:/data -v $(pwd):/backup alpine tar xzf /backup/data-backup.tar.gz -C /data

# Update application
docker-compose pull
docker-compose up -d
```

### Production Checklist
- [ ] SSL/TLS certificates configured
- [ ] Environment variables set
- [ ] Database backups scheduled
- [ ] Monitoring alerts configured
- [ ] Resource limits defined
- [ ] Security headers enabled
- [ ] Log rotation configured
- [ ] Health checks implemented

---

**For additional support, please refer to the main README.md or create an issue on GitHub.** 