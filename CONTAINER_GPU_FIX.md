# 容器 GPU 访问问题修复指南

## 问题症状

运行代码时出现：
```
RuntimeError: CUDA is not available
cuInit failed with error 100 (CUDA_ERROR_NO_DEVICE)
```

## 根本原因

这是一个**容器环境配置问题**。CUDA 驱动无法找到 GPU 设备，通常是因为：
1. 容器没有正确挂载 GPU 设备
2. 没有使用 `--gpus` 或 `nvidia-docker` 运行容器
3. 设备文件权限问题

## 诊断步骤

### 1. 检查设备文件

```bash
ls -la /dev/nvidia*
```

应该看到类似：
```
crw-rw-rw- 1 root root 195, 0 Oct 16 09:34 /dev/nvidia0
crw-rw-rw- 1 root root 195, 255 Oct 16 09:34 /dev/nvidiactl
```

如果没有这些文件，说明 GPU 设备没有正确传递给容器。

### 2. 运行诊断脚本

```bash
python3 /app/nano-vllm/diagnose_cuda.py
python3 /app/nano-vllm/test_cuda_direct.py
```

### 3. 检查容器运行方式

如果使用 Docker，确保使用以下方式之一：

**方法 1: 使用 --gpus 标志（推荐）**
```bash
docker run --gpus all your-image
```

**方法 2: 使用 nvidia-docker2**
```bash
nvidia-docker run your-image
```

**方法 3: 使用 docker-compose**
```yaml
version: '3'
services:
  your-service:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

## 解决方案

### 方案 1: 重新启动容器（如果可能）

如果容器已经运行，需要重新启动并确保 GPU 访问：

```bash
# 停止当前容器
docker stop <container-id>

# 使用 GPU 支持重新启动
docker run --gpus all <your-image>
```

### 方案 2: 检查 Docker 配置

确保 Docker 支持 GPU：

```bash
# 检查 nvidia-container-toolkit 是否安装
which nvidia-container-runtime

# 检查 Docker 配置
cat /etc/docker/daemon.json
```

应该包含：
```json
{
  "runtimes": {
    "nvidia": {
      "path": "nvidia-container-runtime",
      "runtimeArgs": []
    }
  }
}
```

### 方案 3: 如果使用 Kubernetes

确保 Pod 配置包含 GPU 资源请求：

```yaml
apiVersion: v1
kind: Pod
spec:
  containers:
  - name: your-container
    resources:
      limits:
        nvidia.com/gpu: 1
```

### 方案 4: 如果使用其他容器运行时

- **Podman**: 使用 `--device` 标志
- **Singularity**: 使用 `--nv` 标志
- **LXC/LXD**: 需要配置 GPU passthrough

## 验证修复

修复后，运行以下命令验证：

```bash
# 1. 检查设备文件
ls -la /dev/nvidia*

# 2. 测试 CUDA 驱动
python3 /app/nano-vllm/test_cuda_direct.py

# 3. 测试 PyTorch
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# 4. 运行示例
python3 example.py
```

## 如果问题持续

如果上述方案都无法解决问题，可能需要：

1. **检查主机 GPU 状态**:
   ```bash
   # 在主机上运行
   nvidia-smi
   ```

2. **检查驱动版本兼容性**:
   - 容器内的 CUDA 版本应该与主机驱动兼容
   - PyTorch CUDA 版本应该与容器 CUDA 版本匹配

3. **联系系统管理员**:
   - 可能需要检查容器编排系统的配置
   - 可能需要检查 GPU 资源分配策略

## 相关文件

- `/app/nano-vllm/diagnose_cuda.py` - CUDA 诊断脚本
- `/app/nano-vllm/test_cuda_direct.py` - 直接 CUDA API 测试
- `/app/nano-vllm/nanovllm/engine/model_runner.py` - 已添加详细错误信息
