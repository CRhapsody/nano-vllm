# CUDA 不可用问题修复指南

## 问题描述

运行 `example.py` 时出现错误：
```
ValueError: ProcessGroupNCCL is only supported with GPUs, no GPUs found!
```

## 根本原因

PyTorch 无法检测到 CUDA，即使：
- ✅ CUDA 驱动已安装（版本 580.95.05）
- ✅ GPU 设备文件存在
- ✅ CUDA 库文件存在且可加载
- ✅ PyTorch 编译时支持 CUDA 12.9

## 诊断步骤

### 1. 运行诊断脚本

```bash
python3 /app/nano-vllm/diagnose_cuda.py
```

这个脚本会检查：
- 环境变量设置
- PyTorch CUDA 支持情况
- CUDA 库路径
- 系统 CUDA 信息

### 2. 检查环境变量

确保设置了正确的环境变量：

```bash
# 设置可见的 GPU
export CUDA_VISIBLE_DEVICES="4,5,6,7"

# 设置 CUDA 库路径
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}"
```

### 3. 验证 CUDA 可用性

```bash
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"
```

## 可能的解决方案

### 方案 1: 设置环境变量（推荐）

在运行脚本之前设置环境变量：

```bash
export CUDA_VISIBLE_DEVICES="4,5,6,7"
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}"
python3 example.py
```

### 方案 2: 使用修复脚本

```bash
source /app/nano-vllm/fix_cuda_env.sh
python3 example.py
```

### 方案 3: 修改 example.py

在 `example.py` 开头添加环境变量设置：

```python
import os
# 设置 CUDA 库路径
os.environ['LD_LIBRARY_PATH'] = "/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:" + os.environ.get('LD_LIBRARY_PATH', '')
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
```

**注意**: 在 Python 中设置 `LD_LIBRARY_PATH` 可能不会生效，因为库加载发生在导入时。

### 方案 4: 检查驱动兼容性

PyTorch 2.9.1+cu129 需要 CUDA 12.9 驱动。检查驱动版本：

```bash
cat /proc/driver/nvidia/version
```

如果驱动版本不匹配，可能需要：
- 更新 NVIDIA 驱动
- 或使用与驱动版本匹配的 PyTorch 版本

## 代码改进

已在 `model_runner.py` 中添加了更好的错误检查：

1. **CUDA 可用性检查**: 在初始化 NCCL 之前检查 CUDA 是否可用
2. **GPU 数量检查**: 确保有足够的 GPU 用于 tensor parallel
3. **详细的错误信息**: 提供诊断信息和修复建议

## 如果问题持续

如果上述方案都无法解决问题，可能需要：

1. **重新安装 PyTorch**:
   ```bash
   pip uninstall torch
   pip install torch --index-url https://download.pytorch.org/whl/cu129
   ```

2. **检查容器/环境配置**: 如果在容器中运行，确保正确挂载了 GPU 设备

3. **联系系统管理员**: 可能需要检查系统级别的 CUDA 配置

## 相关文件

- `/app/nano-vllm/diagnose_cuda.py` - CUDA 诊断脚本
- `/app/nano-vllm/fix_cuda_env.sh` - 环境变量修复脚本
- `/app/nano-vllm/nanovllm/engine/model_runner.py` - 已添加 CUDA 检查的代码
