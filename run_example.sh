#!/bin/bash
# 运行 example.py 的包装脚本
# 在导入 PyTorch 之前设置必要的环境变量

# 设置 CUDA 可见设备
export CUDA_VISIBLE_DEVICES="4,5,6,7"

# 设置 CUDA 库路径（必须在导入 PyTorch 之前）
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}"

# 验证 CUDA 是否可用
echo "检查 CUDA 环境..."
python3 -c "
import sys
import os
print(f'CUDA_VISIBLE_DEVICES: {os.environ.get(\"CUDA_VISIBLE_DEVICES\", \"Not set\")}')
print(f'LD_LIBRARY_PATH: {os.environ.get(\"LD_LIBRARY_PATH\", \"Not set\")[:200]}...')

import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA compiled: {torch.version.cuda}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
else:
    print('⚠️  CUDA 不可用！')
    print('请运行诊断脚本: python3 /app/nano-vllm/diagnose_cuda.py')
    sys.exit(1)
"

if [ $? -ne 0 ]; then
    echo ""
    echo "CUDA 检查失败，请先解决 CUDA 问题。"
    echo "运行诊断: python3 /app/nano-vllm/diagnose_cuda.py"
    exit 1
fi

echo ""
echo "CUDA 环境正常，运行 example.py..."
echo ""

# 运行 example.py
python3 example.py
