#!/bin/bash
# 修复 CUDA 环境变量，使 PyTorch 能够检测到 CUDA

# 添加 CUDA 库路径到 LD_LIBRARY_PATH
export LD_LIBRARY_PATH="/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}"

# 验证 CUDA 是否可用
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"

echo ""
echo "如果 CUDA 现在可用，请使用以下命令运行你的脚本："
echo "export LD_LIBRARY_PATH=\"/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:\${LD_LIBRARY_PATH}\""
echo "python3 example.py"
