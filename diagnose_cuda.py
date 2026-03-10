#!/usr/bin/env python3
"""
CUDA 诊断脚本
用于检查 PyTorch 的 CUDA 支持情况
"""

import os
import sys

print("=" * 80)
print("CUDA 环境诊断")
print("=" * 80)

print("\n1. 环境变量:")
print(f"   CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
print(f"   LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', 'Not set')}")
print(f"   CUDA_HOME: {os.environ.get('CUDA_HOME', 'Not set')}")
print(f"   PATH: {os.environ.get('PATH', 'Not set')[:200]}...")

print("\n2. PyTorch 信息:")
try:
    import torch
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA compiled version: {torch.version.cuda}")
    print(f"   cuDNN compiled version: {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"   CUDA device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("   ⚠️  CUDA 不可用！")
        print("\n   可能的原因:")
        print("   1. CUDA 驱动未正确安装")
        print("   2. CUDA 库路径未正确设置")
        print("   3. PyTorch 安装时未包含 CUDA 支持")
        print("   4. CUDA_VISIBLE_DEVICES 设置错误")
        
        # 尝试检查库路径
        print("\n   尝试查找 CUDA 库:")
        import ctypes
        cuda_lib_paths = [
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudart.so",
            "/usr/lib/x86_64-linux-gnu/libcudart.so",
        ]
        for lib_path in cuda_lib_paths:
            if os.path.exists(lib_path):
                print(f"   ✓ 找到: {lib_path}")
                try:
                    ctypes.CDLL(lib_path)
                    print(f"     ✓ 可以加载")
                except Exception as e:
                    print(f"     ✗ 无法加载: {e}")
            else:
                print(f"   ✗ 未找到: {lib_path}")
        
except ImportError:
    print("   ✗ PyTorch 未安装")
    sys.exit(1)

print("\n3. 系统 CUDA 信息:")
cuda_paths = [
    "/usr/local/cuda",
    "/usr/local/cuda-12.9",
    "/usr/local/cuda-12",
]
for cuda_path in cuda_paths:
    if os.path.exists(cuda_path):
        version_file = os.path.join(cuda_path, "version.txt")
        if os.path.exists(version_file):
            with open(version_file, 'r') as f:
                print(f"   {cuda_path}: {f.read().strip()}")
        else:
            print(f"   {cuda_path}: 存在但无 version.txt")

print("\n4. 建议的修复步骤:")
print("   1. 确保 CUDA_VISIBLE_DEVICES 设置正确")
print("   2. 设置 LD_LIBRARY_PATH 包含 CUDA 库路径:")
print("      export LD_LIBRARY_PATH=\"/usr/local/cuda-12.9/targets/x86_64-linux/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH\"")
print("   3. 如果问题持续，可能需要重新安装 PyTorch 或 CUDA 驱动")

print("\n" + "=" * 80)
