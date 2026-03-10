#!/usr/bin/env python3
"""
直接测试 CUDA 驱动 API
"""
import ctypes
import os

# 设置环境变量
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# 尝试加载 CUDA 驱动库
try:
    # 方法1: 尝试加载 libcuda.so (CUDA 驱动库)
    libcuda = ctypes.CDLL('libcuda.so.1')
    print("✓ 成功加载 libcuda.so.1")
    
    # 定义函数签名
    cuInit = libcuda.cuInit
    cuInit.argtypes = [ctypes.c_uint]
    cuInit.restype = ctypes.c_int
    
    cuDeviceGetCount = libcuda.cuDeviceGetCount
    cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cuDeviceGetCount.restype = ctypes.c_int
    
    # 初始化 CUDA
    result = cuInit(0)
    print(f"cuInit result: {result} (0=success)")
    
    if result == 0:
        count = ctypes.c_int()
        result = cuDeviceGetCount(ctypes.byref(count))
        print(f"cuDeviceGetCount result: {result} (0=success)")
        if result == 0:
            print(f"✓ 找到 {count.value} 个 CUDA 设备")
        else:
            print(f"✗ cuDeviceGetCount 失败，错误代码: {result}")
    else:
        print(f"✗ cuInit 失败，错误代码: {result}")
        
except Exception as e:
    print(f"✗ 加载 CUDA 驱动库失败: {e}")

# 测试 PyTorch
print("\n测试 PyTorch:")
try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device count: {torch.cuda.device_count()}")
except Exception as e:
    print(f"PyTorch 测试失败: {e}")
