#!/usr/bin/env python3
"""
nvidia-smi 替代工具
当 nvidia-smi 无法正常工作时，使用这个脚本来查看 GPU 信息
"""

import subprocess
import sys
import os

def get_gpu_info_via_proc():
    """通过 /proc 文件系统获取 GPU 信息"""
    gpu_info = []
    gpus_dir = '/proc/driver/nvidia/gpus'
    
    if not os.path.exists(gpus_dir):
        return gpu_info
    
    try:
        # GPU 目录名是 PCI 地址（如 0000:0f:00.0），不是数字
        gpu_dirs = [d for d in os.listdir(gpus_dir) if os.path.isdir(os.path.join(gpus_dir, d))]
        
        for gpu_dir in sorted(gpu_dirs):
            info_path = os.path.join(gpus_dir, gpu_dir, 'information')
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    info = {'PCI_Address': gpu_dir}
                    for line in f:
                        if ':' in line:
                            key, value = line.strip().split(':', 1)
                            info[key.strip()] = value.strip()
                    gpu_info.append(info)
    except Exception as e:
        print(f"读取 GPU 信息时出错: {e}")
    
    return gpu_info

def get_gpu_info_via_pytorch():
    """通过 PyTorch 获取 GPU 信息"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            info = []
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                info.append({
                    'index': i,
                    'name': props.name,
                    'total_memory': props.total_memory / 1024**3,  # GB
                    'major': props.major,
                    'minor': props.minor,
                    'multi_processor_count': props.multi_processor_count,
                })
            return info
    except ImportError:
        pass
    return None

def print_gpu_info():
    """打印 GPU 信息"""
    print("=" * 80)
    print("GPU 信息（通过 /proc 文件系统）")
    print("=" * 80)
    
    gpu_info = get_gpu_info_via_proc()
    if not gpu_info:
        print("未找到 GPU 信息")
        return
    
    for idx, info in enumerate(gpu_info):
        print(f"\nGPU {idx}:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 80)
    print("GPU 信息（通过 PyTorch）")
    print("=" * 80)
    
    pytorch_info = get_gpu_info_via_pytorch()
    if pytorch_info:
        for gpu in pytorch_info:
            print(f"\nGPU {gpu['index']}:")
            print(f"  名称: {gpu['name']}")
            print(f"  总内存: {gpu['total_memory']:.2f} GB")
            print(f"  计算能力: {gpu['major']}.{gpu['minor']}")
            print(f"  多处理器数量: {gpu['multi_processor_count']}")
    else:
        print("PyTorch 未安装或 CUDA 不可用")
    
    print("\n" + "=" * 80)
    print("驱动版本信息")
    print("=" * 80)
    
    version_path = '/proc/driver/nvidia/version'
    if os.path.exists(version_path):
        with open(version_path, 'r') as f:
            print(f.read())

if __name__ == '__main__':
    try:
        print_gpu_info()
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)
