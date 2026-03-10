#!/usr/bin/env python3
"""
CUDA 启动器
在子进程中设置正确的环境变量并运行脚本
"""
import os
import sys
import subprocess

def setup_cuda_environment():
    """设置 CUDA 环境变量"""
    # 设置 CUDA 可见设备
    os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
    
    # 设置 CUDA 库路径
    cuda_paths = [
        "/usr/local/cuda-12.9/targets/x86_64-linux/lib",
        "/usr/local/cuda/lib64",
        "/usr/local/nvidia/lib",
        "/usr/local/nvidia/lib64",
    ]
    
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    new_ld_path = ":".join(cuda_paths)
    if current_ld_path:
        new_ld_path = f"{new_ld_path}:{current_ld_path}"
    
    os.environ["LD_LIBRARY_PATH"] = new_ld_path
    
    # 设置其他可能需要的环境变量
    os.environ["CUDA_HOME"] = "/usr/local/cuda-12.9"
    os.environ["PATH"] = f"/usr/local/cuda-12.9/bin:{os.environ.get('PATH', '')}"

def verify_cuda():
    """验证 CUDA 是否可用"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA 可用，检测到 {torch.cuda.device_count()} 个 GPU")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            return True
        else:
            print("✗ CUDA 不可用")
            print(f"  PyTorch version: {torch.__version__}")
            print(f"  CUDA compiled: {torch.version.cuda}")
            print(f"  CUDA backend built: {torch.backends.cuda.is_built()}")
            return False
    except Exception as e:
        print(f"✗ 验证 CUDA 时出错: {e}")
        return False

def main():
    """主函数"""
    # 设置环境变量
    setup_cuda_environment()
    
    print("=" * 80)
    print("CUDA 环境设置")
    print("=" * 80)
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH')[:200]}...")
    print()
    
    # 验证 CUDA
    print("验证 CUDA 环境...")
    if not verify_cuda():
        print("\n⚠️  警告: CUDA 不可用，但继续运行脚本...")
        print("如果遇到错误，请检查:")
        print("1. NVIDIA 驱动是否正确安装")
        print("2. CUDA 库路径是否正确")
        print("3. 设备文件权限是否正确")
        print()
    
    # 运行原始脚本
    script_path = sys.argv[1] if len(sys.argv) > 1 else "example.py"
    print(f"运行脚本: {script_path}")
    print("=" * 80)
    print()
    
    # 使用当前环境运行脚本
    result = subprocess.run(
        [sys.executable, script_path] + sys.argv[2:],
        env=os.environ,
        cwd=os.getcwd()
    )
    
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
