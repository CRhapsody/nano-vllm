#!/bin/bash
# 修复 nvidia-smi NVML 初始化失败的问题
# 这个问题通常是由于 Python 包中的 NVIDIA 库与系统库冲突导致的

echo "正在修复 nvidia-smi NVML 初始化问题..."

# 方法1: 设置库路径优先级，确保系统库优先
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

# 方法2: 如果方法1不行，尝试重新加载驱动模块（需要root权限）
if [ "$EUID" -eq 0 ]; then
    echo "尝试重新加载 NVIDIA 驱动模块..."
    modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia 2>/dev/null
    sleep 1
    modprobe nvidia
    modprobe nvidia_modeset
    modprobe nvidia_drm
    modprobe nvidia_uvm
    sleep 2
fi

# 测试 nvidia-smi
echo "测试 nvidia-smi..."
if nvidia-smi > /dev/null 2>&1; then
    echo "✓ 修复成功！nvidia-smi 现在可以正常工作了。"
    nvidia-smi
else
    echo "⚠ 仍然存在问题，尝试其他方法..."
    
    # 方法3: 检查是否有进程占用
    if pgrep -x nvidia-smi > /dev/null; then
        echo "发现 nvidia-smi 进程正在运行，正在终止..."
        pkill -9 nvidia-smi
        sleep 1
    fi
    
    # 方法4: 使用 LD_PRELOAD 强制使用系统库
    echo "尝试使用 LD_PRELOAD 强制使用系统库..."
    if [ -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 ]; then
        LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 nvidia-smi
    else
        echo "✗ 无法找到系统库文件，请检查 NVIDIA 驱动是否正确安装。"
        exit 1
    fi
fi
