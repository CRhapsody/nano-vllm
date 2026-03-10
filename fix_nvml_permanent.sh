#!/bin/bash
# 永久修复 nvidia-smi NVML 初始化失败的问题
# 这个问题通常是由于 Python 包中的 NVIDIA 库与系统库冲突导致的

echo "正在创建永久修复方案..."

# 创建 nvidia-smi 包装脚本
cat > /usr/local/bin/nvidia-smi-fixed << 'EOF'
#!/bin/bash
# nvidia-smi 修复包装脚本
# 确保使用系统库而不是 Python 包中的库

# 保存原始 LD_LIBRARY_PATH
ORIGINAL_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"

# 设置库路径优先级，系统库优先
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib64:${ORIGINAL_LD_LIBRARY_PATH}"

# 移除 Python 包中的 NVIDIA 库路径（如果存在）
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v "/usr/local/lib/python3.*/dist-packages/nvidia" | tr '\n' ':' | sed 's/:$//')

# 执行原始的 nvidia-smi
exec /usr/bin/nvidia-smi "$@"
EOF

chmod +x /usr/local/bin/nvidia-smi-fixed

# 创建别名（可选，添加到 ~/.bashrc 或 ~/.zshrc）
echo ""
echo "修复脚本已创建: /usr/local/bin/nvidia-smi-fixed"
echo ""
echo "使用方法："
echo "1. 直接使用: /usr/local/bin/nvidia-smi-fixed"
echo "2. 或者创建别名（推荐）:"
echo "   echo 'alias nvidia-smi=\"/usr/local/bin/nvidia-smi-fixed\"' >> ~/.bashrc"
echo "   source ~/.bashrc"
echo ""
echo "或者，如果你想替换系统命令（需要 root 权限）："
echo "  sudo mv /usr/bin/nvidia-smi /usr/bin/nvidia-smi.orig"
echo "  sudo ln -s /usr/local/bin/nvidia-smi-fixed /usr/bin/nvidia-smi"
