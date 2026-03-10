import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# 预加载 PyTorch 自带的 cublas 库，避免与系统 CUDA 12.9 的 cublasLt 版本冲突
import ctypes
import nvidia.cublas.lib
_nvidia_lib = os.path.dirname(nvidia.cublas.lib.__file__)
ctypes.CDLL(os.path.join(_nvidia_lib, "libcublasLt.so.12"))
ctypes.CDLL(os.path.join(_nvidia_lib, "libcublas.so.12"))
import time
import torch
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
from random import randint, seed
from nanovllm import LLM, SamplingParams
# from vllm import LLM, SamplingParams

# profiler 输出目录
PROFILE_DIR = "./profile_results"


def main():
    seed(0)
    num_seqs = 16
    max_input_len = 16
    max_ouput_len = 64

    path = os.path.expanduser("/data/Qwen3-8B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096, tensor_parallel_size=4)

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(8, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(16, max_ouput_len)) for _ in range(num_seqs)]
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    # warmup run（不做 profiling）
    llm.generate(["Benchmark: "], SamplingParams())

    os.makedirs(PROFILE_DIR, exist_ok=True)

    # 使用 torch.profiler 同时追踪 CPU 和 CUDA 活动
    # 关闭 with_stack / record_shapes / profile_memory 大幅减小 trace 文件体积
    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA,
        ],
        record_shapes=False,      # 关闭：记录 tensor 形状会显著增大文件
        profile_memory=False,     # 关闭：内存分配事件数量巨大
        with_stack=False,         # 关闭：调用栈是文件膨胀的最大元凶
        with_flops=True,          # 保留：FLOPs 估算开销很小
    ) as prof:
        t = time.time()
        llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
        t = (time.time() - t)

    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")

    # ========== 导出 profiling 结果 ==========

    # 1. 导出 Chrome Trace JSON（可用 Nsight Systems 的 "Import" 功能或 chrome://tracing 查看）
    chrome_trace_path = os.path.join(PROFILE_DIR, "trace_small.json")
    prof.export_chrome_trace(chrome_trace_path)
    print(f"Chrome trace exported to: {chrome_trace_path}")

    # 2. 打印 CPU 端耗时 Top-20 算子
    print("\n===== Top 20 CPU operators =====")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))

    # 3. 打印 CUDA 端耗时 Top-20 算子
    print("\n===== Top 20 CUDA operators =====")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


if __name__ == "__main__":
    main()
