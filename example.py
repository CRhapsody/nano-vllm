import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# 预加载 PyTorch 自带的 cublas 库，避免与系统 CUDA 12.9 的 cublasLt 版本冲突
import ctypes
import nvidia.cublas.lib
_nvidia_lib = os.path.dirname(nvidia.cublas.lib.__file__)
ctypes.CDLL(os.path.join(_nvidia_lib, "libcublasLt.so.12"))
ctypes.CDLL(os.path.join(_nvidia_lib, "libcublas.so.12"))
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("/data/Qwen3-8B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
        "what is the capital of France?",
        "what is the capital of Germany?",
        "what is the capital of Italy?",
        "what is the capital of Spain?",
        "what is the capital of Portugal?",
        "what is the capital of Greece?",
        "what is the capital of Turkey?",
        "what is the capital of Egypt?",
    ]
    prompts = [
        tokenizer.apply_chat_template( # 应用chat模版，在prompt之前添加一些标识符
            [{"role": "user", "content": prompt}],
            tokenize=False, # 如果是true, 会直接变成id, 而不是文本内容
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()