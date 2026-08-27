<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Qwen3 MoE

Qwen3 MoE checkpoints are selected automatically from `config.json`. The implementation includes Top-K routing, packed expert weights, grouped prefill execution, Triton decode kernels, Tensor Parallelism, and Expert Parallelism.

```python
llm = LLM(
    "/YOUR/QWEN3-MOE/PATH",
    tensor_parallel_size=2,
    expert_parallel_size=2,
    enforce_eager=True,
)
```

`tensor_parallel_size * expert_parallel_size` is the total GPU count. Expert Parallelism pipelines two All-to-All chunks with local expert computation and currently requires eager mode. Single-GPU and Tensor Parallel MoE decode can use CUDA Graphs.

The router follows checkpoint Top-K probabilities exactly. It does not drop tokens or override expert choices at inference time, because forced balancing would change model output. Load balancing remains the training-time property encoded by the checkpoint router.

The optional `expert_cache_size` keeps only that many local experts from each MoE layer on GPU and stores the remaining expert weights on CPU. This is an LRU expert-weight cache, not a KV cache. KV cache remains attention state; existing prefix caching already reuses the complete cached Transformer prefix.

```python
llm = LLM(
    "/YOUR/QWEN3-MOE/PATH",
    expert_cache_size=16,
    enforce_eager=True,
)
```

Distributed correctness tests can be run with:

```bash
torchrun --standalone --nproc-per-node=4 tests/test_moe_distributed.py --tp 2 --ep 2
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
