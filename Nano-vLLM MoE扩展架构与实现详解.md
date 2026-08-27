# Nano-vLLM MoE 扩展架构与实现详解

> 本文档详细说明在 nano-vLLM 原有架构上新增的 Qwen3 MoE 支持，包括 Top-K Router、专家权重组织、Prefill 分组计算、Triton Decode Kernel、专家权重缓存、Tensor Parallelism、Expert Parallelism、All-to-All 通信和 CUDA Graph。

> nano-vLLM 原始执行引擎、PagedAttention、Prefix Caching 和 Dense Qwen3 的基础知识，请配合 [Nano-vLLM 完整架构与实现详解](Nano-vLLM%20完整架构与实现详解.md) 阅读。

**项目**：nano-vLLM  
**支持模型**：Qwen3ForCausalLM、Qwen3MoeForCausalLM  
**文档状态**：实现代码已完成，GPU 数值与性能实验待验证

---

## 目录

1. [扩展目标与设计边界](#1-扩展目标与设计边界)
2. [扩展后的整体架构](#2-扩展后的整体架构)
3. [从 Dense MLP 到 MoE](#3-从-dense-mlp-到-moe)
4. [配置和模型选择](#4-配置和模型选择)
5. [Top-K Router 详解](#5-top-k-router-详解)
6. [专家权重的组织和加载](#6-专家权重的组织和加载)
7. [Prefill 的专家分组计算](#7-prefill-的专家分组计算)
8. [Decode 的 Triton MoE Kernel](#8-decode-的-triton-moe-kernel)
9. [Qwen3 MoE 模型层](#9-qwen3-moe-模型层)
10. [TP 和 EP 并行组](#10-tp-和-ep-并行组)
11. [Expert Parallelism 的 All-to-All 数据流](#11-expert-parallelism-的-all-to-all-数据流)
12. [All-to-All 与专家计算重叠](#12-all-to-all-与专家计算重叠)
13. [MoE Decode 与 CUDA Graph](#13-moe-decode-与-cuda-graph)
14. [专家权重 LRU Cache](#14-专家权重-lru-cache)
15. [MoE 与 KV Cache、Prefix Caching 的关系](#15-moe-与-kv-cacheprefix-caching-的关系)
16. [调度器为什么不直接预测专家](#16-调度器为什么不直接预测专家)
17. [从请求到专家输出的完整流程](#17-从请求到专家输出的完整流程)
18. [测试与 GPU 验证方法](#18-测试与-gpu-验证方法)
19. [已知限制和后续优化方向](#19-已知限制和后续优化方向)
20. [代码阅读顺序](#20-代码阅读顺序)

---

## 1. 扩展目标与设计边界

### 1.1 扩展目标

本次扩展要在不破坏 nano-vLLM 原有简洁结构的前提下，增加以下能力：

1. 加载 Qwen3 MoE checkpoint。
2. 按 checkpoint 路由概率完成 Top-K 专家选择。
3. Prefill 时按专家组织 token，降低小 GEMM 和 kernel launch 数量。
4. Decode 时使用 Triton 执行固定 shape 的专家计算。
5. 支持 Tensor Parallelism，每个专家内部继续切分 intermediate dimension。
6. 支持 Expert Parallelism，不同 GPU 保存不同专家。
7. 使用 All-to-All 发送 token，并尝试和本地专家计算重叠。
8. 允许在 CPU 保存专家权重，GPU 只缓存最近使用的专家。
9. 保留 nano-vLLM 原有 Prefix Caching、Paged KV Cache 和 CUDA Graph 路径。

### 1.2 正确性优先的设计边界

有三个原始设想需要重新界定。

#### 不强制平衡推理路由

MoE 训练可以使用 auxiliary load-balancing loss，但推理时 checkpoint 已经固定。如果框架为了让 GPU 更平衡而强制把 token 改分给其他专家，模型输出会改变。

因此当前实现：

- 忠实执行 checkpoint 的 Top-K 路由。
- 不做 token dropping。
- 不做 capacity overflow reroute。
- 只在执行方式上适应路由不平衡，不修改路由结果。

#### 不创建“专家级 KV Cache”

KV Cache 是 Attention 的 K/V 状态，MoE Expert 是 MLP，不产生 Attention K/V。因此将 KV Cache 按 expert ID 切分没有正确的模型语义。

正确的缓存对象是：

- Attention 历史状态：继续交给 BlockManager 和 Prefix Caching。
- MoE 大量专家参数：可选地交给 Expert Weight Cache。

#### 不在 Scheduler 中猜测逐层专家

一个 token 在第 `L` 层选择哪个专家，依赖第 `L` 层 Router 的输入 hidden state。这个 hidden state 又依赖前面所有层的计算结果。请求调度器在模型执行前并不知道它。

因此“按专家分组 batch”放在 MoE Layer 内部，而不是在请求 Scheduler 中。

---

## 2. 扩展后的整体架构

### 2.1 新增组件

```text
nanovllm/
├── config.py
│   ├── tensor_parallel_size
│   ├── expert_parallel_size       # 新增
│   └── expert_cache_size          # 新增
├── layers/
│   └── moe.py                     # 新增
│       ├── TopKRouter
│       ├── Experts
│       ├── MoE
│       ├── moe_gate_up_kernel
│       └── moe_down_kernel
├── models/
│   └── qwen3_moe.py               # 新增
│       ├── Qwen3MoeDecoderLayer
│       ├── Qwen3MoeModel
│       └── Qwen3MoeForCausalLM
├── utils/
│   ├── loader.py                  # 扩展专家权重加载
│   └── parallel_state.py          # 新增 TP/EP 并行组
└── engine/
    ├── llm_engine.py              # 启动 TP×EP 个进程
    └── model_runner.py            # 模型选择和并行初始化
```

### 2.2 整体数据流

```text
input_ids
   |
VocabParallelEmbedding
   |
Qwen3MoeDecoderLayer × N
   |
   +-- Attention
   |     +-- TP QKV projection
   |     +-- FlashAttention / KV Cache
   |     +-- TP output projection + All-Reduce
   |
   +-- MLP branch
         |
         +-- Dense layer: Qwen3MLP
         |
         +-- Sparse layer: MoE
                +-- TopKRouter
                +-- Prefill: grouped batched GEMM
                +-- Decode: Triton kernels
                +-- EP: All-to-All dispatch/return
                +-- optional: expert weight LRU cache
   |
Final RMSNorm
   |
ParallelLMHead
   |
Sampler on global rank 0
```

### 2.3 原有组件如何复用

| 原有组件 | MoE 中的用途 |
|---|---|
| `Qwen3Attention` | Dense 和 MoE 模型共用同一 Attention |
| `Qwen3MLP` | `mlp_only_layers` 和非 sparse step 使用 Dense MLP |
| `RMSNorm` | 保持原残差融合执行路径 |
| `VocabParallelEmbedding` | 词表继续只按 TP 切分 |
| `ParallelLMHead` | Logits 继续只在 TP group 内 gather |
| `Attention` | KV Cache 结构不因 MoE 改变 |
| `ModelRunner` | 复用 Warmup、KV Cache 分配和 CUDA Graph |
| `Scheduler` | 保留 Prefill 优先、Decode batching 和抢占策略 |
| `BlockManager` | 只管理 Attention KV Cache |

---

## 3. 从 Dense MLP 到 MoE

### 3.1 Dense MLP

Qwen3 Dense MLP 的数学形式：

```text
gate = x @ W_gate^T
up   = x @ W_up^T
h    = SiLU(gate) * up
y    = h @ W_down^T
```

nano-vLLM 把 `W_gate` 和 `W_up` 合并：

```text
W_gate_up = concat(W_gate, W_up, dim=0)
gate_up = x @ W_gate_up^T
gate, up = chunk(gate_up, 2)
```

每个 token 都经过同一组 MLP 权重。

### 3.2 MoE MLP

MoE 把一组 MLP 改为 `E` 组专家 MLP：

```text
expert_0(x), expert_1(x), ..., expert_(E-1)(x)
```

Router 为 token `t` 选择 `K` 个专家：

```text
expert_ids[t] = [e_0, e_1, ..., e_(K-1)]
weights[t]    = [p_0, p_1, ..., p_(K-1)]
```

最终输出：

```text
y_t = sum(p_j * expert_(e_j)(x_t), j=0..K-1)
```

### 3.3 Shape 约定

设：

```text
T = 当前 MoE 层的 token 数
H = hidden_size
I = moe_intermediate_size
E = num_experts
K = num_experts_per_tok
```

则：

```text
x                  [T, H]
router.weight      [E, H]
router_logits      [T, E]
routing_weights    [T, K]
expert_ids         [T, K]
gate_up_proj       [E, 2I, H]
down_proj          [E, H, I]
output             [T, H]
```

### 3.4 Qwen3-30B-A3B 示例

以常见配置为例：

```text
H = 2048
I = 768
E = 128
K = 8
```

如果当前层有 `T=1000` 个 token：

```text
router_logits   [1000, 128]
expert_ids      [1000, 8]
routing_weights [1000, 8]
assignment 数  1000 * 8 = 8000
output          [1000, 2048]
```

参数量很大，但每个 token 只激活 8 个专家，而不是计算 128 个专家。

---

## 4. 配置和模型选择

### 4.1 新增 Config 字段

```python
tensor_parallel_size: int = 1
expert_parallel_size: int = 1
expert_cache_size: int = -1
```

#### `expert_parallel_size`

表示一个 EP group 中的 GPU 数量。专家沿 expert dimension 分布到这些 GPU。

#### `expert_cache_size`

- `-1`：所有本地专家常驻 GPU。
- 正整数：每层只保留这么多个本地专家在 GPU。

它的单位是“每层、每个 EP rank 的专家数”，不是整个模型的总缓存数。

### 4.2 总进程数

```python
@property
def world_size(self):
    return self.tensor_parallel_size * self.expert_parallel_size
```

例如：

```text
TP=2, EP=1 -> world_size=2
TP=1, EP=4 -> world_size=4
TP=2, EP=4 -> world_size=8
```

`LLMEngine` 现在启动 `world_size-1` 个 worker，再由主进程担任 global rank 0。

### 4.3 参数校验

Config 会检查：

```text
1 <= tensor_parallel_size <= 8
1 <= expert_parallel_size <= 8
TP * EP <= 8
num_experts % EP == 0
moe_intermediate_size % TP == 0
expert_cache_size == -1
    or 1 <= expert_cache_size <= num_local_experts
```

这些限制避免权重无法整除切分。

### 4.4 根据 checkpoint 选择模型

`ModelRunner` 读取：

```python
hf_config.architectures[0]
```

然后选择：

```python
model_class = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "Qwen3MoeForCausalLM": Qwen3MoeForCausalLM,
}[hf_config.architectures[0]]
```

这保证 Dense Qwen3 旧路径仍然存在，MoE 不需要新增一套用户 API。

### 4.5 Eager 约束

当前两种模式强制 `enforce_eager=True`：

```text
expert_parallel_size > 1
expert_cache_size != -1
```

原因：

- EP 的 All-to-All split size 由当前路由结果决定，每轮可能不同。
- Expert Cache 使用 `unique().tolist()`、Python LRU 和动态 CPU/GPU 拷贝。
- 这些都不满足当前 CUDA Graph 的固定 shape 和固定执行拓扑条件。

---

## 5. Top-K Router 详解

### 5.1 Router 参数

```python
self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
```

Shape：

```text
weight [E, H]
```

每个专家有一条长度为 `H` 的路由向量。

### 5.2 逐行解释 `forward()`

```python
logits = F.linear(x, self.weight)
```

等价于：

```text
logits = x @ weight^T
[T,H] @ [H,E] = [T,E]
```

`logits[t,e]` 表示 token `t` 对 expert `e` 的未归一化偏好。

```python
weights = F.softmax(logits, dim=-1, dtype=torch.float)
```

使用 FP32 做 Softmax，减少 BF16/FP16 下的溢出、下溢和路由次序不稳定。输出 shape 仍为 `[T,E]`。

```python
weights, expert_ids = torch.topk(weights, self.top_k, dim=-1)
```

对每个 token 只保留概率最大的 `K` 个专家：

```text
weights    [T,K]
expert_ids [T,K]
```

```python
if self.norm_topk_prob:
    weights.div_(weights.sum(dim=-1, keepdim=True))
```

如果 checkpoint 配置要求 Top-K 二次归一化，则使每个 token 的 K 个权重之和为 1。

```python
return weights.to(x.dtype), expert_ids
```

Router 在 FP32 中做概率计算，但专家乘法使用模型 dtype，避免后续混合 dtype 导致额外转换。

### 5.3 为什么 Router 不按 TP 切分？

Router 的输出决定全局 expert ID。如果沿 expert dimension 切分 Router，每个 TP rank 只知道局部 Top-K，还需要额外的全局 Top-K 通信。

当前 Qwen3 MoE Router 相对专家权重很小，因此在 TP/EP rank 上复制它，换取更简单的路由流程。

### 5.4 负载不平衡如何处理？

当前不修改 `expert_ids`。执行层会根据实际分布选择：

- 分布较均匀：使用 padded grouped BMM，降低 kernel launch。
- 分布严重倾斜：按活跃专家循环，避免过大的 padding tensor。

这是“执行负载感知”，不是“改写模型路由”。

---

## 6. 专家权重的组织和加载

### 6.1 Packed 权重

`Experts` 不创建 `ModuleList[Expert]`，而是使用两个三维 Parameter：

```python
self.gate_up_proj = nn.Parameter(torch.empty(
    num_local_experts,
    2 * intermediate_size_per_tp,
    hidden_size,
))

self.down_proj = nn.Parameter(torch.empty(
    num_local_experts,
    hidden_size,
    intermediate_size_per_tp,
))
```

相比 `ModuleList`，这种形式的优势：

1. 专家维在内存中连续。
2. 可以直接用 `torch.bmm`。
3. Triton 可根据 expert ID 做简单偏移寻址。
4. 更容易沿 expert dimension 做 EP 切分。
5. 避免为每个专家创建大量 Python Module。

### 6.2 TP 和 EP 同时切分后的 shape

设：

```text
E_local = E / EP
I_local = I / TP
```

每个 global rank 保存：

```text
gate_up_proj [E_local, 2*I_local, H]
down_proj    [E_local, H, I_local]
```

例如 `E=128, I=768, TP=2, EP=4`：

```text
E_local = 32
I_local = 384

gate_up_proj [32, 768, 2048]
down_proj    [32, 2048, 384]
```

注意 `gate_up_proj` 第二维是 `2*384=768`，不是原始的 `2*768=1536`。

### 6.3 Qwen3 原始 checkpoint 格式

原始 checkpoint 通常为每个专家保存独立权重：

```text
model.layers.0.mlp.experts.0.gate_proj.weight
model.layers.0.mlp.experts.0.up_proj.weight
model.layers.0.mlp.experts.0.down_proj.weight
model.layers.0.mlp.experts.1.gate_proj.weight
...
```

加载器要把 expert ID 从参数名中拆出：

```text
checkpoint name:
model.layers.0.mlp.experts.2.gate_proj.weight

expert_id:
2

packed parameter name:
model.layers.0.mlp.experts.gate_up_proj
```

### 6.4 非本地专家跳过加载

Qwen3MoeForCausalLM 提供：

```python
def is_expert_local(self, expert_id: int):
    return self.expert_start <= expert_id \
        < self.expert_start + self.num_local_experts
```

如果当前 EP rank 只拥有 expert 32–63，加载器遇到 expert 0–31 或 64–127 时直接 `continue`，不调用 `get_tensor()`。

这一点很重要：如果先把 tensor 从 safetensors 取出再丢弃，虽然最终不会存在 GPU，但仍有多余的 CPU 读取和内存拷贝。

### 6.5 gate/up 的加载和 TP 切分

单个 checkpoint gate 或 up 权重：

```text
[I, H]
```

每个 TP rank 只保留：

```text
[I/TP, H]
```

它在 packed parameter 中的位置：

```text
gate: [0:I_local]
up:   [I_local:2*I_local]
```

加载流程：

```text
checkpoint expert ID
    |
判断是否属于当前 EP rank
    |
转为 local expert ID
    |
沿 output dimension 按 TP 切分
    |
写入 gate 或 up 对应区间
```

### 6.6 down 权重的 TP 切分

Checkpoint down 权重：

```text
[H, I]
```

down projection 是 Row Parallel，因此沿 input dimension 切分：

```text
[H, I/TP]
```

每个 rank 计算一部分 `y_partial`，之后使用 TP All-Reduce 相加。

### 6.7 Packed checkpoint 兼容

加载器也支持：

```text
model.layers.0.mlp.experts.gate_up_proj
model.layers.0.mlp.experts.down_proj
```

这种权重已经包含完整 expert dimension。加载时先沿 expert dimension 取当前 EP rank 的范围，再沿 intermediate dimension 做 TP 切分。

### 6.8 为什么加载映射要按完整段匹配？

错误写法：

```python
if "up_proj" in weight_name:
```

`gate_up_proj` 也包含字符序列 `up_proj`，可能被再次映射为错误名称。

当前写法：

```python
if f".{key}." in weight_name:
```

只匹配完整参数名段，避免 `gate_up_proj` 和 `up_proj` 混淆。

---

## 7. Prefill 的专家分组计算

### 7.1 为什么 Prefill 不使用逐 token Triton GEMV？

Prefill 通常有大量 token。如果每个 token-expert assignment 都启动一个小 GEMV，GPU 难以充分利用 Tensor Core，kernel 数量也会很大。

更合适的方法是把同一专家的 token 组织成 batch，让每个专家处理一组 token。

### 7.2 assignment 展开

输入：

```text
x          [T,H]
expert_ids [T,K]
weights    [T,K]
```

展开后：

```text
A = T*K

assignment_experts [A]
assignment_tokens  [A]
assignment_weights [A]
```

例如：

```text
expert_ids = [
  [2,0],
  [1,2],
  [0,2],
]
```

则：

```text
assignment_experts = [2,0,1,2,0,2]
assignment_tokens  = [0,0,1,1,2,2]
```

### 7.3 按专家排序

```python
order = assignment_experts.argsort()
```

上例排序后：

```text
assignment_experts = [0,0,1,2,2,2]
assignment_tokens  = [0,2,1,0,1,2]
```

同一专家的 token 变得连续。

### 7.4 计算专家内位置

```python
counts = torch.bincount(
    assignment_experts,
    minlength=num_local_experts,
)
capacity = counts.max().item()
offsets = counts.cumsum(0) - counts
positions = arange(A) - repeat_interleave(offsets, counts)
```

上例：

```text
counts    = [2,1,3]
capacity  = 3
offsets   = [0,2,3]
positions = [0,1,0,0,1,2]
```

`positions[i]` 表示第 `i` 个 assignment 在自己专家 batch 中的行号。

### 7.5 构建 grouped tensor

```python
expert_inputs = x.new_zeros(
    num_local_experts,
    capacity,
    hidden_size,
)

expert_inputs[assignment_experts, positions] = x[assignment_tokens]
```

得到：

```text
expert_inputs [E_local,C,H]
```

`C=capacity`，数量不足 `C` 的专家用 0 padding。

### 7.6 两次 batched GEMM

Gate/up：

```python
gate_up = torch.bmm(
    expert_inputs,
    gate_up_proj.transpose(1, 2),
)
```

Shape：

```text
[E,C,H] @ [E,H,2I_local]
    = [E,C,2I_local]
```

Down：

```python
expert_outputs = torch.bmm(
    F.silu(gate) * up,
    down_proj.transpose(1, 2),
)
```

Shape：

```text
[E,C,I_local] @ [E,I_local,H]
    = [E,C,H]
```

### 7.7 恢复 token 顺序

```python
y = expert_outputs[assignment_experts, positions]
y *= assignment_weights[:, None]
output = torch.zeros_like(x)
output.index_add_(0, assignment_tokens, y)
```

`index_add_` 会把同一 token 的 K 个专家输出累加。

### 7.8 不平衡回退

Grouped tensor 的实际容量为：

```text
E_local * capacity
```

真实 assignment 数为：

```text
A = T*K
```

当：

```python
capacity * num_local_experts > 2 * A
```

说明 padding 位置已超过真实 assignment 的一倍。此时改为遍历活跃专家，避免分配过大的中间 tensor。

这个回退会增加 kernel launch，但保护显存。

---

## 8. Decode 的 Triton MoE Kernel

### 8.1 Decode 和 Prefill 的性能特征不同

Decode 时每个序列只有一个新 token，当前 MoE 层输入为：

```text
x [batch_size,H]
```

此时如果继续排序、建立 padded expert tensor，数据整理和 Python 同步开销可能超过小批量专家计算本身。

当前 Triton 路径不显式排序，而是为每个 token-expert assignment 直接读取对应专家权重。

### 8.2 Gate/up kernel 的 grid

```python
A = num_tokens * top_k
grid = (A, ceil_div(I_local, 64))
```

- `program_id(0)`：assignment ID。
- `program_id(1)`：当前计算的 intermediate output block。
- 每个 program 计算 64 个 intermediate 输出元素。

### 8.3 从 assignment 找 token 和 expert

```python
assignment_id = tl.program_id(0)
token_id = assignment_id // K
expert_id = tl.load(expert_ids_ptr + assignment_id)
```

`expert_ids` 在内存中按 `[T,K]` 连续存储，因此可以当作长度 `A` 的一维 tensor 读取。

例如 `K=2`：

```text
assignment 0,1 -> token 0
assignment 2,3 -> token 1
assignment 4,5 -> token 2
```

### 8.4 读取 gate/up 权重

```python
n = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
```

`n` 是本 program 要计算的 64 个 intermediate index。

Gate 权重偏移：

```text
(expert_id * 2I + n) * H + k
```

Up 权重偏移：

```text
(expert_id * 2I + I + n) * H + k
```

`+I` 跳过当前专家的 gate 区域，进入 up 区域。

### 8.5 沿 hidden dimension 累加

```python
for start in range(0, H, BLOCK_K):
    k = start + tl.arange(0, BLOCK_K)
    x = tl.load(...)
    gate_weight = tl.load(...)
    up_weight = tl.load(...)
    gate += tl.sum(gate_weight * x[None, :], axis=1)
    up += tl.sum(up_weight * x[None, :], axis=1)
```

`BLOCK_K=32`。每次读取 32 个 hidden 元素，为 64 个 intermediate output 做部分点积，最终在 FP32 accumulator 中相加。

### 8.6 融合 SiLU 和门控乘法

```python
output = gate * tl.sigmoid(gate) * up
```

因为：

```text
SiLU(gate) = gate * sigmoid(gate)
```

这样不需要另外启动 activation kernel。

### 8.7 Down kernel

Down kernel 的 grid：

```python
grid = (A, ceil_div(H, 64))
```

每个 program 计算一个 assignment 的 64 个 hidden output。权重偏移：

```text
(expert_id * H + hidden_index) * I_local + intermediate_index
```

累加完成后直接融合 routing weight：

```python
output *= routing_weight
```

输出：

```text
assignment_outputs [A,H]
```

### 8.8 合并 Top-K 输出

```python
output = assignment_outputs \
    .view(num_tokens, top_k, hidden_size) \
    .sum(dim=1)
```

因为每个 assignment 已经乘了 routing weight，所以沿 Top-K dimension 直接相加即可。

### 8.9 Triton 路径的当前定位

当前 kernel 是为了实现以下目标：

- 数值等价的 MoE Decode。
- 无 Python 专家循环。
- 无动态 capacity 和 `.item()`。
- 可进入 CUDA Graph。

它还不是最终性能版本。后续可以根据 GPU 型号和 batch size 更换 `BLOCK_N/BLOCK_K`，或改为更成熟的 grouped GEMM kernel。在完成 GPU profiling 前，不应预设它一定快于 Torch BMM。

---

## 9. Qwen3 MoE 模型层

### 9.1 Decoder Layer 如何选择 Dense 或 MoE

```python
if config.num_experts > 0 \
        and layer_id not in (config.mlp_only_layers or []) \
        and (layer_id + 1) % config.decoder_sparse_step == 0:
    self.mlp = MoE(...)
else:
    self.mlp = Qwen3MLP(...)
```

三个条件分别表示：

1. 配置中确实有专家。
2. 当前层没有被显式列为 Dense-only 层。
3. 当前层符合 sparse layer 间隔。

### 9.2 为什么复用 `Qwen3Attention`？

Qwen3 Dense 和 Qwen3 MoE 的主要差别在 MLP。Attention 的 Q/K/V projection、Q/K Norm、RoPE、FlashAttention 和 KV Cache 语义一致。

复用可以避免：

- 重复实现 Attention。
- Dense 和 MoE 产生两套 KV Cache 逻辑。
- 修改 Attention 时遗漏其中一条路径。

### 9.3 残差路径没有改变

```text
input
  |
RMSNorm
  |
Attention
  |
add residual + RMSNorm
  |
Dense MLP or MoE
  |
next layer
```

MoE 只替换 `self.mlp(hidden_states)` 的内部实现，不改变层输入输出接口：

```text
[T,H] -> [T,H]
```

### 9.4 模型参数名

Qwen3MoeForCausalLM 新增：

```python
stacked_experts = True
```

这是给 loader 的标志，表示 checkpoint 中可能出现 `experts.<id>.*` 权重，而模型内部要存入 stacked Parameter。

---

## 10. TP 和 EP 并行组

### 10.1 为什么不能继续使用 WORLD group？

扩展前：

```text
world_size = TP
```

所以 `dist.all_reduce()` 默认在 WORLD group 中通信没有问题。

扩展后：

```text
world_size = TP * EP
```

如果 RowParallelLinear 仍然在 WORLD group 中 All-Reduce，它会把不同专家分区的副本也相加，结果被额外乘上 EP 大小，数值错误。

因此必须显式建立 TP group 和 EP group。

### 10.2 rank 映射

```python
tp_rank = global_rank % tp_size
ep_rank = global_rank // tp_size
```

例如 `TP=2, EP=2`：

```text
global rank 0: tp_rank=0, ep_rank=0
global rank 1: tp_rank=1, ep_rank=0
global rank 2: tp_rank=0, ep_rank=1
global rank 3: tp_rank=1, ep_rank=1
```

### 10.3 group 布局

```text
TP group for ep_rank 0: [0,1]
TP group for ep_rank 1: [2,3]

EP group for tp_rank 0: [0,2]
EP group for tp_rank 1: [1,3]
```

理解方式：

- 横向 TP：同一专家分区内，分摊一个矩阵乘。
- 纵向 EP：同一 TP lane 上，不同 rank 拥有不同专家。

### 10.4 哪些操作只在 TP group 中执行？

| 操作 | 通信组 |
|---|---|
| `RowParallelLinear` 输出相加 | TP group |
| Vocab Parallel Embedding 输出相加 | TP group |
| LM Head logits gather | TP group |
| Attention head 切分 | TP group |
| KV head 切分 | TP group |
| 专家 intermediate dimension 切分 | TP group |
| token-to-expert dispatch | EP group |
| expert output return | EP group |

### 10.5 KV Cache 为什么只除以 TP？

每个 TP rank 只拥有一部分 KV heads，所以：

```python
num_kv_heads_per_rank = num_key_value_heads // tp_size
```

EP rank 之间复制 Attention，只有专家不同。因此 EP 不能再除一次 KV heads。

错误写法：

```text
num_kv_heads / (TP*EP)
```

正确写法：

```text
num_kv_heads / TP
```

---

## 11. Expert Parallelism 的 All-to-All 数据流

### 11.1 专家 owner 计算

每个 EP rank 拥有连续的专家区间：

```text
num_local_experts = E / EP
owner = global_expert_id // num_local_experts
local_expert_id = global_expert_id - owner * num_local_experts
```

例如 `E=8, EP=2`：

```text
EP rank 0: global expert 0,1,2,3
EP rank 1: global expert 4,5,6,7
```

global expert 6：

```text
owner = 6 // 4 = 1
local_expert_id = 6 - 1*4 = 2
```

### 11.2 为什么每个 EP group 只有 ep_rank 0 发送 token？

Attention 和 Dense 部分在 EP rank 间是复制的。每个 EP rank 在进入 MoE 层时都拥有相同 hidden states。

如果所有 EP rank 都发送自己的相同 token，每个专家会重复计算 EP 次。

当前实现中：

- `MoE.forward()` 在所有 EP rank 上计算 Router；因为 hidden states 和 Router 权重相同，路由结果也相同。
- `ep_rank==0` 是该 EP group 的 token source。
- 只有 source 使用路由结果生成 dispatch，其他 rank 的同值 Router 结果被忽略。
- 其他 EP rank 只接收属于自己的 token。
- 完成专家计算后，结果返回 source。
- source 加权聚合后 broadcast 给该 EP group 的其他 rank。

### 11.3 dispatch 前的数据整理

Source 执行：

```python
token_ids = arange(T).repeat_interleave(K)
expert_ids = expert_ids.flatten()
weights = weights.flatten()
owners = expert_ids // num_local_experts
order = owners.argsort()
```

按 owner 排序后，发给同一 EP rank 的 assignment 在内存中连续。

### 11.4 先交换 count

```python
send_counts = torch.bincount(owners, minlength=ep_size)
dist.all_to_all_single(recv_counts, send_counts, group=ep_group)
```

`send_counts[i]` 表示当前 rank 要向 EP rank `i` 发送多少 assignment。

通过 count exchange，每个目标 rank 才知道要分配多大的 `recv_x` 和 `recv_experts`。

### 11.5 发送 hidden states 和 local expert ID

```python
dist.all_to_all_single(
    recv_x,
    send_x,
    output_split_sizes=recv_splits,
    input_split_sizes=send_splits,
    group=ep_group,
)
```

发送两种数据：

```text
send_x          [num_sent_assignments,H]
local_expert_id [num_sent_assignments]
```

Routing weight 不需要发到 expert rank。它保留在 source，专家输出返回后再乘，数学上等价，并减少一个 All-to-All tensor。

### 11.6 本地专家计算

目标 rank 收到：

```text
recv_x       [R,H]
recv_experts [R]
```

每个 assignment 已经对应唯一个 local expert，因此可以把它视为 `top_k=1`：

```python
local_weights = ones([R,1])
local_output = experts(
    recv_x,
    local_weights,
    recv_experts[:,None],
)
```

### 11.7 返回和聚合

完成专家计算后反向 All-to-All：

```text
expert rank -> source rank
```

Source 恢复：

```python
returned *= routing_weights[:,None]
output.index_add_(0, token_ids, returned)
```

因为 `token_ids` 保留了每个 assignment 对应的原 token，`index_add_` 可以将 K 个专家输出恢复成 `[T,H]`。

### 11.8 为什么最后还要 broadcast？

只有 source 拥有完整聚合结果，但下一层 Attention 在所有 EP rank 上复制执行。

因此需要：

```python
dist.broadcast(output, ep_source_rank, group=ep_group)
```

使所有 EP rank 重新拥有相同 hidden states。

---

## 12. All-to-All 与专家计算重叠

### 12.1 为什么分两个 chunk？

如果一次发送完整 batch，时间线是：

```text
dispatch all
wait
compute all
return all
wait
```

通信和计算完全串行。

当前实现把 token dimension 分成最多两块：

```text
chunk 0: token [0:ceil(T/2)]
chunk 1: token [ceil(T/2):T]
```

### 12.2 重叠时间线

```text
NCCL stream:  dispatch chunk 0 | dispatch chunk 1 | return chunk 0 | return chunk 1
Compute:                         compute chunk 0  | compute chunk 1
```

目标重叠：

```text
compute chunk 0  overlap dispatch chunk 1
compute chunk 1  overlap return chunk 0
```

### 12.3 `async_op=True`

```python
work = dist.all_to_all_single(..., async_op=True)
```

返回 Work handle，而不是在 Python 这一行等待整个 collective 完成。在真正读取接收 tensor 前调用：

```python
work.wait()
```

### 12.4 为什么必须保留 input tensor？

异步 collective 未完成时，NCCL 可能仍在读取 `send_x` 或 `send_experts`。如果 Python 引用被提前释放，caching allocator 可能复用这块内存。

因此 chunk 状态会保留：

```text
send_x
send_experts
recv_x
recv_experts
Work handles
```

直到对应工作完成。

### 12.5 当前 overlap 的限制

- Batch size 为 1 时没有第二个 chunk。
- Count exchange 仍然是同步的。
- 两个 chunk 是固定策略，还没有根据消息大小和 GPU 计算能力自适应。
- 是否真正并发取决于 NCCL、CUDA stream 依赖和硬件。
- 必须用 Nsight Systems 或 PyTorch Profiler 检查 timeline，不能只看 Python 代码中是否传了 `async_op=True`。

---

## 13. MoE Decode 与 CUDA Graph

### 13.1 可捕获路径

当以下条件成立时：

```text
expert_parallel_size == 1
expert_cache_size == -1
enforce_eager == False
```

Decode 进入 Triton 专家路径。

### 13.2 为什么 Top-K 专家会变，Graph 仍然可以固定？

CUDA Graph 要求操作拓扑和 tensor shape 固定，但不要求 tensor 数值固定。

在固定 graph batch size `B` 下：

```text
x shape             [B,H]
expert_ids shape    [B,K]
weights shape       [B,K]
assignment shape    [B*K]
hidden_states shape [B*K,I_local]
outputs shape       [B*K,H]
```

Expert ID 可以每次回放都不同，因为 Triton kernel 只把它当作数据读取，kernel grid 不会变。

### 13.3 为什么 Prefill 不捕获？

Prefill 中：

- Token 总数可变。
- 每个专家的 assignment count 可变。
- `capacity = counts.max().item()` 是数据依赖的 CPU 同步。
- grouped tensor shape 随 capacity 改变。

因此 Prefill 继续使用 eager 执行。

### 13.4 TP CUDA Graph

TP MoE 的 Triton 输出会在 TP group 内 All-Reduce。这个 collective 也要在所有 TP rank 上以相同顺序进入 Graph capture 和 replay。

是否可用还受 PyTorch、CUDA 和 NCCL 版本影响，因此已提供 CUDA Graph 测试，但需要在目标 GPU 环境中确认。

---

## 14. 专家权重 LRU Cache

### 14.1 要解决的问题

MoE 模型的总专家权重很大，但每个 token 只激活 K 个专家。如果 GPU 显存无法保存所有本地专家，可以将完整本地专家权重保存在 CPU，GPU 只保存少量 cache slot。

### 14.2 存储结构

CPU master weights：

```text
gate_up_proj [E_local,2I_local,H]
down_proj    [E_local,H,I_local]
```

GPU cache：

```text
gate_up_cache [cache_size,2I_local,H]
down_cache    [cache_size,H,I_local]
```

LRU metadata：

```text
cache_slots: expert_id -> slot_id
cache_ids:   slot_id -> expert_id
cache_age:   每个 slot 最近使用时钟
cache_clock: 单调递增计数器
cache_hits
cache_misses
```

### 14.3 Cache hit

```python
if expert_id in cache_slots:
    slot = cache_slots[expert_id]
    cache_hits += 1
    cache_age[slot] = cache_clock
```

不发生 CPU/GPU 权重传输。

### 14.4 Cache miss

优先使用空 slot：

```python
slot = cache_ids.index(-1)
```

如果没有空 slot，选最老的 slot：

```python
slot = cache_age.index(min(cache_age))
```

然后：

```python
gate_up_cache[slot].copy_(gate_up_proj[expert_id], non_blocking=True)
down_cache[slot].copy_(down_proj[expert_id], non_blocking=True)
```

### 14.5 缓存路径的专家计算

当前实现遍历本轮活跃专家：

```python
for expert_id in expert_ids.unique().tolist():
    token_ids, topk_ids = torch.where(expert_ids == expert_id)
    slot = load_expert(expert_id)
    gate_up = F.linear(x[token_ids], gate_up_cache[slot])
    gate, up = gate_up.chunk(2, dim=-1)
    y = F.linear(F.silu(gate) * up, down_cache[slot])
    output.index_add_(
        0,
        token_ids,
        y * weights[token_ids, topk_ids, None],
    )
```

优点：逻辑直接，显存上限明确，容易验证。

代价：

- `unique().tolist()` 会产生 GPU/CPU 同步。
- 每个活跃专家有独立 GEMM launch。
- Cache miss 需要 CPU/GPU 权重传输。
- 如果每轮激活的专家远多于 cache size，会发生抖动。

### 14.6 `non_blocking=True` 不等于一定重叠

CPU master weight 当前不强制使用 pinned memory，因为将整个大型 MoE 专家参数全部 pin 住可能耗尽系统页锁定内存。

因此 `copy_(..., non_blocking=True)` 只表示允许异步，不保证在当前环境中与计算完全重叠。真实传输行为必须 profiling。

### 14.7 何时适合使用？

适合：

- 所有专家权重无法放入 GPU。
- 路由具有明显热点。
- 对显存可用性的需求高于延迟。

不适合：

- 路由在所有专家间高度均匀。
- Decode batch 大，每层每轮几乎激活所有专家。
- PCIe 带宽或 CPU 内存容量不足。

---

## 15. MoE 与 KV Cache、Prefix Caching 的关系

### 15.1 KV Cache 保存什么？

对每个 Attention 层：

```text
K = key projection result
V = value projection result
```

单层 K 或 V 的 Paged Cache shape：

```text
[num_physical_blocks,
 block_size,
 num_kv_heads_per_tp_rank,
 head_dim]
```

MoE 专家位于 Attention 之后的 MLP 分支，不生成 K/V。

### 15.2 Prefix Caching 命中时 MoE 会怎样？

如果一个序列前 `P` 个 token 的 KV block 命中：

```python
input_ids.extend(seq[seq.num_cached_tokens:])
```

已缓存的 `P` 个 token 不会再进入模型。因此它们的：

- Embedding 不重算。
- Attention 不重算。
- MoE Router 不重算。
- Expert MLP 不重算。

换句话说，Prefix Caching 已经在计算层面复用了整个 Transformer prefix。

### 15.3 为什么不缓存专家中间激活？

专家输入 hidden state 依赖：

- 前面所有 token。
- 前面所有 Transformer 层。
- 当前层 Attention 输出。
- 当前模型权重。

它不像 Attention K/V 那样会被未来 token 直接查询。为单独专家保存中间激活会产生巨大容量和严格的上下文一致性问题，没有常规 KV Cache 的复用价值。

### 15.4 BlockManager 为什么保持不变？

BlockManager 的 block table、hash、ref_count 都围绕 Attention KV token slot 设计。加入 expert ID 会混合两种不同生命周期的资源：

- KV block 生命周期跟随 Sequence。
- Expert weight 生命周期跟随模型和路由热度。

因此两者分开管理，保持类责任单一。

---

## 16. 调度器为什么不直接预测专家

### 16.1 Scheduler 看得到的信息

Scheduler 在调用模型前只知道：

- prompt token IDs。
- Sequence 长度。
- KV block 使用量。
- Prefix cache 命中量。
- 当前 waiting/running 队列。

### 16.2 Router 需要的信息

第 `L` 层 Router 输入：

```text
hidden_state_L = f(
    token,
    all previous tokens,
    layers 0..L-1,
    attention_L,
)
```

Scheduler 不执行模型就无法准确知道 `hidden_state_L`。

### 16.3 真正的专家分组位置

正确时序：

```text
Scheduler 建立 token batch
    |
Model 执行到当前 MoE layer
    |
Router 计算当前层 expert_ids
    |
MoE executor 按 expert_ids 分组
    |
专家计算
```

这仍然是 MoE-aware batching，只是它属于模型执行调度，不属于请求队列调度。

### 16.4 后续可能的 Scheduler 优化

如果未来保存每个 Sequence 的历史路由统计，Scheduler 可以将其作为启发式信号，例如：

- 将专家热点相似的 Decode Sequence 放在同一 batch。
- 提前 prefetch 历史上常用的专家。
- 把 cache miss 预计作为 batch cost。

但这些是预测性优化，不能代替当前层真实 Router 结果，也尚未在当前版本实现。

---

## 17. 从请求到专家输出的完整流程

### 17.1 初始化

```text
LLM(...)
  |
Config 读取 config.json
  |
world_size = TP * EP
  |
启动 worker 进程
  |
NCCL WORLD group
  |
创建 TP groups 和 EP groups
  |
选择 Qwen3MoeForCausalLM
  |
构建 packed expert parameters
  |
按 EP 和 TP 加载 checkpoint
  |
Warmup
  |
分配 Attention KV Cache
  |
可选捕获 CUDA Graph
```

### 17.2 单 GPU Prefill

```text
packed prompt tokens [T]
  |
Embedding -> hidden [T,H]
  |
Attention
  |
Router -> expert_ids [T,K], weights [T,K]
  |
展开 T*K assignments
  |
按 expert ID 排序
  |
grouped BMM gate/up
  |
SiLU * up
  |
grouped BMM down
  |
routing weight
  |
index_add -> [T,H]
```

### 17.3 单 GPU Decode

```text
one token per sequence [B]
  |
Embedding -> hidden [B,H]
  |
Attention reads complete KV history
  |
Router -> [B,K]
  |
Triton gate/up kernel
  |
Triton down + routing weight kernel
  |
sum over K -> [B,H]
  |
CUDA Graph replay when enabled
```

### 17.4 TP×EP Prefill/Decode

```text
Every EP replica obtains same hidden states and computes same Router
  |
Only EP source uses routing result for dispatch
  |
global expert ID -> EP owner + local expert ID
  |
All-to-All dispatch within each EP group
  |
local expert gate/up and down
  |
TP All-Reduce within each expert owner
  |
reverse All-to-All
  |
source applies routing weight and index_add
  |
broadcast complete hidden states in EP group
  |
next Transformer layer
```

### 17.5 Logits 和采样

EP 只切分 expert，不切分 vocabulary。Vocabulary 仍只按 TP 切分：

```text
each TP rank computes local logits
  |
gather inside each TP group
  |
TP root obtains complete logits
  |
only global rank 0 samples token IDs
```

其他 EP 副本的 TP root 虽然也可以得到完整 logits，但只有 global rank 0 的结果返回给 Scheduler。

---

## 18. 测试与 GPU 验证方法

### 18.1 单元测试覆盖

`tests/test_moe.py` 包含：

1. Router Top-K 和归一化测试。
2. MoE 输出与逐 token、逐专家参考实现对比。
3. Expert Cache hit/miss 和数值测试。
4. 模型 packed Parameter 名称测试。
5. 原始每专家 checkpoint 加载测试。
6. Fused packed checkpoint 加载测试。
7. Triton 与 Torch 路径对比。
8. CUDA Graph capture/replay 测试。

### 18.2 分布式测试

`tests/test_moe_distributed.py` 会：

1. 在所有 rank 创建相同完整参考权重。
2. 通过权重 loader 按 TP/EP 切入当前 rank。
3. 执行分布式 MoE。
4. 用未切分的完整权重执行参考 MoE。
5. 使用 `torch.testing.assert_close` 比较。

### 18.3 建议测试顺序

#### 步骤 1：单元测试

```bash
python -m unittest tests.test_moe -v
```

#### 步骤 2：两卡 TP

```bash
torchrun --standalone --nproc-per-node=2 \
  tests/test_moe_distributed.py --tp 2 --ep 1
```

#### 步骤 3：两卡 EP

```bash
torchrun --standalone --nproc-per-node=2 \
  tests/test_moe_distributed.py --tp 1 --ep 2
```

#### 步骤 4：四卡 TP×EP

```bash
torchrun --standalone --nproc-per-node=4 \
  tests/test_moe_distributed.py --tp 2 --ep 2
```

#### 步骤 5：真实 checkpoint Eager

```python
llm = LLM(
    model_path,
    tensor_parallel_size=1,
    expert_parallel_size=1,
    enforce_eager=True,
)
```

先确认能完成加载、Prefill、Decode 和采样，再打开 CUDA Graph。

#### 步骤 6：真实 checkpoint CUDA Graph

```python
llm = LLM(
    model_path,
    tensor_parallel_size=1,
    expert_parallel_size=1,
    enforce_eager=False,
)
```

#### 步骤 7：真实 checkpoint EP

```python
llm = LLM(
    model_path,
    tensor_parallel_size=1,
    expert_parallel_size=2,
    enforce_eager=True,
)
```

### 18.4 数值验证指标

建议记录：

```text
max_abs_error
max_relative_error
first-token logits top-20
generated token IDs
```

验证顺序：

```text
Torch reference
  vs grouped Prefill
  vs Triton Decode
  vs CUDA Graph Decode
  vs TP
  vs EP
  vs TP×EP
```

建议先比较单个 MoE layer，再比较整个模型。整模型 token ID 不同时，单层对比更容易定位是 Router、专家 GEMM、TP 还是 EP 的问题。

### 18.5 性能测试指标

| 指标 | 观察目标 |
|---|---|
| TTFT | Prefill 分组和 EP dispatch 是否增加首 token 时间 |
| Prefill tokens/s | Grouped BMM 是否比逐专家循环快 |
| Decode tokens/s | Triton 和 CUDA Graph 的效果 |
| Inter-token latency | Decode 单步延迟 |
| Peak GPU memory | EP 切分和 Expert Cache 的显存收益 |
| All-to-All time | EP 通信成本 |
| overlap ratio | 通信和计算是否真正重叠 |
| cache hit rate | Expert Cache 是否适合当前 workload |
| active experts/layer | 实际路由稀疏度和倾斜程度 |

### 18.6 当前本地验证状态

已完成：

```text
Python compileall
AST parsing
git diff --check
```

当前本地环境不能执行测试，原因：

```text
Python 3.14.3
ModuleNotFoundError: No module named 'torch'
```

项目要求 Python `>=3.10,<3.13`，因此 GPU 测试结果仍然是本实现完成验收的必要条件。

---

## 19. 已知限制和后续优化方向

### 19.1 已知限制

1. 当前只新增 Qwen3 MoE 模型结构。
2. 尚未支持专家量化权重。
3. EP 使用动态 split，暂不支持 CUDA Graph。
4. Expert Cache 路径是正确性优先的参考实现，不是最终性能版本。
5. Triton kernel 未针对不同 GPU 和 batch size 自动调优。
6. All-to-All chunk 数固定为最多 2。
7. 不支持多机 rendezvous；原 ModelRunner 仍使用 `localhost:2333`。
8. 当前不保证 Expert Cache 在任何 workload 下都带来性能收益。
9. 尚未用真实 Qwen3 MoE checkpoint 完成端到端 GPU 验证。

### 19.2 优化优先级

建议后续按以下顺序优化：

1. 先修复所有数值正确性问题。
2. 测量 Torch grouped BMM 和 Triton Decode 的真实瓶颈。
3. 调整 Triton `BLOCK_N/BLOCK_K/num_warps`。
4. 评估是否需要 grouped GEMM 或 block-sparse GEMM。
5. 用 profiler 验证 All-to-All overlap。
6. 根据消息大小自适应 chunk 数。
7. 添加专家路由统计和热度预测。
8. 实现专用 H2D prefetch stream 和少量 pinned staging buffers。
9. 评估静态 capacity 的 EP CUDA Graph 方案。

### 19.3 不应优先做的事

- 在没有 profiling 时盲目增加更多 kernel。
- 为了平衡 GPU 而修改 Router Top-K 结果。
- 把 expert ID 塞进 KV BlockManager。
- 在没有精度对比时只测生成文本是否“看起来正常”。
- 在没有检查 timeline 时将 `async_op=True` 当成已经实现 overlap 的证据。

---

## 20. 代码阅读顺序

建议按以下顺序阅读：

### 第一阶段：先理解模型数学

1. `nanovllm/layers/moe.py::TopKRouter`
2. `nanovllm/layers/moe.py::Experts.forward_loop`
3. `nanovllm/layers/moe.py::MoE.forward`

`forward_loop` 最接近 MoE 数学定义，适合先理解正确性。

### 第二阶段：理解 Prefill 优化

4. `Experts.forward_torch`
5. assignment sort
6. grouped tensor 构建
7. batched GEMM
8. `index_add_`

### 第三阶段：理解 Decode 优化

9. `moe_gate_up_kernel`
10. `moe_down_kernel`
11. `Experts.forward_triton`
12. `ModelRunner.capture_cudagraph`

### 第四阶段：理解权重切分

13. `utils/loader.py`
14. `Experts.gate_up_weight_loader`
15. `Experts.down_weight_loader`
16. `utils/parallel_state.py`

### 第五阶段：理解分布式 MoE

17. `MoE.forward_ep`
18. All-to-All count exchange
19. async dispatch/return
20. TP All-Reduce
21. EP broadcast

### 第六阶段：理解显存交换

22. `Experts.load_expert`
23. `Experts.forward_cached`
24. `expert_cache_size`
25. Prefix Caching 和 Expert Cache 的区别

---

## 总结

这次扩展保持了 nano-vLLM 原有的核心分层：

```text
Scheduler 管理请求
BlockManager 管理 Attention KV
ModelRunner 管理模型执行和 CUDA Graph
MoE Layer 管理路由和专家计算
Parallel State 管理 TP/EP group
Expert Cache 管理专家权重驻留
```

最关键的设计点：

1. Router 只决定计算哪些专家，不改变 token 的 Attention 上下文。
2. Prefill 和 Decode 的性能特征不同，因此使用不同专家执行路径。
3. TP 切分专家内部矩阵，EP 切分专家集合，两者通信组不能混用。
4. KV Cache 属于 Attention，Expert Cache 属于 MoE 参数，不应合并到同一 BlockManager。
5. CUDA Graph 的关键是 shape 和执行拓扑固定，Expert ID 数值本身可以变化。
6. 所有性能收益都需要 GPU profiling 证明，当前代码只能说已实现对应执行路径。

---

**文档结束**

> 建议先运行单层 MoE 测试，再运行整模型；先验证数值正确性，再根据 profiler 结果做性能优化。
