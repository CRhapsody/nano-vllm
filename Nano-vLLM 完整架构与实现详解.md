# Nano-vLLM 完整架构与实现详解

> 本文档整理自完整的代码学习过程，涵盖 nano-vllm 项目的架构设计、实现细节和关键技术点。

**日期**: 2026-02-23  
**项目**: nano-vllm - 轻量级 vLLM 实现  
**代码量**: ~1200 行 Python 代码

---

## 📑 目录

1. [整体架构设计](#整体架构设计)
2. [LLM 推理引擎的基本运行思路](#llm-推理引擎的基本运行思路)
3. [配置与入口层](#配置与入口层)
4. [工具层](#工具层)
5. [神经网络层](#神经网络层)
6. [模型层](#模型层)
7. [引擎层](#引擎层)
8. [BlockManager 深度解析](#blockmanager-深度解析)
9. [关键技术详解](#关键技术详解)
10. [使用指南](#使用指南)

> **项目概述**: nano-vllm 是一个约 1200 行 Python 代码的轻量级 vLLM 实现，在保持与 vLLM 相当（甚至略快）性能的同时，集成了 PagedAttention、前缀缓存、张量并行、CUDA Graph 等核心优化技术。

---

## 整体架构设计

### 分层架构图

```
┌───────────────────────────────────────────────────────────────────┐
│                         用户接口层 (API)                           │
│  nanovllm/__init__.py  →  LLM, SamplingParams                     │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │
┌─────────────────────────────────▼─────────────────────────────────┐
│                        推理引擎层 (Engine)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐ │
│  │  LLMEngine   │  │  Scheduler   │  │     BlockManager         │ │
│  │  (调度入口)   │  │ (请求调度)    │  │   (KV缓存块管理)          │ │
│  └──────────────┘  └──────────────┘  └──────────────────────────┘ │
│  ┌──────────────┐  ┌──────────────────────────────────────────┐   │
│  │ ModelRunner  │  │           Sequence (序列状态)             │   │
│  │ (模型执行器)  │  └──────────────────────────────────────────┘   │
│  └──────────────┘                                                 │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │
┌─────────────────────────────────▼─────────────────────────────────┐
│                        神经网络层 (Layers)                         │
│  ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌─────────────────────┐│
│  │ Attention │ │  Linear   │ │  RMSNorm  │ │ RotaryEmbedding     ││
│  └───────────┘ └───────────┘ └───────────┘ └─────────────────────┘│
│  ┌───────────┐ ┌───────────┐ ┌───────────────────────────────────┐│
│  │ Activation│ │  Sampler  │ │ Embed/LMHead (词嵌入/输出头)       ││
│  └───────────┘ └───────────┘ └───────────────────────────────────┘│
└─────────────────────────────────┬─────────────────────────────────┘
                                  │
┌─────────────────────────────────▼─────────────────────────────────┐
│                         模型层 (Models)                            │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │  Qwen3ForCausalLM  →  Qwen3Model  →  Qwen3DecoderLayer     │   │
│  │        ↓                                   ↓               │   │
│  │  Qwen3Attention + Qwen3MLP (组合使用 Layers 层组件)         │   │
│  └────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────┬─────────────────────────────────┘
                                  │
┌─────────────────────────────────▼─────────────────────────────────┐
│                        工具层 (Utils)                              │
│  ┌───────────────────────┐  ┌─────────────────────────────────┐   │
│  │  Context (全局上下文)  │  │  Loader (模型权重加载器)          │   │
│  └───────────────────────┘  └─────────────────────────────────┘   │
└───────────────────────────────────────────────────────────────────┘
```

### 目录结构

```
nanovllm/
├── __init__.py          # 包导出
├── config.py            # 配置类
├── llm.py               # LLM 入口
├── sampling_params.py   # 采样参数
├── utils/               # 工具层
│   ├── context.py      # 全局上下文
│   └── loader.py       # 权重加载器
├── layers/              # 神经网络层
│   ├── attention.py    # FlashAttention
│   ├── linear.py       # 张量并行线性层
│   ├── layernorm.py    # RMSNorm
│   ├── activation.py  # SiLU
│   ├── rotary_embedding.py  # RoPE
│   ├── embed_head.py   # 词嵌入/输出头
│   └── sampler.py      # Gumbel-Max 采样
├── models/             # 模型层
│   └── qwen3.py        # Qwen3 模型实现
└── engine/             # 引擎层
    ├── llm_engine.py   # 主引擎
    ├── scheduler.py    # 调度器
    ├── model_runner.py # 模型执行器
    ├── sequence.py     # 序列状态
    └── block_manager.py # KV Cache 块管理
```

---

## LLM 推理引擎的基本运行思路

> 以 `bench.py` 的运行过程为脉络，完整梳理一个 LLM 推理引擎从初始化到生成完毕的全流程，并在每个环节点出其中涉及的**并行思路**、**存储优化**和**计算优化**。

### 全局视角：一次 `generate()` 调用经历了什么？

```
用户调用 llm.generate(prompts, sampling_params)
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│  Phase 0: 引擎初始化（只执行一次）                                  │
│  ① 加载配置 & 模型权重（含张量并行切分）                              │
│  ② 预热模型（Warmup）→ 探测显存峰值                                │
│  ③ 分配 KV Cache 显存池                                           │
│  ④ 捕获 CUDA Graph（可选）                                        │
└──────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│  Phase 1: 请求注册                                                │
│  将每条 prompt 封装为 Sequence，放入 Scheduler.waiting 队列          │
└──────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────┐
│  Phase 2: 迭代推理循环（while not finished）                        │
│                                                                    │
│  每一轮 step() 执行：                                               │
│    ① schedule()  → 调度器决定本轮执行哪些序列（Prefill 或 Decode）     │
│    ② run()       → ModelRunner 准备输入 + 执行模型 + 采样            │
│    ③ postprocess()→ 更新序列状态，判断终止条件                        │
│                                                                    │
│  循环直到 waiting 和 running 队列均为空                               │
└──────────────────────────────────────────────────────────────────┘
    │
    ▼
  返回所有序列的生成结果
```

### Phase 0: 引擎初始化

对应 `LLM(path, enforce_eager=False, max_model_len=4096, tensor_parallel_size=4)` 这一行。

#### 0.1 多进程启动与张量并行

当 `tensor_parallel_size > 1` 时，引擎会通过 `mp.spawn` 启动多个子进程，每个进程绑定一张 GPU（`rank=0,1,2,...`）。所有进程通过 NCCL 初始化分布式通信组。

**并行思路 — 张量并行 (Tensor Parallelism)**:
- 模型权重在加载时就按 GPU 数量切分：
  - **列并行 (ColumnParallel)**: QKV 投影、gate+up 投影按列切分，每张 GPU 只持有一部分输出维度，无需通信
  - **行并行 (RowParallel)**: O 投影、down 投影按行切分，每张 GPU 计算部分结果后通过 `all_reduce` 聚合
- 每个 Transformer 层只需 **2 次 all_reduce**（Attention 一次 + MLP 一次），通信开销极小

```
单层 Transformer 的并行通信模式：
  ColumnParallel(QKV) → 本地 Attention → RowParallel(O) + all_reduce
  ColumnParallel(gate+up) → 本地 SiLU → RowParallel(down) + all_reduce
```

**进程间协调**: 主进程（rank=0）通过共享内存（SharedMemory）将方法名和参数序列化后广播给子进程，子进程通过 `Event` 机制等待信号并执行相同操作，保证所有 GPU 执行同步。

#### 0.2 模型预热 (Warmup)

```python
# 用最大可能的输入尺寸做一次空跑
seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
self.run(seqs, True)
torch.cuda.empty_cache()
```

**为什么需要预热？**
1. 触发 PyTorch 的 CUDA 内核编译和内存分配器初始化
2. 记录显存峰值（`peak_memory`），为后续 KV Cache 分配提供精确的剩余显存估算

#### 0.3 KV Cache 显存池分配

**存储优化 — PagedAttention**:

传统做法为每个序列预分配 `max_seq_len` 长度的连续 KV Cache，导致严重的内存浪费和碎片。nano-vllm 借鉴操作系统的分页机制：

```
操作系统                          BlockManager
─────────────────                ─────────────────
虚拟页 → 物理页帧                  逻辑块 → 物理 KV Cache 块
页表                              block_table
空闲页链表                         free_block_ids
引用计数（共享页）                  ref_count（前缀缓存共享）
```

- KV Cache 被划分为固定大小的**块**（默认 256 tokens/块）
- 根据剩余显存自动计算可分配的块数：`num_blocks = available_memory // block_bytes`
- 所有块组成一个全局池，由 `BlockManager` 按需分配和回收
- 序列通过 `block_table`（块表）间接寻址，避免连续内存需求

#### 0.4 CUDA Graph 捕获

**计算优化 — CUDA Graph**:

Decode 阶段每次只处理 1 个 token/序列，计算量小但 kernel 启动频繁。CUDA Graph 将一系列 GPU 操作预录制为计算图，推理时直接回放，消除逐个 kernel 的 CPU 启动开销。

```python
# 预捕获不同 batch size 的计算图：1, 2, 4, 8, 16, 32, ...
for bs in reversed(graph_bs):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool):
        outputs[:bs] = model(input_ids[:bs], positions[:bs])
    graphs[bs] = graph
```

- 从大到小捕获，共享同一个显存池（`graph.pool()`），避免重复分配
- 推理时根据实际 batch size 选择最接近的图进行回放
- Prefill 阶段因输入长度可变，不使用 CUDA Graph

### Phase 1: 请求注册

对应 `llm.generate(prompt_token_ids, sampling_params)` 中的 `add_request()` 循环。

```python
for prompt, sp in zip(prompts, sampling_params):
    seq = Sequence(prompt, sp)       # 封装为序列对象
    scheduler.waiting.append(seq)    # 放入等待队列
```

每个 `Sequence` 对象维护：
- `token_ids`: 当前所有 token（prompt + 已生成）
- `status`: 状态机（WAITING → RUNNING → FINISHED）
- `block_table`: 该序列的 KV Cache 块映射表
- `sampling_params`: 温度、最大生成长度等采样参数

### Phase 2: 迭代推理循环

这是推理引擎的核心，每一轮 `step()` 包含三个子阶段。

#### 2.1 调度 (Schedule) — 决定"这一轮做什么"

调度器采用 **Prefill 优先** 策略：

```
schedule() 执行逻辑：
    ① 优先检查 waiting 队列 → 如果有等待的序列，执行 Prefill
    ② waiting 为空时 → 从 running 队列取序列，执行 Decode
    ③ 内存不足时 → 抢占（preempt）低优先级序列，释放其 KV Cache
```

**Prefill 调度**:
- 从 `waiting` 队列逐个取出序列
- 受 `max_num_seqs`（最大并发序列数）和 `max_num_batched_tokens`（最大批处理 token 数）约束
- 为每个序列调用 `BlockManager.allocate()` 分配 KV Cache 块

**存储优化 — 前缀缓存 (Prefix Caching)**:

在分配 KV Cache 块时，`BlockManager` 会通过**链式哈希**检查是否存在可复用的前缀：

```
序列 A: [Block 0: hash₀] → [Block 1: hash₁=H(hash₀+tokens₁)] → [Block 2]
序列 B: [Block 0: hash₀] → [Block 1: hash₁=H(hash₀+tokens₁)] → [Block 3]
                ↑ 共享！              ↑ 共享！                      ↑ 不同
```

- 命中缓存的块直接复用（增加引用计数），跳过对应 token 的 Prefill 计算
- 释放块时不清除哈希映射（延迟回收），后续相同前缀可重新激活

**Decode 调度**:
- 从 `running` 队列取序列
- 检查是否需要新块（当前块已满时分配新块）
- 内存不足时抢占：将低优先级序列退回 `waiting` 队列，释放其 KV Cache

#### 2.2 模型执行 (Run) — "跑一次前向传播"

##### 输入准备

**Prefill 和 Decode 的输入差异很大**:

| 维度 | Prefill | Decode |
|------|---------|--------|
| input_ids | 每个序列的完整 prompt（跳过已缓存部分） | 每个序列仅 1 个 token（last_token） |
| positions | `[0, 1, 2, ..., seq_len-1]` | `[当前位置]` |
| 注意力范围 | 序列内全部 token | 全部历史 token（从 KV Cache 读取） |
| 计算复杂度 | O(n²)（self-attention） | O(n)（单 query 对全部 KV） |

**全局上下文 (Context)**: 为避免在模型各层间传递大量参数，引擎将 `is_prefill`、`cu_seqlens`、`slot_mapping`、`block_tables` 等信息写入全局 Context，模型内部直接读取。

##### 前向传播

数据流经整个 Transformer：

```
input_ids → Embedding → hidden_states
    ↓
for each DecoderLayer:
    ├── RMSNorm（残差融合优化：加法 + 归一化一步完成）
    ├── Attention
    │   ├── QKV 投影（合并为一次大矩阵乘法）
    │   ├── RoPE 位置编码
    │   ├── Prefill: flash_attn_varlen_func（变长 FlashAttention）
    │   │   Decode:  flash_attn_with_kvcache（从缓存读取 KV）
    │   ├── KV 写入缓存（Triton kernel，通过 slot_mapping 定位物理位置）
    │   └── O 投影 + all_reduce
    ├── RMSNorm
    └── MLP
        ├── gate_up 投影（合并为一次大矩阵乘法）
        ├── SiLU 激活 × 门控
        └── down 投影 + all_reduce
    ↓
RMSNorm → LM Head → logits
```

**计算优化汇总**:

| 优化技术 | 作用 | 收益 |
|---------|------|------|
| **矩阵乘法合并** | QKV 三个投影合一，gate+up 两个投影合一 | 减少 kernel 启动次数，提高 GPU 利用率 |
| **FlashAttention** | 分块计算 Attention，避免 O(n²) 显存占用 | 显存从 O(n²) 降为 O(n)，速度提升 2-4× |
| **残差融合** | 残差加法与 RMSNorm 在一次 kernel 中完成 | 减少一次显存读写 |
| **CUDA Graph** | Decode 阶段预录制计算图，回放代替逐 kernel 启动 | 消除 CPU-GPU 同步开销 |
| **Gumbel-Max 采样** | 用 `argmax(p/Exp(1))` 替代 `multinomial` | 更快，可被 `torch.compile` 优化 |

##### CUDA Graph 回放（Decode 阶段）

```python
if not is_prefill and not enforce_eager:
    graph = graphs[nearest_bs]          # 选择预捕获的图
    graph_vars["input_ids"][:bs] = input_ids   # 填入实际数据
    graph_vars["positions"][:bs] = positions
    graph.replay()                       # 直接回放，无需逐 kernel 启动
    logits = compute_logits(graph_vars["outputs"][:bs])
```

#### 2.3 后处理 (Postprocess) — "更新状态，判断终止"

```python
for seq, token_id in zip(seqs, token_ids):
    seq.append_token(token_id)                    # 追加新 token
    if token_id == eos or seq达到max_tokens:
        seq.status = FINISHED                      # 标记完成
        block_manager.deallocate(seq)              # 释放 KV Cache 块
        running.remove(seq)                        # 从运行队列移除
```

- 完成的序列释放 KV Cache 块（引用计数 -1，归零时回收到空闲池）
- 未完成的序列继续留在 `running` 队列，等待下一轮 Decode
- 循环持续直到 `waiting` 和 `running` 队列均为空

### 运行全景：以 bench.py 为例

```
bench.py 执行时间线：

1. LLM(path, tensor_parallel_size=4)
   ├── 启动 4 个进程，各绑定 1 张 GPU
   ├── 加载模型权重（按列/行切分到 4 张 GPU）
   ├── Warmup → 探测显存峰值
   ├── 分配 KV Cache 显存池
   └── 捕获 CUDA Graph（不同 batch size）

2. generate(["Benchmark: "], SamplingParams())   ← Warmup 推理

3. generate(prompt_token_ids, sampling_params)    ← 正式推理
   │
   ├── add_request() × 256                       ← 注册 256 个序列
   │
   └── while not finished:
       │
       ├── [Prefill 阶段] ─────────────────────────────────────
       │   schedule(): 从 waiting 取序列，分配 KV Cache（前缀缓存）
       │   run(): 批量处理多个 prompt
       │     ├── prepare_prefill(): 拼接变长输入
       │     ├── model(): FlashAttention + 写入 KV Cache
       │     └── sampler(): 采样第一个 token
       │   postprocess(): 追加 token，判断终止
       │   ↓ (重复直到 waiting 为空)
       │
       ├── [Decode 阶段] ──────────────────────────────────────
       │   schedule(): 从 running 取序列，检查/分配块
       │   run(): 批量处理每个序列的 1 个 token
       │     ├── prepare_decode(): 只取 last_token
       │     ├── CUDA Graph replay()
       │     └── sampler(): 采样下一个 token
       │   postprocess(): 追加 token，完成的序列出队
       │   ↓ (重复直到所有序列完成)
       │
       └── 返回结果，打印吞吐量
```

### 核心优化思路总结

| 类别 | 技术 | 解决的问题 | 生效阶段 |
|------|------|-----------|---------|
| **并行** | 张量并行 (TP) | 大模型单卡放不下 | 全程 |
| **并行** | 批处理 (Batching) | 提高 GPU 利用率 | Prefill + Decode |
| **存储** | PagedAttention | KV Cache 内存碎片 | 全程 |
| **存储** | 前缀缓存 | 相同前缀重复计算 | Prefill |
| **存储** | 引用计数 + 延迟回收 | 块共享与高效复用 | 全程 |
| **计算** | FlashAttention | Attention 显存爆炸 | Prefill + Decode |
| **计算** | 矩阵乘法合并 | kernel 启动开销 | 全程 |
| **计算** | CUDA Graph | CPU-GPU 同步开销 | Decode |
| **计算** | Gumbel-Max 采样 | multinomial 慢 | 采样 |
| **计算** | 残差融合 | 多余的显存读写 | 全程 |
| **调度** | Prefill 优先 + 抢占 | 资源竞争与公平性 | 调度 |

---

## 配置与入口层

### 1. `config.py` - 核心配置类

```python
@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384  # 单次批处理最大 token 数
    max_num_seqs: int = 512              # 最大并发序列数
    max_model_len: int = 4096           # 单个序列最大长度
    gpu_memory_utilization: float = 0.9 # GPU 显存利用率
    tensor_parallel_size: int = 1        # 张量并行数
    enforce_eager: bool = False         # 是否强制 eager 模式
    kvcache_block_size: int = 256       # KV Cache 块大小
    num_kvcache_blocks: int = -1        # KV Cache 块数量（自动计算）
```

**关键设计**:
- 参数验证前置：`__post_init__` 中验证所有参数
- 懒加载：`hf_config` 在初始化时才加载
- 约束传递：`max_model_len` 受模型能力约束

### 2. `sampling_params.py` - 采样参数

```python
@dataclass
class SamplingParams:
    temperature: float = 1.0    # 温度参数
    max_tokens: int = 64        # 最大生成 token 数
    ignore_eos: bool = False   # 是否忽略 EOS
```

### 3. `llm.py` - LLM 入口类

```python
class LLM(LLMEngine):
    pass
```

**设计思想**: 接口与实现分离，`LLM` 是用户接口，`LLMEngine` 是实际实现。

### 4. `__init__.py` - 包导出

```python
from nanovllm.llm import LLM
from nanovllm.sampling_params import SamplingParams
```

**最小暴露原则**: 只导出用户需要的类，隐藏内部实现。

---

## 工具层

### 1. `utils/context.py` - 全局上下文管理

**为什么需要全局上下文？**

避免参数爆炸，简化函数签名：

```python
# 传统方案：参数爆炸
def model(input_ids, positions, is_prefill, cu_seqlens_q, cu_seqlens_k, ...):
    # 需要传递大量参数

# 全局上下文方案
set_context(is_prefill=True, cu_seqlens_q=..., ...)
# 模型内部直接获取
context = get_context()
```

**Context 字段**:

| 字段 | Prefill 阶段 | Decode 阶段 |
|------|-------------|-------------|
| `is_prefill` | `True` | `False` |
| `cu_seqlens_q` | ✅ 必需 | ❌ 不用 |
| `slot_mapping` | ✅ 必需 | ✅ 必需 |
| `context_lens` | ❌ 不用 | ✅ 必需 |
| `block_tables` | 🔸 前缀缓存时需要 | ✅ 必需 |

### 2. `utils/loader.py` - 模型权重加载器

**权重打包机制**:

HuggingFace 模型中的 `q_proj`, `k_proj`, `v_proj` 被合并成 `qkv_proj`：

```python
packed_modules_mapping = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
}
```

**加载流程**:
1. 遍历所有 `.safetensors` 文件
2. 检查权重名是否在 `packed_modules_mapping` 中
3. 调用对应的 `weight_loader` 加载权重（处理张量并行切分）

---

## 神经网络层

### 1. `layers/layernorm.py` - RMSNorm

**RMSNorm vs LayerNorm**:

```
LayerNorm(x) = (x - mean(x)) / sqrt(var(x) + ε) * weight + bias
RMSNorm(x)   = x / sqrt(mean(x²) + ε) * weight

# RMSNorm 省略了：1. 减均值  2. bias
# 好处：计算更快，效果相当
```

**残差融合优化**:

```python
def add_rms_forward(self, x, residual):
    x = x.float().add_(residual.float())  # 先做残差加法
    residual = x.to(orig_dtype)           # 保存新残差
    # 然后做 RMSNorm
    return x, residual
```

融合后只需一次内存读写，而不是两次。

### 2. `layers/activation.py` - SiLU 激活函数

**SwiGLU 结构**:

```
SwiGLU(x) = SiLU(gate_proj(x)) * up_proj(x)
```

`gate_proj` 和 `up_proj` 被合并成 `gate_up_proj`，一次大矩阵乘法比两次小矩阵乘法更快。

### 3. `layers/rotary_embedding.py` - RoPE

**RoPE 核心思想**: 通过旋转向量来编码位置信息。

**链式哈希**: 每个块的哈希包含前一个块的哈希，确保前缀匹配的完整性。

### 4. `layers/sampler.py` - Gumbel-Max 采样

**Gumbel-Max 技巧**:

```python
# 传统方法：multinomial（慢）
token = torch.multinomial(probs, 1)

# Gumbel-Max：argmax（快）
token = (probs / Exp(1)).argmax()
```

**数学原理**:
```
argmax_i (p_i / E_i) ~ Categorical(p_1, ..., p_n)
其中 E_i ~ Exp(1)
```

### 5. `layers/linear.py` - 张量并行线性层

**列并行 (ColumnParallelLinear)**:
- 权重按列切分到多个 GPU
- 每张 GPU 计算输出的一部分
- 无需通信

**行并行 (RowParallelLinear)**:
- 权重按行切分到多个 GPU
- 每张 GPU 计算部分结果
- 需要 `all_reduce` 聚合

**QKV 并行 (QKVParallelLinear)**:
- Q、K、V 合并成一个大权重
- 按头数切分到多个 GPU
- 支持 GQA（Grouped Query Attention）

### 6. `layers/attention.py` - FlashAttention

**Prefill vs Decode**:

| 特性 | Prefill | Decode |
|------|---------|--------|
| Q 长度 | 完整 prompt（可变） | 1 |
| K/V 来源 | 当前计算 + 可能的缓存 | 全部从 cache |
| 计算复杂度 | O(n²) | O(n) |
| FlashAttention 接口 | `flash_attn_varlen_func` | `flash_attn_with_kvcache` |

**KV Cache 存储**: 使用 Triton kernel 高效写入。

### 7. `layers/embed_head.py` - 词嵌入和输出头

**词嵌入并行**: 词表按行切分，使用 mask + all_reduce。

**LM Head 并行**: 权重按列切分，使用 gather 收集所有 GPU 的 logits。

---

## 模型层

### `models/qwen3.py` - Qwen3 模型实现

**模型结构**:

```
Qwen3ForCausalLM
├── Qwen3Model
│   ├── VocabParallelEmbedding
│   ├── Qwen3DecoderLayer × N
│   │   ├── Qwen3Attention
│   │   │   ├── QKVParallelLinear
│   │   │   ├── RotaryEmbedding
│   │   │   ├── Attention (FlashAttention)
│   │   │   └── RowParallelLinear
│   │   ├── Qwen3MLP
│   │   │   ├── MergedColumnParallelLinear (gate+up)
│   │   │   ├── SiluAndMul
│   │   │   └── RowParallelLinear (down)
│   │   └── RMSNorm × 2
│   └── RMSNorm
└── ParallelLMHead
```

**数据流**:

```
input_ids → embed_tokens → hidden_states
    ↓
for each layer:
    hidden_states, residual = layer(positions, hidden_states, residual)
    ↓
norm → lm_head → logits
```

---

## 引擎层

### 1. `engine/sequence.py` - 序列状态管理

**Sequence 类**:

```python
class Sequence:
    seq_id: int                    # 唯一 ID
    status: SequenceStatus         # WAITING/RUNNING/FINISHED
    token_ids: list[int]           # 所有 token
    num_prompt_tokens: int         # prompt token 数
    num_cached_tokens: int         # 已缓存的 token 数
    block_table: list[int]         # 块表
```

**序列化**: 只传输必要信息给其他 GPU（Prefill 传完整 token_ids，Decode 只传 last_token）。

### 2. `engine/scheduler.py` - 请求调度器

**调度策略**:

1. **优先 Prefill**: 从 `waiting` 队列取序列，分配 KV Cache 块
2. **然后 Decode**: 从 `running` 队列取序列，检查内存
3. **内存不足时抢占**: 抢占其他序列，释放其 KV Cache

**约束条件**:
- `max_num_seqs`: 最大并发序列数
- `max_num_batched_tokens`: 单次批处理最大 token 数
- KV Cache 块是否足够

### 3. `engine/model_runner.py` - 模型执行器

**主要功能**:

1. **初始化**: 加载模型、分配 KV Cache、捕获 CUDA Graph
2. **准备输入**: `prepare_prefill` / `prepare_decode`
3. **执行模型**: `run_model`（支持 CUDA Graph）
4. **采样**: 调用 `Sampler`

**CUDA Graph 捕获**:

```python
# 预捕获不同 batch size 的计算图
for bs in [1, 2, 4, 8, 16, 32, ...]:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool):
        outputs[:bs] = model(inputs[:bs])
    graphs[bs] = graph
```

**KV Cache 分配**:

```python
# 根据可用显存计算块数
available = total * gpu_memory_utilization - used - peak + current
num_blocks = available // block_bytes

# 分配 KV Cache 张量
kv_cache = torch.empty(2, num_layers, num_blocks, block_size, num_heads, head_dim)
```

### 4. `engine/llm_engine.py` - 推理引擎主入口

**执行流程**:

```
generate(prompts)
    ↓
add_request() → Scheduler.waiting
    ↓
while not finished:
    schedule() → 调度序列
    ↓
    model_runner.run() → 执行模型
    ↓
    postprocess() → 更新状态
    ↓
返回结果
```

---

## BlockManager 深度解析

### 核心概念

`BlockManager` 是 **PagedAttention** 的核心实现，管理 KV Cache 的物理内存。

**类比操作系统**:

```
操作系统                          BlockManager
─────────────────                ─────────────────
虚拟页 → 物理页帧                  逻辑块 → 物理 KV Cache 块
页表                              block_table
空闲页链表                         free_block_ids
引用计数（共享页）                  ref_count（前缀缓存共享）
```

### Block 类

```python
class Block:
    block_id: int      # 唯一标识
    ref_count: int     # 引用计数（支持共享）
    hash: int          # 内容哈希（用于前缀缓存）
    token_ids: list    # 块中的 token（用于验证）
```

### BlockManager 数据结构

```python
class BlockManager:
    blocks: list[Block]                    # 所有物理块
    hash_to_block_id: dict[int, int]       # 哈希 → 块 ID 映射
    free_block_ids: deque[int]              # 空闲块队列
    used_block_ids: set[int]                # 使用中的块集合
```

### `compute_hash` - 链式哈希计算 ⭐

```python
@classmethod
def compute_hash(cls, token_ids: list[int], prefix: int = -1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))  # 链式哈希
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

**为什么需要 prefix？**

前缀缓存要求：**两个块必须在相同位置、包含相同内容、并且前面所有块也都相同**，才能共享。

```
序列 A: "Hello world how are you today very nice weather ..."
        Block 0: hash_0 = H(tokens_0)
        Block 1: hash_1 = H(hash_0 + tokens_1)  ← 包含前缀！
        Block 2: hash_2 = H(hash_1 + tokens_2)

序列 B: "Hello world how are you today let us go outside ..."
        Block 0: hash_0' = hash_0  ← 相同！可以共享
        Block 1: hash_1' = hash_1  ← 相同！可以共享
        Block 2: hash_2' ≠ hash_2  ← 不同
```

**链式哈希确保**: 如果 Block 0 不同，Block 1 的哈希也一定不同（即使 tokens_1 相同）。

### `allocate` - 前缀缓存分配 ⭐

**完整流程**:

```python
def allocate(self, seq: Sequence):
    h = -1  # 链式哈希值（局部变量）
    cache_miss = False
    
    for i in range(seq.num_blocks):
        token_ids = seq.block(i)
        
        # 只对完整块计算哈希
        h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
        
        # 尝试在缓存中查找
        block_id = self.hash_to_block_id.get(h, -1)
        
        if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
            cache_miss = True  # 一旦为 True，后续所有块都不可能命中
        
        if cache_miss:
            # 缓存未命中：分配新块
            block_id = self.free_block_ids[0]
            block = self._allocate_block(block_id)
        else:
            # 缓存命中：复用现有块
            seq.num_cached_tokens += self.block_size
            if block_id in self.used_block_ids:
                # 块正在使用 → 共享，增加引用计数
                block.ref_count += 1
            else:
                # 块空闲但哈希有效 → 重新激活
                block = self._allocate_block(block_id)
        
        # 更新哈希映射（只对完整块）
        if h != -1:
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block_id
        
        seq.block_table.append(block_id)
```

**关键点**:

1. **`h` 是局部变量，`block.hash` 是对象属性** - 两者独立
2. **`cache_miss` 只能单向变化** - 一旦为 True，后续块不可能命中
3. **不完整块不计算哈希** - 最后一个块通常不完整，内容还会变
4. **延迟复用机制** - 块释放后，`hash_to_block_id` 保留，新序列可以重新激活

### `deallocate` - 释放块

```python
def deallocate(self, seq: Sequence):
    for block_id in reversed(seq.block_table):
        block = self.blocks[block_id]
        block.ref_count -= 1
        if block.ref_count == 0:
            self._deallocate_block(block_id)
            # 注意：hash_to_block_id 不清除！
```

**为什么 `hash_to_block_id` 不清除？**

这样下次有相同前缀的序列来时，仍然可以找到这个块，只需要从 `free_block_ids` 重新激活。

### `may_append` - Decode 时的块管理

**三种情况**:

1. **`len(seq) % block_size == 1`**: 需要新块（上一个块刚好填满）
2. **`len(seq) % block_size == 0`**: 当前块刚好填满，计算哈希
3. **其他**: 普通追加，无需特殊处理

---

## 关键技术详解

### 1. 矩阵乘法合并优化

**为什么一次大矩阵乘法比两次小矩阵乘法更快？**

1. **减少 Kernel 启动开销**: 每次 CUDA kernel 调用有固定开销
2. **更好的 GPU 利用率**: 大矩阵并行度更高
3. **内存访问优化**: 只读取输入一次，而不是两次

**实现**:

```python
# 原始：两次独立矩阵乘法
gate = gate_proj(x)  # 第一次
up = up_proj(x)      # 第二次

# 合并：一次大矩阵乘法
gate_up = gate_up_proj(x)  # 一次
gate, up = gate_up.chunk(2, dim=-1)
```

### 2. Gumbel-Max 采样原理

**数学定理**:

```
argmax_i (p_i / E_i) ~ Categorical(p_1, ..., p_n)
其中 E_i ~ Exp(1)
```

**实现**:

```python
probs = torch.softmax(logits / temperature, dim=-1)
exp_noise = torch.empty_like(probs).exponential_(1)
token = (probs / exp_noise).argmax(dim=-1)
```

**优势**: 只需要 `argmax`，比 `multinomial` 更快，可以被 `torch.compile` 优化。

### 3. 前缀缓存 (Prefix Caching)

**原理**: 如果多个序列有相同的前缀，可以共享这部分前缀的 KV Cache。

**实现机制**:
- 使用链式哈希计算块内容哈希
- `hash_to_block_id` 映射表查找匹配的块
- 引用计数管理共享块的生命周期

**效果**: 显著减少重复计算，提升吞吐量。

### 4. CUDA Graph 加速

**原理**: 预先录制 GPU 操作序列，推理时直接回放。

**优势**:
- 减少 CPU-GPU 同步开销
- 减少 kernel 启动开销
- 更好的 GPU 利用率

**实现**:

```python
# 捕获不同 batch size 的图
for bs in [1, 2, 4, 8, ...]:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool):
        outputs[:bs] = model(inputs[:bs])
    graphs[bs] = graph

# 推理时回放
graph = graphs[bs]
graph.replay()
```

### 5. 张量并行 (Tensor Parallelism)

**列并行**: 权重按列切分，每张 GPU 计算输出的一部分，无需通信。

**行并行**: 权重按行切分，每张 GPU 计算部分结果，需要 `all_reduce` 聚合。

**通信模式**:

```
Attention: ColumnParallel (QKV) → 本地计算 → RowParallel (O) + all_reduce
MLP:       ColumnParallel (gate+up) → 本地计算 → RowParallel (down) + all_reduce
```

### 6. PagedAttention

**核心思想**: 将 KV Cache 分成固定大小的块，通过块表管理。

**优势**:
- 避免内存碎片
- 支持动态分配
- 支持前缀缓存共享

**实现**: `BlockManager` 管理块的分配、释放和共享。

---

## 使用指南

### 基本使用

```python
from nanovllm import LLM, SamplingParams

# 创建 LLM 实例
llm = LLM("/path/to/model", enforce_eager=True, tensor_parallel_size=1)

# 创建采样参数
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)

# 生成
prompts = ["Hello, world!", "What is AI?"]
outputs = llm.generate(prompts, sampling_params)

# 获取结果
for output in outputs:
    print(output["text"])
```

### 指定 GPU

**方法 1: 环境变量**（推荐）

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python example.py
```

**方法 2: Python 代码**

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# 必须在 import torch 之前！
```

**注意**: `CUDA_VISIBLE_DEVICES` 会将物理 GPU 4-7 映射为程序中的 cuda:0-3。

### 多 GPU 并行

```python
# 使用 4 张 GPU 做张量并行
llm = LLM("/path/to/model", tensor_parallel_size=4)
```

### 配置参数

```python
llm = LLM(
    "/path/to/model",
    max_num_batched_tokens=16384,  # 单次批处理最大 token 数
    max_num_seqs=512,              # 最大并发序列数
    max_model_len=4096,            # 单个序列最大长度
    gpu_memory_utilization=0.9,    # GPU 显存利用率
    tensor_parallel_size=1,        # 张量并行数
    enforce_eager=False,           # 是否使用 CUDA Graph
    kvcache_block_size=256,        # KV Cache 块大小
)
```

---

## 总结

### 关键优化技术

1. **张量并行**: 多 GPU 协同推理，列并行 + 行并行最小化通信
2. **PagedAttention**: 分块管理 KV Cache，消除内存碎片
3. **前缀缓存**: 链式哈希 + 引用计数，共享相同前缀的 KV Cache
4. **FlashAttention**: 分块计算 Attention，显存从 O(n²) 降为 O(n)
5. **矩阵乘法合并**: QKV/gate+up 合并，减少 kernel 启动开销
6. **CUDA Graph**: 预录制 Decode 计算图，消除 CPU-GPU 同步开销
7. **Gumbel-Max 采样**: 用 argmax 替代 multinomial，更快更可优化
8. **残差融合**: 残差加法与 RMSNorm 融合，减少显存读写

### 学习路径建议

1. **配置与入口**: `config.py` → `sampling_params.py` → `llm.py`
2. **工具层**: `utils/context.py` → `utils/loader.py`
3. **神经网络层**: `layernorm.py` → `activation.py` → `linear.py` → `attention.py`
4. **模型层**: `models/qwen3.py`
5. **引擎层**: `sequence.py` → `block_manager.py` → `scheduler.py` → `model_runner.py` → `llm_engine.py`

---

## 附录：代码阅读问答

本附录整理阅读 `model_runner.py`、`embed_head.py`、`attention.py` 和 `sampler.py` 时遇到的问题。以下说明以当前仓库代码的实际行为为准。

### 1. `prepare_prefill()` 如何组织输入？

`prepare_prefill()` 不把不同长度的序列补齐成 padded batch，而是把本轮需要计算的 token 拼成一维 packed batch，并用元数据保存边界和 KV Cache 地址。

- `input_ids`：尚未缓存的 token。
- `positions`：这些 token 在完整序列中的绝对位置，供 RoPE 使用。
- `cu_seqlens_q`：各序列 Query 的累计边界。
- `cu_seqlens_k`：各序列完整 K/V 上下文的累计边界。
- `max_seqlen_q/max_seqlen_k`：batch 内最大 Q、K 长度，供 FlashAttention 规划 kernel。
- `slot_mapping`：每个新 token 的 K/V 写入哪个物理 Cache slot。
- `block_tables`：逻辑 block 到物理 block 的映射。

```python
for seq in seqs:
    seqlen = len(seq)
    input_ids.extend(seq[seq.num_cached_tokens:])
    positions.extend(range(seq.num_cached_tokens, seqlen))
    seqlen_q = seqlen - seq.num_cached_tokens
    seqlen_k = seqlen
```

若完整序列为 `[A,B,C,D,E,F]`，前四个 token 已缓存：

```text
input_ids = [E,F]
positions = [4,5]
seqlen_q = 2
seqlen_k = 6
```

只需计算 E、F 的 Query，但它们仍需读取 A 到 F 的 K/V。

累计边界示例：三个序列的 Query 长度为 2、5、3：

```text
cu_seqlens_q = [0,2,7,10]
序列 0：q[0:2]
序列 1：q[2:7]
序列 2：q[7:10]
```

FlashAttention 依靠累计边界隔离 packed tensor 中的不同序列。

`slot_mapping` 计算：

```python
start = seq.block_table[i] * self.block_size
```

即：

```text
slot = physical_block_id × block_size + block_offset
```

若 `block_size=256`、物理 block ID 为 7，则该 block 对应 slot 1792 到 2047。最后一个 block 只加入真实 token 数，避免写入未使用位置。

当前缀缓存命中时，`seqlens_k > seqlens_q`。历史 K/V 可能分散在不连续物理 block 中，因此需构建 `block_tables`，供 FlashAttention 完成逻辑位置到物理 block 的寻址。

```python
torch.tensor(..., pin_memory=True).cuda(non_blocking=True)
```

- `pin_memory=True`：CPU tensor 使用页锁定内存，GPU DMA 可直接读取。
- `non_blocking=True`：请求异步 CPU 到 GPU 复制。
- 两者配合才能通常实现真正异步传输。
- 同一 CUDA stream 的顺序保证模型不会在复制完成前读取输入。

`set_context(...)` 把 Attention 元数据放入全局 Context，避免这些参数逐层穿过整个模型调用栈。

### 2. 为什么新 Query 需要完整 K/V？

假设缓存 token 为 A、B、C、D，本轮 token 为 E、F：

```text
Q_E 可关注 K_A、K_B、K_C、K_D、K_E
Q_F 可关注 K_A、K_B、K_C、K_D、K_E、K_F
```

所以 Query 长度为 2，K/V 长度为 6。完整 K/V 由“历史缓存 K/V + 本轮新计算 K/V”组成。新 K/V 先根据 `slot_mapping` 写入 KV Cache，再参与本轮 Attention；`causal=True` 保证 E 不能看到未来位置 F。

历史 Query 的输出已经算完，不需要保存；历史 K/V 会被未来 Query 反复使用。因此它叫 KV Cache，而不是 QKV Cache。

### 3. 为什么使用 packed token，而不是 padded batch？

序列长度为 `[2,5,3]` 时，padded batch 为：

```text
A: [a1,a2,PAD,PAD,PAD]
B: [b1,b2,b3,b4,b5]
C: [c1,c2,c3,PAD,PAD]
```

共 15 个位置，只有 10 个真实 token。即使 Attention mask 排除 PAD，Embedding、RMSNorm、QKV projection、MLP 等仍可能处理无效位置。

Packed batch：

```text
[a1,a2,b1,b2,b3,b4,b5,c1,c2,c3]
```

只处理 10 个真实 token，得到：

```text
hidden_states = [total_real_tokens, hidden_size]
```

收益：消除 padding 计算、减少中间激活显存、适应长度差异大的在线请求，并直接匹配 `flash_attn_varlen_func`。Packed 只改变物理布局；`cu_seqlens_q/cu_seqlens_k` 仍严格隔离各序列。

### 4. `prepare_decode()` 如何工作？

Decode 每轮每个序列只计算最新 token：

```python
input_ids.append(seq.last_token)
positions.append(len(seq) - 1)
context_lens.append(len(seq))
slot_mapping.append(
    seq.block_table[-1] * self.block_size
    + seq.last_block_num_tokens - 1
)
```

- `last_token`：上轮采样后追加的 token。
- `len(seq)-1`：其绝对位置。
- `context_lens`：该序列完整 KV 上下文长度。
- `slot_mapping`：该 token 的新 K/V 写入位置。

Decode 始终需要 `block_tables`，因为当前一个 Query 必须读取分散在物理 block 池中的全部历史 K/V。

### 5. CUDA Graph 分支如何工作？

Decode 计算量小，CPU 逐个提交 GPU kernel 的开销占比高。CUDA Graph 预先捕获前向操作，之后通过 `graph.replay()` 一次提交。

Graph 要求 tensor 地址和 shape 固定，因此每轮把动态数据原地复制到捕获时创建的静态 buffer：

```python
graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
graph_vars["input_ids"][:bs] = input_ids
graph_vars["positions"][:bs] = positions
```

实际 batch 为 6 时可选择容量 8 的 Graph；多余两个 lane 是 padding。不能把静态 tensor 替换成新 tensor，因为 Graph 内 kernel 仍指向捕获时的旧地址。

```python
graph_vars["slot_mapping"].fill_(-1)
graph_vars["slot_mapping"][:bs] = context.slot_mapping
graph_vars["context_lens"].zero_()
graph_vars["context_lens"][:bs] = context.context_lens
```

`slot=-1` 让 Triton kernel 跳过 padding lane；`context_len=0` 使其不读取有效 KV。回放后只取真实 batch：

```python
graph.replay()
return self.model.compute_logits(graph_vars["outputs"][:bs])
```

当前实现只捕获模型主体；LM Head 和采样仍在 Graph 外。

### 6. Gumbel-Max 采样代码如何工作？

```python
logits = logits.float().div_(temperatures.unsqueeze(1))
probs = torch.softmax(logits, dim=-1)
sample_tokens = probs.div_(
    torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
).argmax(dim=-1)
```

- `float()` 提高 Softmax 数值稳定性。
- `temperatures.unsqueeze(1)` 把 `[B]` 变为 `[B,1]`，使每个序列的温度广播到词表维。
- 温度小于 1 时分布更尖锐，大于 1 时更平坦。
- `softmax` 才把 logits 转成概率；`run_model()` 返回的不是概率。
- `exponential_(1)` 生成独立随机变量 `E_i ~ Exp(1)`。
- `clamp_min_(1e-10)` 防止除零。
- `argmax_i(p_i/E_i)` 与经典 `argmax_i(log p_i + G_i)` Gumbel-Max 采样等价，结果服从分类分布 `p`。

### 7. rank 0 的共享内存通信叫什么？

严格名称是进程间通信（IPC）。本项目具体使用：

```text
SharedMemory + multiprocessing.Event + pickle
```

- `SharedMemory` 保存方法名和参数。
- `pickle` 把 Python 对象序列化为字节。
- `Event` 通知 worker 有新命令。
- rank 0 是命令生产者；其他 rank 等待、读取并执行同名方法。

可称为“基于共享内存和事件通知的主从式 IPC 控制通道”，上层模式近似 RPC，但没有请求 ID、返回值通道、超时、错误传播和并发请求管理。

需要区分：

1. 控制面：`SharedMemory + Event` 传输方法名和 `Sequence` 元数据。
2. 数据面：NCCL 传输 GPU tensor，执行 `all_reduce`、`gather`、`barrier` 等 collective。

其他方式包括 `multiprocessing.Pipe/Queue`、共享内存配合 `Semaphore/Condition`、Unix Domain Socket、TCP Socket、`dist.broadcast_object_list()`、`dist.broadcast()`、PyTorch RPC、ZeroMQ、gRPC 和 Ray Actor。

当前实现适合单机同步教学引擎，但固定共享内存名、固定 1 MiB 容量、无错误回传、无 worker 完成确认和固定初始化端口都不适合直接作为生产级协议。

### 8. KV Cache 的完整维度是什么？

完整分配 shape：

```text
[2, num_layers, num_physical_blocks, block_size,
 num_kv_heads_per_rank, head_dim]
```

- `2`：K 和 V。
- `num_layers`：Transformer 层数。
- `num_physical_blocks`：物理 KV block 数。
- `block_size`：每个 block 的 token 容量。
- `num_kv_heads_per_rank`：当前 TP rank 的 KV head 数。
- `head_dim`：每个 head 的维度。

每层 Attention 取得：

```python
module.k_cache = self.kv_cache[0, layer_id]
module.v_cache = self.kv_cache[1, layer_id]
```

所以单层 K 或 V shape 为：

```text
[num_physical_blocks, block_size,
 num_kv_heads_per_rank, head_dim]
```

前两维可逻辑展平为 token slot。传统连续 KV Cache 常用 `[2,layers,batch,max_seq_len,kv_heads,head_dim]`；Paged KV Cache 用 `[num_blocks,block_size]` 取代 `[batch,max_seq_len]`，使请求共享物理块池。

### 9. 为什么 Vocab Parallel Embedding 要减去 `vocab_start_idx`？

假设 `vocab_size=8`、`tp_size=2`：

```text
rank 0 保存全局 token 0..3
rank 1 保存全局 token 4..7
```

每个本地权重 tensor 的行号仍从 0 开始。rank 1 中：

```text
本地行 0 = 全局 token 4
本地行 1 = 全局 token 5
本地行 2 = 全局 token 6
本地行 3 = 全局 token 7
```

因此：

```text
local_token_id = global_token_id - vocab_start_idx
```

全局 token 6 在 rank 1 上对应 `6-4=2`。

完整执行：

```python
mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
x = mask * (x - self.vocab_start_idx)
y = F.embedding(x, self.weight)
y = mask.unsqueeze(1) * y
dist.all_reduce(y)
```

1. `mask` 判断 token 是否属于当前 rank。
2. 本 rank token 转为本地行号。
3. 非本 rank token 变为 0，避免 `F.embedding()` 索引越界。
4. 查表后再次乘 mask，把占位行 0 的假结果清零。
5. `all_reduce(sum)` 相加各 rank 输出。每个 token 只有一个 rank 保留真实 embedding，因此所有 rank 最终得到完整 hidden states。

`x` 是整数 token ID tensor，不是 `[batch,seq,vocab]` one-hot tensor：

```text
x = [N]
weight = [local_vocab_size, hidden_size]
y = [N, hidden_size]
y[i] = weight[x[i]]
```

`mask.unsqueeze(1)` 把 `[N]` 变成 `[N,1]`，再广播到 `[N,hidden_size]`，按 token 清零整条向量。

### 10. `ParallelLMHead` 为什么 Prefill 只选择最后位置？

```python
last_indices = context.cu_seqlens_q[1:] - 1
x = x[last_indices].contiguous()
```

若 packed hidden states 为 `[A0,A1,B0,B1,B2,C0]`：

```text
cu_seqlens_q = [0,2,5,6]
last_indices = [1,4,5]
```

选择 `[A1,B2,C0]`。Causal LM 用 prompt 最后位置预测第一个 completion token，不需要为 prompt 中间位置采样。这里 `x` 是经过所有 Transformer 层后的 hidden states，不是原始 embedding。

每张 GPU 计算自己词表分片的 logits：

```text
local_logits = [batch_size, vocab_size/tp_size]
```

`dist.gather()` 把它们发送到 rank 0；rank 0 沿最后一维拼接为 `[batch_size,vocab_size]` 并采样。其他 rank 不保留完整 logits。

### 11. Triton KV Cache 写入 kernel 如何工作？

Kernel 目标等价于：

```python
for token_idx in range(N):
    slot = slot_mapping[token_idx]
    if slot == -1:
        continue
    k_cache_flat[slot] = key[token_idx]
    v_cache_flat[slot] = value[token_idx]
```

输入 shape：

```text
key/value = [N, num_kv_heads, head_dim]
k_cache/v_cache = [num_blocks, block_size, num_kv_heads, head_dim]
slot_mapping = [N]
```

`store_kvcache_kernel[(N,)](...)` 启动 N 个 Triton program，每个 program 处理一个 token：

```python
idx = tl.program_id(0)
slot = tl.load(slot_mapping_ptr + idx)
if slot == -1:
    return
```

`idx` 是 token 编号，`slot` 是目标物理位置。`-1` 用于 CUDA Graph padding lane。

令：

```text
D = num_kv_heads × head_dim
```

`D: tl.constexpr` 表示编译期常量，使 Triton 为固定向量宽度生成专用 kernel。

```python
key_offsets = idx * key_stride + tl.arange(0, D)
value_offsets = idx * value_stride + tl.arange(0, D)
key = tl.load(key_ptr + key_offsets)
value = tl.load(value_ptr + value_offsets)
```

`tl.arange(0,D)` 创建并行 lane，一次加载该 token 的全部 KV heads。显式 `stride(0)` 允许 K/V 是合并 QKV tensor 切分出的 view。

```python
cache_offsets = slot * D + tl.arange(0, D)
tl.store(k_cache_ptr + cache_offsets, key)
tl.store(v_cache_ptr + cache_offsets, value)
```

每个物理 token slot 占连续 D 个标量。上述代码等价于：

```python
block_id = slot // block_size
block_offset = slot % block_size
k_cache[block_id, block_offset, :, :] = key[idx, :, :]
v_cache[block_id, block_offset, :, :] = value[idx, :, :]
```

包装函数中的 stride 断言保证 head 内连续、同一 token 的多个 KV heads 连续、Cache 中相邻 token 相隔 D 个元素，并保证每个输入 token 恰好有一个 slot。

使用 Triton 可在单个 kernel 中完成 slot 读取、无效 lane 判断、K/V 加载和散写，避免 boolean indexing 临时 tensor及多个 PyTorch kernel。

---

**文档结束**

> 本文档基于完整的代码学习过程整理，涵盖了 nano-vllm 的核心架构、实现细节和代码阅读问答。建议结合源代码阅读，深入理解每个细节。
