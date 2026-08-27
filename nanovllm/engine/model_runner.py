import os
import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.qwen3_moe import Qwen3MoeForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.utils.parallel_state import init_parallel_groups, get_tp_size


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.world_size
        self.rank = rank
        self.event = event

        # # 检查 CUDA 是否可用
        # if not torch.cuda.is_available():
        #     cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')
        #     ld_library_path = os.environ.get('LD_LIBRARY_PATH', 'Not set')
            
        #     # 尝试诊断问题
        #     diagnostic_info = []
        #     diagnostic_info.append(f"PyTorch version: {torch.__version__}")
        #     diagnostic_info.append(f"CUDA compiled version: {torch.version.cuda}")
        #     diagnostic_info.append(f"CUDA backend built: {torch.backends.cuda.is_built()}")
        #     diagnostic_info.append(f"cuDNN available: {torch.backends.cudnn.is_available()}")
            
        #     # 检查设备文件
        #     import glob
        #     nvidia_devices = glob.glob('/dev/nvidia*')
        #     diagnostic_info.append(f"NVIDIA device files: {len(nvidia_devices)} found")
            
        #     # 检查 CUDA 驱动
        #     try:
        #         import ctypes
        #         libcuda = ctypes.CDLL('libcuda.so.1')
        #         cuInit = libcuda.cuInit
        #         cuInit.argtypes = [ctypes.c_uint]
        #         cuInit.restype = ctypes.c_int
        #         result = cuInit(0)
        #         if result == 0:
        #             diagnostic_info.append("CUDA driver: Initialized successfully")
        #         else:
        #             diagnostic_info.append(f"CUDA driver: cuInit failed with error {result} (100=NO_DEVICE)")
        #     except Exception as e:
        #         diagnostic_info.append(f"CUDA driver: Cannot load ({e})")
            
        #     raise RuntimeError(
        #         f"CUDA is not available. This usually indicates a container/environment configuration issue.\n\n"
        #         f"Diagnostic information:\n" + "\n".join(f"  - {info}" for info in diagnostic_info) + "\n\n"
        #         f"Environment variables:\n"
        #         f"  CUDA_VISIBLE_DEVICES: {cuda_visible}\n"
        #         f"  LD_LIBRARY_PATH: {ld_library_path[:200]}...\n\n"
        #         f"Possible solutions:\n"
        #         f"1. If running in Docker, ensure GPU access is enabled:\n"
        #         f"   docker run --gpus all ...\n"
        #         f"   or use nvidia-docker2\n\n"
        #         f"2. If running in a container, check device mounting:\n"
        #         f"   ls -la /dev/nvidia*\n\n"
        #         f"3. Verify NVIDIA driver is accessible:\n"
        #         f"   python3 /app/nano-vllm/test_cuda_direct.py\n\n"
        #         f"4. Run full diagnostics:\n"
        #         f"   python3 /app/nano-vllm/diagnose_cuda.py\n\n"
        #         f"5. Check if this is a container environment issue - GPU devices may not be properly passed to the container."
        #     )
        
        # # 检查是否有足够的 GPU
        # if torch.cuda.device_count() < self.world_size:
        #     raise RuntimeError(
        #         f"Not enough GPUs available. Required: {self.world_size}, "
        #         f"Available: {torch.cuda.device_count()}\n"
        #         f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}"
        #     )
        
        # 初始化分布式环境
        # NCCL 用于多 GPU 之间的通信，需要先确保 CUDA 可用
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank) #Q:这里用来做什么？？？
        torch.cuda.set_device(rank)
        init_parallel_groups(config.tensor_parallel_size, config.expert_parallel_size)

        # 设置默认数据类型和设备
        default_dtype = torch.get_default_dtype() # float32
        torch.set_default_dtype(hf_config.torch_dtype)
        torch.set_default_device("cuda")

        # 加载模型 Q: 以后详细讲
        model_class = {
            "Qwen3ForCausalLM": Qwen3ForCausalLM,
            "Qwen3MoeForCausalLM": Qwen3MoeForCausalLM,
        }[hf_config.architectures[0]]
        if config.expert_parallel_size > 1:
            assert model_class is Qwen3MoeForCausalLM
            assert self.enforce_eager, "expert parallelism currently requires enforce_eager=True"
        if config.expert_cache_size != -1:
            assert model_class is Qwen3MoeForCausalLM
            assert self.enforce_eager, "expert cache currently requires enforce_eager=True"
            hf_config.expert_cache_size = config.expert_cache_size
        self.model = model_class(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()

        # 预热模型，避免第一次推理时出现性能瓶颈
        self.warmup_model()

        # 分配KV缓存
        self.allocate_kv_cache()
        if not self.enforce_eager: # 是否开启cuda graph 优化；在调试代码时关闭方便调试
            self.capture_cudagraph()
        torch.set_default_device("cpu") # 重新设置为cpu，因为后面的部分操作是在cpu上的。Q：哪些操作
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1: # Q: 后面代码的设置方法和spwan调用有什么区别，请详细距离说明
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier() # Q: barrier是什么，在这里是怎么用的？A: 等待所有进程都执行到这一步，然后继续执行后续的代码。
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        if dist.is_initialized():
            dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait() # Q: 这里为什么要被阻塞？ A：因为需要等待主进程的信号，当主进程完成推理后，会设置event，然后子进程会收到信号，然后继续执行。
        n = int.from_bytes(self.shm.buf[0:4], "little") #Q：little是什么意思？ 这里的用处是什么？
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set() # Q: event.set() 会执行什么操作, 它的基本使用方法是什么？

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // get_tp_size()
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]): #Q：prepare_block_tables的基本逻辑是什么，什么时候会使用它呢
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs: 
            seqlen = len(seq)
            input_ids.extend(seq[seq.num_cached_tokens:])
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size
                if i != seq.num_blocks - 1:
                    end = start + self.block_size
                else:
                    end = start + seq.last_block_num_tokens 
                slot_mapping.extend(list(range(start, end))) #Q：slot_mapping是什么，这里的用处是什么？ A:加入每个新 token 对应的物理 KV Cache slot。
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # 比较 batch 的：完整 KV token 总数 vs 本轮 query token 总数
            block_tables = self.prepare_block_tables(seqs) # 无前缀缓存时，Prefill 的 K/V 都是当前连续 tensor，可以直接使用 k、v，不需要 block_tables 读取历史缓存。
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True) #Q：pin_memory=True是什么意思？ 这里的用处是什么？ A：Pinned memory 可减少中间复制，并支持真正异步 CPU 到 GPU 传输。CPU 到 GPU 真正异步通常要求源 tensor 位于 pinned memory，因此pin_memory=True和cuda(non_blocking=True)是配套使用。
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True) #Q: non_blocking=True是什么意思？ 这里的用处是什么？
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1) #最新 token 的绝对位置。
            context_lens.append(len(seq)) #记录当前完整上下文长度，FlashAttention Decode 调用 flash_attn_with_kvcache 需要
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0) #Graph记录GPU的一串操作，然后通过replay运行整个图。被捕获 kernel 使用的tensor 地址，tensor shape, 操作拓扑必须稳定，所以不能把本轮新建 tensor 直接交给 Graph。需要把数据复制到捕获时建立的静态 buffer
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)] #选择第一个容量不小于实际 batch 的 CUDA Graph。
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1) #先把整个最大 buffer 填为 -1，后续Triton KV 写入 kernel 中，padding lane 不写 KV Cache。
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_() #所有 lane 的上下文长度清零，防止残留上轮较大 batch 的数据。
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay() #replay() 通常是异步提交，不代表 CPU 在这一行等待所有 GPU 工作完成。后续 GPU 操作位于同一 stream，会自动等待 Graph 中前序工作完成。
            return self.model.compute_logits(graph_vars["outputs"][:bs]) #outputs[:bs] = self.model(input_ids[:bs], positions[:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs) #Q: TO be continued,和flash attention的输入参数有关，目的是为了将模块解耦并放到全局变量中
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill) # 输出是概率分布
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None # 根据概率分布采样得到token id
        reset_context() # 重置上下文，因为每个sequence的推理完成后，需要重置上下文，以便下一个sequence的推理使用
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self): 
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size # 向上取整
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs): # 从大到小，因为大batch size的计算图可以复用小batch size的计算图，Q：复用是什么意思？为啥从大到小可以提升效率， 细节请详细说明
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
