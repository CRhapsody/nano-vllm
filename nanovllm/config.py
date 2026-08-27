import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384 # 最大可以被同时执行的token数，一个batch中
    max_num_seqs: int = 512 # 最大可以被同时执行的序列数
    max_model_len: int = 4096 #模型可以处理的最长seq_len
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1 # 用来tp的gpu数
    expert_parallel_size: int = 1
    expert_cache_size: int = -1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1 # 总kvcache块数，一个block中最多包含kvcache_block_size个token, -1表示自动计算

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert 1 <= self.expert_parallel_size <= 8
        assert self.tensor_parallel_size * self.expert_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model) # 读取model文件夹中的config.json文件
        if hasattr(self.hf_config, "num_experts"):
            assert self.hf_config.num_experts % self.expert_parallel_size == 0
            assert self.hf_config.moe_intermediate_size % self.tensor_parallel_size == 0
            num_local_experts = self.hf_config.num_experts // self.expert_parallel_size
            assert self.expert_cache_size == -1 or 1 <= self.expert_cache_size <= num_local_experts
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len

    @property
    def world_size(self):
        return self.tensor_parallel_size * self.expert_parallel_size
