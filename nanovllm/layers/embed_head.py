import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from nanovllm.utils.context import get_context
from nanovllm.utils.parallel_state import get_tp_group, get_tp_rank, get_tp_size, get_tp_src_rank


class VocabParallelEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx) #Q:为什么还要减掉vocab_start_idx？
        y = F.embedding(x, self.weight) #Q: 这个embedding的详细计算步骤是什么？它和普通的linear层是不同的，因为x的shape是(batch_size, seq_len, vocab_size)，而weight的shape是(vocab_size/tp_size, embedding_dim)，直接做乘法是无法对应的
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y #Q: 讲一下shape吧，我对这里的shape还不清楚
            dist.all_reduce(y, group=get_tp_group()) # 依照我的理解，这是权重并行且为行并行，所以各个gpu计算完成后需要all_reduce，会将各个gpu上的所有相同shape的tensor进行相加，得到最终的tensor。
        return y


class ParallelLMHead(VocabParallelEmbedding):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous() # Q: 这里为什么prefill只需要最后一个token的embedding？
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, get_tp_src_rank(), group=get_tp_group()) # Q: 需要一个gather的使用方法。依照我的理解，这是权重并行且为列并行，所以各个gpu计算完成后需要gather。gather的第一个参数是待gather的tensor，第二个参数是存放gather结果的tensor（由rank0准备），第三个参数是目标rank。
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
