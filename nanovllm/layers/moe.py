import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
import triton
import triton.language as tl

from nanovllm.layers.linear import divide
from nanovllm.utils.context import get_context
from nanovllm.utils.parallel_state import (
    get_tp_group, get_tp_rank, get_tp_size,
    get_ep_group, get_ep_rank, get_ep_size, get_ep_src_rank,
)


@triton.jit
def moe_gate_up_kernel(
    x_ptr,
    weight_ptr,
    expert_ids_ptr,
    output_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    assignment_id = tl.program_id(0)
    block_id = tl.program_id(1)
    token_id = assignment_id // K
    expert_id = tl.load(expert_ids_ptr + assignment_id)
    n = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
    up = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, H, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + token_id * H + k, mask=k < H, other=0.0)
        gate_offsets = (expert_id * 2 * I + n[:, None]) * H + k[None, :]
        up_offsets = (expert_id * 2 * I + I + n[:, None]) * H + k[None, :]
        mask = (n[:, None] < I) & (k[None, :] < H)
        gate_weight = tl.load(weight_ptr + gate_offsets, mask=mask, other=0.0)
        up_weight = tl.load(weight_ptr + up_offsets, mask=mask, other=0.0)
        gate += tl.sum(gate_weight * x[None, :], axis=1)
        up += tl.sum(up_weight * x[None, :], axis=1)
    output = gate * tl.sigmoid(gate) * up
    tl.store(output_ptr + assignment_id * I + n, output, mask=n < I)


@triton.jit
def moe_down_kernel(
    x_ptr,
    weight_ptr,
    expert_ids_ptr,
    routing_weights_ptr,
    output_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    assignment_id = tl.program_id(0)
    block_id = tl.program_id(1)
    expert_id = tl.load(expert_ids_ptr + assignment_id)
    routing_weight = tl.load(routing_weights_ptr + assignment_id)
    n = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    output = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, I, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + assignment_id * I + k, mask=k < I, other=0.0)
        offsets = (expert_id * H + n[:, None]) * I + k[None, :]
        mask = (n[:, None] < H) & (k[None, :] < I)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
        output += tl.sum(weight * x[None, :], axis=1)
    output *= routing_weight
    tl.store(output_ptr + assignment_id * H + n, output, mask=n < H)


class TopKRouter(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
    ):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))

    def forward(self, x: torch.Tensor):
        logits = F.linear(x, self.weight)
        weights = F.softmax(logits, dim=-1, dtype=torch.float)
        weights, expert_ids = torch.topk(weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights.div_(weights.sum(dim=-1, keepdim=True))
        return weights.to(x.dtype), expert_ids


class Experts(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        expert_cache_size: int = -1,
    ):
        super().__init__()
        self.tp_rank = get_tp_rank()
        self.tp_size = get_tp_size()
        self.ep_rank = get_ep_rank()
        self.ep_size = get_ep_size()
        self.hidden_size = hidden_size
        self.intermediate_size = divide(intermediate_size, self.tp_size)
        self.num_experts = divide(num_experts, self.ep_size)
        self.expert_start = self.ep_rank * self.num_experts
        self.expert_cache_size = expert_cache_size
        weight_device = "cpu" if expert_cache_size != -1 else None
        self.gate_up_proj = nn.Parameter(torch.empty(
            self.num_experts, 2 * self.intermediate_size, hidden_size,
            device=weight_device,
        ))
        self.down_proj = nn.Parameter(torch.empty(
            self.num_experts, hidden_size, self.intermediate_size,
            device=weight_device,
        ))
        self.gate_up_proj.weight_loader = self.gate_up_weight_loader
        self.down_proj.weight_loader = self.down_weight_loader
        if expert_cache_size != -1:
            self.register_buffer("gate_up_cache", torch.empty(
                expert_cache_size, 2 * self.intermediate_size, hidden_size
            ), persistent=False)
            self.register_buffer("down_cache", torch.empty(
                expert_cache_size, hidden_size, self.intermediate_size
            ), persistent=False)
            self.cache_slots = {}
            self.cache_ids = [-1] * expert_cache_size
            self.cache_clock = 0
            self.cache_age = [0] * expert_cache_size
            self.cache_hits = 0
            self.cache_misses = 0

    def gate_up_weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int | None = None,
        shard_id: int | None = None,
    ):
        if expert_id is None:
            loaded_weight = loaded_weight.narrow(
                0, self.expert_start, self.num_experts
            )
            gate, up = loaded_weight.chunk(2, 1)
            gate = gate.chunk(self.tp_size, 1)[self.tp_rank]
            up = up.chunk(self.tp_size, 1)[self.tp_rank]
            param.data.copy_(torch.cat((gate, up), dim=1))
            return
        if expert_id // self.num_experts != self.ep_rank:
            return
        expert_id -= self.expert_start
        param_data = param.data[expert_id]
        shard_offset = shard_id * self.intermediate_size
        param_data = param_data.narrow(0, shard_offset, self.intermediate_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, 0)[self.tp_rank]
        param_data.copy_(loaded_weight)

    def down_weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int | None = None,
    ):
        if expert_id is None:
            loaded_weight = loaded_weight.narrow(
                0, self.expert_start, self.num_experts
            )
            loaded_weight = loaded_weight.chunk(self.tp_size, 2)[self.tp_rank]
            param.data.copy_(loaded_weight)
            return
        if expert_id // self.num_experts != self.ep_rank:
            return
        expert_id -= self.expert_start
        loaded_weight = loaded_weight.chunk(self.tp_size, 1)[self.tp_rank]
        param.data[expert_id].copy_(loaded_weight)

    def load_expert(self, expert_id: int):
        self.cache_clock += 1
        if expert_id in self.cache_slots:
            slot = self.cache_slots[expert_id]
            self.cache_hits += 1
        else:
            if -1 in self.cache_ids:
                slot = self.cache_ids.index(-1)
            else:
                slot = self.cache_age.index(min(self.cache_age))
            old_expert_id = self.cache_ids[slot]
            if old_expert_id != -1:
                del self.cache_slots[old_expert_id]
            self.gate_up_cache[slot].copy_(self.gate_up_proj[expert_id], non_blocking=True)
            self.down_cache[slot].copy_(self.down_proj[expert_id], non_blocking=True)
            self.cache_ids[slot] = expert_id
            self.cache_slots[expert_id] = slot
            self.cache_misses += 1
        self.cache_age[slot] = self.cache_clock
        return slot

    def forward_cached(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
    ):
        output = torch.zeros_like(x)
        for expert_id in expert_ids.unique().tolist():
            token_ids, topk_ids = torch.where(expert_ids == expert_id)
            slot = self.load_expert(expert_id)
            gate_up = F.linear(x[token_ids], self.gate_up_cache[slot])
            gate, up = gate_up.chunk(2, dim=-1)
            y = F.linear(F.silu(gate) * up, self.down_cache[slot])
            output.index_add_(0, token_ids, y * weights[token_ids, topk_ids, None])
        if self.tp_size > 1:
            dist.all_reduce(output, group=get_tp_group())
        return output

    def forward_torch(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
    ):
        num_tokens, top_k = expert_ids.shape
        assignment_experts = expert_ids.flatten()
        assignment_tokens = torch.arange(num_tokens, device=x.device).repeat_interleave(top_k)
        assignment_weights = weights.flatten()
        order = assignment_experts.argsort()
        assignment_experts = assignment_experts[order]
        assignment_tokens = assignment_tokens[order]
        assignment_weights = assignment_weights[order]
        counts = torch.bincount(assignment_experts, minlength=self.num_experts)
        capacity = counts.max().item()
        if capacity * self.num_experts > order.numel() * 2:
            return self.forward_loop(x, weights, expert_ids)
        offsets = counts.cumsum(0) - counts
        positions = torch.arange(order.numel(), device=x.device) - torch.repeat_interleave(offsets, counts)
        expert_inputs = x.new_zeros(self.num_experts, capacity, self.hidden_size)
        expert_inputs[assignment_experts, positions] = x[assignment_tokens]
        gate_up = torch.bmm(expert_inputs, self.gate_up_proj.transpose(1, 2))
        gate, up = gate_up.chunk(2, dim=-1)
        expert_outputs = torch.bmm(F.silu(gate) * up, self.down_proj.transpose(1, 2))
        y = expert_outputs[assignment_experts, positions]
        y.mul_(assignment_weights[:, None])
        output = torch.zeros_like(x)
        output.index_add_(0, assignment_tokens, y)
        if self.tp_size > 1:
            dist.all_reduce(output, group=get_tp_group())
        return output

    def forward_loop(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
    ):
        output = torch.zeros_like(x)
        for expert_id in expert_ids.unique().tolist():
            token_ids, topk_ids = torch.where(expert_ids == expert_id)
            gate_up = F.linear(x[token_ids], self.gate_up_proj[expert_id])
            gate, up = gate_up.chunk(2, dim=-1)
            y = F.linear(F.silu(gate) * up, self.down_proj[expert_id])
            output.index_add_(0, token_ids, y * weights[token_ids, topk_ids, None])
        if self.tp_size > 1:
            dist.all_reduce(output, group=get_tp_group())
        return output

    def forward_triton(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
    ):
        num_tokens, top_k = expert_ids.shape
        num_assignments = num_tokens * top_k
        hidden_states = torch.empty(
            num_assignments, self.intermediate_size, dtype=x.dtype, device=x.device
        )
        grid = (num_assignments, triton.cdiv(self.intermediate_size, 64))
        moe_gate_up_kernel[grid](
            x, self.gate_up_proj, expert_ids, hidden_states,
            self.hidden_size, self.intermediate_size, top_k,
            BLOCK_N=64, BLOCK_K=32,
        )
        assignment_outputs = torch.empty(
            num_assignments, self.hidden_size, dtype=x.dtype, device=x.device
        )
        grid = (num_assignments, triton.cdiv(self.hidden_size, 64))
        moe_down_kernel[grid](
            hidden_states, self.down_proj, expert_ids, weights, assignment_outputs,
            self.hidden_size, self.intermediate_size,
            BLOCK_N=64, BLOCK_K=32,
        )
        output = assignment_outputs.view(num_tokens, top_k, self.hidden_size).sum(dim=1)
        if self.tp_size > 1:
            dist.all_reduce(output, group=get_tp_group())
        return output

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
    ):
        if x.size(0) == 0:
            return torch.zeros_like(x)
        if self.expert_cache_size != -1:
            return self.forward_cached(x, weights, expert_ids)
        if x.is_cuda and not get_context().is_prefill:
            return self.forward_triton(x, weights, expert_ids)
        return self.forward_torch(x, weights, expert_ids)


class MoE(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        expert_cache_size: int = -1,
    ):
        super().__init__()
        assert hidden_act == "silu"
        self.hidden_size = hidden_size
        self.top_k = top_k
        self.num_experts = num_experts
        self.ep_rank = get_ep_rank()
        self.ep_size = get_ep_size()
        assert num_experts % self.ep_size == 0
        self.num_local_experts = num_experts // self.ep_size
        self.gate = TopKRouter(hidden_size, num_experts, top_k, norm_topk_prob)
        self.experts = Experts(
            hidden_size, intermediate_size, num_experts, expert_cache_size
        )

    def forward_ep(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
    ):
        device = x.device
        if x.size(0) == 0:
            return torch.zeros_like(x)
        chunks = []
        chunk_size = (x.size(0) + 1) // 2
        for start in range(0, x.size(0), chunk_size):
            end = min(start + chunk_size, x.size(0))
            if self.ep_rank == 0:
                token_ids = torch.arange(start, end, device=device)
                token_ids = token_ids.repeat_interleave(self.top_k)
                chunk_experts = expert_ids[start:end].flatten()
                chunk_weights = weights[start:end].flatten()
                owners = chunk_experts // self.num_local_experts
                order = owners.argsort()
                owners = owners[order]
                token_ids = token_ids[order]
                chunk_experts = chunk_experts[order] - owners * self.num_local_experts
                chunk_weights = chunk_weights[order]
                send_counts = torch.bincount(owners, minlength=self.ep_size)
                send_x = x[token_ids]
            else:
                token_ids = torch.empty(0, dtype=torch.int64, device=device)
                chunk_experts = torch.empty(0, dtype=torch.int64, device=device)
                chunk_weights = torch.empty(0, dtype=x.dtype, device=device)
                send_counts = torch.zeros(self.ep_size, dtype=torch.int64, device=device)
                send_x = x.new_empty(0, self.hidden_size)
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts, group=get_ep_group())
            send_splits = send_counts.tolist()
            recv_splits = recv_counts.tolist()
            recv_x = x.new_empty(sum(recv_splits), self.hidden_size)
            recv_experts = torch.empty(
                sum(recv_splits), dtype=torch.int64, device=device
            )
            x_work = dist.all_to_all_single(
                recv_x, send_x,
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=get_ep_group(),
                async_op=True,
            )
            expert_work = dist.all_to_all_single(
                recv_experts, chunk_experts,
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=get_ep_group(),
                async_op=True,
            )
            chunks.append([
                token_ids, chunk_weights, send_splits, recv_splits,
                send_x, chunk_experts, recv_x, recv_experts,
                x_work, expert_work,
            ])

        for chunk in chunks:
            token_ids, chunk_weights, send_splits, recv_splits, \
                _send_x, _send_experts, recv_x, recv_experts, \
                x_work, expert_work = chunk
            x_work.wait()
            expert_work.wait()
            local_weights = x.new_ones(recv_experts.numel(), 1)
            local_output = self.experts(
                recv_x, local_weights, recv_experts[:, None]
            )
            returned = x.new_empty(sum(send_splits), self.hidden_size)
            return_work = dist.all_to_all_single(
                returned, local_output,
                output_split_sizes=send_splits,
                input_split_sizes=recv_splits,
                group=get_ep_group(),
                async_op=True,
            )
            chunk[:] = [token_ids, chunk_weights, returned, return_work, local_output]

        output = torch.zeros_like(x)
        for token_ids, chunk_weights, returned, return_work, _ in chunks:
            return_work.wait()
            if self.ep_rank == 0:
                returned.mul_(chunk_weights[:, None])
                output.index_add_(0, token_ids, returned)
        dist.broadcast(output, get_ep_src_rank(), group=get_ep_group())
        return output

    def forward(self, x: torch.Tensor):
        weights, expert_ids = self.gate(x)
        if self.ep_size > 1:
            return self.forward_ep(x, weights, expert_ids)
        return self.experts(x, weights, expert_ids)
