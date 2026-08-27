import argparse
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanovllm.layers.moe import MoE
from nanovllm.utils.parallel_state import init_parallel_groups


def reference(x, gate_weight, gate_up, down, top_k):
    weights = F.softmax(F.linear(x, gate_weight), dim=-1, dtype=torch.float)
    weights, expert_ids = torch.topk(weights, top_k, dim=-1)
    weights /= weights.sum(dim=-1, keepdim=True)
    weights = weights.to(x.dtype)
    output = torch.zeros_like(x)
    for token_id in range(x.size(0)):
        for topk_id in range(top_k):
            expert_id = expert_ids[token_id, topk_id]
            gate, up = F.linear(x[token_id], gate_up[expert_id]).chunk(2)
            y = F.linear(F.silu(gate) * up, down[expert_id])
            output[token_id] += y * weights[token_id, topk_id]
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    backend = "gloo" if args.cpu else "nccl"
    dist.init_process_group(backend)
    rank = dist.get_rank()
    assert dist.get_world_size() == args.tp * args.ep
    if args.cpu:
        device = torch.device("cpu")
        dtype = torch.float32
    else:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dtype = torch.float16
    init_parallel_groups(args.tp, args.ep)

    torch.manual_seed(0)
    hidden_size = 16
    intermediate_size = 32
    num_experts = 4
    top_k = 2
    x = torch.randn(7, hidden_size, device=device, dtype=dtype)
    gate_weight = torch.randn(num_experts, hidden_size, device=device, dtype=dtype) * 0.1
    gate_up = torch.randn(
        num_experts, 2 * intermediate_size, hidden_size,
        device=device, dtype=dtype,
    ) * 0.1
    down = torch.randn(
        num_experts, hidden_size, intermediate_size,
        device=device, dtype=dtype,
    ) * 0.1
    moe = MoE(
        hidden_size, intermediate_size, "silu", num_experts, top_k, True
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        moe.gate.weight.copy_(gate_weight)
        moe.experts.gate_up_weight_loader(moe.experts.gate_up_proj, gate_up)
        moe.experts.down_weight_loader(moe.experts.down_proj, down)
        output = moe(x)
        expected = reference(x, gate_weight, gate_up, down, top_k)
    tolerance = 1e-5 if args.cpu else 3e-2
    torch.testing.assert_close(output, expected, atol=tolerance, rtol=tolerance)
    if rank == 0:
        print(f"MoE distributed test passed: TP={args.tp}, EP={args.ep}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
