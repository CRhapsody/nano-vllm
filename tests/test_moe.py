import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from transformers import Qwen3MoeConfig

from nanovllm.layers.moe import MoE, TopKRouter
from nanovllm.models.qwen3_moe import Qwen3MoeForCausalLM
from nanovllm.utils.loader import load_model


class FakeSafetensors:

    def __init__(self, weights):
        self.weights = weights

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def keys(self):
        return self.weights.keys()

    def get_tensor(self, name):
        return self.weights[name]


class TestMoE(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.owns_process_group = not dist.is_initialized()
        if cls.owns_process_group:
            cls.tempdir = tempfile.TemporaryDirectory()
            cls.rendezvous = f"{cls.tempdir.name}/store"
            dist.init_process_group("gloo", init_method=f"file://{cls.rendezvous}", rank=0, world_size=1)

    @classmethod
    def tearDownClass(cls):
        if cls.owns_process_group:
            dist.destroy_process_group()
            cls.tempdir.cleanup()

    def test_router(self):
        router = TopKRouter(2, 3, 2, True)
        with torch.no_grad():
            router.weight.copy_(torch.tensor([
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, -1.0],
            ]))
        x = torch.tensor([[2.0, 1.0], [0.0, 3.0]])
        weights, expert_ids = router(x)
        probs = torch.softmax(torch.nn.functional.linear(x, router.weight), dim=-1)
        expected_weights, expected_ids = torch.topk(probs, 2, dim=-1)
        expected_weights /= expected_weights.sum(dim=-1, keepdim=True)
        self.assertTrue(torch.equal(expert_ids, expected_ids))
        self.assertTrue(torch.allclose(weights, expected_weights))

    def test_moe(self):
        torch.manual_seed(0)
        moe = MoE(4, 8, "silu", 3, 2, True)
        with torch.no_grad():
            for param in moe.parameters():
                param.normal_(std=0.1)
        x = torch.randn(5, 4)
        output = moe(x)
        weights, expert_ids = moe.gate(x)
        expected = torch.zeros_like(x)
        for token_id in range(x.size(0)):
            for topk_id in range(expert_ids.size(1)):
                expert_id = expert_ids[token_id, topk_id].item()
                gate_up = torch.nn.functional.linear(
                    x[token_id], moe.experts.gate_up_proj[expert_id]
                )
                gate, up = gate_up.chunk(2, dim=-1)
                y = torch.nn.functional.linear(
                    torch.nn.functional.silu(gate) * up,
                    moe.experts.down_proj[expert_id],
                )
                expected[token_id] += y * weights[token_id, topk_id]
        self.assertTrue(torch.allclose(output, expected, atol=1e-5, rtol=1e-5))

    def test_expert_cache(self):
        torch.manual_seed(0)
        moe = MoE(4, 8, "silu", 3, 1, True, expert_cache_size=1)
        with torch.no_grad():
            moe.experts.gate_up_proj.normal_(std=0.1)
            moe.experts.down_proj.normal_(std=0.1)
            moe.gate.weight[0].fill_(1)
            moe.gate.weight[1:].fill_(-1)
        x = torch.ones(2, 4)
        output = moe(x)
        gate_up = torch.nn.functional.linear(x, moe.experts.gate_up_proj[0])
        gate, up = gate_up.chunk(2, dim=-1)
        expected = torch.nn.functional.linear(
            torch.nn.functional.silu(gate) * up,
            moe.experts.down_proj[0],
        )
        self.assertTrue(torch.allclose(output, expected, atol=1e-5, rtol=1e-5))
        moe(x)
        self.assertEqual(moe.experts.cache_misses, 1)
        self.assertEqual(moe.experts.cache_hits, 1)

    def test_model_weight_names(self):
        config = Qwen3MoeConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            moe_intermediate_size=4,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=16,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            attention_bias=False,
            use_sliding_window=False,
        )
        model = Qwen3MoeForCausalLM(config)
        names = dict(model.named_parameters())
        self.assertIn("model.layers.0.mlp.gate.weight", names)
        self.assertIn("model.layers.0.mlp.experts.gate_up_proj", names)
        self.assertIn("model.layers.0.mlp.experts.down_proj", names)

    def test_expert_weight_loader(self):
        config = Qwen3MoeConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            moe_intermediate_size=4,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=16,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            attention_bias=False,
            use_sliding_window=False,
        )
        model = Qwen3MoeForCausalLM(config)
        gate = torch.full((4, 8), 1.0)
        up = torch.full((4, 8), 2.0)
        down = torch.full((8, 4), 3.0)
        weights = {
            "model.layers.0.mlp.experts.2.gate_proj.weight": gate,
            "model.layers.0.mlp.experts.2.up_proj.weight": up,
            "model.layers.0.mlp.experts.2.down_proj.weight": down,
        }
        with patch("nanovllm.utils.loader.glob", return_value=["model.safetensors"]), \
             patch("nanovllm.utils.loader.safe_open", return_value=FakeSafetensors(weights)):
            load_model(model, ".")
        experts = model.model.layers[0].mlp.experts
        self.assertTrue(torch.equal(experts.gate_up_proj[2, :4], gate))
        self.assertTrue(torch.equal(experts.gate_up_proj[2, 4:], up))
        self.assertTrue(torch.equal(experts.down_proj[2], down))

    def test_fused_expert_weight_loader(self):
        config = Qwen3MoeConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            moe_intermediate_size=4,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=16,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            attention_bias=False,
            use_sliding_window=False,
        )
        model = Qwen3MoeForCausalLM(config)
        gate_up = torch.randn(4, 8, 8)
        down = torch.randn(4, 8, 4)
        weights = {
            "model.layers.0.mlp.experts.gate_up_proj.weight": gate_up,
            "model.layers.0.mlp.experts.down_proj": down,
        }
        with patch("nanovllm.utils.loader.glob", return_value=["model.safetensors"]), \
             patch("nanovllm.utils.loader.safe_open", return_value=FakeSafetensors(weights)):
            load_model(model, ".")
        experts = model.model.layers[0].mlp.experts
        self.assertTrue(torch.equal(experts.gate_up_proj, gate_up))
        self.assertTrue(torch.equal(experts.down_proj, down))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_triton(self):
        torch.manual_seed(0)
        moe = MoE(16, 32, "silu", 4, 2, True).cuda().half()
        with torch.no_grad():
            for param in moe.parameters():
                param.normal_(std=0.1)
        x = torch.randn(8, 16, device="cuda", dtype=torch.float16)
        weights, expert_ids = moe.gate(x)
        expected = moe.experts.forward_torch(x, weights, expert_ids)
        output = moe.experts.forward_triton(x, weights, expert_ids)
        self.assertTrue(torch.allclose(output, expected, atol=2e-2, rtol=2e-2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cudagraph(self):
        torch.manual_seed(0)
        moe = MoE(16, 32, "silu", 4, 2, True).cuda().half()
        with torch.no_grad():
            for param in moe.parameters():
                param.normal_(std=0.1)
        x = torch.randn(8, 16, device="cuda", dtype=torch.float16)
        expected = moe(x)
        torch.cuda.synchronize()
        output = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output.copy_(moe(x))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(output, expected, atol=2e-2, rtol=2e-2))


if __name__ == "__main__":
    unittest.main()
