from dataclasses import dataclass
from typing import Callable, Union, Optional
import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb
from transformers.masking_utils import create_causal_mask
from transformers.cache_utils import DynamicCache, Cache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.utils.generic import check_model_inputs
from transformers import AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3PreTrainedModel, Qwen3RMSNorm
import time
from transformers.utils import auto_docstring
# import sys
# sys.path.insert(0, '/app/nano-vllm')
# from nanovllm import LLM, SamplingParams
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, 
        input_embeds: torch.Tensor | None = None, 
        input_ids: torch.Tensor | None = None, 
        labels: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        cache_position: torch.Tensor = None, 
        past_key_values: Optional[Cache] = None,
        position_ids: torch.Tensor = None, 
        use_cache: bool | None = None,
        logits_to_keep: Union[int, torch.Tensor] = 0) -> CausalLMOutputWithPast:
        
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = ForCausalLMLoss(logits=logits, labels=labels, vocab_size=self.config.vocab_size)

        
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

@auto_docstring
class Qwen3Model(Qwen3PreTrainedModel):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config, layer_idx = i) for i in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

        self.post_init()

    @check_model_inputs
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    cache_position: torch.Tensor | None = None, 
    inputs_embeds: torch.Tensor | None = None,
    past_key_values: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None, use_cache: bool = False):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0  # pyright: ignore[reportUnreachable]
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for layer in self.layers[:self.config.num_hidden_layers]:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping["full_attention"],
                past_key_values=past_key_values,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, position_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None = None, past_key_values: Optional[Cache] = None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, past_key_values, attention_mask)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size)
        self.norm = Qwen3RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.scale = self.head_dim ** -0.5
        
        # self.causal = True
        self.dropout = 0.0
    

    def repeat_kv(self, hidden_states: torch.Tensor, n_rep: int):
        bs_kv, n_kv_heads, seq_len, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(bs_kv, n_kv_heads, n_rep, seq_len, head_dim)
        return hidden_states.reshape(bs_kv, n_kv_heads * n_rep, seq_len, head_dim)
    
    def eager_attention_forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attention_mask: torch.Tensor, scaling: float):
        k = self.repeat_kv(k, self.num_key_value_groups)
        value_states = self.repeat_kv(v, self.num_key_value_groups)
        # attn_weights = torch.einsum('bhqd, bhkd -> bhqk',  q.contiguous(), k.transpose(2, 3).contiguous()) * scaling
        # from IPython import embed; embed()
        attn_weights = torch.matmul(q, k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : k.shape[-2]]
            attn_weights = attn_weights + causal_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        # attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)

        # debug_save_context(None, None, value_states, attn_weights, None, "matmul_2")

        # attn_output = torch.matmul(attn_weights.contiguous(), value_states.contiguous())
        attn_flattened = attn_weights.view(-1, attn_weights.shape[-2], attn_weights.shape[-1]).contiguous()
        value_flattened = value_states.view(-1, value_states.shape[-2], value_states.shape[-1]).contiguous()
        output = torch.matmul(attn_flattened, value_flattened).reshape(attn_weights.shape[0], -1, attn_weights.shape[-2], value_states.shape[-1])


        attn_output = output.transpose(1, 2).contiguous()
        return attn_output, attn_weights


    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Optional[Cache] = None,
        attention_mask: torch.Tensor | None = None):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q = self.q_proj(hidden_states).view(hidden_shape)
        q = self.norm(q).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape)
        k = self.norm(k).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        # print(q.stride())
        # print(k.stride())
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            # but for now we don't have a static cache, so we just pass an empty dictionary
            cache_kwargs = {}
            k,v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)
        attn_output, _ = self.eager_attention_forward(q, k, v, attention_mask, self.scale)
        output = self.o_proj(attn_output.reshape(*input_shape, -1)) 
        return output

class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor):
        gate_up = self.gate_up_proj(hidden_states)
        up = self.up_proj(hidden_states)
        down = self.down_proj(self.act_fn(gate_up) * up)
        return down

def debug_save_context(q, k, v, attn_weights, scaling, tag="step_crash"):
    torch.cuda.synchronize() # 确保之前的异步算子已完成
    save_path = f"debug_data_{tag}.pt"
    
    # 打印诊断信息
    print(f"\n{'='*20} DEBUG INFO {'='*20}")
    for name, t in [("Q", q), ("K", k), ("V", v), ("Attn", attn_weights)]:
        if t is not None:
            print(f"{name}: shape={list(t.shape)}, dtype={t.dtype}, device={t.device}, stride={t.stride()}, is_contiguous={t.is_contiguous()}")
            if torch.isnan(t).any(): print(f"⚠️  WARNING: {name} contains NaN")
            if torch.isinf(t).any(): print(f"⚠️  WARNING: {name} contains Inf")
    
    # 封装保存
    payload = {
        "q": q.detach().cpu() if q is not None else None,
        "k": k.detach().cpu() if k is not None else None,
        "v": v.detach().cpu() if v is not None else None,
        "attn_weights": attn_weights.detach().cpu() if attn_weights is not None else None,
        "scaling": scaling
    }
    torch.save(payload, save_path)
    print(f"✅ Data saved to {save_path}")
    print(f"{'='*50}\n")

# --- 在报错行前调用 ---
# 第一次报错处调用
# debug_save_context(q, key_states, None, None, scaling, "matmul_1")

# 第二次报错处调用（即你刚提到的这一行）
# debug_save_context(None, None, value_states, attn_weights, None, "matmul_2")

# 原始报错行
# attn_output = torch.matmul(attn_weights.contiguous(), value_states.contiguous())

def main():
    # ========== 配置 ==========
    model_path = "/data/Qwen3-8B"  
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    
    # 测试参数
    batch_size = 1
    input_length = 128
    output_length = 64
    warmup_steps = 2
    test_steps = 10
    # ========== 加载 tokenizer ==========
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # ========== 加载模型配置和权重 ==========
    print("Loading model...")
    config = Qwen3Config.from_pretrained(model_path)
    model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype)
    model.eval()

     # ========== 准备输入 ==========
    # 生成随机 input_ids 作为测试
    input_ids = torch.randint(0, config.vocab_size, (batch_size, input_length), device=device)

    # ========== 预热 ==========
    print("Warming up...")
    with torch.no_grad():
    
        for _ in range(warmup_steps):
            _ = greedy_generate(model, input_ids, output_length)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # ========== 正式测试 ==========
    print(f"Benchmarking ({test_steps} steps)...")
    total_tokens = 0
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for _ in range(test_steps):
            output_ids = greedy_generate(model, input_ids, output_length)
            total_tokens += output_ids.shape[1]  # 生成的 token 数
    
    if device == "cuda":
        torch.cuda.synchronize()
    
    end_time = time.perf_counter()
    elapsed = end_time - start_time

    # ========== 输出结果 ==========
    throughput = total_tokens / elapsed
    latency_per_token = elapsed / total_tokens * 1000  # ms
    
    print("=" * 50)
    print(f"Batch size:          {batch_size}")
    print(f"Input length:        {input_length}")
    print(f"Output length:       {output_length}")
    print(f"Total time:          {elapsed:.2f} s")
    print(f"Total tokens:        {total_tokens}")
    print(f"Throughput:          {throughput:.2f} tokens/s")
    print(f"Latency per token:   {latency_per_token:.2f} ms")
    print("=" * 50)

def greedy_generate(model, input_ids, output_length):
    device = input_ids.device
    batch_size, seq_len = input_ids.shape
    
    # prefill
    prefill_outputs = model(input_ids=input_ids)

    # 获取下一个 token
    next_token_logits = prefill_outputs.logits[:, -1, :]
    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
    generated_ids = torch.cat([input_ids, next_token], dim=-1)
    past_key_values = prefill_outputs.past_key_values

   # 自回归解码
    for i in range(output_length):
        with torch.no_grad():
            # 只输入最新的 token
            inputs_embeds = model.model.embed_tokens(next_token)
            cache_position = torch.tensor([seq_len + i + 1], device=device)
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
            
            outputs = model(
                input_embeds=inputs_embeds,
                cache_position=cache_position,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values
    
    return generated_ids
if __name__ == "__main__":
    main()
    # from transformers import AutoTokenizer, Qwen3ForCausalLM
    # tokenizer = AutoTokenizer.from_pretrained("/data/Qwen3-8B")
    # model = Qwen3ForCausalLM.from_pretrained("/data/Qwen3-8B", dtype=torch.bfloat16).cuda()
    # model.config._attn_implementation = "eager"
    # model.eval()
    # input_ids = tokenizer.encode("Hello, how are you?", return_tensors="pt").cuda()
    # outputs = model(input_ids)
    # print(outputs.logits.shape)

