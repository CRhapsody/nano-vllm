import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {}) # 获取模型中的packed_modules_mapping，用于将想要做额外加载处理的模型参数进行处理，比如qkv放在一起
    stacked_experts = getattr(model, "stacked_experts", False)
    for file in glob(os.path.join(path, "*.safetensors")): # 当前主流大模型权重都是.safetensors文件
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys(): # 遍历模型权重文件中的所有权重
                expert_id = None
                param_name = weight_name
                if stacked_experts and ".experts." in weight_name:
                    parts = weight_name.split(".")
                    expert_pos = parts.index("experts") + 1
                    if parts[expert_pos].isdigit():
                        expert_id = int(parts.pop(expert_pos))
                        if not model.is_expert_local(expert_id):
                            continue
                        param_name = ".".join(parts)
                for k in packed_modules_mapping:
                    if f".{k}." in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = param_name.replace(k, v) # 将q/k/v_proj的key统一替换为qkv_proj, 或将gate_proj/up_proj的key统一替换为gate_up_proj
                        if expert_id is not None:
                            param_name = param_name.removesuffix(".weight")
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader") # 一定要提供自定义权重加载器weight_loader
                        if expert_id is None:
                            weight_loader(param, f.get_tensor(weight_name), shard_id)
                        else:
                            weight_loader(param, f.get_tensor(weight_name), expert_id, shard_id)
                        break
                else: #如果没有一个被map，说明这个权重不需要做额外加载处理，直接加载
                    if stacked_experts and ".experts." in weight_name:
                        param_name = param_name.removesuffix(".weight")
                    param = model.get_parameter(param_name) #返回weight的引用。Q: 这个一定要在model中手动写一个weight变量才能使用吗
                    weight_loader = getattr(param, "weight_loader", default_weight_loader) # Q: weight参数为什么有weight_loader属性？ 是nn.Parameter的属性还是nn.Module的属性？
                    if expert_id is None:
                        weight_loader(param, f.get_tensor(weight_name))
                    else:
                        weight_loader(param, f.get_tensor(weight_name), expert_id)
