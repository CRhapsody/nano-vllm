import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn") # Q: spawn是什么? 
        for i in range(1, config.tensor_parallel_size): # 启动自进程，rank=1,2,3...
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events) # 主进程的model_runner
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit) # Q: 默认的退出函数是什么？为什么这里需要额外注册？

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join() # Q: join是什么，这里是在做什么？

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str): # 如果是字符串，则编码为token id
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        token_ids = self.model_runner.call("run", seqs, is_prefill) #Q: TO be continued
        self.scheduler.postprocess(seqs, token_ids)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished] # 获取所有完成序列的id和token id
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs) # 计算prefill和decode的token数，如果是prefill，则返回所有序列的token数，如果是decode，则返回所有序列数的负数
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        if use_tqdm: # 是否使用tqdm显示进度条, Q: 使用tqdm的方法
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts) # 对每个sequence使用相同的sampling_params
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp) # 添加请求，将prompt和sampling_params作为sequence添加到 scheduler的waiting队列中，等待被调度执行
        outputs = {}
        prefill_throughput = decode_throughput = 0. # 记录prefill和decode的吞吐量，初始设置为0
        while not self.is_finished(): # 如果scheduler的waiting队列和running队列都为空，则认为推理结束
            t = perf_counter()
            output, num_tokens = self.step() # 执行一个step，从waiting队列中取出一个sequence放入running队列，并调用model_runner.run()进行推理
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t) # 计算decode的吞吐量，因为之前step的步骤，若为decode，则num_tokens为负数，所以需要取负数
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs
