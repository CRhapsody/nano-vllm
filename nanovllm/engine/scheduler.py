from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs # 最大序列数
        self.max_num_batched_tokens = config.max_num_batched_tokens # 最大总token数
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque() # 等待队列，cpu会在每个step取waiting队列中的序列放入running队列
        self.running: deque[Sequence] = deque() # 运行队列

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # prefill
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs: # 一次prefill运行会将max_num_seqs个序列放入running队列，如果waiting队列不为空，并且序列数小于最大序列数，则继续执行：因为是prefill优先，所以会先检查waiting，当waiting为空时，说明prefill在此函数中完成，或者调用这个函数要进行的是decode
            seq = self.waiting[0] # 取waiting队列中的第一个序列
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq): # 如果当前batch的token数加上新序列的token数大于最大总token数，或者不能分配block，则停止分配
                break
            num_seqs += 1 # 增加序列数
            self.block_manager.allocate(seq) # 分配block
            num_batched_tokens += len(seq) - seq.num_cached_tokens # 更新当前batch的token数，将cache命中后的token数减去. Q:为什么要减掉呢，什么时候会num_cached_tokens会更新呢？
            seq.status = SequenceStatus.RUNNING # 将序列状态设置为运行中
            self.waiting.popleft() # 将序列从waiting队列中移除
            self.running.append(seq) # 将序列放入running队列
            scheduled_seqs.append(seq) # 将序列添加到scheduled_seqs中
        if scheduled_seqs:
            return scheduled_seqs, True # 返回scheduled_seqs，并且说明是prefill，退出

        # decode
        while self.running and num_seqs < self.max_num_seqs: # 还是会受到max_num_seqs的限制
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq): # block资源是否足够
                if self.running:
                    self.preempt(self.running.pop()) # 如果资源不够，则强行释放当前seq的内存，并从running队列中移除
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs)) # 将scheduled_seqs中的序列插入到running队列的头部，因为extendleft是通过连续执行 appendleft 实现的。因此，插入后的元素顺序会与原迭代对象中的顺序相反,所以这里要再反转一次。
        return scheduled_seqs, False

    def preempt(self, seq: Sequence): #Q：preempt是什么，它的基本使用方法是什么？
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens: # 判断是否到达最大生成token数或遇到EOS
                seq.status = SequenceStatus.FINISHED # 将序列状态设置为完成
                self.block_manager.deallocate(seq) # 释放block
                self.running.remove(seq) # 将序列从running队列中移除
