from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0 # 使用前缀缓存的思想，不将多个sequence共用的token(使用block存储记录)进行复制使用，而是用指针指向同一个token（对应的block）, 并增加引用计数。
        self.hash = -1 #通过hash值对block快速比对，判断是否为同一个block
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager: 

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict() # 哈希表，key为hash值，value为block的id，用来快速查找block
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1): # block 放满时计算 hash
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little")) # 将prefix转换为8字节的little endian格式，并更新到hash中 -> 基于之前的所有token的hash值计算当前block的hash值
        h.update(np.array(token_ids).tobytes()) # 将token_ids转换为bytes，并更新到hash中 
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block: # 分配block，该block id 从free_block_ids中获取
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset() # 重置block，将引用计数设置为0，hash值设置为-1，token_ids设置为空
        self.free_block_ids.remove(block_id) # 将block_id从free_block_ids中移除，加入used_block_ids中
        self.used_block_ids.add(block_id) # 将block_id加入used_block_ids中
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block: # 注意 deallocate不会clear hash table, 延迟缓存回收。
        assert self.blocks[block_id].ref_count == 0 # 确保block的引用计数为0（不用了）
        self.used_block_ids.remove(block_id) # 将block_id从used_block_ids中移除，加入free_block_ids中
        self.free_block_ids.append(block_id) # 将block_id加入free_block_ids中

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence): # prefill
        assert not seq.block_table # make sure the block table is empty
        h = -1 # hash of the first block, initially set to -1, will be updated later
        cache_miss = False
        for i in range(seq.num_blocks):
            token_ids = seq.block(i) # get the token ids of the current block
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1 # if the block is not full, set hash to -1; if the block is full, compute the hash according to the previous block
            block_id = self.hash_to_block_id.get(h, -1)  # 从hash_to_block_id中获取block_id，如果获取不到，则返回-1
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids: # if the block is not found in the hash table or the token ids are different, set cache_miss to True. # maybe hash table has the same hash but different token ids, so we need to allocate a new block. Q: why hash table has the same hash but different token ids? A: hash collision
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                seq.num_cached_tokens += self.block_size # cache命中，可以复用前缀，update the number of cached tokens
                if block_id in self.used_block_ids: # if the block is already used, 说明找到了那个前缀，increment the reference count
                    block = self.blocks[block_id] # 复用前缀，增加引用计数
                    block.ref_count += 1
                else: # 情况1: bolck_id != -1, 说明找到了前缀，但不在used_block_ids中, 说明刚被释放，需要把它重新用回来
                    block = self._allocate_block(block_id)
            if h != -1: # if the hash is not -1, the block is full, write information of the new block with hash and token ids
                block.update(h, token_ids) # 注意，如果上面的else被用了，它更新的也是block的hash值为-1，不是h，并且会重新把之前更新为-1的h重新更新回来
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id) # append the block id to the block table

    def deallocate(self, seq: Sequence): # prefill
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool: # decode时，判断是否可以继续添加token 
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1) # only need one more block if the sequence add one more token after the last block is full

    def may_append(self, seq: Sequence): # decode时，对block更新
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0: # Only the last block is full, we need to compute the hash and update the block
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1 # 取前缀的hash值
            h = self.compute_hash(token_ids, prefix) #根据最后一个block的token_ids和前缀的hash值计算当前block的hash值
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            assert last_block.hash == -1
