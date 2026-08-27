import torch.distributed as dist


_TP_GROUP = None
_EP_GROUP = None
_TP_RANK = 0
_EP_RANK = 0
_TP_SIZE = 1
_EP_SIZE = 1
_TP_SRC_RANK = 0
_EP_SRC_RANK = 0


def init_parallel_groups(tp_size: int, ep_size: int):
    global _TP_GROUP, _EP_GROUP, _TP_RANK, _EP_RANK
    global _TP_SIZE, _EP_SIZE, _TP_SRC_RANK, _EP_SRC_RANK
    rank = dist.get_rank()
    _TP_SIZE = tp_size
    _EP_SIZE = ep_size
    _TP_RANK = rank % tp_size
    _EP_RANK = rank // tp_size
    if tp_size * ep_size == 1:
        _TP_GROUP = _EP_GROUP = dist.group.WORLD
        return
    for ep_rank in range(ep_size):
        ranks = list(range(ep_rank * tp_size, (ep_rank + 1) * tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            _TP_GROUP = group
            _TP_SRC_RANK = ranks[0]
    for tp_rank in range(tp_size):
        ranks = [ep_rank * tp_size + tp_rank for ep_rank in range(ep_size)]
        group = dist.new_group(ranks)
        if rank in ranks:
            _EP_GROUP = group
            _EP_SRC_RANK = ranks[0]


def get_tp_group():
    return _TP_GROUP or dist.group.WORLD


def get_ep_group():
    return _EP_GROUP or dist.group.WORLD


def get_tp_rank():
    return _TP_RANK


def get_ep_rank():
    return _EP_RANK


def get_tp_size():
    return _TP_SIZE


def get_ep_size():
    return _EP_SIZE


def get_tp_src_rank():
    return _TP_SRC_RANK


def get_ep_src_rank():
    return _EP_SRC_RANK
