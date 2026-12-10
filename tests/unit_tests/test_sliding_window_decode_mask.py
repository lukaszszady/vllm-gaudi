import torch
import pytest
import math
from unittest.mock import MagicMock
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner, get_habana_paged_attn_buffers, _set_block_mapping
from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1

class MinimalRunner:
    def __init__(self, sliding_window=1024, attn_block_size=128, block_size=128):
        self.sliding_window = sliding_window
        self.attn_block_size = attn_block_size
        self.block_size = block_size
        self.use_contiguous_pa = False
        self.bucketing_manager = MagicMock()
        self.bucketing_manager.find_decode_bucket = lambda bs, blocks: (0, 0, 1024)
        self.get_dp_padding = lambda n: 0
        self.model_config = MagicMock()
        self.model_config.dtype = torch.float32

    def get_habana_paged_attn_buffers_wrapper(self, *args, **kwargs):
        return get_habana_paged_attn_buffers(self, *args, **kwargs)

    def set_block_mapping_wrapper(self, *args, **kwargs):
        return _set_block_mapping(self, *args, **kwargs)

def test_sliding_window_decode_mask_small():
    W = 4
    bs = 2
    runner = MinimalRunner(sliding_window=W, attn_block_size=bs, block_size=bs)
    device = torch.device('cpu')
    dtype = torch.float32
    
    block_tables = [[0, 1, 2]]
    slot_mapping = [[5]]
    batch_size = 1
    window_lower = [2]
    
    res = runner.get_habana_paged_attn_buffers_wrapper(block_tables, slot_mapping, batch_size, 
                                                       block_size=bs, block_lower=window_lower)
    
    # res: block_list, block_groups, block_usage, block_lower_flat
    metadata = MagicMock(spec=HPUAttentionMetadataV1)
    metadata.window_block_usage = res[2]
    metadata.window_block_groups = res[1]
    metadata.window_block_lower = res[3]
    
    res_metadata = runner.set_block_mapping_wrapper(metadata, batch_size, device, dtype, is_window_block=True)
    bias = res_metadata.window_attn_bias
    
    assert bias[0, 0, 0, 0] == float('-inf')
    assert bias[0, 0, 0, 1] == float('-inf')
    assert bias[0, 0, 1, 0] == 0.0
    assert bias[0, 0, 1, 1] == 0.0
    assert bias[0, 0, 2, 0] == 0.0
    assert bias[0, 0, 2, 1] == float('-inf')

def test_prefill_sliding_window_bias():
    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.prefill_use_fusedsdpa = False
    runner.use_window_sdpa = False
    runner.block_size = 128
    
    metadata = MagicMock(spec=HPUAttentionMetadataV1)
    metadata.is_prompt = True
    metadata.context_lens_tensor = torch.tensor([6], dtype=torch.long)
    metadata.block_list = torch.tensor([[0, 1]], dtype=torch.long)
    
    W = 4
    device = torch.device('cpu')
    dtype = torch.float32
    seq_len = 3
    
    res_metadata = runner._set_attn_bias_for_sliding_window(metadata, 1, seq_len, W, device, dtype)
    bias = res_metadata.window_attn_bias
    
    for j in range(9):
        if j in [3, 4, 5, 6]:
            assert bias[0, 0, 0, j] == 0.0
        else:
            assert bias[0, 0, 0, j] == float('-inf')
