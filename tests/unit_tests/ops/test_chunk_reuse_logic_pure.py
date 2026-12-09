import torch
import numpy as np

# Mock the custom_tuple_replace logic
def custom_tuple_replace(tup, attr, **kwargs):
    # Since HPUAttentionMetadataV1 is a namedtuple-like structure, 
    # we simulate it with a simple object or a dict
    res = dict(tup) if isinstance(tup, dict) else tup.__dict__.copy()
    res.update(kwargs)
    return res

class DummyRunner:
    def __init__(self, block_size=128):
        self.block_size = block_size

    def _set_block_mapping(self, metadata, batch_size, device, dtype, is_window_block=False, update_for_chunked_attention=False):
        # Logic from hpu_model_runner.py
        if is_window_block:
            block_usage = metadata.get('window_block_usage')
            block_groups = metadata.get('window_block_groups')
        elif update_for_chunked_attention:
            block_usage = metadata.get('chunked_block_usage')
            block_groups = metadata.get('chunked_block_groups')
        else:
            block_usage = metadata.get('block_usage')
            block_groups = metadata.get('block_groups')

        # Simple simulation of the block_mapping and attn_bias creation
        # In reality, this depends on block_usage and block_groups
        # We use a deterministic hash of the inputs to simulate the result
        mapping_val = torch.sum(block_groups).item() if block_groups is not None else 0
        bias_val = torch.sum(block_usage).item() if block_usage is not None else 0
        
        res_mapping = torch.tensor([mapping_val], dtype=dtype)
        res_bias = torch.tensor([bias_val], dtype=dtype)
        
        if is_window_block:
            metadata = custom_tuple_replace(metadata, "TrimmedAttentionMetadata", window_block_mapping=res_mapping, window_attn_bias=res_bias)
        elif update_for_chunked_attention:
            metadata = custom_tuple_replace(metadata, "TrimmedAttentionMetadata", chunked_block_mapping=res_mapping, chunked_attn_bias=res_bias)
        else:
            metadata = custom_tuple_replace(metadata, "TrimmedAttentionMetadata", block_mapping=res_mapping, attn_bias=res_bias)
        return metadata

def test_chunk_reuse_logic():
    device = torch.device('cpu')
    dtype = torch.float32
    batch_size = 2
    
    runner = DummyRunner()
    
    # Common inputs
    block_usage = torch.tensor([1, 2], dtype=torch.int32)
    block_groups = torch.tensor([0, 1], dtype=torch.int32)
    
    # Scenario A: Chunk Reuse OFF
    # 1. Metadata created with chunked buffers
    meta_off = {
        'block_usage': block_usage,
        'block_groups': block_groups,
        'chunked_block_usage': torch.tensor([3, 4], dtype=torch.int32),
        'chunked_block_groups': torch.tensor([0, 1], dtype=torch.int32),
    }
    # 2. Standard processing
    meta_off = runner._set_block_mapping(meta_off, batch_size, device, dtype)
    # 3. Chunked processing (called because chunked_block_usage is not None)
    meta_off = runner._set_block_mapping(meta_off, batch_size, device, dtype, update_for_chunked_attention=True)
    
    # Scenario B: Chunk Reuse ON
    # 1. Metadata created with chunked buffers = None
    meta_on = {
        'block_usage': block_usage,
        'block_groups': block_groups,
        'chunked_block_usage': None,
        'chunked_block_groups': None,
    }
    # 2. Standard processing
    meta_on = runner._set_block_mapping(meta_on, batch_size, device, dtype)
    # 3. Chunked processing (GUARDED by check: only if chunked_block_usage is not None)
    if meta_on.get('chunked_block_usage') is not None:
        meta_on = runner._set_block_mapping(meta_on, batch_size, device, dtype, update_for_chunked_attention=True)
    
    # Assertions
    # Main path equivalence
    assert torch.equal(meta_off['block_mapping'], meta_on['block_mapping'])
    assert torch.equal(meta_off['attn_bias'], meta_on['attn_bias'])
    
    # Chunked path: OFF should have them, ON should NOT have them (because guard prevented the call)
    assert 'chunked_block_mapping' in meta_off
    assert 'chunked_block_mapping' not in meta_on
    
    print("Logic equivalence test passed!")

if __name__ == "__main__":
    test_chunk_reuse_logic()
