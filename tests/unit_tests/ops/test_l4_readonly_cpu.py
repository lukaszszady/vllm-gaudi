# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from vllm_gaudi.extension.l4_readonly import collect_readonly_ranges

def test_collect_readonly_ranges_cpu():
    """Test the collection and overlap logic using CPU tensors."""
    device = "cpu"
    
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Param 1: normal
            self.param1 = torch.nn.Parameter(torch.randn(10, 10))
            # Param 2: will be shared with KV cache
            self.param2 = torch.nn.Parameter(torch.randn(10, 10))
            self.register_buffer("buf_p", torch.randn(5, 5), persistent=True)
            self.register_buffer("buf_np", torch.randn(5, 5), persistent=False)
            self.weight = torch.randn(20, 20)
            
            # Create a KV cache tensor that shares storage with param2
            # This simulates a scenario where a weight buffer is used as KV cache
            self.kv_cache = self.param2.view(100) 

    model = TinyModel()
    kv_caches = [model.kv_cache]
    
    begins, ends, total, excluded = collect_readonly_ranges(
        model, kv_caches=kv_caches, device_filter=device
    )
    
    # Expected inclusions:
    # 1. param1
    # 2. buf_p
    # 3. weight
    # param2 should be excluded because it overlaps with kv_cache.
    
    assert len(begins) == 3
    assert excluded == 1
    
    kv_st = model.kv_cache.untyped_storage()
    kv_ptr = kv_st.data_ptr()
    kv_size = kv_st.nbytes() if callable(kv_st.nbytes) else kv_st.nbytes
    kv_end = kv_ptr + kv_size
    
    for b, e in zip(begins, ends):
        assert not (b < kv_end and e > kv_ptr), "Overlap was not excluded"

if __name__ == "__main__":
    pytest.main([__file__])
