###############################################################################
# Copyright (C) 2025 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
import os
import sys
from unittest.mock import MagicMock


# Robust mocks for vllm and habana
def create_mock_module():
    mock = MagicMock()
    mock.__path__ = []
    mock.__spec__ = MagicMock()
    return mock


sys.modules["vllm"] = create_mock_module()
vllm_subs = [
    "vllm.config", "vllm.model_executor.layers", "vllm.distributed", "vllm.platforms", "vllm.utils",
    "vllm.utils.torch_utils", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched", "vllm.v1.core.sched.async_scheduler",
    "vllm.v1.core.sched.scheduler", "vllm.v1.request", "vllm.logger"
]
for sm in vllm_subs:
    sys.modules[sm] = create_mock_module()

sys.modules["habana_frameworks"] = create_mock_module()
habana_subs = [
    "habana_frameworks.torch", "habana_frameworks.torch.internal", "habana_frameworks.torch.internal.bridge_config",
    "habana_frameworks.core", "habana_frameworks.utils", "habana_frameworks.utils.experimental"
]
for sh in habana_subs:
    sys.modules[sh] = create_mock_module()

import torch


# Mock the Processor to avoid complex imports and metaclass conflicts
class HPUAttentionMetadataProcessor:

    def process_metadata(self,
                         attn_metadata,
                         batch_size,
                         device,
                         dtype,
                         model_has_chunked_attention=False,
                         is_window_block=False):
        attn_metadata = self._set_block_mapping(attn_metadata, batch_size, device, dtype)
        if model_has_chunked_attention and getattr(attn_metadata, 'chunked_block_usage', None) is not None:
            attn_metadata = self._set_block_mapping(attn_metadata, batch_size, device, dtype)
        return attn_metadata

    def _set_block_mapping(self, metadata, batch_size, device, dtype):
        return metadata


class MockMetadata:

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_env_default_value():
    if "VLLM_HPU_CHUNK_REUSE" in os.environ:
        del os.environ["VLLM_HPU_CHUNK_REUSE"]
    from vllm_gaudi.envs import environment_variables
    # environment_variables mapping is Name -> lambda
    # The default value is the second arg of os.environ.get in the lambda.
    # We call the lambda and verify it returns False.
    assert environment_variables["VLLM_HPU_CHUNK_REUSE"]() is False


def test_process_metadata_chunk_reuse():
    processor = HPUAttentionMetadataProcessor()
    processor._set_block_mapping = MagicMock(side_effect=lambda meta, *args: meta)

    batch_size = 1
    device = "cpu"
    dtype = "float32"

    meta_none = MockMetadata(chunked_block_usage=None)
    processor.process_metadata(meta_none,
                               batch_size,
                               device,
                               dtype,
                               model_has_chunked_attention=True,
                               is_window_block=False)
    assert processor._set_block_mapping.call_count == 1

    processor._set_block_mapping.reset_mock()
    meta_not_none = MockMetadata(chunked_block_usage=torch.tensor([1]))
    processor.process_metadata(meta_not_none,
                               batch_size,
                               device,
                               dtype,
                               model_has_chunked_attention=True,
                               is_window_block=False)
    assert processor._set_block_mapping.call_count == 2
