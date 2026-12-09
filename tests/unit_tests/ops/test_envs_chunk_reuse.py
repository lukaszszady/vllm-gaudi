# SPDX-License-Identifier: Apache-2.0
import os
from unittest import TestCase
from vllm_gaudi import envs


class TestEnvsChunkReuse(TestCase):

    def test_chunk_reuse_default(self):
        # Testing the lambda in environment_variables
        os.environ["VLLM_HPU_CHUNK_REUSE"] = "0"
        self.assertFalse(envs.environment_variables["VLLM_HPU_CHUNK_REUSE"]())
        os.environ["VLLM_HPU_CHUNK_REUSE"] = "1"
        self.assertTrue(envs.environment_variables["VLLM_HPU_CHUNK_REUSE"]())
        os.environ["VLLM_HPU_CHUNK_REUSE"] = "true"
        self.assertTrue(envs.environment_variables["VLLM_HPU_CHUNK_REUSE"]())
