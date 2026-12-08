import sys
from types import SimpleNamespace

# Stub vllm and habana before any imports
sys.modules["vllm"] = SimpleNamespace(distributed=SimpleNamespace(init_distributed_environment=lambda *a, **k: None,
                                                                  initialize_model_parallel=lambda *a, **k: None))
sys.modules["habana_frameworks"] = SimpleNamespace()
sys.modules["habana_frameworks.torch"] = SimpleNamespace()

import pytest  # noqa: E402
if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "tests/unit_tests/worker/test_decode_input_data_cpu.py"]))
