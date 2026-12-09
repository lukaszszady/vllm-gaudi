import unittest
from unittest.mock import patch, MagicMock
import os
from vllm_gaudi.v1.worker import hpu_affinity

class TestHpuAffinityLogic(unittest.TestCase):
    def test_core_slice_distribution(self):
        # Mock sysfs for _core_slice
        # 2 cards, 4 physical cores (0,1), (2,3), (4,5), (6,7)
        # Card 0 should get cores [0,1], [2,3]
        # Card 1 should get cores [4,5], [6,7]
        
        with patch('vllm_gaudi.v1.worker.hpu_affinity._read') as mock_read:
            # Mocking _read to return cpulists and thread_siblings
            # we need to mock multiple calls.
            # For _physical_cores and _core_slice
            def side_effect(path):
                if "numa_node" in path: return "0"
                if "local_cpulist" in path: return "0-7"
                if "thread_siblings_list" in path:
                    if "cpu0" in path: return "0,1"
                    if "cpu1" in path: return "0,1"
                    if "cpu2" in path: return "2,3"
                    if "cpu3" in path: return "2,3"
                    if "cpu4" in path: return "4,5"
                    if "cpu5" in path: return "4,5"
                    if "cpu6" in path: return "6,7"
                    if "cpu7" in path: return "6,7"
                return None
            mock_read.side_effect = side_effect
            
            # Mock _visible_cards to return 2 cards
            with patch('vllm_gaudi.v1.worker.hpu_affinity._visible_cards', return_value=["pci0", "pci1"]):
                slice0 = hpu_affinity._core_slice("pci0", 0, {0,1,2,3,4,5,6,7}, "/sys")
                slice1 = hpu_affinity._core_slice("pci1", 0, {0,1,2,3,4,5,6,7}, "/sys")
                
                self.assertEqual(slice0, {0,1,2,3})
                self.assertEqual(slice1, {4,5,6,7})

    def test_bind_mode_parsing(self):
        with patch.dict(os.environ, {"VLLM_HPU_BIND_NUMA": "l4_pin"}):
            self.assertEqual(hpu_affinity.bind_mode(), "l4_pin")
        with patch.dict(os.environ, {"VLLM_HPU_BIND_NUMA": "invalid"}):
            self.assertEqual(hpu_affinity.bind_mode(), "0")

if __name__ == "__main__":
    unittest.main()
