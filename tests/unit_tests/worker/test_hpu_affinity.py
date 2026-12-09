###############################################################################
# Copyright (C) 2025 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
import os
import subprocess
import sys
import pytest
from vllm_gaudi.v1.worker import hpu_affinity

def make_host(tmp_path, card_module_ids, num_cpus):
    sysfs = tmp_path / "sys"
    sysfs.mkdir()
    
    node0 = sysfs / "devices" / "system" / "node" / "node0"
    node0.mkdir(parents=True)
    (node0 / "cpulist").write_text(f"0-{num_cpus-1}")
    
    pci_dir = sysfs / "bus" / "pci" / "devices"
    pci_dir.mkdir(parents=True)
    
    pcis = []
    for i, mid in enumerate(card_module_ids):
        pci = pci_dir / f"0000:0{i}:00.0"
        pci.mkdir()
        (pci / "vendor").write_text("0x1da3")
        (pci / "numa_node").write_text("0")
        (pci / "local_cpulist").write_text(f"0-{num_cpus-1}")
        (pci / "module_id").write_text(str(mid))
        pcis.append(str(pci))
        
    for cpu in range(num_cpus):
        cpu_dir = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
        cpu_dir.mkdir(parents=True)
        sibling = cpu + 1 if cpu % 2 == 0 and cpu + 1 < num_cpus else cpu - 1 if cpu % 2 == 1 else cpu
        (cpu_dir / "thread_siblings_list").write_text(f"{cpu},{sibling}" if sibling != cpu else f"{cpu}")
        
    accel_dir = sysfs / "class" / "accel"
    accel_dir.mkdir(parents=True)
    for i, pci_path in enumerate(pcis):
        dev_link = accel_dir / f"accel{i}" / "device"
        dev_link.parent.mkdir(parents=True)
        os.symlink(pci_path, dev_link)
        
    return sysfs

def run_affinity_subprocess(sysfs, proc, dev, rank, local_rank, env_bind_numa):
    script = f"""
import os
import sys
from vllm_gaudi.v1.worker import hpu_affinity
os.environ["VLLM_HPU_BIND_NUMA"] = "{env_bind_numa}"
hpu_affinity.apply_affinity({rank}, {local_rank}, sysfs="{sysfs}", proc="{proc}", dev="{dev}")
print(list(os.sched_getaffinity(0)))
    """
    env = os.environ.copy()
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, env=env
    )
    if res.returncode != 0:
        raise RuntimeError(f"Subprocess failed: {res.stderr}")
    return eval(res.stdout.strip())

def test_main_core_isolation(tmp_path):
    sysfs = make_host(tmp_path, [0, 1], 4)
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "self" / "task").mkdir(parents=True)
    (proc / "self" / "fd").mkdir(parents=True)
    os.symlink(str(sysfs / "class" / "accel" / "accel0" / "device"), str(proc / "self" / "fd" / "10"))
    
    affinity = run_affinity_subprocess(str(sysfs), str(proc), str(tmp_path / "dev"), 0, 0, "main_core")
    assert 0 in affinity
    assert 1 not in affinity
    assert 2 not in affinity
    assert 3 not in affinity

def test_fallback_when_cards_gt_cores(tmp_path):
    sysfs = make_host(tmp_path, [0, 1, 2, 3], 2)
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "self" / "task").mkdir(parents=True)
    (proc / "self" / "fd").mkdir(parents=True)
    os.symlink(str(sysfs / "class" / "accel" / "accel0" / "device"), str(proc / "self" / "fd" / "10"))
    
    affinity = run_affinity_subprocess(str(sysfs), str(proc), str(tmp_path / "dev"), 0, 0, "main_core")
    assert affinity == {0, 1}

def test_unset_env_no_change(tmp_path):
    sysfs = make_host(tmp_path, [0], 4)
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "self" / "task").mkdir(parents=True)
    (proc / "self" / "fd").mkdir(parents=True)
    os.symlink(str(sysfs / "class" / "accel" / "accel0" / "device"), str(proc / "self" / "fd" / "10"))
    
    affinity = run_affinity_subprocess(str(sysfs), str(proc), str(tmp_path / "dev"), 0, 0, "0")
    assert len(affinity) > 0
