# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only checks of the hpu_affinity helpers (loaded from file, so no HPU stack is imported).

Covers the VLLM_HPU_BIND_NUMA mode parsing, the cpulist round-trip, and the per-rank core
slicing on a fabricated 2-socket host (8 cards, 104 CPUs per socket, hyperthread pairs):
slices must stay node-local, keep whole hyperthread pairs and tile the CPU space without
double-booking a CPU to two ranks.
"""
import importlib
import importlib.util
from pathlib import Path

import pytest

# hpu_affinity imports nothing from the HPU stack, and its logger resolves without vllm
# (vllm_gaudi.extension.logger falls back to stdlib logging); load it from the file the
# same way test_kimi_k3_gate.py loads the Kimi-K3 gate.
ROOT = Path(__file__).resolve().parents[3]
AFFINITY_PATH = ROOT / "vllm_gaudi" / "v1" / "worker" / "hpu_affinity.py"


@pytest.fixture(name="affinity")
def load_affinity():
    spec = importlib.util.spec_from_file_location("hpu_affinity_cpu", AFFINITY_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bind_mode_default_and_values(affinity, monkeypatch):
    monkeypatch.delenv("VLLM_HPU_BIND_NUMA", raising=False)
    assert affinity.bind_mode() == "0"
    for value, expected in [("0", "0"), ("off", "0"), ("no", "0"), ("", "0"), ("1", "1"), ("true", "1"), ("on", "1"),
                            ("yes", "1"), ("core", "core"), ("CORE", "core")]:
        monkeypatch.setenv("VLLM_HPU_BIND_NUMA", value)
        assert affinity.bind_mode() == expected
    monkeypatch.setenv("VLLM_HPU_BIND_NUMA", "bogus")
    assert affinity.bind_mode() == "0"


def test_cpu_list_round_trip(affinity):
    assert affinity.parse_cpu_list("0-3,8,10-11") == {0, 1, 2, 3, 8, 10, 11}
    assert affinity.parse_cpu_list("") == set()
    assert affinity.format_cpu_list({0, 1, 2, 8}) == "0-2,8"
    assert affinity.format_cpu_list({11}) == "11"
    assert affinity.format_cpu_list(set()) == "-"


def make_host(tmp_path, nodes, cpus_per_node):
    """Fabricates the sysfs of a host whose NUMA nodes hold cpus_per_node logical CPUs each.

    Node n owns CPUs [n*cpus_per_node, (n+1)*cpus_per_node); each CPU's hyperthread sibling
    is the other half of its physical core, within the same node. One card per entry of
    nodes (PCI index order); no /dev device node is created, so the sysfs cards are the
    full visible set.
    """
    sysfs = tmp_path / "sys"
    (tmp_path / "dev").mkdir(parents=True)
    node_order = sorted(set(nodes))

    def write(rel, text):
        path = sysfs / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def base(node):
        return node_order.index(node) * cpus_per_node

    half = cpus_per_node // 2
    for node in node_order:
        write(f"devices/system/node/node{node}/cpulist", ",".join(str(base(node) + c) for c in range(cpus_per_node)))
        for c in range(cpus_per_node):
            sibling = base(node) + (c + half) if c < half else base(node) + (c - half)
            write(f"devices/system/cpu/cpu{base(node) + c}/topology/thread_siblings_list",
                  f"{base(node) + c},{sibling}")
    for i, node in enumerate(nodes):
        pci = f"0000:0{i}:00.0"
        write(f"bus/pci/devices/{pci}/vendor", "0x1da3\n")
        write(f"bus/pci/devices/{pci}/numa_node", f"{node}\n")
        link_dir = sysfs / "class" / "accel" / f"accel{i}"
        link_dir.mkdir(parents=True)
        (link_dir / "device").symlink_to(sysfs / "bus" / "pci" / "devices" / pci)
    return sysfs


def test_core_slices_disjoint_for_tp8_two_sockets(affinity, tmp_path):
    sysfs = make_host(tmp_path, [0, 0, 0, 0, 1, 1, 1, 1], 104)
    pcis = [f"0000:0{i}:00.0" for i in range(8)]
    slices = []
    for i, pci in enumerate(pcis):
        node = 0 if i < 4 else 1
        cpus = affinity._node_cpus(pci, node, str(sysfs))
        assert cpus == set(range(104 * node, 104 * (node + 1)))
        slices.append(affinity._core_slice(pci, node, cpus, str(sysfs), dev=str(tmp_path / "dev")))
    for i, slice_ in enumerate(slices):
        node = 0 if i < 4 else 1
        assert slice_, f"rank {i} got an empty slice"
        assert all(104 * node <= c < 104 * (node + 1) for c in slice_), \
            f"rank {i} escaped its socket: {affinity.format_cpu_list(slice_)}"
        assert all((c + 52) in slice_ or (c - 52) in slice_ for c in slice_), \
            f"rank {i} split a hyperthread pair: {affinity.format_cpu_list(slice_)}"
    union = set().union(*slices)
    assert union == set(range(208)), "the slices must cover the node CPUs exactly once"
    for i in range(8):
        for j in range(i + 1, 8):
            assert not (slices[i] & slices[j]), f"ranks {i} and {j} share CPUs"


def test_core_slice_is_shared_when_thin(affinity, tmp_path):
    # 4 cards on one socket with only 3 physical cores: no card ends up empty, and a core is
    # shared (round robin) because there are fewer cores than cards
    sysfs = make_host(tmp_path, [0, 0, 0, 0], 6)
    pcis = [f"0000:0{i}:00.0" for i in range(4)]
    slices = [
        affinity._core_slice(pci, 0, affinity._node_cpus(pci, 0, str(sysfs)), str(sysfs), dev=str(tmp_path / "dev"))
        for i, pci in enumerate(pcis)
    ]
    assert all(sliced for sliced in slices)
    assert slices[0] & slices[3], "the 4th card must reuse the 1st card's core (3 cores, 4 cards)"


def test_apply_affinity_never_raises(affinity, tmp_path, monkeypatch):
    # a card that cannot be identified must keep the process unbound without raising
    monkeypatch.setenv("HABANA_VISIBLE_MODULES", "")
    monkeypatch.setenv("HL_VISIBLE_PCI_ADDRESS", "")
    absent = str(tmp_path / "absent")
    for mode in ("1", "core"):
        monkeypatch.setenv("VLLM_HPU_BIND_NUMA", mode)
        affinity.apply_affinity(0, 0, sysfs=absent, proc=absent, dev=absent)
    monkeypatch.setenv("VLLM_HPU_BIND_NUMA", "0")
    affinity.apply_affinity(0, 0, sysfs=absent, proc=absent, dev=absent)
