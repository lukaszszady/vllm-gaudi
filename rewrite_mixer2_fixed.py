import os

path = 'vllm_gaudi/ops/hpu_mamba_mixer2.py'
with open(path, 'r') as f:
    lines = f.readlines()

# We will rebuild the file by filtering and editing the la-diff areas.
# 1. FP8 projections: 58-109
# 2. Dense state: 112-123, 134-140
# 3. SSM kernels: 143-158, 207-226
# 4. Transposed/SSM_KERNEL branches in _ssm_decode_update: 291-306
# 5. Prep kernels: 741-749, 835-849, 968, 971-974, 999-1001
# 6. Decode branch prep_kernel_ok: remove 'if' and 'else', keep else body.
# 7. Gated Norm simplification

def get_filtered_lines():
    # Filter based on 6a27ec70 indices
    kept = []
    # We use a set of indices to delete
    to_delete = set()
    # (1)
    for i in range(58, 110): to_delete.add(i)
    # (2)
    for i in range(112, 124): to_delete.add(i)
    for i in range(134, 141): to_delete.add(i)
    # (3)
    for i in range(143, 159): to_delete.add(i)
    for i in range(207, 227): to_delete.add(i)
    for i in range(291, 307): to_delete.add(i)
    # (5)
    for i in range(741, 750): to_delete.add(i)
    for i in range(835, 844): to_delete.add(i)
    for i in range(845, 850): to_delete.add(i)
    to_delete.add(968)
    for i in range(971, 975): to_delete.add(i)
    for i in range(999, 1002): to_delete.add(i)
    # Decode check
    for i in range(861, 863): to_delete.add(i)
    
    for idx, line in enumerate(lines):
        if (idx+1) in to_delete:
            continue
        kept.append(line)
    return kept

lines = get_filtered_lines()

# Now we handle the structural changes that can't be done by line deletion.

# A. Restore out_proj output
# Find the forward fp8 branch and replace it.
# In 6a27ec70, this was around 644-666, 689-692, 695-704.
# Since we already deleted those in the ranges, we just need to make sure the stock line exists.
# The la-diff said "restore output, _ = self.out_proj(...)".
# Actually, in 6a27ec70, this was inside the FP8 branch which I just deleted.
# I need to ensure the stock F.linear calls are there.
# Since I'm starting from 6a27ec70 and ONLY deleting the FP8 branch, 
# the stock path (the 'else' or the fall-through) should remain.
# Wait, if the la-diff had a 'if _fp8_proj_enabled: ... else: ...', 
# and I delete the 'if' block, I must delete the 'else:' line and unindent its body.

# B. Fix the prep_kernel_ok branch (decode)
# Find 'if self._prep_kernel_ok' and remove the if/else and unindent body.
# This needs to be done on the CURRENT lines list.

def fix_prep_kernel_branch(lines):
    new_lines = []
    i = 0
    while i < len(lines):
        if 'if self._prep_kernel_ok' in lines[i]:
            # find 'else:'
            j = i + 1
            indent = len(lines[i]) - len(lines[i].lstrip())
            while j < len(lines):
                if lines[j].strip() == 'else:':
                    break
                if lines[j].strip() and (len(lines[j]) - len(lines[j].lstrip()) <= indent):
                    break
                j += 1
            if j < len(lines) and lines[j].strip() == 'else:':
                j += 1 # skip 'else:'
                while j < len(lines):
                    if not lines[j].strip():
                        new_lines.append(lines[j])
                        j += 1
                        continue
                    if len(lines[j]) - len(lines[j].lstrip()) <= indent:
                        break
                    new_lines.append(lines[j][4:])
                    j += 1
                i = j
                continue
        new_lines.append(lines[i])
        i += 1
    return new_lines

lines = fix_prep_kernel_branch(lines)

# C. Gated Norm simplification
# Replace the _gated_norm_op function.
# Find 'def _gated_norm_op(x):' and 'class HPUMixer2RMSNormGated'
start_idx = -1
end_idx = -1
for i, line in enumerate(lines):
    if 'def _gated_norm_op(x):' in line:
        start_idx = i
        break
for i, line in enumerate(lines):
    if 'class HPUMixer2RMSNormGated' in line:
        end_idx = i
        break

if start_idx != -1 and end_idx != -1:
    replacement = [
        "def _gated_norm_op(x):\n",
        "    _GATED_NORM_MODE = os.environ.get(\"VLLM_GRANITE_GATED_NORM_KERNEL\", \"0\")\n",
        "    _GATED_NORM_EXACT = True\n",
        "    _GATED_NORM_OP = \"mamba2_gated_rmsnorm_v3\"\n",
        "    _GATED_NORM_OP_DECODE = \"mamba2_gated_rmsnorm_v4\"\n",
        "    _GATED_NORM_KERNEL = (_GATED_NORM_MODE == \"1\" and g4_custom_ops.has(_GATED_NORM_OP)\n",
        "                          and g4_custom_ops.has(_GATED_NORM_OP_DECODE))\n",
        "    _GATED_NORM_DECODE_MAX_TOKENS = 64\n",
        "    _GATED_NORM_EXACT_DECODE_MIN = 2\n",
        "    _GATED_NORM_EXACT_DECODE_MAX = 32\n",
        "    _GATED_NORM_EXACT_PREFILL_MIN = 1024\n",
        "    if not (_GATED_NORM_KERNEL and x.dim() == 2 and x.dtype == torch.bfloat16 and x.shape[1] % 512 == 0):\n",
        "        return None\n",
        "    if x.shape[0] <= _GATED_NORM_DECODE_MAX_TOKENS:\n",
        "        if x.shape[0] < _GATED_NORM_EXACT_DECODE_MIN:\n",
        "            return None\n",
        "        return _GATED_NORM_OP_DECODE\n",
        "    if x.shape[0] < _GATED_NORM_EXACT_PREFILL_MIN:\n",
        "        return None\n",
        "    return _GATED_NORM_OP\n",
        "\n"
    ]
    lines = lines[:start_idx] + replacement + lines[end_idx:]

# D. Final cleanup of any remaining GATED_NORM_CHECK or RELAY
final_lines = []
for line in lines:
    if 'GATED_NORM_CHECK' in line or 'GATED_NORM_RELAY' in line:
        continue
    final_lines.append(line)

with open(path, 'w') as f:
    f.writelines(final_lines)
