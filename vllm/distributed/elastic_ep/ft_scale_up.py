# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import Counter
from dataclasses import dataclass
from heapq import heapify, heapreplace

import torch

from vllm.distributed.eplb.eplb_state import EplbModelState, compute_logical_maps


def build_ft_scale_up_mapping(
    placement: torch.Tensor,
    existing: list[int],
    world_size: int,
    num_logical_experts: int,
) -> torch.Tensor:
    """Fill only the physical slots masked by FT scale-down, on the CPU."""
    joining = sorted(set(range(world_size)).difference(existing))
    if not existing or not joining or len(existing) + len(joining) != world_size:
        raise ValueError("Invalid surviving ranks for fault-tolerant scale-up")
    result = placement.clone(memory_format=torch.contiguous_format)
    slots = result.view(result.shape[0], world_size, -1)
    if not (slots[:, joining] == -1).all():
        raise ValueError("Replacement ranks must have only inactive slots")

    # Break replica-count ties by alternating source ranks.
    sources = slots[:, existing].transpose(1, 2).flatten(1)
    for layer, experts in enumerate(sources.tolist()):
        counts = Counter(experts)
        if counts.keys() != set(range(num_logical_experts)):
            raise ValueError(f"Invalid surviving expert coverage in layer {layer}")
        heap = [(counts[e], i, e) for i, e in enumerate(counts)]
        heapify(heap)
        replicas = []
        for _ in range(len(joining) * slots.shape[2]):
            count, order, expert = heap[0]
            replicas.append(expert)
            heapreplace(heap, (count + 1, order, expert))
        slots[layer, joining] = result.new_tensor(replicas).view(len(joining), -1)
    return result


@dataclass
class StagedExpertMapping:
    """Compact device maps staged without changing the live routing tables."""

    physical: torch.Tensor
    logical: torch.Tensor
    counts: torch.Tensor

    @classmethod
    def stage(
        cls, placement: torch.Tensor, state: EplbModelState
    ) -> "StagedExpertMapping":
        logical, counts = compute_logical_maps(
            placement, state.logical_replica_count.shape[1]
        )
        if logical.shape[-1] > state.logical_to_physical_map.shape[-1]:
            raise ValueError("Scale-up exceeds EPLB replica capacity")
        device = state.physical_to_logical_map.device
        return cls(placement.to(device), logical.to(device), counts.to(device))

    def commit(self, state: EplbModelState) -> None:
        state.physical_to_logical_map.copy_(self.physical)
        inverse = state.logical_to_physical_map
        inverse.fill_(-1)
        inverse[..., : self.logical.shape[-1]].copy_(self.logical)
        state.logical_replica_count.copy_(self.counts)
        state.expert_load_pass.zero_()
        state.expert_load_window.zero_()
