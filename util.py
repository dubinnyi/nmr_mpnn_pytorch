"""
Pure PyTorch sparse graph batching and device utilities (strictly O(N), zero padding, no DGL).
"""

import torch


def collate_sparse_graphs(batch: list) -> dict:
    """
    Collate a list of variable-size sparse molecular graphs into a single disjoint-union
    batch graph in strictly O(sum(N_i) + sum(E_i)) time and memory.

    Shifts `edge_index`, `ch2_partner`, and `pair_pool_idx` by per-molecule node offsets
    so message passing, Tier-1 pair readout/PIL (CH2 + diastereotopic methyls), and
    Tier-2 cycle permutation-mixture all operate flat on the batch with zero padding!
    """
    node_attrs = []
    edge_indices = []
    edge_attrs = []
    shifts = []
    masks = []
    ch2_partners = []
    pair_pool_idxs = []
    perm_buckets = []
    perm_units = []
    batch_idxs = []
    atom_idxs = []
    mol_idxs = []
    n_nodes_list = []

    node_offset = 0
    for b_i, item in enumerate(batch):
        n = int(item["n_nodes"])
        node_attrs.append(item["node_attr"])
        edge_indices.append(item["edge_index"] + node_offset)
        edge_attrs.append(item["edge_attr"])
        shifts.append(item["shift"])
        masks.append(item["mask"])
        ch2_partners.append(item["ch2_partner"] + node_offset)
        if "pair_pool_idx" in item and item["pair_pool_idx"] is not None:
            pair_pool_idxs.append(item["pair_pool_idx"] + node_offset)
        else:
            pair_pool_idxs.append(
                torch.arange(node_offset, node_offset + n, dtype=torch.long).unsqueeze(1).repeat(1, 3)
            )
        if "perm_bucket" in item and item["perm_bucket"] is not None:
            perm_buckets.append(item["perm_bucket"])
            perm_units.append(item["perm_unit"])
        else:
            perm_buckets.append(torch.zeros(n, dtype=torch.long))
            perm_units.append(torch.full((n,), -1, dtype=torch.long))

        batch_idxs.append(torch.full((n,), b_i, dtype=torch.long))
        atom_idxs.append(torch.arange(n, dtype=torch.long))
        mol_idxs.append(int(item["mol_idx"]))
        n_nodes_list.append(n)
        node_offset += n

    return {
        "node_attr": torch.cat(node_attrs, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1),
        "edge_attr": torch.cat(edge_attrs, dim=0),
        "shift": torch.cat(shifts, dim=0),
        "mask": torch.cat(masks, dim=0),
        "ch2_partner": torch.cat(ch2_partners, dim=0),
        "pair_pool_idx": torch.cat(pair_pool_idxs, dim=0),
        "perm_bucket": torch.cat(perm_buckets, dim=0),
        "perm_unit": torch.cat(perm_units, dim=0),
        "batch_idx": torch.cat(batch_idxs, dim=0),
        "atom_idx": torch.cat(atom_idxs, dim=0),
        "mol_idx": torch.tensor(mol_idxs, dtype=torch.long),
        "n_nodes": torch.tensor(n_nodes_list, dtype=torch.long),
        "num_graphs": len(batch),
    }


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    non_blocking = device.type == "cuda"
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=non_blocking)
        else:
            out[k] = v
    return out


def has_nonfinite_parameters(net: torch.nn.Module) -> bool:
    for p in net.parameters():
        if not torch.isfinite(p).all():
            return True
    return False
