"""Boolean visibility masks. Rows query columns; True means visible."""

import torch


def attention_mask(native, extra, mode="causal", *, device=None):
    """Keep the native block bidirectional and append a causal extension by default."""
    if native < 1 or extra < 0:
        raise ValueError("Expected a positive native width and nonnegative extension")
    positions = torch.arange(native + extra, device=device)
    query = positions[:, None]
    key = positions[None, :]
    if mode == "causal":
        return (key < native) | (key <= query)
    if mode == "plain":
        return torch.ones_like(query + key, dtype=torch.bool)
    if mode == "chain":
        return (key < native) | (query >= native)
    if mode == "fullcausal":
        return key <= query
    if mode == "isolated":
        return ((query < native) & (key < native)) | ((key >= native) & (key <= query))
    raise ValueError(f"Unknown mask: {mode}")


def packed_mask(layout, anchors, length):
    """An anchor sees earlier target states and its own block, never a neighboring draft."""
    count, width = len(anchors), len(layout)
    history = torch.arange(length, device=anchors.device) < anchors[:, None]
    history = history[:, None, :].expand(count, width, length)
    own = torch.eye(count, dtype=torch.bool, device=anchors.device)
    blocks = own[:, None, :, None] & layout[None, :, None, :]
    return torch.cat((history, blocks.flatten(2)), dim=2).view(1, 1, count * width, -1)
