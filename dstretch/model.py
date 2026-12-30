"""Packed DeepSpec inference for a single target sequence."""

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from .masks import packed_mask

_runtime = Path(__file__).resolve().parents[1] / ".runtime" / "eval"
if not (_runtime / "deepspec").is_dir():
    raise ImportError("Use the source checkout and run python scripts/prepare_deepspec.py first")
sys.path.insert(0, str(_runtime))

from deepspec.modeling.dspark.common import create_noise_embed, create_position_ids, extract_context_feature
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from deepspec.modeling.dspark.qwen3.modeling import rotate_half


def load_models(target_path, draft_path, device):
    """Load local target and draft checkpoints in BF16 evaluation mode."""
    def load(model_class, path):
        model, info = model_class.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise ValueError(f"{path}: {key}: {info[key]}")
        return model.to(device).eval()

    target = load(AutoModelForCausalLM, target_path)
    draft = load(Qwen3DSparkModel, draft_path)
    if (draft.config.vocab_size != target.config.vocab_size
            or draft.config.hidden_size != target.config.hidden_size
            or draft.config.num_target_layers != target.config.num_hidden_layers):
        raise ValueError("Incompatible target and draft configurations")
    if any(layer.self_attn.sliding_window is not None for layer in draft.layers):
        raise ValueError("The draft must support full attention")
    return target, draft


class ContextKV:
    """Reusable target keys and values, with per-call draft slots appended on demand."""

    def __init__(self, draft, features):
        history = draft.hidden_norm(draft.fc(features))
        self.length = history.size(1)
        positions = torch.arange(self.length, device=history.device)[None]
        cos, sin = (tensor[:, None] for tensor in draft.rotary_emb(history, positions))
        self.layers = []
        for layer in draft.layers:
            attention = layer.self_attn
            shape = (1, self.length, attention.num_key_value_heads, attention.head_dim)
            keys = attention.k_norm(attention.k_proj(history).view(shape)).transpose(1, 2)
            keys = keys * cos + rotate_half(keys) * sin
            values = attention.v_proj(history).view(shape).transpose(1, 2)
            self.layers.append((keys, values))

    def update(self, keys, values, index, cache_kwargs=None):
        history_keys, history_values = self.layers[index]
        return torch.cat((history_keys, keys), dim=-2), torch.cat((history_values, values), dim=-2)


def features(target, draft, ids):
    states = target.model(input_ids=ids[None], output_hidden_states=True, use_cache=False)
    return extract_context_feature(states.hidden_states, draft.target_layer_ids)


@torch.inference_mode()
def context(target, draft, ids, *, replay=False):
    """Cache up to the last anchor. In replay the final token is a label, never an anchor."""
    stop = len(ids) - (2 if replay else 1)
    return ContextKV(draft, features(target, draft, ids)[:, :stop])


def _layers(draft, hidden, positions, mask, cache, start, stop, first_mask=None):
    angles = draft.rotary_emb(hidden, positions)
    for index in range(start, stop):
        hidden = draft.layers[index](
            hidden_states=hidden, target_hidden_states=hidden[:, :0],
            attention_mask=first_mask if index == 0 and first_mask is not None else mask,
            position_ids=positions, position_embeddings=angles,
            past_key_value=cache, is_causal=False,
        )
    return hidden


def _insert_tail(draft, groups, extra, init, foreign):
    last = groups[:, -1]
    if init == "mask":
        source = draft.embed_tokens.weight[draft.mask_token_id].expand_as(last)
    elif init == "last":
        source = last
    elif init in ("previous", "rms"):
        source = groups[:, -2]
    elif init == "foreign" and foreign is not None and foreign.shape == last.shape:
        source = foreign
    else:
        raise ValueError("Expected a valid initializer and one donor per anchor for foreign")
    if init in ("rms", "foreign"):
        actual = torch.linalg.vector_norm(source.float(), dim=-1, keepdim=True)
        desired = torch.linalg.vector_norm(last.float(), dim=-1, keepdim=True)
        source = (source.float() * (desired / actual.clamp_min(1e-12))).to(last.dtype)
    tail = source[:, None].expand(-1, extra, -1)
    return torch.cat((groups, tail), dim=1).flatten(0, 1)[None]


def _readout(draft, hidden, parents, fixed, markov):
    logits = draft.compute_logits(hidden).view(len(parents), -1, draft.config.vocab_size)
    if fixed is not None:
        logits = logits[:, fixed.size(1):]
        parents = fixed[:, -1]
    if markov and draft.markov_head is not None:
        tokens = []
        for scores in logits.unbind(1):
            scores = draft.markov_head.apply_step_logits(scores, token_ids=parents, hidden_states=None)
            parents = scores.argmax(-1)
            tokens.append(parents)
        result = torch.stack(tokens, dim=1)
    else:
        result = logits.argmax(-1)
    return result if fixed is None else torch.cat((fixed, result), dim=1)


def boundary_proposals(draft, ids, anchors, history, layout):
    """Figure 6 used DeepSpec's native full-history path, including masked keys."""
    starts = anchors[None]
    noise = create_noise_embed(
        draft.embed_tokens, ids[None], starts, torch.ones_like(starts, dtype=torch.bool),
        mask_token_id=draft.mask_token_id, block_size=len(layout),
    )
    positions = torch.cat((torch.arange(len(ids), device=ids.device)[None],
                           create_position_ids(starts, len(layout))), dim=1)
    hidden = draft._forward_backbone(
        position_ids=positions, noise_embedding=noise, target_hidden_states=history,
        attention_mask=packed_mask(layout, anchors, len(ids)),
    )
    return _readout(draft, hidden, ids[anchors], fixed=None, markov=True)


@torch.inference_mode()
def propose(draft, ids, anchors, cache, layout, *, delay=0, init="last", shared_phase=False,
            foreign=None, fixed=None, markov=True, first_layer_only=False, return_state=False):
    """Predict one block per absolute anchor, or return the native boundary residuals.

    The packed mask limits each block's history to positions strictly before its anchor.
    A fixed prefix supplies the first tail parent and is preserved in the output.
    """
    native = draft.block_size
    width = len(layout)
    depth = len(draft.layers)
    if not 0 <= delay <= depth or (delay == depth and not return_state):
        raise ValueError("Invalid delay for this draft")
    if first_layer_only and delay:
        raise ValueError("First-layer protection requires immediate insertion")
    if fixed is not None and (fixed.shape != (len(anchors), native) or width <= native):
        raise ValueError("A fixed native prefix requires an extended block")
    if delay and width < native and not return_state:
        raise ValueError("Delayed insertion requires at least the native width")

    starts = anchors[None]
    hidden = create_noise_embed(
        draft.embed_tokens, ids[None], starts, torch.ones_like(starts, dtype=torch.bool),
        mask_token_id=draft.mask_token_id, block_size=native if delay or return_state else width,
    )
    if delay or return_state:
        positions = create_position_ids(starts, native)
        visible = layout.new_ones((native, native))
        mask = packed_mask(visible, anchors, cache.length)
        hidden = _layers(draft, hidden, positions, mask, cache, 0, delay)
        groups = hidden.view(len(anchors), native, -1)
        if return_state:
            return groups[:, -1].contiguous()
        if width > native:
            hidden = _insert_tail(draft, groups, width - native, init, foreign)

    positions = create_position_ids(starts, width)
    if shared_phase and width > native:
        blocks = positions.view(len(anchors), width)
        blocks[:, native:] = blocks[:, native - 1:native]
    mask = packed_mask(layout, anchors, cache.length)
    first_mask = None
    if first_layer_only:
        first_mask = mask
        mask = packed_mask(torch.ones_like(layout), anchors, cache.length)
    hidden = _layers(draft, hidden, positions, mask, cache, delay, depth, first_mask)
    return _readout(draft, draft.norm(hidden), ids[anchors], fixed, markov)
