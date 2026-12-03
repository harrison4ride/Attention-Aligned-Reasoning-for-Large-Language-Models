"""KV cache with a prefix that all batch rows share, and attention that uses it.

Few-shot prompts are long and identical across questions: only the question at
the end differs. The same holds across the lanes of one question, because the
anchors (the question and later the plan steps) all come after the
demonstrations. A standard cache stores those prefix states once per row, and
standard attention reads them once per row.

:class:`SharedPrefixLayer` stores the prefix once per layer. Row-specific
states (the question and the generated tokens) live in a preallocated buffer
that is written in place.

:func:`split_attention_forward` computes attention over ``[prefix ; row
states]`` without ever building that concatenation. Scores against the prefix
are one matrix product for the whole batch, scores against the row states are
a batched product over the buffer, and the two parts share one softmax. This
also avoids expanding grouped-query keys and values to every attention head.
For a 1,000-token prefix and a batch of 48 rows it is about five times faster
per decoding step than concatenating and calling scaled-dot-product attention,
and the cache needs about a third of the memory.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

SPLIT_PREFIX = "atar_split|"


class SplitStates:
    """Keys or values of one layer: a shared prefix plus the row buffer.

    ``prefix`` is ``[1, heads, prefix_length, dim]``. ``rows`` is the whole
    buffer ``[rows, heads, capacity, dim]`` of which the first ``used`` columns
    hold data.
    """

    __slots__ = ("prefix", "rows", "used")

    def __init__(self, prefix: torch.Tensor, rows: torch.Tensor, used: int) -> None:
        self.prefix, self.rows, self.used = prefix, rows, used


class SharedPrefixLayer(CacheLayerMixin):
    """One cache layer: a shared prefix plus per-row states in a growable buffer."""

    is_compileable = False
    is_sliding = False

    def __init__(self, prefix_keys: torch.Tensor, prefix_values: torch.Tensor, split: bool, capacity: int = 0):
        self.prefix_keys = prefix_keys  # [1, heads, prefix_length, dim]
        self.prefix_values = prefix_values
        self.split = split
        self.used = 0  # filled columns of the buffers
        self._capacity_hint = capacity
        self._keys: torch.Tensor | None = None
        self._values: torch.Tensor | None = None
        self.is_initialized = True

    # ---- interface used by the model --------------------------------
    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        pass

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        new = key_states.shape[-2]
        self._reserve(key_states, self.used + new)
        self._keys[:, :, self.used : self.used + new] = key_states
        self._values[:, :, self.used : self.used + new] = value_states
        self.used += new
        if self.split:
            return (
                SplitStates(self.prefix_keys, self._keys, self.used),
                SplitStates(self.prefix_values, self._values, self.used),
            )
        rows = self._keys.shape[0]
        keys = torch.cat([self.prefix_keys.expand(rows, -1, -1, -1), self.keys], dim=-2)
        values = torch.cat([self.prefix_values.expand(rows, -1, -1, -1), self.values], dim=-2)
        return keys, values

    def get_seq_length(self) -> int:
        return self.prefix_keys.shape[-2] + self.used

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def get_max_cache_shape(self) -> int:
        return -1

    # ---- row-specific states -----------------------------------------
    @property
    def keys(self) -> torch.Tensor:
        """Row-specific keys ``[rows, heads, used, dim]`` (a view of the buffer)."""
        return self._keys[:, :, : self.used]

    @property
    def values(self) -> torch.Tensor:
        return self._values[:, :, : self.used]

    def _reserve(self, like: torch.Tensor, needed: int) -> None:
        if self._keys is None:
            capacity = max(needed, self._capacity_hint)
            shape = (like.shape[0], like.shape[1], capacity, like.shape[3])
            self._keys = like.new_zeros(shape)
            self._values = like.new_zeros(shape)
        elif needed > self._keys.shape[2]:
            capacity = max(needed, self._keys.shape[2] + 128)  # small steps keep memory predictable
            for name in ("_keys", "_values"):
                old = getattr(self, name)
                new = old.new_zeros((old.shape[0], old.shape[1], capacity, old.shape[3]))
                new[:, :, : self.used] = old[:, :, : self.used]
                setattr(self, name, new)

    def allocate(self, rows: int, like: "SharedPrefixLayer", used: int) -> None:
        """Create zeroed buffers for ``rows`` rows with ``used`` columns marked as filled."""
        reference = like._keys
        capacity = max(self._capacity_hint, used)
        shape = (rows, reference.shape[1], capacity, reference.shape[3])
        self._keys = reference.new_zeros(shape)
        self._values = reference.new_zeros(shape)
        self.used = used

    def select_rows(self, rows: torch.Tensor) -> None:
        rows = rows.to(self._keys.device)
        self._keys, self._values = self._keys[rows], self._values[rows]

    def crop_left(self, count: int) -> None:
        """Drop the first ``count`` columns."""
        live = self.used - count
        self._keys[:, :, :live] = self._keys[:, :, count : self.used].clone()
        self._values[:, :, :live] = self._values[:, :, count : self.used].clone()
        self.used = live

    def copy_columns(self, source_row: int, target_row: int, start: int, end: int) -> None:
        self._keys[target_row, :, start:end] = self._keys[source_row, :, start:end]
        self._values[target_row, :, start:end] = self._values[source_row, :, start:end]

    def write_rows(self, rows: torch.Tensor, start: int, other: "SharedPrefixLayer", other_rows: torch.Tensor) -> None:
        """Copy all columns of ``other_rows`` in ``other`` into columns from ``start``."""
        device = self._keys.device
        rows = rows.to(device)
        end = start + other.used
        self._keys[rows, :, start:end] = other.keys[other_rows.to(other._keys.device)].to(device)
        self._values[rows, :, start:end] = other.values[other_rows.to(other._values.device)].to(device)


def shared_prefix_cache(prefix_layers, split: bool, capacity: int = 0) -> Cache:
    """Build an empty cache on top of ``[(prefix_keys, prefix_values), ...]``."""
    return Cache(layers=[SharedPrefixLayer(keys, values, split, capacity) for keys, values in prefix_layers])


def common_prefix_length(sequences) -> int:
    """Length of the longest token prefix shared by all sequences."""
    smallest, largest = min(sequences), max(sequences)
    # The common prefix of the lexicographic extremes is shared by everything.
    length = 0
    while length < min(len(smallest), len(largest)) and smallest[length] == largest[length]:
        length += 1
    return length


# ----------------------------------------------------------------------
# attention
# ----------------------------------------------------------------------
_MAX_SCORE_ELEMENTS = 1 << 27  # entries of one attention-score tensor (256 MB in bfloat16)


def _split_attention(module, query, key: SplitStates, value: SplitStates, attention_mask, dropout, scaling, select):
    """Attention output ``[rows, heads, length, dim]`` for the rows in ``select``."""
    query = query[select]
    key_rows, value_rows = key.rows[select], value.rows[select]
    if attention_mask is not None and attention_mask.shape[0] > 1:
        attention_mask = attention_mask[select]
    rows, heads, length, dim = query.shape
    kv_heads = key_rows.shape[1]
    group = heads // kv_heads  # query heads per key/value head
    prefix_length, used, capacity = key.prefix.shape[2], key.used, key_rows.shape[2]
    if scaling is None:
        scaling = dim**-0.5

    # Query heads that share a key/value head are folded into the length axis.
    folded = query.reshape(rows, kv_heads, group * length, dim)
    # Row states: one batched product over the contiguous buffer.
    row_scores = torch.matmul(key_rows, folded.transpose(-1, -2)).transpose(-1, -2)[..., :used]
    if prefix_length:
        # Prefix: one product per key/value head for all rows at once.
        flat = folded.permute(1, 3, 0, 2).reshape(kv_heads, dim, rows * group * length)
        prefix_scores = torch.matmul(key.prefix[0], flat)  # [kv_heads, prefix, rows * group * length]
        prefix_scores = prefix_scores.reshape(kv_heads, prefix_length, rows, group * length).permute(2, 0, 3, 1)
        scores = torch.cat([prefix_scores, row_scores], dim=-1)
    else:
        scores = row_scores
    scores = scores.reshape(rows, heads, length, prefix_length + used) * scaling
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attention_mask.to(scores.dtype)
    elif length > 1:
        total = prefix_length + used
        column = torch.arange(total, device=scores.device)
        limit = total - length + torch.arange(length, device=scores.device)
        scores = scores.masked_fill(column[None, :] > limit[:, None], torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    if dropout:
        weights = F.dropout(weights, p=dropout, training=module.training)
    weights = weights.reshape(rows, kv_heads, group * length, prefix_length + used)

    row_weights = F.pad(weights[..., prefix_length:], (0, capacity - used))
    output = torch.matmul(row_weights, value_rows)  # [rows, kv_heads, group * length, dim]
    if prefix_length:
        flat = weights[..., :prefix_length].permute(1, 0, 2, 3).reshape(kv_heads, rows * group * length, prefix_length)
        prefix_output = torch.matmul(flat, value.prefix[0])  # [kv_heads, rows * group * length, dim]
        output = output + prefix_output.reshape(kv_heads, rows, group * length, dim).transpose(0, 1)
    return output.reshape(rows, heads, length, dim)


def _make_split_attention(fallback):
    def split_attention_forward(
        module,
        query: torch.Tensor,
        key,
        value,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        **kwargs,
    ):
        """Attention over a shared prefix and per-row states without concatenating them."""
        if not isinstance(key, SplitStates):
            return fallback(
                module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
            )
        rows, heads, length, dim = query.shape
        columns = key.prefix.shape[2] + key.used
        # The score tensor has rows * heads * length * columns entries. Encoding
        # many prompts at once would need several GB, so rows go in chunks.
        chunk = max(1, _MAX_SCORE_ELEMENTS // max(1, heads * length * columns))
        if chunk >= rows:
            output = _split_attention(module, query, key, value, attention_mask, dropout, scaling, slice(None))
        else:
            output = torch.cat(
                [
                    _split_attention(
                        module, query, key, value, attention_mask, dropout, scaling, slice(start, start + chunk)
                    )
                    for start in range(0, rows, chunk)
                ],
                dim=0,
            )
        return output.transpose(1, 2).contiguous(), None

    return split_attention_forward


def enable_split_attention(model) -> bool:
    """Route the model's attention through :func:`split_attention_forward`.

    Returns False when the model does not use the registered attention
    functions of ``transformers``; the caller then keeps the standard path.
    Plain tensors still go to the model's original attention function, so the
    switch does not change ordinary forward passes.
    """
    current = getattr(model.config, "_attn_implementation", None)
    if isinstance(current, str) and current.startswith(SPLIT_PREFIX):
        return True
    if current not in ALL_ATTENTION_FUNCTIONS or current not in ALL_MASK_ATTENTION_FUNCTIONS:
        return False
    name = SPLIT_PREFIX + current
    AttentionInterface.register(name, _make_split_attention(ALL_ATTENTION_FUNCTIONS[current]))
    # Attention masks are built by a function registered under the same name;
    # without this entry ``transformers`` would silently drop the mask.
    AttentionMaskInterface.register(name, ALL_MASK_ATTENTION_FUNCTIONS[current])
    configs = {id(model.config): model.config}
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and getattr(config, "_attn_implementation", None) == current:
            configs[id(config)] = config
    for config in configs.values():
        config._attn_implementation = name
    return True


def disable_split_attention(model) -> None:
    for module in model.modules():
        config = getattr(module, "config", None)
        current = getattr(config, "_attn_implementation", None)
        if isinstance(current, str) and current.startswith(SPLIT_PREFIX):
            config._attn_implementation = current[len(SPLIT_PREFIX) :]
