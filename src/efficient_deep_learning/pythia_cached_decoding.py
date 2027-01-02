"""Cached decoding helpers shared by the M2.6 H4 timing recovery.

The helpers here keep cache-interface resolution out of timed loops, support
the transformers v5 ``cache`` API (with legacy fallbacks), provide immutable
cache snapshots for block replay, and implement exact BF16<->FP32 promotion
audits used by the cached-vs-fresh diagnostics.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Mapping

from . import pythia_projection as pp


class PythiaCachedDecodingError(RuntimeError):
    """Explicit failure for cached-decoding compatibility or verification."""


@dataclass(frozen=True)
class BackboneCacheInterface:
    cache_parameter: str | None
    use_cache_parameter: str | None
    accepts_var_kwargs: bool
    parameter_names: tuple[str, ...]
    output_cache_attributes: tuple[str, ...]
    forward_repr: str


_INTERFACE_CACHE: dict[Any, BackboneCacheInterface] = {}


def _interface_key(backbone: Any) -> Any:
    forward = getattr(backbone, "forward", None)
    func = getattr(forward, "__func__", forward)
    try:
        hash(func)
    except Exception:
        func = id(func)
    return (type(backbone), func)


def resolve_backbone_cache_interface(backbone: Any) -> BackboneCacheInterface:
    """Resolve the supported cache/use_cache signature once and memoize it."""
    key = _interface_key(backbone)
    cached = _INTERFACE_CACHE.get(key)
    if cached is not None:
        return cached
    forward = getattr(backbone, "forward", None)
    if forward is None:
        raise PythiaCachedDecodingError("backbone has no forward method")
    signature = inspect.signature(forward)
    parameters = signature.parameters
    parameter_names = tuple(parameters.keys())
    cache_parameter = None
    for candidate in ("cache", "past_key_values", "layer_past"):
        if candidate in parameters:
            cache_parameter = candidate
            break
    accepts_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )
    use_cache_parameter = "use_cache" if "use_cache" in parameters else None
    if use_cache_parameter is None and accepts_var_kwargs and cache_parameter != "layer_past":
        use_cache_parameter = "use_cache"
    interface = BackboneCacheInterface(
        cache_parameter=cache_parameter,
        use_cache_parameter=use_cache_parameter,
        accepts_var_kwargs=bool(accepts_var_kwargs),
        parameter_names=parameter_names,
        output_cache_attributes=("cache", "past_key_values", "layer_past"),
        forward_repr=f"{type(backbone).__name__}.forward{signature}",
    )
    _INTERFACE_CACHE[key] = interface
    return interface


def clear_cache_interface_cache() -> None:
    _INTERFACE_CACHE.clear()


def extract_hidden_states(output: Any) -> Any:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, Mapping) and "last_hidden_state" in output:
        return output["last_hidden_state"]
    if isinstance(output, (tuple, list)):
        if not output:
            raise PythiaCachedDecodingError("empty backbone output")
        return output[0]
    raise PythiaCachedDecodingError("could not extract last_hidden_state from backbone output")


def extract_output_cache(output: Any) -> Any:
    if isinstance(output, Mapping):
        if "cache" in output:
            return output.get("cache")
        for key in ("past_key_values", "layer_past"):
            if key in output and output[key] is not None:
                return output[key]
    elif hasattr(output, "cache"):
        return getattr(output, "cache", None)
    else:
        for attribute in ("past_key_values", "layer_past"):
            candidate = getattr(output, attribute, None)
            if candidate is not None:
                return candidate
    if isinstance(output, (tuple, list)) and len(output) > 1:
        return output[1]
    return None


def call_backbone_cached_with_interface(
    backbone: Any,
    interface: BackboneCacheInterface,
    input_ids: Any,
    attention_mask: Any,
    past_key_values: Any = None,
    *,
    use_cache: bool,
) -> tuple[Any, Any]:
    """Call backbone using a pre-resolved interface; returns (hidden, new_cache)."""
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if interface.use_cache_parameter is not None:
        kwargs[interface.use_cache_parameter] = use_cache
    if interface.cache_parameter is not None:
        kwargs[interface.cache_parameter] = past_key_values
    elif past_key_values is not None:
        raise PythiaCachedDecodingError(
            "backbone forward accepts no cache parameter; "
            f"signature parameters={list(interface.parameter_names)}"
        )
    elif interface.accepts_var_kwargs and use_cache:
        # Legacy fallback for backbones that only accept **kwargs.
        kwargs["past_key_values"] = past_key_values
    output = backbone(**kwargs)
    hidden = extract_hidden_states(output)
    new_past = extract_output_cache(output)
    return hidden, new_past


def call_backbone_cached(
    backbone: Any,
    input_ids: Any,
    attention_mask: Any,
    past_key_values: Any = None,
    *,
    use_cache: bool,
) -> tuple[Any, Any]:
    """Production H4 backbone cache helper (signature memoized)."""
    interface = resolve_backbone_cache_interface(backbone)
    return call_backbone_cached_with_interface(
        backbone,
        interface,
        input_ids,
        attention_mask,
        past_key_values,
        use_cache=use_cache,
    )


def last_token_logits(head: Any, hidden_states: Any, torch: Any) -> Any:
    if hidden_states.ndim != 3:
        raise PythiaCachedDecodingError("hidden states must be 3D")
    return torch.nn.functional.linear(hidden_states[:, -1:, :], head.weight, head.bias)


def cache_type_name(past_key_values: Any) -> str:
    if past_key_values is None:
        return "None"
    return type(past_key_values).__name__


def _layer_length(layer: Any) -> int:
    if layer is None:
        return 0
    getter = getattr(layer, "get_seq_length", None)
    if callable(getter):
        try:
            value = getter()
            return int(value)
        except TypeError:
            try:
                value = getter(0)
                return int(value)
            except Exception:
                pass
        except Exception:
            pass
    if isinstance(layer, (tuple, list)) and layer:
        first = layer[0]
        if hasattr(first, "shape"):
            return int(first.shape[-2])
    if hasattr(layer, "shape"):
        return int(layer.shape[-2])
    for attr in ("keys", "key_cache", "key_states"):
        value = getattr(layer, attr, None)
        if hasattr(value, "shape"):
            return int(value.shape[-2])
    return 0


def get_cache_lengths_per_layer(past_key_values: Any) -> list[int]:
    """Return per-layer cache lengths for transformers v5 Cache, legacy tuples or None."""
    if past_key_values is None:
        return []
    layers = getattr(past_key_values, "layers", None)
    if layers is not None and not isinstance(layers, Mapping):
        try:
            return [_layer_length(layer) for layer in layers]
        except TypeError:
            pass
    getter = getattr(past_key_values, "get_seq_length", None)
    if callable(getter):
        for args in ((), (0,)):
            try:
                value = getter(*args)
                if value is not None:
                    return [int(value)]
            except Exception:
                pass
    key_cache = getattr(past_key_values, "key_cache", None)
    if isinstance(key_cache, (list, tuple)) and key_cache:
        return [int(t.shape[-2]) for t in key_cache if hasattr(t, "shape")]
    if isinstance(past_key_values, (tuple, list)):
        if past_key_values and not hasattr(past_key_values[0], "shape") and isinstance(
            past_key_values[0], (tuple, list)
        ):
            return [_layer_length(layer) for layer in past_key_values]
        if past_key_values and hasattr(past_key_values[0], "shape"):
            return [int(past_key_values[0].shape[-2])]
    return []


def get_cache_length(past_key_values: Any) -> int | None:
    lengths = get_cache_lengths_per_layer(past_key_values)
    if not lengths:
        return 0 if past_key_values is None else None
    return int(lengths[0])


def cache_layer_tensors(past_key_values: Any) -> list[tuple[Any, Any]]:
    """Extract read-only (keys, values) tensors per layer for diagnostics/snapshots."""
    if past_key_values is None:
        return []
    result: list[tuple[Any, Any]] = []
    layers = getattr(past_key_values, "layers", None)
    if layers is not None and not isinstance(layers, Mapping):
        for layer in layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is None:
                keys = getattr(layer, "key_cache", None)
            if values is None:
                values = getattr(layer, "value_cache", None)
            if keys is None and isinstance(layer, (tuple, list)) and len(layer) >= 2:
                keys, values = layer[0], layer[1]
            result.append((keys, values))
        return result
    if isinstance(past_key_values, (tuple, list)):
        if past_key_values and isinstance(past_key_values[0], (tuple, list)):
            for layer in past_key_values:
                if len(layer) >= 2:
                    result.append((layer[0], layer[1]))
            return result
        if len(past_key_values) >= 2 and hasattr(past_key_values[0], "shape"):
            return [(past_key_values[0], past_key_values[1])]
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if isinstance(key_cache, (list, tuple)):
        values = value_cache if isinstance(value_cache, (list, tuple)) else [None] * len(key_cache)
        return list(zip(key_cache, values))
    return result


class ImmutableCacheSnapshot:
    """Non-mutating cache view for block replay (returns concatenated K/V per call)."""

    def __init__(self, layer_tensors: list[tuple[Any, Any]]) -> None:
        self._layer_tensors = list(layer_tensors)

    def __len__(self) -> int:
        return len(self._layer_tensors)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        idx = int(layer_idx or 0)
        if idx < 0 or idx >= len(self._layer_tensors):
            return 0
        keys = self._layer_tensors[idx][0]
        if keys is None:
            return 0
        return int(keys.shape[-2])

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + int(query_length), 0

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        torch = pp._torch()
        idx = 0 if layer_idx is None else int(layer_idx)
        if idx < 0 or idx >= len(self._layer_tensors):
            return key_states, value_states
        old_keys, old_values = self._layer_tensors[idx]
        if old_keys is None or old_values is None:
            return key_states, value_states
        new_keys = torch.cat([old_keys, key_states], dim=-2)
        new_values = torch.cat([old_values, value_states], dim=-2)
        return new_keys, new_values


def make_immutable_cache_snapshot(cache_value: Any) -> Any:
    """Convert a mutable cache object into a non-mutating snapshot when needed."""
    if cache_value is None or isinstance(cache_value, ImmutableCacheSnapshot):
        return cache_value
    if isinstance(cache_value, (tuple, list)):
        # Legacy per-layer (k, v) tuples already concatenate without mutation.
        return cache_value
    has_update = callable(getattr(cache_value, "update", None))
    has_layers = hasattr(cache_value, "layers")
    if (has_update or has_layers) and (
        has_layers
        or callable(getattr(cache_value, "get_seq_length", None))
        or callable(getattr(cache_value, "get_mask_sizes", None))
    ):
        tensors = cache_layer_tensors(cache_value)
        if tensors:
            return ImmutableCacheSnapshot(tensors)
    return cache_value


def snapshot_cache_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    cached_kwargs = dict(kwargs)
    for key in ("cache", "layer_past", "past_key_value", "past_key_values"):
        if key in cached_kwargs and cached_kwargs[key] is not None:
            cached_kwargs[key] = make_immutable_cache_snapshot(cached_kwargs[key])
    return cached_kwargs


def floating_dtype_audit(model: Any) -> dict[str, Any]:
    torch = pp._torch()
    counts: dict[str, int] = {}
    bf16_names: list[str] = []

    def _record(name: str, tensor: Any) -> None:
        if not torch.is_tensor(tensor) or not torch.is_floating_point(tensor):
            return
        key = str(tensor.dtype)
        counts[key] = counts.get(key, 0) + 1
        if tensor.dtype == torch.bfloat16:
            bf16_names.append(name)

    for name, parameter in model.named_parameters():
        _record(f"param:{name}", parameter)
    for name, buffer in model.named_buffers():
        _record(f"buffer:{name}", buffer)
    for name, module in model.named_modules():
        if type(module).__name__ == "_FactoredLinear":
            bias = getattr(module, "bias", None)
            if bias is not None and not isinstance(bias, torch.nn.Parameter):
                _record(f"factored_bias:{name}", bias)
    return {
        "floating_tensor_counts": counts,
        "bf16_floating_tensor_count": len(bf16_names),
        "bf16_floating_tensor_names_first5": bf16_names[:5],
        "all_floating_bfloat16": set(counts.keys()) == {"torch.bfloat16"},
        "all_floating_float32": set(counts.keys()) == {"torch.float32"},
    }


def promote_model_floating_dtype(model: Any, dtype: Any) -> dict[str, Any]:
    """Convert every floating parameter, buffer and factored bias to dtype exactly."""
    torch = pp._torch()
    changed = 0
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point() and parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype)
                changed += 1
        for buffer in model.buffers():
            if buffer.is_floating_point() and buffer.dtype != dtype:
                buffer.data = buffer.data.to(dtype)
                changed += 1
        for module in model.modules():
            if type(module).__name__ == "_FactoredLinear":
                bias = getattr(module, "bias", None)
                if (
                    bias is not None
                    and not isinstance(bias, torch.nn.Parameter)
                    and torch.is_tensor(bias)
                    and bias.is_floating_point()
                    and bias.dtype != dtype
                ):
                    module.bias = bias.to(dtype)
                    changed += 1
    return {"target_dtype": str(dtype), "changed_tensor_count": changed, "audit": floating_dtype_audit(model)}


def enforce_no_bf16_floating_tensors(model: Any, context: str) -> dict[str, Any]:
    torch = pp._torch()
    audit = floating_dtype_audit(model)
    if audit["bf16_floating_tensor_count"] != 0:
        raise PythiaCachedDecodingError(
            f"{context}: BF16 floating tensors remain: {audit['bf16_floating_tensor_names_first5']}"
        )
    return audit


def model_parameter_fingerprint(model: Any) -> dict[str, Any]:
    """Compact deterministic fingerprint of parameter/buffer values (no tensors returned)."""
    torch = pp._torch()
    import hashlib

    digest = hashlib.sha256()
    count = 0
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if not torch.is_tensor(tensor):
            continue
        arr = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(arr.dtype).encode("utf-8"))
        digest.update(str(tuple(arr.shape)).encode("utf-8"))
        digest.update(arr.flatten().view(torch.uint8).numpy().tobytes())
        count += 1
    for name, module in model.named_modules():
        if type(module).__name__ == "_FactoredLinear":
            bias = getattr(module, "bias", None)
            if bias is not None and not isinstance(bias, torch.nn.Parameter) and torch.is_tensor(bias):
                arr = bias.detach().cpu().contiguous()
                digest.update(f"factored_bias:{name}".encode("utf-8"))
                digest.update(str(arr.dtype).encode("utf-8"))
                digest.update(arr.flatten().view(torch.uint8).numpy().tobytes())
                count += 1
    return {"sha256": digest.hexdigest(), "tensor_count": count}


def verify_finite_tensor(tensor: Any, name: str) -> float:
    torch = pp._torch()
    if not torch.is_tensor(tensor):
        raise PythiaCachedDecodingError(f"{name}: expected tensor")
    if not bool(torch.isfinite(tensor).all().item()):
        raise PythiaCachedDecodingError(f"{name}: non-finite values")
    return float(tensor.detach().float().abs().max().item()) if tensor.numel() else 0.0


def record_floating_dtypes(model: Any) -> dict[str, Any]:
    """Record original dtype of every floating parameter, buffer and factored bias."""
    torch = pp._torch()
    mapping: dict[str, Any] = {}
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point():
            mapping[f"param:{name}"] = parameter.dtype
    for name, buffer in model.named_buffers():
        if torch.is_tensor(buffer) and buffer.is_floating_point():
            mapping[f"buffer:{name}"] = buffer.dtype
    for name, module in model.named_modules():
        if type(module).__name__ == "_FactoredLinear":
            bias = getattr(module, "bias", None)
            if (
                bias is not None
                and not isinstance(bias, torch.nn.Parameter)
                and torch.is_tensor(bias)
                and bias.is_floating_point()
            ):
                mapping[f"factored_bias:{name}"] = bias.dtype
    return mapping


def dtype_map_as_strings(dtype_map: Mapping[str, Any]) -> dict[str, str]:
    return {str(key): str(value) for key, value in dtype_map.items()}


def apply_floating_dtypes_from_map(
    model: Any, dtype_map: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply recorded dtypes to matching tensors; preserves original FP32 buffers."""
    torch = pp._torch()
    changed = 0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            key = f"param:{name}"
            target = dtype_map.get(key)
            if target is not None and parameter.is_floating_point() and parameter.dtype != target:
                parameter.data = parameter.data.to(target)
                changed += 1
        for name, buffer in model.named_buffers():
            key = f"buffer:{name}"
            target = dtype_map.get(key)
            if (
                target is not None
                and torch.is_tensor(buffer)
                and buffer.is_floating_point()
                and buffer.dtype != target
            ):
                buffer.data = buffer.data.to(target)
                changed += 1
        for name, module in model.named_modules():
            if type(module).__name__ == "_FactoredLinear":
                key = f"factored_bias:{name}"
                target = dtype_map.get(key)
                bias = getattr(module, "bias", None)
                if (
                    target is not None
                    and bias is not None
                    and not isinstance(bias, torch.nn.Parameter)
                    and torch.is_tensor(bias)
                    and bias.is_floating_point()
                    and bias.dtype != target
                ):
                    module.bias = bias.to(target)
                    changed += 1
    return {"changed_tensor_count": changed, "audit": floating_dtype_audit(model)}


def promote_bf16_tensors_to_float32(
    model: Any, original_dtype_map: Mapping[str, Any]
) -> dict[str, Any]:
    """Promote every BF16 tensor to FP32, leaving originally-FP32 buffers untouched."""
    torch = pp._torch()
    target_map = {
        key: (torch.float32 if value == torch.bfloat16 else value)
        for key, value in original_dtype_map.items()
    }
    result = apply_floating_dtypes_from_map(model, target_map)
    result["target_map"] = dtype_map_as_strings(target_map)
    return result


def restore_floating_dtypes_from_map(
    model: Any, original_dtype_map: Mapping[str, Any]
) -> dict[str, Any]:
    result = apply_floating_dtypes_from_map(model, original_dtype_map)
    result["restored_map"] = dtype_map_as_strings(original_dtype_map)
    return result


def dtype_map_matches(model: Any, original_dtype_map: Mapping[str, Any]) -> bool:
    current = record_floating_dtypes(model)
    if set(current.keys()) != set(original_dtype_map.keys()):
        return False
    return all(current[key] == original_dtype_map[key] for key in current)
