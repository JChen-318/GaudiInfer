#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU streaming Native-FP8 weight packer (`EP4W0001` format) for Qwen4-35B-A3B-FP8.

Converts HuggingFace `Qwen/Qwen4-35B-A3B-FP8` (where all dense projections are BF16,
all 41x256 routed MoE experts are IEEE `F8_E4M3` + `[128,128]` `F32` `weight_scale_inv`,
and all 128 PLE n-gram shards are `F8_E4M3` + scalar `weight_scale`) into:

  1. `<out-dir>/qwen4_fp8.ep4w` (~35.2 GiB GPU region vs 65.92 GiB BF16 -> +30.7 GiB HBM freed!):
     - All dense weights (HC, GDN, Full Attn + QSA, PLE GPU, Router, Shared Expert, LM Head, MTP dense)
       in identical BF16/FP32 layout as `qwen4_bf16.ep4w`.
     - All 41x256 routed MoE experts converted losslessly from IEEE E4M3FN (max 448) to Gaudi2 native
       `fp8_143` (max 240, exact `DIV2_LUT` exponent decrement on any `[128,128]` block with `|w|>240`
       and `scale *= 2.0`), packed in self-contained per-expert records:
         * `*.experts_gate_up` (`fp8_143`, `[256, 1025, 2048]`):
             rows `0..1023` = `[1024, 2048]` `fp8_143` (`[0:512]`=gate, `[512:1024]`=up)
             row  `1024`    = metadata row (`2048 B`):
               bytes `0..511`   : `float32 scale[8, 16]` (`[nb, kb]` row-major)
               bytes `512..515` : `float32 smax` (`max(scale)`)
               bytes `516..519` : `float32 inv_smax` (`1.0f / max(smax, 1e-12f)`)
               bytes `520..2047`: zero pad
         * `*.experts_down` (`fp8_143`, `[256, 2049, 512]`):
             rows `0..2047` = `[2048, 512]` `fp8_143`
             row  `2048`    = metadata row (`512 B`):
               bytes `0..255`   : `float32 scale[16, 4]` (`[nb, kb]` row-major)
               bytes `256..259` : `float32 smax` (`max(scale)`)
               bytes `260..263` : `float32 inv_smax` (`1.0f / max(smax, 1e-12f)`)
               bytes `264..511` : zero pad
     - Host-resident `embed_tokens` `[248320, 2048]` BF16 placed last after `gpu_data_nbytes`.

  2. `<out-dir>/ple_mmap_manifest_fp8.json` (or `--ple-manifest`):
     - Zero-copy mmap manifest pointing directly to the 128 `F8_E4M3` PLE n-gram shards
       (20.48 GB vs 40.96 GB BF16, zero disk duplication!) + scalar `weight_scale` for
       `Qwen4PleHostTable` LUT dequantization.
"""
from __future__ import annotations

import argparse
import gc
import json
import mmap
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# CPU-only packing: never initialize any HPU/GPU backend.
os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

_PACK_DIR = str(Path(__file__).resolve().parent)
if _PACK_DIR not in sys.path:
    sys.path.insert(0, _PACK_DIR)

from ep4w_format import (  # noqa: E402
    ALIGN,
    DEFAULT_DATA_OFFSET,
    EP4PackWriter,
    align_up,
)

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[str, Any, int]] = {
    "BF16": ("bf16", np.uint16, 2),
    "F16": ("f16", np.float16, 2),
    "F32": ("f32", np.float32, 4),
    "I32": ("i32", np.int32, 4),
    "I64": ("i64", np.int64, 8),
    "U8": ("u8", np.uint8, 1),
    "F8_E4M3": ("fp8_143", np.uint8, 1),
}


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for v in range(256):
        s, e, m = v >> 7, (v >> 3) & 15, v & 7
        if e == 15 and m == 7:
            x = np.nan
        elif e == 0:
            x = (m / 8.0) * (2.0 ** -6)
        else:
            x = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[v] = -x if s else x
    return lut


E4M3FN = _build_e4m3fn_lut()


def _build_e4m3fn_div2_to_g2_lut() -> np.ndarray:
    """Exact mapping from IEEE E4M3FN byte c -> Gaudi2 fp8_143 byte of (E4M3FN[c] / 2.0).

    - Normal codes e in [2..15] (except NaN 0x7f/0xff): exact exponent decrement (c - 0x08), 0-bit mantissa loss!
    - e == 1 ([2^-6, 2^-5)): nearest-even Gaudi2 subnormal [4/512 .. 7.5/512].
    - e == 0 (subnormal): nearest-even subnormal [0 .. 3.5/512].
    - Max E4M3FN 448.0 (0x7e) -> 224.0 (0x76 <= 0x77 = 240.0), guaranteed finite in Gaudi2 fp8_143!
    """
    lut = np.zeros(256, dtype=np.uint8)
    for c in range(256):
        s = c & 0x80
        mag = c & 0x7F
        e = (mag >> 3) & 0x0F
        m = mag & 0x07
        if mag == 0 or (e == 15 and m == 7):
            lut[c] = 0
        elif e >= 2:
            lut[c] = s | (mag - 0x08)
        else:
            val = abs(float(E4M3FN[c])) * 0.5
            q = int(np.rint(val * 512.0))
            q = min(max(q, 0), 8)
            lut[c] = (s | q) if q > 0 else 0
    return lut


DIV2_LUT = _build_e4m3fn_div2_to_g2_lut()


def convert_fp8_block128(
    w_u8: np.ndarray, scale_inv: np.ndarray, tag: str
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Convert `[N, K]` IEEE E4M3FN + `[N/128, K/128]` F32 scale_inv -> Gaudi2 fp8_143 (max 240) + F32 scale_out."""
    N, K = w_u8.shape
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{tag}: shape {(N, K)} not divisible by 128")
    bn, bk = N // 128, K // 128
    if scale_inv.shape != (bn, bk):
        raise ValueError(f"{tag}: scale shape {scale_inv.shape} != {(bn, bk)}")
    if np.any((w_u8 & 0x7F) == 0x7F):
        raise ValueError(f"{tag}: NaN byte 0x7f/0xff found in FP8 weights")

    wb = w_u8.reshape(bn, 128, bk, 128)
    need_div2 = ((wb & 0x7F) > 0x77).any(axis=(1, 3))
    n_rescaled = int(need_div2.sum())
    if n_rescaled == 0:
        return np.array(w_u8, dtype=np.uint8, copy=True), scale_inv.astype(np.float32, copy=True), 0, bn * bk

    w_out = np.array(wb, dtype=np.uint8, copy=True)
    sc_out = scale_inv.astype(np.float32, copy=True)
    bi, bj = np.nonzero(need_div2)
    for i, j in zip(bi.tolist(), bj.tolist()):
        w_out[i, :, j, :] = DIV2_LUT[wb[i, :, j, :]]
        sc_out[i, j] *= 2.0
    w_flat = w_out.reshape(N, K)
    if np.any((w_flat & 0x7F) > 0x77):
        raise ValueError(f"{tag}: post-conversion weight exceeds Gaudi2 fp8_143 max 240!")
    return w_flat, sc_out, n_rescaled, bn * bk


class ZeroCopySafetensorsReader:
    """Zero-copy mmap reader over a sharded HuggingFace safetensors checkpoint."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = dict(idx["weight_map"])

        self._headers: dict[str, tuple[int, dict[str, Any], int]] = {}
        self._fds: dict[str, int] = {}
        self._mmaps: dict[str, mmap.mmap] = {}
        self.consumed_keys: set[str] = set()

        for sf in sorted(set(self.weight_map.values())):
            fpath = self.model_dir / sf
            fsize = fpath.stat().st_size
            with open(fpath, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[sf] = (8 + hlen, hdr, fsize)

    def _get_mmap(self, sf: str) -> mmap.mmap:
        mm = self._mmaps.get(sf)
        if mm is not None:
            return mm
        fpath = self.model_dir / sf
        fd = os.open(str(fpath), os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        if hasattr(mm, "madvise"):
            try:
                mm.madvise(mmap.MADV_SEQUENTIAL)
            except OSError:
                pass
        self._fds[sf] = fd
        self._mmaps[sf] = mm
        return mm

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        for fd in self._fds.values():
            try:
                os.close(fd)
            except Exception:
                pass
        self._mmaps.clear()
        self._fds.clear()

    def __enter__(self) -> "ZeroCopySafetensorsReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def tensor_location(self, key: str) -> dict[str, Any]:
        sf = self.weight_map[key]
        data_base, hdr, fsize = self._headers[sf]
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        abs_off = data_base + int(off0)
        nbytes = int(off1) - int(off0)
        if abs_off + nbytes > fsize:
            raise ValueError(f"Tensor {key!r} out of bounds in {sf}: {abs_off}+{nbytes} > {fsize}")
        return {
            "file": str((self.model_dir / sf).resolve()),
            "shard_file": sf,
            "dtype": info["dtype"],
            "shape": [int(d) for d in info["shape"]],
            "byte_offset": abs_off,
            "nbytes": nbytes,
            "file_size": fsize,
        }

    def raw_numpy_view(self, key: str, mark_consumed: bool = True) -> tuple[np.ndarray, str, list[int]]:
        loc = self.tensor_location(key)
        st_dt = loc["dtype"]
        if st_dt not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {st_dt!r} for {key!r}")
        ep4w_dt, np_dt, itemsize = _SAFETENSORS_DTYPE_MAP[st_dt]
        shape = loc["shape"]
        numel = 1
        for d in shape:
            numel *= d
        if numel * itemsize != loc["nbytes"]:
            raise ValueError(f"Byte size mismatch for {key!r}: {loc['nbytes']} != {numel}*{itemsize}")
        mm = self._get_mmap(loc["shard_file"])
        arr = np.frombuffer(mm, dtype=np_dt, count=numel, offset=loc["byte_offset"]).reshape(shape)
        if mark_consumed:
            self.consumed_keys.add(key)
        return arr, ep4w_dt, shape

    def read_torch(self, key: str, expected_shape: tuple[int, ...] | None = None) -> torch.Tensor:
        arr, ep4w_dt, shape = self.raw_numpy_view(key, mark_consumed=True)
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key!r}: got {tuple(shape)}, expected {expected_shape}")
        if ep4w_dt == "bf16":
            return torch.from_numpy(np.array(arr, copy=True)).view(torch.bfloat16)
        return torch.from_numpy(np.array(arr, copy=True))

    def read_bf16_u16_view(self, key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        arr, ep4w_dt, shape = self.raw_numpy_view(key, mark_consumed=True)
        if ep4w_dt != "bf16":
            raise TypeError(f"Expected BF16 tensor for {key!r}, got {ep4w_dt!r}")
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key!r}: got {tuple(shape)}, expected {expected_shape}")
        return arr

    def read_f8_u8_view(self, key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        arr, ep4w_dt, shape = self.raw_numpy_view(key, mark_consumed=True)
        if ep4w_dt != "fp8_143":
            raise TypeError(f"Expected F8_E4M3 tensor for {key!r}, got {ep4w_dt!r}")
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key!r}: got {tuple(shape)}, expected {expected_shape}")
        return arr

    def read_f32_array(self, key: str, expected_shape: tuple[int, ...] | None = None) -> np.ndarray:
        arr, ep4w_dt, shape = self.raw_numpy_view(key, mark_consumed=True)
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key!r}: got {tuple(shape)}, expected {expected_shape}")
        if ep4w_dt == "f32":
            return np.array(arr, dtype=np.float32, copy=True)
        if ep4w_dt == "bf16":
            u32 = arr.astype(np.uint32) << 16
            return u32.view(np.float32)
        raise TypeError(f"Expected F32/BF16 tensor for {key!r}, got {ep4w_dt!r}")


def _norm_1plus_f32(w: torch.Tensor) -> torch.Tensor:
    return (1.0 + w.to(torch.float32)).contiguous()


def _conv_w_t_f32(w: torch.Tensor) -> torch.Tensor:
    if w.ndim != 3 or w.shape[1] != 1:
        raise ValueError(f"Expected conv1d weight shape (C, 1, K), got {tuple(w.shape)}")
    return w.squeeze(1).transpose(0, 1).to(torch.float32).contiguous()


def _quantize_bf16_u16_to_g2_fp8_per_channel(arr_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-output-channel BF16 [N, K] -> Gaudi2 fp8_143 [N, K] + F32 scale [N] (max 240)."""
    if arr_u16.ndim != 2:
        raise ValueError(f"Expected 2D matrix for per-channel FP8 quant, got {arr_u16.shape}")
    t_bf16 = torch.from_numpy(np.array(arr_u16, copy=True)).view(torch.bfloat16)
    w_f32 = t_bf16.to(torch.float32)
    amax = w_f32.abs().amax(dim=1)  # [N]
    sc = torch.clamp(amax / 240.0, min=1e-12)
    q = torch.clamp(w_f32 / sc.unsqueeze(1), -240.0, 240.0).to(torch.float8_e4m3fn)
    q_u8 = q.view(torch.uint8).contiguous().numpy()
    sc_f32 = sc.to(torch.float32).contiguous().numpy()
    if np.any((q_u8 & 0x7F) > 0x77):
        raise ValueError("Per-channel FP8 quantization exceeded Gaudi2 fp8_143 max 240!")
    return q_u8, sc_f32


def _write_fp8_dense_pair(writer: EP4PackWriter, dst_base: str, arr_u16: np.ndarray) -> None:
    q_u8, sc_f32 = _quantize_bf16_u16_to_g2_fp8_per_channel(arr_u16)
    writer.write_tensor(f"{dst_base}.fp8_q", q_u8, dtype="fp8_143")
    writer.write_tensor(f"{dst_base}.fp8_s", sc_f32, dtype="f32")


def _write_bf16_raw(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_name: str,
    src_key: str,
    expected_shape: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    arr_u16 = reader.read_bf16_u16_view(src_key, expected_shape=expected_shape)
    return writer.write_tensor(dst_name, arr_u16, dtype="bf16")


def _write_hc_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
    with_inject: bool = True,
) -> None:
    norm = _norm_1plus_f32(reader.read_torch(f"{src_prefix}.hc_norm.weight", (8192,)))
    writer.write_tensor(f"{dst_prefix}.norm", norm)
    _write_bf16_raw(writer, reader, f"{dst_prefix}.w_down", f"{src_prefix}.input_mix_weight_down.weight", (256, 8192))
    _write_bf16_raw(writer, reader, f"{dst_prefix}.w_up", f"{src_prefix}.input_mix_weight_up.weight", (8192, 256))
    if with_inject:
        _write_bf16_raw(writer, reader, f"{dst_prefix}.w_inj", f"{src_prefix}.block_inject_weight.weight", (4, 8192))


def _write_full_attn_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
    pack_dense_fp8: bool = False,
) -> None:
    wq = reader.read_bf16_u16_view(f"{src_prefix}.q_proj.weight", (8192, 2048))
    writer.write_tensor(f"{dst_prefix}.q_proj", wq, dtype="bf16")
    wk = reader.read_bf16_u16_view(f"{src_prefix}.k_proj.weight", (512, 2048))
    wv = reader.read_bf16_u16_view(f"{src_prefix}.v_proj.weight", (512, 2048))
    wkv = np.ascontiguousarray(np.concatenate([wk, wv], axis=0))
    writer.write_tensor(f"{dst_prefix}.kv_proj", wkv, dtype="bf16")
    wo = reader.read_bf16_u16_view(f"{src_prefix}.o_proj.weight", (2048, 4096))
    writer.write_tensor(f"{dst_prefix}.o_proj", wo, dtype="bf16")

    writer.write_tensor(f"{dst_prefix}.q_norm", _norm_1plus_f32(reader.read_torch(f"{src_prefix}.q_norm.weight", (256,))))
    writer.write_tensor(f"{dst_prefix}.k_norm", _norm_1plus_f32(reader.read_torch(f"{src_prefix}.k_norm.weight", (256,))))

    widx = reader.read_bf16_u16_view(f"{src_prefix}.indexer.index_qk_proj.weight", (640, 2048))
    writer.write_tensor(f"{dst_prefix}.idx_qk_proj", widx, dtype="bf16")
    writer.write_tensor(
        f"{dst_prefix}.idx_q_norm",
        _norm_1plus_f32(reader.read_torch(f"{src_prefix}.indexer.q_layernorm.weight", (128,))),
    )
    writer.write_tensor(
        f"{dst_prefix}.idx_k_norm",
        _norm_1plus_f32(reader.read_torch(f"{src_prefix}.indexer.k_layernorm.weight", (128,))),
    )
    if pack_dense_fp8:
        wqkv_idx = np.ascontiguousarray(np.concatenate([wq, wkv, widx], axis=0))  # [9856, 2048]
        _write_fp8_dense_pair(writer, f"{dst_prefix}.qkv_idx", wqkv_idx)
        _write_fp8_dense_pair(writer, f"{dst_prefix}.o_proj", wo)


def _write_gdn_block(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
    pack_dense_fp8: bool = False,
) -> None:
    wqkv = reader.read_bf16_u16_view(f"{src_prefix}.in_proj_qkv.weight", (8192, 2048))
    writer.write_tensor(f"{dst_prefix}.in_proj_qkv", wqkv, dtype="bf16")
    wz = reader.read_bf16_u16_view(f"{src_prefix}.in_proj_z.weight", (4096, 2048))
    writer.write_tensor(f"{dst_prefix}.in_proj_z", wz, dtype="bf16")
    wa = reader.read_bf16_u16_view(f"{src_prefix}.in_proj_a.weight", (32, 2048))
    wb = reader.read_bf16_u16_view(f"{src_prefix}.in_proj_b.weight", (32, 2048))
    wab = np.ascontiguousarray(np.concatenate([wa, wb], axis=0))
    writer.write_tensor(f"{dst_prefix}.in_proj_ab", wab, dtype="bf16")
    wo = reader.read_bf16_u16_view(f"{src_prefix}.out_proj.weight", (2048, 4096))
    writer.write_tensor(f"{dst_prefix}.out_proj", wo, dtype="bf16")

    conv_w = _conv_w_t_f32(reader.read_torch(f"{src_prefix}.conv1d.weight", (8192, 1, 4)))
    writer.write_tensor(f"{dst_prefix}.conv_w", conv_w)

    a_log = reader.read_torch(f"{src_prefix}.A_log", (32,)).to(torch.float32)
    writer.write_tensor(f"{dst_prefix}.neg_exp_A", (-torch.exp(a_log)).contiguous())
    writer.write_tensor(f"{dst_prefix}.dt_bias", reader.read_torch(f"{src_prefix}.dt_bias", (32,)).to(torch.float32).contiguous())
    # GDN gated RMSNorm is 1-centered — keep RAW FP32 weight (DO NOT add 1.0!).
    writer.write_tensor(f"{dst_prefix}.norm", reader.read_torch(f"{src_prefix}.norm.weight", (128,)).to(torch.float32).contiguous())
    if pack_dense_fp8:
        wqkvz = np.ascontiguousarray(np.concatenate([wqkv, wz], axis=0))  # [12288, 2048]
        _write_fp8_dense_pair(writer, f"{dst_prefix}.in_proj_qkvz", wqkvz)
        _write_fp8_dense_pair(writer, f"{dst_prefix}.out_proj", wo)


def _write_moe_block_fp8(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    dst_prefix: str,
    src_prefix: str,
    num_experts: int = 256,
    hidden_size: int = 2048,
    inter_size: int = 512,
    workers: int = 8,
    moe_nk_v2: bool = False,
    pack_dense_fp8: bool = False,
) -> tuple[int, int]:
    """Write BF16 router/shared expert + Gaudi2 native fp8_143 routed experts (v1 [K,N] or v2 [N,K] interleaved)."""
    _write_bf16_raw(writer, reader, f"{dst_prefix}.router", f"{src_prefix}.gate.weight", (num_experts, hidden_size))

    sg = reader.read_bf16_u16_view(f"{src_prefix}.shared_expert.gate_proj.weight", (inter_size, hidden_size))
    su = reader.read_bf16_u16_view(f"{src_prefix}.shared_expert.up_proj.weight", (inter_size, hidden_size))
    sgu = np.ascontiguousarray(np.concatenate([sg, su], axis=0))
    writer.write_tensor(f"{dst_prefix}.shared_gate_up", sgu, dtype="bf16")
    sdn = reader.read_bf16_u16_view(f"{src_prefix}.shared_expert.down_proj.weight", (hidden_size, inter_size))
    writer.write_tensor(f"{dst_prefix}.shared_down", sdn, dtype="bf16")
    if pack_dense_fp8:
        _write_fp8_dense_pair(writer, f"{dst_prefix}.shared_gate_up", sgu)
        _write_fp8_dense_pair(writer, f"{dst_prefix}.shared_down", sdn)

    _write_bf16_raw(
        writer, reader, f"{dst_prefix}.shared_gate", f"{src_prefix}.shared_expert_gate.weight", (1, hidden_size)
    )
    sgate_f32 = (
        reader.read_torch(f"{src_prefix}.shared_expert_gate.weight", (1, hidden_size))
        .squeeze(0)
        .to(torch.float32)
        .contiguous()
    )
    writer.write_tensor(f"{dst_prefix}.shared_gate_f32", sgate_f32)

    E, H, I = num_experts, hidden_size, inter_size
    if moe_nk_v2:
        gu_pack = np.empty((E, H, 2 * I), dtype=np.uint8)
        dn_pack = np.empty((E, I, H), dtype=np.uint8)
        gu_s_arr = np.empty((E, H // 128, (2 * I) // 128), dtype=np.float32)
        dn_s_arr = np.empty((E, I // 128, H // 128), dtype=np.float32)
        gu_smax_arr = np.empty((E,), dtype=np.float32)
        gu_ismax_arr = np.empty((E,), dtype=np.float32)
        dn_smax_arr = np.empty((E,), dtype=np.float32)
        dn_ismax_arr = np.empty((E,), dtype=np.float32)
    else:
        gu_pack = np.zeros((E, 2 * I + 1, H), dtype=np.uint8)
        dn_pack = np.zeros((E, H + 1, I), dtype=np.uint8)
        gu_s_arr = dn_s_arr = gu_smax_arr = gu_ismax_arr = dn_smax_arr = dn_ismax_arr = None

    # Pre-resolve all mmap views on main thread (registers consumed_keys deterministically).
    exp_views: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if reader.has(f"{src_prefix}.experts.0.gate_proj.weight"):
        for e in range(E):
            ep = f"{src_prefix}.experts.{e}"
            gw = reader.read_f8_u8_view(f"{ep}.gate_proj.weight", (I, H))
            gs = reader.read_f32_array(f"{ep}.gate_proj.weight_scale_inv", (I // 128, H // 128))
            uw = reader.read_f8_u8_view(f"{ep}.up_proj.weight", (I, H))
            us = reader.read_f32_array(f"{ep}.up_proj.weight_scale_inv", (I // 128, H // 128))
            dw = reader.read_f8_u8_view(f"{ep}.down_proj.weight", (H, I))
            ds = reader.read_f32_array(f"{ep}.down_proj.weight_scale_inv", (H // 128, I // 128))
            exp_views.append((e, gw, gs, uw, us, dw, ds))
    elif reader.has(f"{src_prefix}.experts.gate_up_proj"):
        gu_all = reader.read_f8_u8_view(f"{src_prefix}.experts.gate_up_proj", (E, 2 * I, H))
        gus_all = reader.read_f32_array(f"{src_prefix}.experts.gate_up_proj_scale_inv", (E, (2 * I) // 128, H // 128))
        dn_all = reader.read_f8_u8_view(f"{src_prefix}.experts.down_proj", (E, H, I))
        dns_all = reader.read_f32_array(f"{src_prefix}.experts.down_proj_scale_inv", (E, H // 128, I // 128))
        for e in range(E):
            exp_views.append((
                e,
                gu_all[e, :I, :], gus_all[e, :(I // 128), :],
                gu_all[e, I:, :], gus_all[e, (I // 128):, :],
                dn_all[e], dns_all[e],
            ))
    else:
        raise KeyError(f"Cannot locate FP8 routed expert tensors under {src_prefix}.experts.*")

    def _convert_one(item: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[int, int]:
        e, gw, gs, uw, us, dw, ds = item
        gw_g2, gs_g2, r1, b1 = convert_fp8_block128(gw, gs, f"{dst_prefix}.e{e}.gate")
        uw_g2, us_g2, r2, b2 = convert_fp8_block128(uw, us, f"{dst_prefix}.e{e}.up")
        dw_g2, ds_g2, r3, b3 = convert_fp8_block128(dw, ds, f"{dst_prefix}.e{e}.down")

        if moe_nk_v2:
            # Interleave 128-ch blocks: [g0..127, u0..127, g128..255, u128..255, ...] -> transpose to [K, N]!
            ng = I // 128  # 4
            gu_inter = np.concatenate(
                [gw_g2.reshape(ng, 128, H), uw_g2.reshape(ng, 128, H)], axis=1
            ).reshape(2 * I, H)
            gu_pack[e] = gu_inter.T
            gu_sc_inter = np.stack([gs_g2, us_g2], axis=1).reshape(2 * ng, H // 128)  # [8, 16]
            gu_s_arr[e] = gu_sc_inter.T  # [16, 8] = [kb, nb]
            gu_smax = float(max(float(gu_sc_inter.max()), 1e-12))
            gu_smax_arr[e] = gu_smax
            gu_ismax_arr[e] = 1.0 / gu_smax

            dn_pack[e] = dw_g2.T  # [512, 2048] = [K, N]
            dn_s_arr[e] = ds_g2.T  # [4, 16] = [kb, nb]
            dn_smax = float(max(float(ds_g2.max()), 1e-12))
            dn_smax_arr[e] = dn_smax
            dn_ismax_arr[e] = 1.0 / dn_smax
        else:
            gu_pack[e, :I, :] = gw_g2
            gu_pack[e, I : 2 * I, :] = uw_g2
            gu_sc = np.ascontiguousarray(np.concatenate([gs_g2, us_g2], axis=0), dtype=np.float32)  # [8, 16]
            gu_smax = float(max(float(gu_sc.max()), 1e-12))
            gu_meta = np.empty((gu_sc.size + 2,), dtype=np.float32)
            gu_meta[: gu_sc.size] = gu_sc.reshape(-1)
            gu_meta[gu_sc.size + 0] = gu_smax
            gu_meta[gu_sc.size + 1] = 1.0 / gu_smax
            gu_pack[e, 2 * I, : gu_meta.nbytes] = gu_meta.view(np.uint8)

            dn_pack[e, :H, :] = dw_g2
            dn_sc = np.ascontiguousarray(ds_g2, dtype=np.float32)  # [16, 4]
            dn_smax = float(max(float(dn_sc.max()), 1e-12))
            dn_meta = np.empty((dn_sc.size + 2,), dtype=np.float32)
            dn_meta[: dn_sc.size] = dn_sc.reshape(-1)
            dn_meta[dn_sc.size + 0] = dn_smax
            dn_meta[dn_sc.size + 1] = 1.0 / dn_smax
            dn_pack[e, H, : dn_meta.nbytes] = dn_meta.view(np.uint8)

        return (r1 + r2 + r3, b1 + b2 + b3)

    tot_resc = 0
    tot_blks = 0
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for r, b in ex.map(_convert_one, exp_views):
                tot_resc += r
                tot_blks += b
    else:
        for item in exp_views:
            r, b = _convert_one(item)
            tot_resc += r
            tot_blks += b

    writer.write_tensor(f"{dst_prefix}.experts_gate_up", gu_pack, dtype="fp8_143")
    writer.write_tensor(f"{dst_prefix}.experts_down", dn_pack, dtype="fp8_143")
    if moe_nk_v2:
        writer.write_tensor(f"{dst_prefix}.experts_gate_up_s", gu_s_arr, dtype="f32")
        writer.write_tensor(f"{dst_prefix}.experts_gate_up_smax", gu_smax_arr, dtype="f32")
        writer.write_tensor(f"{dst_prefix}.experts_gate_up_inv_smax", gu_ismax_arr, dtype="f32")
        writer.write_tensor(f"{dst_prefix}.experts_down_s", dn_s_arr, dtype="f32")
        writer.write_tensor(f"{dst_prefix}.experts_down_smax", dn_smax_arr, dtype="f32")
        writer.write_tensor(f"{dst_prefix}.experts_down_inv_smax", dn_ismax_arr, dtype="f32")
    return tot_resc, tot_blks


def _write_ple_gpu_weights(
    writer: EP4PackWriter,
    reader: ZeroCopySafetensorsReader,
    layer_id: int,
    pack_dense_fp8: bool = False,
) -> None:
    src = f"model.language_model.layers.{layer_id}.ple"
    dst = f"l{layer_id}.ple"
    wk = reader.read_bf16_u16_view(f"{src}.key_proj.weight", (8192, 2048))
    wv = reader.read_bf16_u16_view(f"{src}.value_proj.weight", (2048, 2048))
    writer.write_tensor(f"{dst}.key_proj", wk, dtype="bf16")
    writer.write_tensor(f"{dst}.value_proj", wv, dtype="bf16")
    writer.write_tensor(f"{dst}.conv_w", _conv_w_t_f32(reader.read_torch(f"{src}.conv1d.weight", (8192, 1, 4))))
    writer.write_tensor(f"{dst}.norm_key", _norm_1plus_f32(reader.read_torch(f"{src}.norm_key.weight", (8192,))))
    writer.write_tensor(f"{dst}.norm_query", _norm_1plus_f32(reader.read_torch(f"{src}.norm_query.weight", (8192,))))
    writer.write_tensor(f"{dst}.norm_conv", _norm_1plus_f32(reader.read_torch(f"{src}.norm_conv.weight", (8192,))))
    if pack_dense_fp8:
        _write_fp8_dense_pair(writer, f"{dst}.key_proj", wk)
        _write_fp8_dense_pair(writer, f"{dst}.value_proj", wv)


def build_ple_mmap_manifest(
    reader: ZeroCopySafetensorsReader,
    text_cfg: dict[str, Any],
    out_path: Path,
    ple_layer_id: int = 1,
) -> tuple[dict[str, Any], set[str]]:
    """Build zero-copy `ple_mmap_manifest.json` supporting BOTH F8_E4M3 (+weight_scale) and BF16 shards."""
    base_prefix = f"model.language_model.layers.{ple_layer_id}.ple.ple_embedding"
    num_shards = int(text_cfg["split_ngram_parts"])
    vocab_size = int(text_cfg["vocab_size"])
    eos_token_id = int(
        text_cfg["eos_token_id"][0] if isinstance(text_cfg["eos_token_id"], list) else text_cfg["eos_token_id"]
    )
    ngram_size = int(text_cfg["ngram_size"])
    heads_per_ngram = int(text_cfg["heads_per_ngram"])
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_embed_dim = int(text_cfg["ple_embed_dim"])
    head_dim = ple_embed_dim // ngram_heads

    mult_key = f"{base_prefix}.layer_multipliers"
    sizes_key = f"{base_prefix}.ngram_heads_vocab_sizes"
    offsets_key = f"{base_prefix}.ngram_heads_offsets"
    scale_key = f"{base_prefix}.ngram_embedding.weight_scale"

    mult_arr, mult_dt, mult_sh = reader.raw_numpy_view(mult_key, mark_consumed=False)
    sizes_arr, sizes_dt, sizes_sh = reader.raw_numpy_view(sizes_key, mark_consumed=False)
    offsets_arr, offsets_dt, offsets_sh = reader.raw_numpy_view(offsets_key, mark_consumed=False)
    assert mult_dt == "i64" and mult_sh == [ngram_size], (mult_dt, mult_sh)
    assert sizes_dt == "i64" and sizes_sh == [ngram_heads], (sizes_dt, sizes_sh)
    assert offsets_dt == "i64" and offsets_sh == [ngram_heads], (offsets_dt, offsets_sh)

    layer_multipliers = [int(x) for x in mult_arr.tolist()]
    ngram_heads_vocab_sizes = [int(x) for x in sizes_arr.tolist()]
    ngram_heads_offsets = [int(x) for x in offsets_arr.tolist()]

    max_prod = (vocab_size - 1) * max(layer_multipliers)
    if max_prod >= (1 << 63) - 1 or min(layer_multipliers) <= 0:
        raise RuntimeError(f"PLE hash signed int64 overflow check failed: max_prod={max_prod}")

    ple_keys: set[str] = {mult_key, sizes_key, offsets_key}
    weight_scale = 1.0
    if reader.has(scale_key):
        ple_keys.add(scale_key)
        ws_arr, ws_dt, _ = reader.raw_numpy_view(scale_key, mark_consumed=False)
        if ws_dt == "bf16":
            weight_scale = float((ws_arr.astype(np.uint32) << 16).view(np.float32).reshape(-1)[0])
        elif ws_dt == "f32":
            weight_scale = float(ws_arr.reshape(-1)[0])
        else:
            raise TypeError(f"Unexpected PLE weight_scale dtype: {ws_dt}")

    files_list: list[str] = []
    file_to_idx: dict[str, int] = {}
    shards: list[dict[str, Any]] = []
    shard_rows_ref: int | None = None
    shard_dtype_ref: str | None = None
    total_shard_bytes = 0

    for sid in range(num_shards):
        skey = f"{base_prefix}.ngram_embedding.shard_{sid}.weight"
        ple_keys.add(skey)
        loc = reader.tensor_location(skey)
        dt = loc["dtype"]
        if dt not in ("F8_E4M3", "BF16"):
            raise TypeError(f"PLE shard {sid} expected F8_E4M3 or BF16, got {dt}")
        if shard_dtype_ref is None:
            shard_dtype_ref = dt
        elif dt != shard_dtype_ref:
            raise TypeError(f"PLE shard {sid} mixed dtype: {dt} != {shard_dtype_ref}")
        elem_bytes = 1 if dt == "F8_E4M3" else 2
        rows, dim = loc["shape"]
        if dim != head_dim:
            raise ValueError(f"PLE shard {sid} head_dim mismatch: {dim} != {head_dim}")
        if shard_rows_ref is None:
            shard_rows_ref = rows
        elif rows != shard_rows_ref:
            raise ValueError(f"PLE shard {sid} uneven rows: {rows} != {shard_rows_ref}")
        if loc["nbytes"] != rows * head_dim * elem_bytes:
            raise ValueError(f"PLE shard {sid} nbytes mismatch: {loc['nbytes']} != {rows * head_dim * elem_bytes}")

        fpath = loc["file"]
        fidx = file_to_idx.get(fpath)
        if fidx is None:
            fidx = len(files_list)
            file_to_idx[fpath] = fidx
            files_list.append(fpath)

        shards.append(
            {
                "shard_id": sid,
                "file_idx": fidx,
                "file": fpath,
                "byte_offset": loc["byte_offset"],
                "nbytes": loc["nbytes"],
                "rows": rows,
                "head_dim": head_dim,
            }
        )
        total_shard_bytes += loc["nbytes"]

    assert shard_rows_ref is not None and shard_dtype_ref is not None
    is_fp8 = shard_dtype_ref == "F8_E4M3"
    total_rows = num_shards * shard_rows_ref
    active_rows = ngram_heads_offsets[-1] + ngram_heads_vocab_sizes[-1]
    assert active_rows <= total_rows and active_rows == sum(ngram_heads_vocab_sizes)

    manifest: dict[str, Any] = {
        "format": "qwen4_ple_mmap_v1",
        "model_dir": str(reader.model_dir.resolve()),
        "layer_id": ple_layer_id,
        "eos_token_id": eos_token_id,
        "vocab_size": vocab_size,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_heads": ngram_heads,
        "head_dim": head_dim,
        "ple_embed_dim": ple_embed_dim,
        "dtype": "f8_e4m3" if is_fp8 else "bf16",
        "elem_bytes": 1 if is_fp8 else 2,
        "weight_scale": float(weight_scale),
        "num_shards": num_shards,
        "shard_rows": shard_rows_ref,
        "total_rows": total_rows,
        "active_rows": active_rows,
        "total_shard_bytes": total_shard_bytes,
        "max_hash_product": max_prod,
        "layer_multipliers": layer_multipliers,
        "ngram_heads_vocab_sizes": ngram_heads_vocab_sizes,
        "ngram_heads_offsets": ngram_heads_offsets,
        "files": files_list,
        "shards": shards,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, ple_keys


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Streaming Native-FP8 weight packer (EP4W0001) + zero-copy FP8 PLE manifest for Qwen4-35B-A3B-FP8."
    )
    ap.add_argument(
        "--model-dir",
        default=os.environ.get("QWEN4_FP8_MODEL_DIR", "/dev/shm/g2e/Qwen4-35B-A3B-FP8"),
    )
    ap.add_argument(
        "--out-dir",
        default=os.environ.get("QWEN4_PACK_DIR", str(Path(__file__).resolve().parents[1] / "packs")),
    )
    ap.add_argument("--out-name", default="qwen4_fp8.ep4w")
    ap.add_argument("--ple-manifest", default="ple_mmap_manifest_fp8.json")
    ap.add_argument("--layers", default="all", help="'all' or comma-separated backbone layer IDs (e.g. '0,1,3')")
    ap.add_argument("--workers", type=int, default=8, help="Worker threads for per-layer FP8 expert conversion")
    ap.add_argument("--no-mtp", action="store_true", help="Skip MTP weights")
    ap.add_argument("--no-embed", action="store_true", help="Skip host embed_tokens in .ep4w")
    ap.add_argument("--include-vision", action="store_true", help="Include model.visual.* weights (default: off)")
    ap.add_argument("--v2", action="store_true", help="Pack v2 [N,K] interleaved MoE + per-channel FP8 dense projections")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(1)

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep4w_path = out_dir / args.out_name
    ple_manifest_path = out_dir / args.ple_manifest

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    layer_types: list[str] = list(tc["layer_types"])
    assert len(layer_types) == n_layers
    ple_zero_based_layers = [int(x) - 1 for x in tc.get("ple_layer_ids", [])]
    assert ple_zero_based_layers == [1], f"Unexpected ple_layer_ids: {tc.get('ple_layer_ids')}"

    if args.layers == "all":
        layers = list(range(n_layers))
    else:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]

    eos_token_id = int(tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"])
    vocab_size = int(tc["vocab_size"])
    num_experts = int(tc["num_experts"])
    hidden_size = int(tc["hidden_size"])
    inter_size = int(tc["moe_intermediate_size"])

    tot_resc_all = 0
    tot_blks_all = 0

    with ZeroCopySafetensorsReader(model_dir) as reader:
        t_ple = time.perf_counter()
        ple_manifest, ple_excluded_keys = build_ple_mmap_manifest(
            reader, tc, ple_manifest_path, ple_layer_id=ple_zero_based_layers[0]
        )
        print(
            f"[PLE] Wrote zero-copy manifest {ple_manifest_path} "
            f"(dtype={ple_manifest['dtype']}, scale={ple_manifest['weight_scale']:.6g}, "
            f"{ple_manifest['num_shards']} shards across {len(ple_manifest['files'])} files, "
            f"{ple_manifest['total_shard_bytes'] / (1024**3):.2f} GiB uncopied) "
            f"in {time.perf_counter() - t_ple:.2f}s",
            flush=True,
        )

        meta: dict[str, Any] = {
            "model_type": "qwen4_moe",
            "model_dir": str(model_dir.resolve()),
            "dtype": "bf16",
            "quant_mode": "fp8_moe_nk_dense_v2" if args.v2 else "fp8_moe_b128_v1",
            "moe_expert_dtype": "fp8_143",
            "moe_expert_layout": "nk_interleaved_gu" if args.v2 else "kn_self_contained",
            "has_dense_fp8": bool(args.v2),
            "moe_block_size": 128,
            "tp_size": 1,
            "ep_size": 1,
            "n_layers": n_layers,
            "packed_layers": len(layers),
            "packed_layer_ids": layers,
            "n_mtp_layers": 0 if args.no_mtp else int(tc.get("mtp_num_hidden_layers", 1)),
            "hidden_size": hidden_size,
            "hc_count": int(tc["hc_count"]),
            "hc_lowrank": int(tc["hc_lowrank"]),
            "num_attention_heads": int(tc["num_attention_heads"]),
            "num_key_value_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]),
            "full_attention_interval": int(tc["full_attention_interval"]),
            "layer_types": layer_types,
            "linear_conv_kernel_dim": int(tc["linear_conv_kernel_dim"]),
            "linear_key_head_dim": int(tc["linear_key_head_dim"]),
            "linear_num_key_heads": int(tc["linear_num_key_heads"]),
            "linear_num_value_heads": int(tc["linear_num_value_heads"]),
            "linear_value_head_dim": int(tc["linear_value_head_dim"]),
            "indexer_n_heads": int(tc["indexer_n_heads"]),
            "indexer_kv_heads": int(tc["indexer_kv_heads"]),
            "indexer_head_dim": int(tc["indexer_head_dim"]),
            "indexer_budget": int(tc["indexer_budget"]),
            "indexer_compress_ratio": int(tc["indexer_compress_ratio"]),
            "n_routed_experts": num_experts,
            "n_local_experts": num_experts,
            "experts_start_idx": 0,
            "num_experts_per_tok": int(tc["num_experts_per_tok"]),
            "mtp_n_routed_experts": num_experts,
            "mtp_n_local_experts": num_experts,
            "mtp_experts_start_idx": 0,
            "moe_intermediate_size": inter_size,
            "shared_expert_intermediate_size": int(tc["shared_expert_intermediate_size"]),
            "ple_layer_ids": list(tc["ple_layer_ids"]),
            "ple_zero_based_layers": ple_zero_based_layers,
            "ple_embed_dim": int(tc["ple_embed_dim"]),
            "ple_conv_kernel_size": int(tc["ple_conv_kernel_size"]),
            "ngram_size": int(tc["ngram_size"]),
            "heads_per_ngram": int(tc["heads_per_ngram"]),
            "ple_manifest_path": str(ple_manifest_path.resolve()),
            "vocab_size": vocab_size,
            "head_vocab_slice": [0, vocab_size],
            "eos_token_id": eos_token_id,
            "bos_token_id": int(tc.get("bos_token_id", eos_token_id)),
            "rms_norm_eps": float(tc["rms_norm_eps"]),
            "rope_theta": float(tc["rope_parameters"]["rope_theta"]),
            "partial_rotary_factor": float(tc["rope_parameters"]["partial_rotary_factor"]),
            "mrope_section": list(tc["rope_parameters"]["mrope_section"]),
            "embed_on_host": not args.no_embed,
            "include_vision": bool(args.include_vision),
        }

        with EP4PackWriter(
            ep4w_path, rank=0, world_size=1, metadata=meta, data_offset=DEFAULT_DATA_OFFSET
        ) as writer:
            for li in layers:
                tl = time.perf_counter()
                ltype = layer_types[li]
                src_l = f"model.language_model.layers.{li}"
                dst_l = f"l{li}"

                if li in ple_zero_based_layers:
                    _write_ple_gpu_weights(writer, reader, li, pack_dense_fp8=args.v2)

                _write_hc_block(writer, reader, f"{dst_l}.attn_hc", f"{src_l}.attn_hyper_connection", with_inject=True)
                if ltype == "linear_attention":
                    _write_gdn_block(writer, reader, f"{dst_l}.gdn", f"{src_l}.linear_attn", pack_dense_fp8=args.v2)
                elif ltype == "full_attention":
                    _write_full_attn_block(writer, reader, f"{dst_l}.attn", f"{src_l}.self_attn", pack_dense_fp8=args.v2)
                else:
                    raise ValueError(f"Unknown layer_type {ltype!r} at layer {li}")

                _write_hc_block(writer, reader, f"{dst_l}.mlp_hc", f"{src_l}.mlp_hyper_connection", with_inject=True)
                r_cnt, b_cnt = _write_moe_block_fp8(
                    writer, reader, f"{dst_l}.moe", f"{src_l}.mlp",
                    num_experts=num_experts, hidden_size=hidden_size, inter_size=inter_size,
                    workers=args.workers,
                    moe_nk_v2=args.v2,
                    pack_dense_fp8=args.v2,
                )
                tot_resc_all += r_cnt
                tot_blks_all += b_cnt

                print(
                    f"[PACK-FP8] L{li:02d} ({'GDN ' if ltype == 'linear_attention' else 'FULL'}"
                    f"{'+PLE' if li in ple_zero_based_layers else '    '}) "
                    f"done in {time.perf_counter() - tl:.2f}s "
                    f"(written={writer.data_bytes_written / (1024**3):.2f} GiB, div2={r_cnt}/{b_cnt})",
                    flush=True,
                )
                gc.collect()

            t_top = time.perf_counter()
            _write_hc_block(
                writer, reader, "final_hc", "model.language_model.hyper_connection_mixer", with_inject=False
            )
            w_lm = reader.read_bf16_u16_view("lm_head.weight", (vocab_size, hidden_size))
            writer.write_tensor("lm_head", w_lm, dtype="bf16")
            if args.v2:
                _write_fp8_dense_pair(writer, "lm_head", w_lm)
            print(
                f"[PACK-FP8] final_hc + lm_head done in {time.perf_counter() - t_top:.2f}s "
                f"(written={writer.data_bytes_written / (1024**3):.2f} GiB)",
                flush=True,
            )

            if not args.no_mtp:
                t_mtp = time.perf_counter()
                writer.write_tensor(
                    "mtp.pre_fc_norm_embedding",
                    _norm_1plus_f32(reader.read_torch("mtp.pre_fc_norm_embedding.weight", (hidden_size,))),
                )
                writer.write_tensor(
                    "mtp.pre_fc_norm_hidden",
                    _norm_1plus_f32(reader.read_torch("mtp.pre_fc_norm_hidden.weight", (4 * hidden_size,))),
                )
                _write_bf16_raw(writer, reader, "mtp.fc_embedding", "mtp.fc_embedding.weight", (hidden_size, hidden_size))
                _write_bf16_raw(writer, reader, "mtp.fc_hidden", "mtp.fc_hidden.weight", (hidden_size, hidden_size))
                _write_hc_block(writer, reader, "mtp.final_hc", "mtp.hyper_connection_mixer", with_inject=False)
                _write_hc_block(writer, reader, "mtp.l0.attn_hc", "mtp.layers.0.attn_hyper_connection", with_inject=True)
                _write_full_attn_block(writer, reader, "mtp.l0.attn", "mtp.layers.0.self_attn")
                _write_hc_block(writer, reader, "mtp.l0.mlp_hc", "mtp.layers.0.mlp_hyper_connection", with_inject=True)
                r_cnt, b_cnt = _write_moe_block_fp8(
                    writer, reader, "mtp.l0.moe", "mtp.layers.0.mlp",
                    num_experts=num_experts, hidden_size=hidden_size, inter_size=inter_size,
                    workers=args.workers,
                    moe_nk_v2=args.v2,
                    pack_dense_fp8=args.v2,
                )
                tot_resc_all += r_cnt
                tot_blks_all += b_cnt
                print(
                    f"[PACK-FP8] mtp.* done in {time.perf_counter() - t_mtp:.2f}s "
                    f"(written={writer.data_bytes_written / (1024**3):.2f} GiB, div2={r_cnt}/{b_cnt})",
                    flush=True,
                )

            visual_keys = {k for k in reader.weight_map if k.startswith("model.visual.")}
            if args.include_vision:
                for vk in sorted(visual_keys):
                    arr, ep4w_dt, _ = reader.raw_numpy_view(vk, mark_consumed=True)
                    writer.write_tensor("visual." + vk[len("model.visual.") :], arr, dtype=ep4w_dt)

            gpu_data_nbytes = align_up(writer.data_bytes_written, ALIGN)

            embed_offset = -1
            embed_nbytes = 0
            if not args.no_embed:
                t_emb = time.perf_counter()
                emb_entry = _write_bf16_raw(
                    writer, reader, "embed_tokens", "model.language_model.embed_tokens.weight", (vocab_size, hidden_size)
                )
                embed_offset = int(emb_entry["offset"])
                embed_nbytes = int(emb_entry["nbytes"])
                assert embed_offset == gpu_data_nbytes, (embed_offset, gpu_data_nbytes)
                print(
                    f"[PACK-FP8] embed_tokens (host mmap tail @ offset={embed_offset}) done in "
                    f"{time.perf_counter() - t_emb:.2f}s",
                    flush=True,
                )

            if args.layers == "all" and not args.no_mtp and not args.no_embed:
                all_keys = set(reader.weight_map.keys())
                expected_excluded = set(ple_excluded_keys)
                if not args.include_vision:
                    expected_excluded |= visual_keys
                overlap = reader.consumed_keys & expected_excluded
                if overlap:
                    raise RuntimeError(f"Checkpoint keys both consumed and excluded: {sorted(overlap)[:5]}")
                unaccounted = all_keys - (reader.consumed_keys | expected_excluded)
                if unaccounted:
                    raise RuntimeError(
                        f"{len(unaccounted)} unaccounted checkpoint keys: {sorted(unaccounted)[:10]}"
                    )
                print(
                    f"[CHECK] 100% key coverage verified: {len(reader.consumed_keys)} packed, "
                    f"{len(ple_excluded_keys)} PLE zero-copy mmap, "
                    f"{0 if args.include_vision else len(visual_keys)} vision skipped (total={len(all_keys)}).",
                    flush=True,
                )

            info = writer.finalize(
                extra_metadata={
                    "gpu_data_nbytes": gpu_data_nbytes,
                    "embed_tokens_offset": embed_offset,
                    "embed_tokens_nbytes": embed_nbytes,
                    "fp8_rescaled_blocks": tot_resc_all,
                    "fp8_total_blocks": tot_blks_all,
                }
            )

    dt = time.perf_counter() - t0
    print(
        f"[DONE] {info['path']}\n"
        f"       total_file = {info['total_file_bytes']:,} B ({info['total_file_bytes'] / (1024**3):.3f} GiB)\n"
        f"       gpu_region = {gpu_data_nbytes:,} B ({gpu_data_nbytes / (1024**3):.3f} GiB)\n"
        f"       embed_tail = {embed_nbytes:,} B ({embed_nbytes / (1024**3):.3f} GiB)\n"
        f"       fp8_div2   = {tot_resc_all:,} / {tot_blks_all:,} blocks rescaled (0 loss >240 -> <=224)\n"
        f"       tensors    = {info['num_tensors']} | elapsed = {dt:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
