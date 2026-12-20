#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile & ELF-verify Native-FP8 Qwen4 MoE Gaudi2 TPC-C kernels (`bf16/kernels/build_moe_fp8/*.o`).

Outputs (isolated directory, atomic rename):
  bf16/kernels/build_moe_fp8/qwen4_fp8_deq_f8.o
  bf16/kernels/build_moe_fp8/qwen4_fp8_gather_quant.o
  bf16/kernels/build_moe_fp8/qwen4_fp8_swiglu_quant.o
  bf16/kernels/build_moe_fp8/qwen4_fp8_dn_rescale.o
  bf16/kernels/build_moe_fp8/qwen4_fp8_gemv_r1.o
  bf16/kernels/build_moe_fp8/qwen4_fp8_deq_bf16.o
"""
import os
import struct
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KERNELS_DIR = os.path.join(ROOT, "kernels")
OUT_DIR = os.path.join(KERNELS_DIR, "build_moe_fp8")
INC_DIR = os.path.join(ROOT, "runtime")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

TARGETS = [
    ("qwen4_fp8_deq_f8.o",          "qwen4_moe_fp8.c",    ["-DQ4_FP8_KERNEL=1"]),
    ("qwen4_fp8_gather_quant.o",    "qwen4_moe_fp8.c",    ["-DQ4_FP8_KERNEL=2"]),
    ("qwen4_fp8_swiglu_quant.o",    "qwen4_moe_fp8.c",    ["-DQ4_FP8_KERNEL=3"]),
    ("qwen4_fp8_dn_rescale.o",      "qwen4_moe_fp8.c",    ["-DQ4_FP8_KERNEL=4"]),
    ("qwen4_fp8_gemv_r1.o",         "qwen4_moe_fp8.c",    ["-DQ4_FP8_KERNEL=5"]),
    ("qwen4_fp8_deq_bf16.o",        "qwen4_moe_fp8.c",    ["-DQ4_FP8_KERNEL=6"]),
    ("qwen4_fp8_vmoe_dec.o",        "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=1"]),
    ("qwen4_fp8_vmoe_fin.o",        "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=2"]),
    ("qwen4_fp8_deq_f8_nt.o",       "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=3"]),
    ("qwen4_fp8_swiglu_quant_nt.o", "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=4"]),
    ("qwen4_fp8_row_quant.o",       "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=5"]),
    ("qwen4_fp8_col_rescale.o",     "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=6"]),
    ("qwen4_fp8_mega_fin.o",        "qwen4_moe_fp8_v2.c", ["-DQ4_FP8V2_KERNEL=7"]),
    ("qwen4_fp8_sh_swiglu_quant.o", "qwen4_moe_fp8_v2.c",    ["-DQ4_FP8V2_KERNEL=8"]),
    ("qwen4_fp8_vmoe_w13.o",        "qwen4_moe_fp8_v2.c",    ["-DQ4_FP8V2_KERNEL=9"]),
    ("qwen4_fp8_vmoe_w2.o",         "qwen4_moe_fp8_v2.c",    ["-DQ4_FP8V2_KERNEL=10"]),
    ("qwen4_fp8_vmoe_swiglu_red.o", "qwen4_moe_fp8_v2.c",    ["-DQ4_FP8V2_KERNEL=11"]),
    ("qwen4_fp8_row_quant_pad.o",   "qwen4_moe_fp8_v2.c",    ["-DQ4_FP8V2_KERNEL=13"]),
    ("qwen4_fp8_gather_pad.o",      "qwen4_moe_fp8_v2.c",    ["-DQ4_FP8V2_KERNEL=14"]),
    ("qwen4_fp8_hc_dec.o",          "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=1"]),
    ("qwen4_fp8_gdn_conv_dec.o",    "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=2"]),
    ("qwen4_fp8_gdn_dec.o",         "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=3"]),
    ("qwen4_fp8_attn_qkv_dec.o",    "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=4"]),
    ("qwen4_fp8_gdn_dec_2h.o",      "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=5"]),
    ("qwen4_fp8_gdn_out_nq.o",      "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=6"]),
    ("qwen4_fp8_gdn_s2.o",          "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=7"]),
    ("qwen4_fp8_copy_spans256.o",   "qwen4_dense_fp8_dec.c", ["-DQ4_DFP8_KERNEL=8"]),
    ("qwen4_fp8_hc_mk.o",           "qwen4_hc_mk.c",         []),
    ("qwen4_fp8_vmoe_mk.o",         "qwen4_vmoe_mk.c",       []),
    ("qwen4_fp8_gdn_mk.o",          "qwen4_gdn_mk.c",        []),
    ("qwen4_fp8_gdn_ba.o",          "qwen4_gdn_ba.c",        []),
    ("qwen4_fp8_route_1tok.o",      "qwen4_route_1tok.c",    []),
    ("qwen4_fp8_lm_fused.o",        "qwen4_lm_fused.c",      []),
]


def parse_elf_sections(path: str):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"\x7fELF", f"Not ELF: {path}"
    ei_class = data[4]
    if ei_class == 2:
        e_shoff, = struct.unpack_from("<Q", data, 40)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
        fmt = "<IIQQQQIIQQ"
    else:
        e_shoff, = struct.unpack_from("<I", data, 32)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 46)
        fmt = "<IIIIIIIIII"
    shdrs = [struct.unpack_from(fmt, data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    str_off, str_sz = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
    strtab = data[str_off:str_off + str_sz]
    secs = {}
    for sh in shdrs:
        name_off = sh[0]
        end = strtab.find(b"\x00", name_off)
        name = strtab[name_off:end].decode("ascii", errors="replace")
        secs[name] = (sh[4], sh[5], sh[1])
    return data, secs


def verify_elf(path: str, max_text: int = 32768):
    data, secs = parse_elf_sections(path)
    assert ".text" in secs, f"Missing .text in {path}"
    text_sz = secs[".text"][1]
    assert 0 < text_sz < max_text, f".text size {text_sz} out of (0, {max_text}) in {path}"
    assert ".tpc_metadata" in secs, f"Missing .tpc_metadata in {path}"
    md_off, md_sz, _ = secs[".tpc_metadata"]
    md = data[md_off:md_off + md_sz]
    small_vlm = md[4] if len(md) > 4 else -1
    march = md[8] if len(md) > 8 else -1
    num_srfs = md[12] if len(md) > 12 else -1
    assert small_vlm == 0, f"Expected small_vlm == 0, got {small_vlm} in {path}"
    assert march == 4, f"Expected march == 4 (gaudi2), got {march} in {path}"
    out = subprocess.check_output(["readelf", "-Ws", path], text=True)
    found_main = False
    und_syms = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            val, shndx, sym_name = parts[1], parts[6], parts[7]
            if sym_name == "main":
                found_main = (int(val, 16) == 0)
            if shndx == "UND" and sym_name:
                und_syms.append(sym_name)
    assert found_main, f"main not found at 0x0 in {path}"
    assert len(und_syms) == 0, f"Undefined symbols in {path}: {und_syms}"
    return text_sz, small_vlm, march, num_srfs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pid = os.getpid()
    print("=== Building Gaudi2 Native-FP8 MoE TPC-C Kernels ===", flush=True)
    for obj_name, src_name, extra in TARGETS:
        src = os.path.join(KERNELS_DIR, src_name)
        dst = os.path.join(OUT_DIR, obj_name)
        tmp = os.path.join(OUT_DIR, f".{obj_name}.tmp.{pid}")
        cmd = [
            TPC_CLANG, "-march=gaudi2", "-O2", "-Wall", "-Werror",
            f"-I{INC_DIR}", "-c", src, "-o", tmp, *extra,
        ]
        try:
            subprocess.check_call(cmd)
            max_txt = 262144 if obj_name == "qwen4_fp8_vmoe_mk.o" else (
                131072 if obj_name in ("qwen4_fp8_vmoe_dec.o", "qwen4_fp8_hc_mk.o") else (
                65536 if obj_name in ("qwen4_fp8_vmoe_w13.o", "qwen4_fp8_vmoe_w2.o", "qwen4_fp8_gdn_dec.o", "qwen4_fp8_attn_qkv_dec.o", "qwen4_fp8_gdn_mk.o", "qwen4_fp8_lm_fused.o") else 32768
            ))
            text_sz, small_vlm, march, num_srfs = verify_elf(tmp, max_text=max_txt)
            os.replace(tmp, dst)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        print(
            f"  [OK] {obj_name:26s} .text={text_sz:5d} B ({text_sz/1024:5.2f} KiB)  "
            f"small_vlm={small_vlm}  march={march}  srfs={num_srfs}  UND=0",
            flush=True,
        )


if __name__ == "__main__":
    main()
