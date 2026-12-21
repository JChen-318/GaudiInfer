#!/usr/bin/env python3
"""Capture Gaudi2 MME descriptors for Muse-Glimmer-1.5-30B + DFlash2-b16 and emit the embedded bundle.

The complete SPECS inventory below mirrors `apps/muse15_mme_capture.cpp::make_specs()` (406 template names,
360 unique geometries including deduplicated pa16/a16, v16/pf16 and shared DFlash2 shapes). The standalone
muse15_mme_capture binary performs the Synapse graph compilation, sparse-word + LZSS bundle generation, and
optional Gaudi2 hardware verification (--verify).
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(ROOT, "build", "muse15_mme_capture")
DEFAULT_BUNDLE = os.path.join(ROOT, "include", "g2e", "muse15_mme_bundle.hpp")

SPECS = []


def add(name, in_dtype, out_dtype, M, K, N, ta=0, tb=1):
    SPECS.append((name, [in_dtype, out_dtype, str(M), str(K), str(N), str(ta), str(tb)]))


def build_specs():
    SPECS.clear()

    # 1. Target dense linears: FP8 and BF16 weights across decode + prefill T buckets.
    target_t = [
        (1, "d1_"), (4, "b4_"), (8, "b8_"), (16, "v16_"), (16, "pf16_"), (32, "pf32_"),
        (64, "pf64_"), (128, "pf128_"), (256, "pf256_"), (512, "pf512_"), (1024, "pf1024_"),
        (2048, "pf2048_"), (4096, "pf4096_"),
    ]
    for T, p in target_t:
        add(p + "qkvg_f8", "f8", "bf16", T, 6656, 8704)
        add(p + "qkvg_bf16", "bf16", "bf16", T, 6656, 8704)
        add(p + "qg_f8", "f8", "bf16", T, 6656, 8192)
        add(p + "kv_bf16", "bf16", "bf16", T, 6656, 512)
        add(p + "o_f8", "f8", "bf16", T, 4096, 6656)
        add(p + "o_bf16", "bf16", "bf16", T, 4096, 6656)
        add(p + "gu_f8", "f8", "bf16", T, 6656, 39936)
        add(p + "gu_bf16", "bf16", "bf16", T, 6656, 39936)
        add(p + "dn_f8", "f8", "bf16", T, 19968, 6656)
        add(p + "dn_bf16", "bf16", "bf16", T, 19968, 6656)

    # 2. Target + DFlash2 LM heads.
    for T, p in [(1, "d1_"), (4, "b4_"), (8, "b8_"), (16, "v16_"), (15, "df2_15_")]:
        add(p + "lmhead_bf16", "bf16", "f32", T, 6656, 202048)
        add(p + "lmhead_f8", "f8", "f32", T, 6656, 202048)

    # 3. Target GQA 16:1 attention (BF16 and FP8->BF16), S up to 4096.
    for T in (1, 4, 8, 16):
        M = 16 * T
        for S in (128, 256, 512, 1024, 2048, 4096):
            add(f"a{T}_qk_{S}", "bf16", "bf16", M, 128, S, tb=1)
            add(f"a{T}_pv_{S}", "bf16", "bf16", M, S, 128, tb=0)
            add(f"a{T}_qk_{S}_f8bf", "f8", "bf16", M, 128, S, tb=1)
            add(f"a{T}_pv_{S}_f8bf", "f8", "bf16", M, S, 128, tb=0)

    # 4. Target prefill tiled attention (QT=16..512, S=256..4096).
    for QT in (16, 32, 64, 128, 256, 512):
        M = 16 * QT
        for S in (256, 512, 1024, 2048, 4096):
            add(f"pa{QT}_qk_{S}", "bf16", "bf16", M, 128, S, tb=1)
            add(f"pa{QT}_pv_{S}", "bf16", "bf16", M, S, 128, tb=0)
            add(f"pa{QT}_qk_{S}_f8bf", "f8", "bf16", M, 128, S, tb=1)
            add(f"pa{QT}_pv_{S}_f8bf", "f8", "bf16", M, S, 128, tb=0)

    # 5. DFlash2-b16 context ingest (fc + ctx_kv).
    for T in (1, 16, 64, 256, 512, 1024, 2048):
        add(f"df2_fc_{T}_bf16", "bf16", "bf16", T, 33280, 6656)
        add(f"df2_fc_{T}_f8", "f8", "bf16", T, 33280, 6656)
        add(f"df2_ctx_kv_{T}_bf16", "bf16", "bf16", T, 6656, 10240)
        add(f"df2_ctx_kv_{T}_f8", "f8", "bf16", T, 6656, 10240)

    # 6. DFlash2-b16 backbone B=16 + draft head S=15.
    add("df2_conv_kp_16", "bf16", "bf16", 16, 6656, 1664)
    add("df2_hproj_15", "bf16", "bf16", 15, 6656, 256)
    for nm, K, N in (("qkv", 6656, 6144), ("o", 4096, 6656), ("gu", 6656, 39936), ("dn", 19968, 6656)):
        add(f"df2_{nm}_16_bf16", "bf16", "bf16", 16, K, N)
        add(f"df2_{nm}_16_f8", "f8", "bf16", 16, K, N)

    # 7. DFlash2-b16 attention (M=64, D=128).
    for S in (16, 128, 256, 512, 1024, 2048):
        add(f"df2_qk16_{S}", "bf16", "bf16", 64, 128, S, tb=1)
        add(f"df2_pv16_{S}", "bf16", "bf16", 64, S, 128, tb=0)


build_specs()

seen = set()
for name, _ in SPECS:
    if name in seen:
        raise SystemExit(f"duplicate spec name: {name}")
    seen.add(name)
assert len(SPECS) == 406, f"expected 406 specs, got {len(SPECS)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default=os.environ.get("MUSE15_MME_CAPTURE_BIN", DEFAULT_BIN),
                    help="path to muse15_mme_capture binary")
    ap.add_argument("--emit-bundle", default=DEFAULT_BUNDLE,
                    help="output header path for --capture (default: include/g2e/muse15_mme_bundle.hpp)")
    ap.add_argument("--filter", default="", help="optional capture substring filter (debug only)")
    ap.add_argument("--verify", action="store_true", help="run muse15_mme_capture --verify")
    ap.add_argument("--print-specs", action="store_true", help="print all 406 spec names and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the command without running it")
    args = ap.parse_args()

    if args.print_specs:
        for name, desc in SPECS:
            print(name, " ".join(desc))
        return 0

    bin_path = args.bin
    if not os.path.exists(bin_path) and os.path.exists(os.path.join(ROOT, "build", "muse15_mme_capture")):
        bin_path = os.path.join(ROOT, "build", "muse15_mme_capture")
    cmd = [bin_path]
    if args.verify:
        cmd.append("--verify")
    else:
        cmd += ["--capture", "--emit-bundle", args.emit_bundle]
        if args.filter:
            cmd += ["--filter", args.filter]
    print(f"Specs: {len(SPECS)} template names", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    env = os.environ.copy()
    out_root = env.get("OUT")
    if out_root:
        os.makedirs(os.path.join(out_root, "mme_cap_tmp"), exist_ok=True)
    r = subprocess.run(cmd, env=env)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
