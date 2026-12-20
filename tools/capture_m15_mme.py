#!/usr/bin/env python3
"""Capture Gaudi2 MME hardware descriptors for Muse-Glimmer-1.5-30B + DFlash2-b16 into tools/mme_descs_m15/."""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "g2e_capture_mme")
OUT = os.path.join(ROOT, "tools", "mme_descs_m15")

SPECS = []

# 1. Target 52L Dense FP8 projections (H=6656, F=19968, QKVG=8704, O=4096->6656)
#    Decode/Verify: T=1, 4, 8, 16; Prefill: T=16..4096
for T, p in [(1, "d1_"), (4, "b4_"), (8, "b8_"), (16, "v16_")] + [
    (t, f"pf{t}_") for t in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
]:
    sT = str(T)
    SPECS += [
        (p + "qkvg_f8", ["f8", "bf16", sT, "6656",  "8704"]),
        (p + "o_f8",    ["f8", "bf16", sT, "4096",  "6656"]),
        (p + "gu_f8",   ["f8", "bf16", sT, "6656",  "39936"]),
        (p + "dn_f8",   ["f8", "bf16", sT, "19968", "6656"]),
        # Optional BF16 fallback/KV-BF16 shapes:
        (p + "qg_f8",   ["f8", "bf16", sT, "6656",  "8192"]),
        (p + "kv_bf16", ["bf16", "bf16", sT, "6656", "512"]),
    ]

# Target LM Head (V=202048, H=6656)
for T, p in [(1, "d1_"), (4, "b4_"), (8, "b8_"), (16, "v16_"), (15, "df2_15_")]:
    sT = str(T)
    SPECS += [
        (p + "lmhead_bf16", ["bf16", "f32", sT, "6656", "202048"]),
        (p + "lmhead_f8",   ["f8",   "f32", sT, "6656", "202048"]),
    ]

# 2. Target GQA 16:1 Attention 2D GEMMs (paired across MME 0 & MME 1 via add_mme_pair -> works for ANY KV cap up to 1M!)
for T in (1, 4, 8, 16):
    M = 16 * T
    for S in (128, 256, 512, 1024, 2048):
        SPECS += [
            (f"a{T}_qk_{S}", ["bf16", "bf16", str(M), "128", str(S), "0", "1"]),
            (f"a{T}_pv_{S}", ["bf16", "bf16", str(M), str(S), "128", "0", "0"]),
        ]

# Prefill tiled attention (QT=16 -> 256 rows, QT=32 -> 512 rows, QT=64 -> 1024 rows)
for QT in (16, 32, 64):
    M = 16 * QT
    for S in (256, 512, 1024, 2048):
        SPECS += [
            (f"pa{QT}_qk_{S}", ["bf16", "bf16", str(M), "128", str(S), "0", "1"]),
            (f"pa{QT}_pv_{S}", ["bf16", "bf16", str(M), str(S), "128", "0", "0"]),
        ]

# 3. DFlash2-b16 assistant (5L, H=6656, F=19968, NH=32, KV=8, D=128, G=4, ctx_kv=10240, fc_in=33280)
for T in (1, 16, 64, 256, 512, 2048):
    sT = str(T)
    SPECS += [
        (f"df2_fc_{T}_bf16",     ["bf16", "bf16", sT, "33280", "6656"]),
        (f"df2_fc_{T}_f8",       ["f8",   "bf16", sT, "33280", "6656"]),
        (f"df2_ctx_kv_{T}_bf16", ["bf16", "bf16", sT, "6656",  "10240"]),
        (f"df2_ctx_kv_{T}_f8",   ["f8",   "bf16", sT, "6656",  "10240"]),
    ]

SPECS += [
    ("df2_conv_kp_16",  ["bf16", "bf16", "16", "6656", "1664"]),
    ("df2_qkv_16_bf16", ["bf16", "bf16", "16", "6656", "6144"]),
    ("df2_qkv_16_f8",   ["f8",   "bf16", "16", "6656", "6144"]),
    ("df2_o_16_bf16",   ["bf16", "bf16", "16", "4096", "6656"]),
    ("df2_o_16_f8",     ["f8",   "bf16", "16", "4096", "6656"]),
    ("df2_gu_16_bf16",  ["bf16", "bf16", "16", "6656", "39936"]),
    ("df2_gu_16_f8",    ["f8",   "bf16", "16", "6656", "39936"]),
    ("df2_dn_16_bf16",  ["bf16", "bf16", "16", "19968", "6656"]),
    ("df2_dn_16_f8",    ["f8",   "bf16", "16", "19968", "6656"]),
    ("df2_hproj_15",    ["bf16", "bf16", "15", "6656", "256"]),
]
# DFlash2 attention (2D per KV head paired across MME 0 & 1 + S=16 block tile, B=8 KV heads, G=4 -> M=4*16=64, D=128)
for S in (16, 128, 256, 512, 1024, 2048):
    SPECS += [
        (f"df2_qk16_{S}", ["bf16", "bf16", "64", "128", str(S), "0", "1"]),
        (f"df2_pv16_{S}", ["bf16", "bf16", "64", str(S), "128", "0", "0"]),
    ]

# Deduplicate while keeping order
seen = set()
dedup = []
for name, args in SPECS:
    if name not in seen:
        seen.add(name)
        dedup.append((name, args))
SPECS = dedup

os.makedirs(OUT, exist_ok=True)
TMP_LOGS = "/tmp/habana_logs_m15_cap"
print(f"Capturing {len(SPECS)} Muse-Glimmer-1.5 MME descriptor templates into {OUT} ...", flush=True)
for idx, (name, args) in enumerate(SPECS, 1):
    dst = os.path.join(OUT, name)
    if os.path.isdir(dst) and any(f.endswith(".txt") for f in os.listdir(dst)):
        continue
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    if os.path.isdir(TMP_LOGS):
        shutil.rmtree(TMP_LOGS)
    os.makedirs(TMP_LOGS, exist_ok=True)
    env = os.environ.copy()
    env["HABANA_LOGS"] = TMP_LOGS
    env["ENABLE_EXPERIMENTAL_FLAGS"] = "true"
    env["PRINT_MME_DESCRIPTORS"] = "1"
    env["LOG_LEVEL_ALL"] = "0"
    env["SRAM_SLICER_MAX_CAPACITY_BYTES"] = "0"
    env["ENABLE_LAYERED_PIPELINE_BRAIN"] = "false"
    env["G2E_RECIPE_CACHE"] = ""
    r = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL [{idx}/{len(SPECS)}] {name}: {r.stdout} {r.stderr}", flush=True)
        sys.exit(1)
    mme_dir = os.path.join(TMP_LOGS, "mme_debug")
    txts = sorted(f for f in os.listdir(mme_dir) if f.startswith("act_") and f.endswith(".txt")) if os.path.isdir(mme_dir) else []
    for f in txts:
        shutil.copy2(os.path.join(mme_dir, f), os.path.join(dst, f))
    print(f"  [{idx:3d}/{len(SPECS)}] OK {name:24s}: {len(txts)} descs | {r.stdout.strip()}", flush=True)
if os.path.isdir(TMP_LOGS):
    shutil.rmtree(TMP_LOGS)
print(f"ALL {len(SPECS)} MUSE-GLIMMER-1.5 MME DESCRIPTORS CAPTURED!", flush=True)
