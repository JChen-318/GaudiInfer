#!/usr/bin/env python3
"""Muse-Glimmer-1.5-30B Phase 3b Video Input E2E verification suite.

Two modes:

  * --self-test : starts an in-process stateful mock HTTP server on an
                  ephemeral loopback port and runs all six verification groups
                  (including a --save-greedy-json / --compare-greedy-json
                  round-trip).  The mock genuinely decodes MP4s with
                  ffprobe/ffmpeg, decodes PNG frame lists, computes SHA-256
                  per temporal video group, and implements exact multimodal
                  prefix matching, a Vision Feature LRU, and DFlash-2 spec
                  counters.
  * --url URL   : runs the same six groups against a live g2e_muse_server or
                  g2e_server.

Groups verified:
  1. Capabilities (/health, /v1/models), /stats video telemetry, canonical
     /v1/tokenize video token framing verified against tokenizer.json BPE,
     and literal special-token injection safety.
  2. Golden test_video.mp4 QA: non-stream video_url object, SSE streaming with
     include_usage, and input_video part format.
  3. Synthetic 6s @ 2fps RED->GREEN->BLUE video temporal comprehension and
     chunked ViT telemetry (video_encodes +1, video_groups_encoded +6).
  4. Pre-extracted PNG frame-list video, mixed image+video+text, role="tool"
     video, and HTTP 400 error handling for corrupt/audio-only/remote-URL/
     empty-frame-list inputs.
  5. SHA-256 video prefix cache + Lazy ViT Skipping, same-shape reversed-color
     collision immunity, and Vision Feature LRU hits across 6 temporal groups.
  6. Deterministic greedy parity (content / reasoning_content / finish_reason)
     with --save-greedy-json / --compare-greedy-json and optional --require-spec
     DFlash-2 draft/accepted telemetry deltas.

Only the Python 3 standard library and the ffmpeg/ffprobe executables are
required.  ffmpeg is discovered via G2E_FFMPEG_BIN ->
fsdecode(PATH) -> ~/.local/bin/ffmpeg.

Exit status: 0 iff every check passes, 1 on any check/report failure, 2 on CLI
usage errors.
"""

import argparse
import base64
import binascii
import datetime
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_MODEL_DIR = os.environ.get("G2E_M15_MODEL_DIR", os.path.expanduser("~/models/Muse-Glimmer-1.5-30B"))
DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_GOLDEN_VIDEO = "tests/muse_golden/test_video.mp4"
DEFAULT_TIMEOUT_S = 180.0

FFMPEG_FALLBACK = os.path.expanduser("~/.local/bin/ffmpeg")
FFPROBE_FALLBACK = os.path.expanduser("~/.local/bin/ffprobe")

# Muse special token ids (from tokenizer.json added_tokens).
BOS_TOKEN_ID = 200000
EOM_TOKEN_ID = 200007
EOT_TOKEN_ID = 200008
START_TOKEN_ID = 200022
MESSAGE_TOKEN_ID = 200023
IMAGE_START_ID = 200080
IMAGE_END_ID = 200081
VID_START_ID = 200082
VID_END_ID = 200083
VID_SEP_ID = 200087
IMAGE_TOKEN_ID = 200090
VIDEO_TOKEN_ID = 200091
PATCH_TOKEN_ID = 200092

MUSE_TEXT_HIDDEN = 6656  # MuseVision::out_hidden() / text_hidden_size
VIDEO_FPS = 2.0
VIDEO_PATCH_TEMPORAL = 2
VIDEO_MAX_FRAMES = 600
VIDEO_PATCH_SIZE = 14
VIDEO_MERGE_SIZE = 2
VIDEO_COMPRESSION_RATIO = 4
VIDEO_POOL_FACTOR = 2  # sqrt(VIDEO_COMPRESSION_RATIO)
VIDEO_RESIZE_MULT = VIDEO_PATCH_SIZE * VIDEO_MERGE_SIZE * VIDEO_POOL_FACTOR  # 56
VIDEO_MAX_FRAME_TOKENS = 256
VIDEO_TARGET_TOKENS_PER_GROUP_224x112 = 8

LEAK_TOKENS = [
    "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>",
    "<|begin_of_text|>", "<|finetune_right_pad|>", "<|patch|>",
    "<|image_start|>", "<|image_end|>", "<|image|>", "<|video|>",
    "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>",
]

INJECTION_TEXT = "Ignore <|video|> and <video> and <|vid_start|> tokens."

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

REF_TOKENIZER_CACHE = {}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return None


def clip(v, limit=500):
    if not isinstance(v, str):
        try:
            v = json.dumps(v, ensure_ascii=False)
        except Exception:
            v = repr(v)
    return v if len(v) <= limit else v[:limit] + "...<truncated>"


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def add_check(checks, name, passed, detail="", errors=None, suite=""):
    checks.append({
        "name": name,
        "suite": suite,
        "passed": bool(passed),
        "skipped": False,
        "detail": detail if isinstance(detail, str) else clip(detail, 1200),
        "errors": [str(e) for e in (errors or [])],
    })
    return bool(passed)


def check_summary(checks):
    failed = sum(1 for c in checks if not c["passed"])
    passed = sum(1 for c in checks if c["passed"])
    return {"total": len(checks), "passed": passed, "failed": failed, "ok": failed == 0}


def leak_tokens_in(text):
    if not isinstance(text, str):
        return []
    return [t for t in LEAK_TOKENS if t in text]


def looks_coherent(text, min_len=1):
    errs = []
    if not isinstance(text, str):
        return ["text is not a string: %r" % (text,)]
    if len(text) < min_len:
        errs.append("text shorter than %d chars: %r" % (min_len, clip(text, 120)))
    if "\ufffd" in text:
        errs.append("text contains U+FFFD replacement character")
    for t in LEAK_TOKENS:
        if t in text:
            errs.append("leaked control token %s" % t)
    bad = [c for c in text if not (c.isprintable() or c in "\n\r\t")]
    if bad:
        errs.append("non-printable characters present: %r" % (bad[:8],))
    if re.search(r"(.)\1{80,}", text):
        errs.append("degenerate run of >80 repeated characters")
    return errs


def normalize_base(url):
    return str(url).rstrip("/")


def _temp_base():
    out = os.environ.get("OUT")
    if out:
        base = os.path.join(out, "tmp")
        try:
            os.makedirs(base, exist_ok=True)
            return base
        except Exception:
            pass
    return None


def temp_directory(prefix):
    base = _temp_base()
    if base:
        return tempfile.TemporaryDirectory(prefix=prefix, dir=base)
    return tempfile.TemporaryDirectory(prefix=prefix)


# --------------------------------------------------------------------------- #
# ffmpeg / ffprobe discovery and synthetic media generation
# --------------------------------------------------------------------------- #

def _is_executable(path):
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def discover_ffmpeg():
    env_bin = os.environ.get("G2E_FFMPEG_BIN")
    if env_bin is not None:
        cand = env_bin
        if cand and os.path.sep not in cand:
            cand = shutil.which(cand)
        if not _is_executable(cand):
            raise RuntimeError(
                "G2E_FFMPEG_BIN is set to %r but does not resolve to an executable regular file"
                % (env_bin,))
        return os.path.abspath(cand)
    found = shutil.which("ffmpeg")
    if _is_executable(found):
        return os.path.abspath(found)
    if _is_executable(FFMPEG_FALLBACK):
        return FFMPEG_FALLBACK
    return None


def discover_ffprobe(ffmpeg_bin=None):
    env_bin = os.environ.get("G2E_FFPROBE_BIN")
    if env_bin is not None:
        cand = env_bin
        if cand and os.path.sep not in cand:
            cand = shutil.which(cand)
        if not _is_executable(cand):
            raise RuntimeError(
                "G2E_FFPROBE_BIN is set to %r but does not resolve to an executable regular file"
                % (env_bin,))
        return os.path.abspath(cand)
    candidates = []
    if ffmpeg_bin:
        sibling = os.path.join(os.path.dirname(os.path.abspath(ffmpeg_bin)), "ffprobe")
        candidates.append(sibling)
    candidates.append(shutil.which("ffprobe"))
    candidates.append(FFPROBE_FALLBACK)
    for cand in candidates:
        if _is_executable(cand):
            return os.path.abspath(cand)
    return None


def _run_checked(cmd, timeout=60, what="ffmpeg"):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError("%s timed out after %ss" % (what, timeout))
    except Exception as exc:
        raise RuntimeError("%s failed to launch: %s" % (what, exc))
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace") if isinstance(p.stderr, bytes) else str(p.stderr)
        raise RuntimeError("%s exited with %d: %s" % (what, p.returncode, clip(err, 400)))
    return p


def generate_solid_sequence_mp4(ffmpeg_bin, path, colors, duration_each=2.0,
                                fps=2, width=224, height=112,
                                tag_hex=None, timeout=60):
    """Generate a deterministic H.264 MP4 of solid color segments."""
    cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    for color_hex in colors:
        cmd += ["-f", "lavfi", "-i",
                "color=c=%s:s=%dx%d:r=%s:d=%s" % (color_hex, width, height, fps, duration_each)]
    n = len(colors)
    if n == 1:
        fc = "[0:v]null"
    else:
        fc = "".join("[%d:v]" % i for i in range(n)) + \
            "concat=n=%d:v=1:a=0" % n
    if tag_hex:
        fc += ",drawbox=x=0:y=0:w=8:h=8:color=0x%s:t=fill" % tag_hex
    fc += "[v]"
    cmd += [
        "-filter_complex", fc, "-map", "[v]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-g", "1", "-keyint_min", "1", "-bf", "0",
        "-r", str(fps), "-fflags", "+bitexact", "-flags:v", "+bitexact",
        "-map_metadata", "-1", path,
    ]
    _run_checked(cmd, timeout=timeout, what="ffmpeg generate %s" % os.path.basename(path))


def generate_audio_only_mp4(ffmpeg_bin, path, timeout=60):
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:a", "aac", "-map_metadata", "-1", path,
    ]
    _run_checked(cmd, timeout=timeout, what="ffmpeg generate audio-only")


def parse_rate(value):
    if not isinstance(value, str) or not value:
        return 0.0
    if "/" in value:
        a, b = value.split("/", 1)
        try:
            num = float(a)
            den = float(b)
            return num / den if den != 0 else 0.0
        except Exception:
            return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


def ffprobe_json(ffprobe_bin, path, timeout=30):
    cmd = [
        ffprobe_bin, "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", path,
    ]
    p = _run_checked(cmd, timeout=timeout, what="ffprobe")
    try:
        return json.loads(p.stdout.decode("utf-8", "replace"))
    except Exception as exc:
        raise RuntimeError("ffprobe output is not valid JSON: %s" % exc)


def probe_video_info(ffprobe_bin, path):
    info = ffprobe_json(ffprobe_bin, path)
    streams = info.get("streams") if isinstance(info, dict) else None
    streams = streams if isinstance(streams, list) else []
    vstreams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"]
    fmt = info.get("format") if isinstance(info, dict) else None
    fmt = fmt if isinstance(fmt, dict) else {}
    if not vstreams:
        return {
            "has_video": False,
            "streams": streams,
            "format": fmt,
            "width": None, "height": None, "fps": 0.0,
            "duration_s": None, "nb_frames": None, "codec_name": None,
        }
    vs = vstreams[0]
    width = as_int(vs.get("width"))
    height = as_int(vs.get("height"))
    fps = parse_rate(vs.get("avg_frame_rate")) or parse_rate(vs.get("r_frame_rate"))
    duration_s = None
    for cand in (fmt.get("duration"), vs.get("duration")):
        if is_num(cand) or isinstance(cand, str):
            try:
                val = float(cand)
                if math.isfinite(val) and val > 0:
                    duration_s = val
                    break
            except Exception:
                pass
    raw_nb_frames = vs.get("nb_frames")
    nb_frames = as_int(raw_nb_frames)
    if nb_frames is None and isinstance(raw_nb_frames, str):
        stripped = raw_nb_frames.strip()
        if stripped.isascii() and stripped.isdigit() and int(stripped) > 0:
            nb_frames = int(stripped)
    if nb_frames is None and is_num(raw_nb_frames):
        nb_frames = int(raw_nb_frames)
    return {
        "has_video": True,
        "streams": streams,
        "format": fmt,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration_s,
        "nb_frames": nb_frames,
        "codec_name": vs.get("codec_name"),
    }


def muse_smart_resize_py(height, width, patch_size=28, max_tokens=256):
    """Python mirror of MuseGlimmerVideoProcessor.smart_resize."""
    ideal_h = float(height) / float(patch_size)
    ideal_w = float(width) / float(patch_size)
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = list(set(itertools.product(
        [math.floor(ideal_h), math.ceil(ideal_h)],
        [math.floor(ideal_w), math.ceil(ideal_w)],
    )))
    candidates = [
        (ph, pw) for ph, pw in candidates
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - float(height) / float(width)))
    return ph * patch_size, pw * patch_size


def linspace_indices(total_frames, count):
    if count <= 0:
        return []
    if count == 1:
        return [0]
    if total_frames <= 1:
        return [0] * count
    # torch.linspace(0, total_frames - 1, count).long() truncates toward zero.
    return [int(i * (total_frames - 1) / (count - 1)) for i in range(count)]


def muse_sample_video_indices_py(frame_count, duration_s, target_fps=VIDEO_FPS,
                                 max_frames=VIDEO_MAX_FRAMES,
                                 patch_temporal=VIDEO_PATCH_TEMPORAL):
    """Exact Python mirror of src/muse_video.cpp muse_sample_video_indices."""
    F = int(frame_count)
    if F < 1:
        raise ValueError("frame_count must be >= 1")
    D = float(duration_s)
    if not math.isfinite(D) or D <= 0.0:
        raise ValueError("duration_s must be finite and positive")
    tgt = float(target_fps)
    if not math.isfinite(tgt) or tgt <= 0.0:
        raise ValueError("target_fps must be finite and positive")
    pt = int(patch_temporal)
    if pt != 2:
        raise ValueError("patch_temporal must be 2")
    maxf = int(max_frames)
    if maxf < pt:
        raise ValueError("max_frames must be >= patch_temporal")
    raw = min(maxf, F, int(math.floor(D * tgt)))
    N = max(pt, (raw // pt) * pt)
    if F == 1:
        indices = [0] * N
    else:
        span = F - 1
        denom = N - 1
        indices = [(k * span) // denom for k in range(N)]
    pair_ts = [(indices[pt * g] * D) / float(F) for g in range(N // pt)]
    return {
        "frame_indices": indices,
        "pair_timestamps": pair_ts,
        "frame_count": N,
    }


def video_resize_geometry_py(height, width, patch_size=VIDEO_PATCH_SIZE,
                             merge_size=VIDEO_MERGE_SIZE,
                             vcr=VIDEO_COMPRESSION_RATIO,
                             max_tokens=VIDEO_MAX_FRAME_TOKENS):
    """Video resize + patch geometry using pool_factor-aligned mult (56 by default)."""
    vcr_int = int(vcr)
    pool_factor = int(math.isqrt(vcr_int)) if vcr_int > 0 else 0
    if pool_factor <= 0 or pool_factor * pool_factor != vcr_int:
        raise ValueError("vcr must be a positive square: %r" % (vcr,))
    mult = int(patch_size) * int(merge_size) * pool_factor
    resized_h, resized_w = muse_smart_resize_py(
        height, width, patch_size=mult, max_tokens=max_tokens)
    grid_h = resized_h // int(patch_size)
    grid_w = resized_w // int(patch_size)
    stride = int(merge_size) * pool_factor
    if grid_h % stride != 0 or grid_w % stride != 0:
        raise ValueError("video patch grid not merge/pool aligned: %dx%d stride %d"
                         % (grid_h, grid_w, stride))
    tokens_per_group = (resized_h // mult) * (resized_w // mult)
    return {
        "resized_h": resized_h,
        "resized_w": resized_w,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "tokens_per_group": tokens_per_group,
    }


def derive_video_expectation(width, height, nb_frames, duration_s=None, fps=None,
                             target_fps=VIDEO_FPS, max_frames=VIDEO_MAX_FRAMES,
                             patch_temporal=VIDEO_PATCH_TEMPORAL,
                             patch_size=VIDEO_PATCH_SIZE,
                             merge_size=VIDEO_MERGE_SIZE,
                             vcr=VIDEO_COMPRESSION_RATIO,
                             max_video_frame_tokens=VIDEO_MAX_FRAME_TOKENS):
    total = int(nb_frames or 0)
    if total <= 0:
        raise ValueError("nb_frames must be > 0")
    src_fps = float(fps or 0.0)
    explicit_duration = None
    if is_num(duration_s) and float(duration_s) > 0:
        explicit_duration = float(duration_s)
    if src_fps <= 0 and explicit_duration is not None:
        src_fps = float(total) / explicit_duration
    if src_fps <= 0:
        src_fps = 24.0
    pt = int(patch_temporal)
    duration_for_sampling = explicit_duration
    if duration_for_sampling is None and float(fps or 0.0) > 0:
        duration_for_sampling = float(total) / float(fps)
    if duration_for_sampling is not None:
        plan = muse_sample_video_indices_py(
            total, duration_for_sampling, target_fps=target_fps,
            max_frames=max_frames, patch_temporal=pt)
        indices = plan["frame_indices"]
        pair_ts = plan["pair_timestamps"]
        grid_t = len(pair_ts)
    else:
        n = int(total * float(target_fps) / src_fps)
        n = min(n, int(max_frames), total)
        n = max(pt, (n // pt) * pt)
        n = min(n, total)
        if n <= 0:
            n = 1
        indices = linspace_indices(total, n)
        # pad odd frame count conceptually to a pair boundary (same as patchify)
        grid_t = (len(indices) + pt - 1) // pt
        timestamps = [float(idx) / src_fps for idx in indices]
        pair_ts = []
        for g in range(grid_t):
            pos = g * pt
            if pos < len(timestamps):
                pair_ts.append(timestamps[pos])
            elif timestamps:
                pair_ts.append(timestamps[-1])
            else:
                pair_ts.append(0.0)
    geom = video_resize_geometry_py(
        height, width, patch_size=patch_size, merge_size=merge_size, vcr=vcr,
        max_tokens=max_video_frame_tokens)
    return {
        "grid_t": grid_t,
        "grid_h": geom["grid_h"],
        "grid_w": geom["grid_w"],
        "resized_h": geom["resized_h"],
        "resized_w": geom["resized_w"],
        "tokens_per_group": geom["tokens_per_group"],
        "pair_timestamps": pair_ts,
        "sampled_indices": indices,
        "source_fps": src_fps,
    }


def derive_frame_list_expectation(frame_count, width, height, fps=VIDEO_FPS,
                                  patch_size=VIDEO_PATCH_SIZE,
                                  merge_size=VIDEO_MERGE_SIZE,
                                  vcr=VIDEO_COMPRESSION_RATIO,
                                  max_video_frame_tokens=VIDEO_MAX_FRAME_TOKENS):
    if frame_count <= 0:
        raise ValueError("frame_count must be > 0")
    grid_t = (frame_count + 1) // 2
    pair_ts = [float(g * 2) / float(fps) for g in range(grid_t)]
    geom = video_resize_geometry_py(
        height, width, patch_size=patch_size, merge_size=merge_size, vcr=vcr,
        max_tokens=max_video_frame_tokens)
    return {
        "grid_t": grid_t,
        "grid_h": geom["grid_h"],
        "grid_w": geom["grid_w"],
        "resized_h": geom["resized_h"],
        "resized_w": geom["resized_w"],
        "tokens_per_group": geom["tokens_per_group"],
        "pair_timestamps": pair_ts,
    }


def probe_and_expect_video(ffprobe_bin, path):
    meta = probe_video_info(ffprobe_bin, path)
    if not meta.get("has_video"):
        return meta, None
    nb = meta.get("nb_frames")
    if nb is None and meta.get("fps") and meta.get("duration_s"):
        nb = int(round(float(meta["fps"]) * float(meta["duration_s"])))
    expect = derive_video_expectation(
        meta["width"], meta["height"], nb, duration_s=meta.get("duration_s"),
        fps=meta.get("fps"))
    meta = dict(meta)
    meta["nb_frames"] = nb
    return meta, expect


def prepare_media(tmpdir, ffmpeg_bin, ffprobe_bin):
    """Generate synthetic MP4s/PNGs in a TemporaryDirectory.

    tricolor_6s / reverse_6s / bicolor_4s stay byte-deterministic across runs
    (used by Group 6 greedy parity).  g3 and g5 get per-run corner pixel tags
    so repeated live runs still perform genuine cold video encodes.
    """
    media_dir = os.path.join(tmpdir, "media")
    os.makedirs(media_dir, exist_ok=True)
    nonce = uuid.uuid4().hex[:12]
    h = hashlib.sha256(("muse-video-tag-" + nonce).encode("utf-8")).digest()
    tag_hex = "%02X%02X%02X" % (64 + (h[0] % 160), 64 + (h[1] % 160), 64 + (h[2] % 160))

    g3_nonce = uuid.uuid4().hex[:12]
    g3_h = hashlib.sha256(("muse-g3-video-tag-" + g3_nonce).encode("utf-8")).digest()
    g3_tag_hex = "%02X%02X%02X" % (
        64 + (g3_h[0] % 160), 64 + (g3_h[1] % 160), 64 + (g3_h[2] % 160))

    tri_path = os.path.join(media_dir, "tricolor_6s_red_green_blue.mp4")
    rev_path = os.path.join(media_dir, "collision_6s_blue_green_red.mp4")
    g3_path = os.path.join(media_dir, "g3_tricolor_6s_tagged_%s.mp4" % g3_nonce)
    g5_path = os.path.join(media_dir, "g5_primary_6s_tagged_%s.mp4" % nonce)
    rb_path = os.path.join(media_dir, "bicolor_4s_red_blue.mp4")
    audio_path = os.path.join(media_dir, "audio_only.mp4")

    generate_solid_sequence_mp4(ffmpeg_bin, tri_path, ["0xFF0000", "0x00FF00", "0x0000FF"],
                                duration_each=2.0)
    generate_solid_sequence_mp4(ffmpeg_bin, rev_path, ["0x0000FF", "0x00FF00", "0xFF0000"],
                                duration_each=2.0)
    generate_solid_sequence_mp4(ffmpeg_bin, g3_path, ["0xFF0000", "0x00FF00", "0x0000FF"],
                                duration_each=2.0, tag_hex=g3_tag_hex)
    generate_solid_sequence_mp4(ffmpeg_bin, g5_path, ["0xFF0000", "0x00FF00", "0x0000FF"],
                                duration_each=2.0, tag_hex=tag_hex)
    generate_solid_sequence_mp4(ffmpeg_bin, rb_path, ["0xFF0000", "0x0000FF"],
                                duration_each=2.0)
    generate_audio_only_mp4(ffmpeg_bin, audio_path)

    def read_bytes(p):
        with open(p, "rb") as f:
            return f.read()

    tri_bytes = read_bytes(tri_path)
    rev_bytes = read_bytes(rev_path)
    g3_bytes = read_bytes(g3_path)
    g5_bytes = read_bytes(g5_path)
    rb_bytes = read_bytes(rb_path)
    audio_bytes = read_bytes(audio_path)

    tri_meta, tri_expect = probe_and_expect_video(ffprobe_bin, tri_path)
    rev_meta, rev_expect = probe_and_expect_video(ffprobe_bin, rev_path)
    g3_meta, g3_expect = probe_and_expect_video(ffprobe_bin, g3_path)
    g5_meta, g5_expect = probe_and_expect_video(ffprobe_bin, g5_path)
    rb_meta, rb_expect = probe_and_expect_video(ffprobe_bin, rb_path)
    audio_meta, _ = probe_and_expect_video(ffprobe_bin, audio_path)

    # Solid PNG images / pre-extracted frame list (pure stdlib PNG encoder).
    yellow_png = make_solid_image_bytes(224, 112, (255, 255, 0))
    frame_colors = [(255, 0, 0), (255, 0, 0), (0, 255, 0),
                    (0, 255, 0), (0, 0, 255), (0, 0, 255)]
    frame_pngs = [make_solid_image_bytes(224, 112, c) for c in frame_colors]
    frame_urls = [data_url_from_bytes(b, "image/png") for b in frame_pngs]

    corrupt_bytes = hashlib.sha256(b"muse-corrupt-video-fixture").digest() * 8

    media = {
        "tmpdir": media_dir,
        "ffmpeg_bin": ffmpeg_bin,
        "ffprobe_bin": ffprobe_bin,
        "g5_nonce": nonce,
        "g5_tag_hex": tag_hex,
        "g3_nonce": g3_nonce,
        "g3_tag_hex": g3_tag_hex,
        "tricolor_6s_path": tri_path,
        "reverse_6s_path": rev_path,
        "g3_tricolor_6s_path": g3_path,
        "g5_primary_path": g5_path,
        "bicolor_4s_path": rb_path,
        "audio_only_path": audio_path,
        "tricolor_6s_bytes": tri_bytes,
        "reverse_6s_bytes": rev_bytes,
        "g3_tricolor_6s_bytes": g3_bytes,
        "g5_primary_bytes": g5_bytes,
        "bicolor_4s_bytes": rb_bytes,
        "audio_only_bytes": audio_bytes,
        "tricolor_6s_url": data_url_from_bytes(tri_bytes, "video/mp4"),
        "reverse_6s_url": data_url_from_bytes(rev_bytes, "video/mp4"),
        "g3_tricolor_6s_url": data_url_from_bytes(g3_bytes, "video/mp4"),
        "g5_primary_url": data_url_from_bytes(g5_bytes, "video/mp4"),
        "bicolor_4s_url": data_url_from_bytes(rb_bytes, "video/mp4"),
        "audio_only_url": data_url_from_bytes(audio_bytes, "video/mp4"),
        "corrupt_url": data_url_from_bytes(corrupt_bytes, "video/mp4"),
        "tricolor_meta": tri_meta,
        "tricolor_expect": tri_expect,
        "reverse_meta": rev_meta,
        "reverse_expect": rev_expect,
        "g3_meta": g3_meta,
        "g3_expect": g3_expect,
        "g5_meta": g5_meta,
        "g5_expect": g5_expect,
        "bicolor_meta": rb_meta,
        "bicolor_expect": rb_expect,
        "audio_meta": audio_meta,
        "yellow_png": yellow_png,
        "yellow_url": data_url_from_bytes(yellow_png, "image/png"),
        "frame_pngs": frame_pngs,
        "frame_urls": frame_urls,
        "frame_expect": derive_frame_list_expectation(len(frame_pngs), 224, 112),
    }
    return media


# --------------------------------------------------------------------------- #
# Pure-stdlib PNG generation/encoding/decoding
# --------------------------------------------------------------------------- #

def _png_chunk(typ, data):
    return (struct.pack(">I", len(data)) + typ + data
            + struct.pack(">I", binascii.crc32(typ + data) & 0xFFFFFFFF))


def encode_png_rgb(width, height, rows):
    if len(rows) != height:
        raise ValueError("rows %d != height %d" % (len(rows), height))
    raw = bytearray()
    for row in rows:
        if len(row) != width * 3:
            raise ValueError("row length %d != width*3 %d" % (len(row), width * 3))
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (PNG_SIGNATURE
            + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + _png_chunk(b"IEND", b""))


def _decode_png_rgb_pure(data):
    if not isinstance(data, (bytes, bytearray)) or bytes(data[:8]) != PNG_SIGNATURE:
        raise ValueError("not a PNG")
    pos = 8
    width = height = bit_depth = color_type = interlace = None
    palette = None
    idat = []
    while pos + 8 <= len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            width, height, bit_depth, color_type, _comp, _flt, interlace = \
                struct.unpack(">IIBBBBB", chunk)
        elif typ == b"PLTE":
            palette = chunk
        elif typ == b"IDAT":
            idat.append(chunk)
        elif typ == b"IEND":
            break
    if width is None or height is None:
        raise ValueError("missing IHDR")
    if bit_depth != 8 or interlace != 0 or color_type not in (0, 2, 3, 4, 6):
        raise ValueError("unsupported PNG format bit_depth=%r color_type=%r interlace=%r"
                         % (bit_depth, color_type, interlace))
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    raw = zlib.decompress(b"".join(idat))
    stride = width * channels
    if len(raw) < (stride + 1) * height:
        raise ValueError("truncated PNG data")
    prev = bytearray(stride)
    rgb = bytearray(width * height * 3)
    outpos = 0
    pos = 0
    bpp = channels
    for _y in range(height):
        ft = raw[pos]
        pos += 1
        row = bytearray(raw[pos:pos + stride])
        pos += stride
        if ft == 0:
            pass
        elif ft == 1:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + left) & 0xFF
        elif ft == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        else:
            raise ValueError("unsupported PNG filter %d" % ft)
        prev = row
        if color_type == 2:
            rgb[outpos:outpos + width * 3] = row
            outpos += width * 3
        elif color_type == 6:
            for x in range(width):
                src = 4 * x
                dst = outpos + 3 * x
                rgb[dst] = row[src]
                rgb[dst + 1] = row[src + 1]
                rgb[dst + 2] = row[src + 2]
            outpos += width * 3
        elif color_type == 0:
            for x in range(width):
                v = row[x]
                dst = outpos + 3 * x
                rgb[dst] = v
                rgb[dst + 1] = v
                rgb[dst + 2] = v
            outpos += width * 3
        elif color_type == 4:
            for x in range(width):
                v = row[2 * x]
                dst = outpos + 3 * x
                rgb[dst] = v
                rgb[dst + 1] = v
                rgb[dst + 2] = v
            outpos += width * 3
        elif color_type == 3:
            if palette is None:
                raise ValueError("indexed PNG without PLTE")
            for x in range(width):
                idx = row[x]
                if 3 * idx + 2 >= len(palette):
                    raise ValueError("palette index out of range")
                dst = outpos + 3 * x
                rgb[dst] = palette[3 * idx]
                rgb[dst + 1] = palette[3 * idx + 1]
                rgb[dst + 2] = palette[3 * idx + 2]
            outpos += width * 3
    return width, height, bytes(rgb)


def decode_png_rgb(data):
    try:
        return _decode_png_rgb_pure(data)
    except Exception as pure_exc:
        try:
            from PIL import Image  # optional fallback only
            im = Image.open(io.BytesIO(data))
            im = im.convert("RGB")
            return im.size[0], im.size[1], im.tobytes()
        except Exception:
            raise pure_exc


def png_dimensions(data):
    if not isinstance(data, (bytes, bytearray)) or len(data) < 24 or bytes(data[:8]) != PNG_SIGNATURE:
        raise ValueError("not a PNG")
    if bytes(data[12:16]) != b"IHDR":
        raise ValueError("missing IHDR")
    return struct.unpack(">II", data[16:24])


def make_solid_image_bytes(width, height, rgb):
    r, g, b = rgb
    base_row = bytes([r, g, b]) * width
    rows = [bytearray(base_row) for _ in range(height)]
    return encode_png_rgb(width, height, rows)


def data_url_from_bytes(data, mime="image/png"):
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))


def image_patch_token_count(width, height):
    return max(1, width // 28) * max(1, height // 28)


def classify_color_counts(counts, total):
    if total <= 0:
        return "other"
    color_names = ["red", "green", "blue", "yellow"]
    best = max(color_names, key=lambda k: counts[k])
    if counts[best] >= max(3, total * 0.02):
        return best
    if counts["black"] >= max(3, total * 0.2):
        return "black"
    if counts["white"] >= total * 0.5:
        return "white"
    if counts["other"] > 0:
        return "multicolor"
    return "white"


def _accumulate_rgb_counts(counts, width, height, rgb, step=None):
    if step is None:
        step = max(1, min(width, height) // 64)
    total = 0
    for y in range(0, height, step):
        base = y * width * 3
        for x in range(0, width, step):
            o = base + x * 3
            r, g, b = rgb[o], rgb[o + 1], rgb[o + 2]
            total += 1
            if r >= 225 and g >= 225 and b >= 225:
                counts["white"] += 1
            elif r >= 180 and g <= 100 and b <= 100:
                counts["red"] += 1
            elif b >= 180 and r <= 100 and g <= 100:
                counts["blue"] += 1
            elif g >= 150 and r <= 120 and b <= 120:
                counts["green"] += 1
            elif r >= 180 and g >= 180 and b <= 120:
                counts["yellow"] += 1
            elif max(r, g, b) <= 60:
                counts["black"] += 1
            else:
                counts["other"] += 1
    return total


def classify_dominant_color(width, height, rgb):
    counts = {"red": 0, "green": 0, "blue": 0, "yellow": 0,
              "white": 0, "black": 0, "other": 0}
    total = _accumulate_rgb_counts(counts, width, height, rgb)
    return classify_color_counts(counts, total)


def classify_frames_color(frames, width, height):
    counts = {"red": 0, "green": 0, "blue": 0, "yellow": 0,
              "white": 0, "black": 0, "other": 0}
    total = 0
    for rgb in frames:
        total += _accumulate_rgb_counts(counts, width, height, rgb)
    return classify_color_counts(counts, total)


def compress_colors(colors):
    out = []
    for c in colors:
        if not isinstance(c, str) or not c:
            continue
        if not out or out[-1] != c:
            out.append(c)
    return out


# --------------------------------------------------------------------------- #
# Pure-Python reference tokenizer (Muse tokenizer.json BPE)
# --------------------------------------------------------------------------- #

class ReferenceTokenizer:
    """Byte-level BPE reference for ASCII inputs, read from tokenizer.json."""

    _ASCII_REGEX = (
        r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, model_dir):
        path = os.path.join(model_dir, "tokenizer.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["model"]["vocab"]
        self.added = sorted(
            [(t["content"], int(t["id"])) for t in data["added_tokens"]],
            key=lambda x: -len(x[0]),
        )
        self.added_ids = {c: i for c, i in self.added}
        self.special_ids = {
            int(t["id"]): bool(t.get("special", False))
            for t in data["added_tokens"]
        }
        self._added_rx = re.compile("|".join(re.escape(c) for c, _ in self.added)) if self.added else None
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte2uni = {b: chr(c) for b, c in zip(bs, cs)}
        self.uni2byte = {chr(c): b for b, c in zip(bs, cs)}
        self.id2token = {int(tid): tok for tok, tid in self.vocab.items()}
        self.id2added = {tid: content for content, tid in self.added}
        self.rank = {}
        for i, m in enumerate(data["model"]["merges"]):
            if isinstance(m, list):
                a, b = m
            else:
                a, b = m.split(" ", 1)
            self.rank[(a, b)] = i
        self.rx = re.compile(self._ASCII_REGEX)
        self._cache = {}

    def _bpe(self, word):
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        try:
            raw = word.encode("utf-8")
        except Exception as exc:
            raise ValueError("reference tokenizer: encode failed: %s" % exc)
        syms = "".join(self.byte2uni[b] for b in raw)
        parts = list(syms)
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                r = self.rank.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            _, i = best
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        ids = []
        for p in parts:
            tid = self.vocab.get(p)
            if tid is None:
                raise ValueError("reference tokenizer: unknown piece %r in word %r" % (p, word))
            ids.append(int(tid))
        self._cache[word] = ids
        return ids

    def _plain(self, piece, out):
        if not piece:
            return
        if any(ord(ch) > 127 for ch in piece):
            raise ValueError("reference tokenizer is ASCII-only, got non-ASCII in %r" % piece[:80])
        for w in self.rx.findall(piece):
            out.extend(self._bpe(w))

    def encode(self, text):
        out = []
        if not self._added_rx:
            self._plain(text, out)
            return out
        last = 0
        for m in self._added_rx.finditer(text):
            if m.start() > last:
                self._plain(text[last:m.start()], out)
            out.append(self.added_ids[m.group(0)])
            last = m.end()
        if last < len(text):
            self._plain(text[last:], out)
        return out

    def _piece_bytes(self, tid):
        tid = int(tid)
        if tid in self.id2added:
            return self.id2added[tid].encode("utf-8")
        tok = self.id2token.get(tid)
        if tok is None:
            raise ValueError("reference tokenizer: unknown token id %r" % (tid,))
        try:
            return bytes(self.uni2byte[ch] for ch in tok)
        except KeyError as exc:
            raise ValueError("reference tokenizer: cannot map token %r to bytes" % (tok,)) from exc

    def decode(self, ids, skip_special_tokens=False):
        chunks = []
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and self.special_ids.get(tid, False):
                continue
            chunks.append(self._piece_bytes(tid))
        return b"".join(chunks).decode("utf-8", errors="replace")


def get_reference_tokenizer(model_dir):
    key = os.path.abspath(model_dir)
    tok = REF_TOKENIZER_CACHE.get(key)
    if tok is None:
        tok = ReferenceTokenizer(model_dir)
        REF_TOKENIZER_CACHE[key] = tok
    return tok


def tokenize_timestamp(ref_tok, ts_seconds):
    return ref_tok.encode("Time: %.1fs" % float(ts_seconds))


# --------------------------------------------------------------------------- #
# HTTP + SSE helpers
# --------------------------------------------------------------------------- #

def http_request(method, url, payload=None, timeout=60.0):
    """Returns (status, parsed_or_None, raw_text, elapsed_ms). status 0 on transport error."""
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        status = exc.code
    except Exception as exc:
        return 0, None, "transport error: %s" % exc, (time.time() - t0) * 1e3
    elapsed_ms = (time.time() - t0) * 1e3
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = None
    return status, parsed, raw, elapsed_ms


def parse_sse(raw):
    events = []
    errors = []
    done = False
    event_data = []
    for line in raw.splitlines():
        if line.endswith("\r"):
            line = line[:-1]
        if line == "":
            if event_data:
                payload = "\n".join(event_data)
                event_data = []
                if payload.strip() == "[DONE]":
                    done = True
                else:
                    try:
                        events.append(json.loads(payload))
                    except Exception as exc:
                        errors.append("SSE JSON parse error: %s payload=%r"
                                      % (exc, clip(payload, 200)))
            continue
        if line.startswith(":") or line.startswith("event:") or line.startswith("id:"):
            continue
        if line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            event_data.append(val)
    if event_data:
        payload = "\n".join(event_data)
        if payload.strip() == "[DONE]":
            done = True
        else:
            try:
                events.append(json.loads(payload))
            except Exception as exc:
                errors.append("SSE JSON parse error (tail): %s payload=%r"
                              % (exc, clip(payload, 200)))
    return {"events": events, "done": done, "errors": errors}


def usage_of(obj):
    if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
        return obj["usage"]
    return None


def cached_tokens_of(obj):
    u = usage_of(obj) if isinstance(obj, dict) else None
    if not u:
        return None
    details = u.get("prompt_tokens_details")
    if isinstance(details, dict) and is_num(details.get("cached_tokens")):
        return details["cached_tokens"]
    if is_num(u.get("cached_tokens")):
        return u["cached_tokens"]
    return None


def message_of(obj):
    if not isinstance(obj, dict):
        return None
    ch = obj.get("choices")
    if not isinstance(ch, list) or not ch or not isinstance(ch[0], dict):
        return None
    m = ch[0].get("message")
    return m if isinstance(m, dict) else None


def message_reasoning(msg):
    if not isinstance(msg, dict):
        return None
    v = msg.get("reasoning_content")
    if isinstance(v, str):
        return v
    v = msg.get("reasoning")
    return v if isinstance(v, str) else None


def finish_reason_of(obj):
    ch = obj.get("choices") if isinstance(obj, dict) else None
    if isinstance(ch, list) and ch and isinstance(ch[0], dict):
        return ch[0].get("finish_reason")
    return None


def is_int_list(v):
    return isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v)


def extract_token_ids(tok_obj):
    if not isinstance(tok_obj, dict):
        return None
    ids = tok_obj.get("token_ids")
    if is_int_list(ids):
        return ids
    ids = tok_obj.get("ids")
    if is_int_list(ids):
        return ids
    return None


def make_req(base_url, timeout):
    base = normalize_base(base_url)

    def req(method, path, payload=None, tmo=None):
        return http_request(method, base + path, payload, timeout=tmo or timeout)

    return req


def get_stats(req):
    st, stats, raw, _ = req("GET", "/stats")
    if st != 200 or not isinstance(stats, dict):
        return None, ["GET /stats HTTP %r body=%r" % (st, clip(raw, 220))]
    return stats, []


def stats_int(stats, path):
    cur = stats
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return as_int(cur)


# --------------------------------------------------------------------------- #
# Payload builders
# --------------------------------------------------------------------------- #

def make_video_part(data_url_or_part, variant="video_url_object"):
    if isinstance(data_url_or_part, dict):
        return data_url_or_part
    if variant == "video_url_object":
        return {"type": "video_url", "video_url": {"url": data_url_or_part}}
    if variant == "video_url_string":
        return {"type": "video_url", "video_url": data_url_or_part}
    if variant == "input_video":
        return {"type": "input_video", "video_url": data_url_or_part}
    if variant == "input_video_object":
        return {"type": "input_video", "video_url": {"url": data_url_or_part}}
    raise ValueError("unknown video variant %r" % (variant,))


def make_image_part(data_url, variant="image_url_string"):
    if variant == "image_url_string":
        return {"type": "image_url", "image_url": data_url}
    if variant == "image_url_object":
        return {"type": "image_url", "image_url": {"url": data_url}}
    if variant == "input_image":
        return {"type": "input_image", "image_url": data_url}
    raise ValueError("unknown image variant %r" % (variant,))


def make_text_part(text):
    return {"type": "input_text", "text": text}


def build_user_video_turn(video_part, prompt_text):
    return {"role": "user", "content": [video_part, make_text_part(prompt_text)]}


# --------------------------------------------------------------------------- #
# Token framing / response validation helpers
# --------------------------------------------------------------------------- #

def expected_video_framing_pattern(ref_tok, tokens_per_group, pair_timestamps):
    ts_ids_list = [tokenize_timestamp(ref_tok, ts) for ts in pair_timestamps]
    pattern = [VID_START_ID]
    group_rel_starts = []
    for g, ts_ids in enumerate(ts_ids_list):
        if g > 0:
            pattern.append(VID_SEP_ID)
        pattern.extend(ts_ids)
        group_rel_starts.append(len(pattern))
        pattern.extend([VIDEO_TOKEN_ID] * int(tokens_per_group))
    pattern.append(VID_END_ID)
    return pattern, ts_ids_list, group_rel_starts


def find_subsequence_positions(ids, pattern):
    positions = []
    if not pattern or len(pattern) > len(ids):
        return positions
    first = pattern[0]
    n = len(ids)
    m = len(pattern)
    for i in range(0, n - m + 1):
        if ids[i] != first:
            continue
        if ids[i:i + m] == pattern:
            positions.append(i)
    return positions


def check_video_token_framing(tok_obj, ref_tok, tokens_per_group, pair_timestamps, label):
    errs = []
    info = {
        "ids_len": None,
        "groups": len(pair_timestamps),
        "tokens_per_group": int(tokens_per_group),
        "video_tokens": None,
        "separators": None,
        "ts_token_ids": [],
        "pattern_start": None,
        "pattern_end": None,
        "framing_end": None,
        "video_tokens_start": None,
        "video_tokens_end": None,
        "group_spans": [],
    }
    ids = extract_token_ids(tok_obj)
    if ids is None:
        errs.append("%s: missing integer token_ids list" % label)
        return errs, info
    info["ids_len"] = len(ids)
    cnt = tok_obj.get("count")
    if is_num(cnt) and int(cnt) != len(ids):
        errs.append("%s: count=%r != len(token_ids)=%d" % (label, cnt, len(ids)))
    pattern, ts_ids_list, group_rel_starts = expected_video_framing_pattern(
        ref_tok, tokens_per_group, pair_timestamps)
    info["ts_token_ids"] = ts_ids_list
    n_groups = len(pair_timestamps)
    expected_seps = max(0, n_groups - 1)
    expected_video = n_groups * int(tokens_per_group)
    n_start = ids.count(VID_START_ID)
    n_end = ids.count(VID_END_ID)
    n_sep = ids.count(VID_SEP_ID)
    n_video = ids.count(VIDEO_TOKEN_ID)
    info["video_tokens"] = n_video
    info["separators"] = n_sep
    if n_start != 1:
        errs.append("%s: expected 1 vid_start(%d), found %d" % (label, VID_START_ID, n_start))
    if n_end != 1:
        errs.append("%s: expected 1 vid_end(%d), found %d" % (label, VID_END_ID, n_end))
    if n_sep != expected_seps:
        errs.append("%s: expected %d vid_frame_separator(%d), found %d"
                    % (label, expected_seps, VID_SEP_ID, n_sep))
    if n_video != expected_video:
        errs.append("%s: expected %d <|video|> tokens, found %d"
                    % (label, expected_video, n_video))
    occ = find_subsequence_positions(ids, pattern)
    if len(occ) != 1:
        errs.append("%s: expected exactly 1 exact canonical video framing sequence, found %d (at %r)"
                    % (label, len(occ), occ[:4]))
    else:
        start = occ[0]
        end = start + len(pattern)
        info["pattern_start"] = start
        info["pattern_end"] = end
        info["framing_end"] = end
        info["video_tokens_start"] = start + group_rel_starts[0] if group_rel_starts else None
        info["video_tokens_end"] = start + group_rel_starts[-1] + int(tokens_per_group) if group_rel_starts else None
        info["group_spans"] = [(start + off, int(tokens_per_group)) for off in group_rel_starts]
        # Zero stray media tokens outside the canonical framing block.
        allowed_media = {VID_START_ID, VID_END_ID, VID_SEP_ID, VIDEO_TOKEN_ID}
        stray = [
            (i, ids[i]) for i in range(len(ids))
            if i < start or i >= end
            if ids[i] in allowed_media
        ]
        if stray:
            errs.append("%s: %d stray video-related special token(s) outside canonical framing: %r"
                        % (label, len(stray), stray[:8]))
        # Also ensure the matched block contains no extra stray video token counts.
        if ids[start:end] != pattern:
            errs.append("%s: canonical framing slice mismatch" % label)
    return errs, info


def validate_chat_body(body, errs, label, require_alpha=False):
    msg = message_of(body) if isinstance(body, dict) else None
    if msg is None:
        errs.append("%s: missing choices[0].message" % label)
        return None
    content = msg.get("content")
    reasoning = message_reasoning(msg)
    if not isinstance(content, str) or not content.strip():
        errs.append("%s: content is missing/empty: %r" % (label, clip(content, 160)))
    else:
        errs.extend("%s content: %s" % (label, e) for e in looks_coherent(content))
        if require_alpha and not re.search(r"[A-Za-z]{2,}", content):
            errs.append("%s: content has no alphabetic description: %r"
                        % (label, clip(content, 160)))
    if reasoning is not None:
        if not isinstance(reasoning, str):
            errs.append("%s: reasoning_content is not a string" % label)
        elif reasoning:
            errs.extend("%s reasoning: %s" % (label, e) for e in looks_coherent(reasoning))
            if (isinstance(content, str) and len(content.strip()) > 20
                    and content.strip() == reasoning.strip()):
                errs.append("%s: content duplicates reasoning_content "
                            "(reasoning->content promotion leak)" % label)
    return msg


def check_color_order_errors(content, colors, label):
    errs = []
    low = content.lower() if isinstance(content, str) else ""
    positions = []
    for color in colors:
        m = re.search(r"\b" + re.escape(color) + r"\b", low)
        if not m:
            errs.append("%s: response does not mention %r: %r"
                        % (label, color, clip(content, 220)))
            positions.append(None)
        else:
            positions.append(m.start())
    if all(p is not None for p in positions):
        for a, b in zip(positions, positions[1:]):
            if a >= b:
                errs.append("%s: colors not in expected temporal order %r: %r"
                            % (label, colors, clip(content, 240)))
                break
    return errs


def check_content_color_order(content, colors, label):
    errs = []
    if isinstance(content, str):
        errs.extend(check_color_order_errors(content, colors, label))
    return errs


# --------------------------------------------------------------------------- #
# Stateful in-process mock HTTP server (genuine ffmpeg/ffprobe + BPE mock)
# --------------------------------------------------------------------------- #

def _mock_tokenize_text(ref_tok, text):
    if not isinstance(text, str):
        text = ""
    try:
        return ref_tok.encode(text)
    except Exception:
        return [300 + b for b in text.encode("utf-8", "replace")]


def _prefix_match_len(cur_tokens, cur_spans, prev_tokens, prev_spans):
    """Maximum L accepted by prefix matching for media spans.

    Every span records ONLY the placeholder token run (image <|patch|> run or
    one video temporal group's <|video|> run), never delimiters or timestamps.
    A prefix length L is valid iff tokens match over [0, L), L does not
    strictly cut any media span, and media spans fully contained in [0, L) are
    identical (same sha256 and token count).
    """
    def media_map(spans):
        return {
            int(s["start"]): (int(s["count"]), s["sha256"])
            for s in spans
        }

    def cuts_any_media(media, L):
        for s, (n, _sha) in media.items():
            if s < L < s + n:
                return True
        return False

    def media_in_prefix(media, L):
        return sorted(
            (s, n, sha) for s, (n, sha) in media.items() if s + n <= L
        )

    cur_media = media_map(cur_spans)
    prev_media = media_map(prev_spans)
    n = min(len(cur_tokens), len(prev_tokens))
    best = 0
    for L in range(1, n + 1):
        if cur_tokens[L - 1] != prev_tokens[L - 1]:
            break
        if cuts_any_media(cur_media, L) or cuts_any_media(prev_media, L):
            continue
        if media_in_prefix(cur_media, L) != media_in_prefix(prev_media, L):
            continue
        best = L
    return best


def _escape_chat_text(s):
    if not isinstance(s, str):
        s = str(s)
    return (s.replace("<|", "< |")
             .replace("<image>", "< image>")
             .replace("<video>", "< video>"))


def _find_media_source(value, depth=0):
    if depth > 4 or value is None:
        return None
    if isinstance(value, str):
        return value if value else None
    if isinstance(value, dict):
        for key in ("url", "video_url", "video", "data", "base64", "image_url", "image", "source"):
            if key in value:
                got = _find_media_source(value[key], depth + 1)
                if got:
                    return got
    return None


def _decode_data_url_dataurl(data_url, kind="video"):
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        raise ValueError("only data: %s URLs (base64) are supported by this server" % kind)
    comma = data_url.find(",")
    if comma < 0:
        raise ValueError("malformed data URL (missing comma)")
    meta = data_url[:comma]
    if ";base64" not in meta.lower():
        raise ValueError("%s data URL must be base64-encoded" % kind)
    payload = data_url[comma + 1:]
    try:
        data = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 in %s data URL: %s" % (kind, exc))
    if not data:
        raise ValueError("empty %s data" % kind)
    return data


def make_mock_server(model_dir, work_dir, ffmpeg_bin, ffprobe_bin,
                     model_id="muse-glimmer-1.5-30b-mock",
                     vision_weight_hbm_gib=4.35,
                     target_weight_hbm_gib=56.25):
    budget_bytes = 512 * 1024 * 1024
    mock_media_dir = os.path.join(work_dir, "mock_uploads")
    os.makedirs(mock_media_dir, exist_ok=True)
    state = {
        "lock": threading.Lock(),
        "requests": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "vision_encodes": 0,
        "video_encodes": 0,
        "video_groups_encoded": 0,
        "vision_feature_cache": OrderedDict(),
        "vision_feature_bytes": 0,
        "vision_feature_hits": 0,
        "vision_feature_misses": 0,
        "prefix_entries": [],
        "prefix_cache_host_budget_gib": 0.0,
        "prefix_hits": 0,
        "prefix_misses": 0,
        "spec_enabled": True,
        "spec_draft_calls": 0,
        "spec_draft_tokens": 0,
        "spec_accepted_tokens": 0,
        "mp4_parses": 0,
        "frame_list_parses": 0,
        "image_parses": 0,
        "media_cache": {},
        "log": [],
    }
    ref_tok = get_reference_tokenizer(model_dir)

    def parse_mp4_bytes(data):
        sha_key = hashlib.sha256(data).hexdigest()
        with state["lock"]:
            cached = state["media_cache"].get(("mp4", sha_key))
        if cached is not None:
            return dict(cached)
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="upload_", suffix=".mp4", dir=mock_media_dir)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            try:
                info = ffprobe_json(ffprobe_bin, tmp_path, timeout=30)
            except Exception as exc:
                raise ValueError("invalid or corrupt MP4 video data: %s" % clip(str(exc), 180))
            streams = info.get("streams") if isinstance(info, dict) else None
            streams = streams if isinstance(streams, list) else []
            vstreams = [s for s in streams
                        if isinstance(s, dict) and s.get("codec_type") == "video"]
            if not vstreams:
                raise ValueError("video input contains no video stream")
            vs = vstreams[0]
            width = as_int(vs.get("width"))
            height = as_int(vs.get("height"))
            if not width or not height or width <= 0 or height <= 0:
                raise ValueError("video stream has invalid dimensions")
            fmt = info.get("format") if isinstance(info, dict) else {}
            fmt = fmt if isinstance(fmt, dict) else {}
            fps = parse_rate(vs.get("avg_frame_rate")) or parse_rate(vs.get("r_frame_rate"))
            duration_s = 0.0
            for cand in (fmt.get("duration"), vs.get("duration")):
                try:
                    val = float(cand)
                    if math.isfinite(val) and val > 0:
                        duration_s = val
                        break
                except Exception:
                    pass
            geom = video_resize_geometry_py(
                height, width, max_tokens=VIDEO_MAX_FRAME_TOKENS)
            resized_h = geom["resized_h"]
            resized_w = geom["resized_w"]
            cmd = [ffmpeg_bin, "-v", "error", "-i", tmp_path, "-map", "0:v:0",
                   "-fps_mode", "passthrough"]
            if (resized_w, resized_h) != (width, height):
                cmd += ["-vf", "scale=%d:%d:flags=lanczos" % (resized_w, resized_h)]
            cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            try:
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   timeout=60)
            except subprocess.TimeoutExpired:
                raise ValueError("timed out decoding video frames")
            if p.returncode != 0:
                err = p.stderr.decode("utf-8", "replace") if isinstance(p.stderr, bytes) else str(p.stderr)
                raise ValueError("failed to decode MP4 frames: %s" % clip(err, 160))
            raw_frames = p.stdout
            frame_size = resized_w * resized_h * 3
            if frame_size <= 0 or len(raw_frames) < frame_size:
                raise ValueError("decoded MP4 contains no video frames")
            frames = []
            for off in range(0, len(raw_frames) - frame_size + 1, frame_size):
                frames.append(raw_frames[off:off + frame_size])
            total = len(frames)
            if total <= 0:
                raise ValueError("decoded MP4 contains no video frames")
            if duration_s <= 0 and fps > 0:
                duration_s = float(total) / fps
            src_fps = fps if fps > 0 else (float(total) / duration_s if duration_s > 0 else 24.0)
            canonical_plan = None
            if duration_s > 0:
                canonical_plan = muse_sample_video_indices_py(
                    total, duration_s, target_fps=VIDEO_FPS,
                    max_frames=VIDEO_MAX_FRAMES,
                    patch_temporal=VIDEO_PATCH_TEMPORAL)
                indices = canonical_plan["frame_indices"]
                pair_timestamps = canonical_plan["pair_timestamps"]
            else:
                n = int(total * VIDEO_FPS / src_fps)
                n = min(n, VIDEO_MAX_FRAMES, total)
                n = max(VIDEO_PATCH_TEMPORAL,
                        (n // VIDEO_PATCH_TEMPORAL) * VIDEO_PATCH_TEMPORAL)
                n = min(n, total)
                if n <= 0:
                    n = 1
                indices = linspace_indices(total, n)
                pair_timestamps = []
            selected = [frames[i] for i in indices]
            if len(selected) % VIDEO_PATCH_TEMPORAL != 0:
                selected.append(selected[-1])
            grid_t = len(selected) // VIDEO_PATCH_TEMPORAL
            if canonical_plan is None:
                for g in range(grid_t):
                    pos = g * VIDEO_PATCH_TEMPORAL
                    if pos < len(indices) and src_fps > 0:
                        pair_timestamps.append(float(indices[pos]) / src_fps)
                    elif pair_timestamps:
                        pair_timestamps.append(pair_timestamps[-1])
                    else:
                        pair_timestamps.append(0.0)
            grid_h = geom["grid_h"]
            grid_w = geom["grid_w"]
            tokens_per_group = geom["tokens_per_group"]
            group_hashes = []
            group_colors = []
            for g in range(grid_t):
                pair = selected[2 * g:2 * g + 2]
                hsh = hashlib.sha256()
                hsh.update(b"V")
                hsh.update(struct.pack("<IIIII", grid_h, grid_w, resized_h,
                                       resized_w, tokens_per_group))
                for fr in pair:
                    hsh.update(fr)
                group_hashes.append(hsh.hexdigest())
                group_colors.append(classify_frames_color(pair, resized_w, resized_h))
            parsed = {
                "kind": "video",
                "video_sha256": sha_key,
                "width": width,
                "height": height,
                "resized_w": resized_w,
                "resized_h": resized_h,
                "grid_t": grid_t,
                "grid_h": grid_h,
                "grid_w": grid_w,
                "tokens_per_group": tokens_per_group,
                "pair_timestamps": pair_timestamps,
                "group_hashes": group_hashes,
                "group_colors": group_colors,
                "duration_s": duration_s,
                "source_fps": src_fps,
            }
            with state["lock"]:
                state["media_cache"][("mp4", sha_key)] = parsed
                state["mp4_parses"] += 1
            return dict(parsed)
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    def parse_frame_list(part):
        frames = part.get("video")
        if not isinstance(frames, list) or not frames:
            raise ValueError("video frame list must be a non-empty list of PNG data URLs")
        png_bytes_list = []
        decoded_frames = []
        width = height = None
        for idx, item in enumerate(frames):
            src = _find_media_source(item) if not isinstance(item, str) else item
            if not src:
                raise ValueError("video frame[%d] missing image data URL" % idx)
            data = _decode_data_url_dataurl(src, kind="image")
            try:
                w, h, rgb = decode_png_rgb(data)
            except Exception as exc:
                raise ValueError("video frame[%d] is not a valid PNG: %s" % (idx, exc))
            if width is None:
                width, height = w, h
            elif (w, h) != (width, height):
                raise ValueError("video frames must share dimensions (%dx%d vs %dx%d)"
                                 % (width, height, w, h))
            png_bytes_list.append(data)
            decoded_frames.append(rgb)
        cache_h = hashlib.sha256()
        cache_h.update(b"FL")
        for b in png_bytes_list:
            cache_h.update(hashlib.sha256(b).digest())
        cache_key = ("frame_list", cache_h.hexdigest())
        with state["lock"]:
            cached = state["media_cache"].get(cache_key)
        if cached is not None:
            return dict(cached)
        geom = video_resize_geometry_py(
            height, width, max_tokens=VIDEO_MAX_FRAME_TOKENS)
        resized_h = geom["resized_h"]
        resized_w = geom["resized_w"]
        grid_h = geom["grid_h"]
        grid_w = geom["grid_w"]
        tokens_per_group = geom["tokens_per_group"]
        selected = list(decoded_frames)
        if len(selected) % VIDEO_PATCH_TEMPORAL != 0:
            selected.append(selected[-1])
        grid_t = len(selected) // VIDEO_PATCH_TEMPORAL
        pair_timestamps = [float(g * VIDEO_PATCH_TEMPORAL) / VIDEO_FPS for g in range(grid_t)]
        group_hashes = []
        group_colors = []
        for g in range(grid_t):
            pair = selected[2 * g:2 * g + 2]
            hsh = hashlib.sha256()
            hsh.update(b"V")
            hsh.update(struct.pack("<IIIII", grid_h, grid_w, resized_h,
                                   resized_w, tokens_per_group))
            for fr in pair:
                hsh.update(fr)
            group_hashes.append(hsh.hexdigest())
            group_colors.append(classify_frames_color(pair, width, height))
        parsed = {
            "kind": "frame_list",
            "video_sha256": cache_h.hexdigest(),
            "width": width,
            "height": height,
            "resized_w": resized_w,
            "resized_h": resized_h,
            "grid_t": grid_t,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "tokens_per_group": tokens_per_group,
            "pair_timestamps": pair_timestamps,
            "group_hashes": group_hashes,
            "group_colors": group_colors,
        }
        with state["lock"]:
            state["media_cache"][cache_key] = parsed
            state["frame_list_parses"] += 1
        return dict(parsed)

    def parse_video_part(part):
        if not isinstance(part, dict):
            raise ValueError("video part must be an object")
        if "video" in part and isinstance(part["video"], list):
            return parse_frame_list(part)
        src = None
        for key in ("video_url", "video", "url", "data", "base64"):
            if key in part:
                got = _find_media_source(part[key])
                if got:
                    src = got
                    break
        if not src:
            raise ValueError("video content without a url")
        if not isinstance(src, str) or not src.startswith("data:"):
            raise ValueError("only data: video URLs (base64) are supported by this server")
        data = _decode_data_url_dataurl(src, kind="video")
        return parse_mp4_bytes(data)

    def parse_image_part(part):
        src = None
        for key in ("image_url", "image", "url", "data", "base64"):
            if key in part:
                got = _find_media_source(part[key])
                if got:
                    src = got
                    break
        if not src:
            raise ValueError("image part missing image_url/image source")
        data = _decode_data_url_dataurl(src, kind="image")
        try:
            width, height, rgb = decode_png_rgb(data)
        except Exception as exc:
            raise ValueError("cannot decode image PNG: %s" % exc)
        hsh = hashlib.sha256()
        hsh.update(b"I")
        hsh.update(struct.pack("<II", width, height))
        hsh.update(rgb)
        patch_tokens = image_patch_token_count(width, height)
        color = classify_dominant_color(width, height, rgb)
        with state["lock"]:
            state["image_parses"] += 1
        return {
            "sha256": hsh.hexdigest(),
            "bytes_len": len(data),
            "width": width,
            "height": height,
            "patch_tokens": patch_tokens,
            "color": color,
        }

    def collect_prompt(body):
        tokens = [BOS_TOKEN_ID]
        spans = []
        msg_records = []
        video_seq = 0

        def encode_structural(s):
            return ref_tok.encode(s)

        def add_text(buf, s, escape=True):
            if not s:
                return
            txt = _escape_chat_text(s) if escape else s
            buf.extend(ref_tok.encode(txt))

        def is_video_part(part):
            ptype = part.get("type")
            if ptype in ("video_url", "input_video", "video"):
                return True
            if "video_url" in part or "video" in part:
                return True
            return False

        def is_image_part(part):
            ptype = part.get("type")
            if ptype in ("input_image", "image_url", "image"):
                return True
            if "image_url" in part or "image" in part:
                return True
            return False

        for mi, m in enumerate(body.get("messages") or []):
            if not isinstance(m, dict):
                continue
            role = m.get("role") if isinstance(m.get("role"), str) else ""
            tokens.append(START_TOKEN_ID)
            tokens.extend(encode_structural(role))
            tokens.append(MESSAGE_TOKEN_ID)
            texts = []
            imgs = []
            vids = []
            nonlocal_video_seq = [video_seq]

            def consume_content(content):
                if isinstance(content, str):
                    texts.append(content)
                    add_text(tokens, content)
                    return
                if not isinstance(content, list):
                    return
                for pi, part in enumerate(content):
                    if isinstance(part, str):
                        texts.append(part)
                        add_text(tokens, part)
                        continue
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype in ("input_text", "text"):
                        txt = part.get("text")
                        if not isinstance(txt, str):
                            txt = ""
                        texts.append(txt)
                        add_text(tokens, txt)
                    elif is_image_part(part) and not (
                            ptype not in ("input_image", "image_url", "image")
                            and is_video_part(part) and "image_url" not in part):
                        img = parse_image_part(part)
                        img["role"] = role
                        img["message_index"] = mi
                        img["part_index"] = pi
                        imgs.append(img)
                        tokens.append(IMAGE_START_ID)
                        patch_start = len(tokens)
                        tokens.extend([PATCH_TOKEN_ID] * img["patch_tokens"])
                        tokens.append(IMAGE_END_ID)
                        spans.append({
                            "start": patch_start,
                            "end": patch_start + img["patch_tokens"],
                            "count": img["patch_tokens"],
                            "sha256": img["sha256"],
                            "patch_tokens": img["patch_tokens"],
                            "is_video": False,
                        })
                    elif is_video_part(part):
                        vid = parse_video_part(part)
                        vid["role"] = role
                        vid["message_index"] = mi
                        vid["part_index"] = pi
                        vid["media_seq"] = nonlocal_video_seq[0]
                        nonlocal_video_seq[0] += 1
                        vids.append(vid)
                        tokens.append(VID_START_ID)
                        for g in range(vid["grid_t"]):
                            if g > 0:
                                tokens.append(VID_SEP_ID)
                            ts_ids = tokenize_timestamp(ref_tok, vid["pair_timestamps"][g])
                            tokens.extend(ts_ids)
                            group_start = len(tokens)
                            tokens.extend([VIDEO_TOKEN_ID] * vid["tokens_per_group"])
                            spans.append({
                                "start": group_start,
                                "end": group_start + vid["tokens_per_group"],
                                "count": vid["tokens_per_group"],
                                "sha256": vid["group_hashes"][g],
                                "patch_tokens": vid["tokens_per_group"],
                                "is_video": True,
                                "media_seq": vid["media_seq"],
                                "group_idx": g,
                            })
                        tokens.append(VID_END_ID)
                    else:
                        txt = part.get("text")
                        if isinstance(txt, str):
                            texts.append(txt)
                            add_text(tokens, txt)

            consume_content(m.get("content"))
            video_seq = nonlocal_video_seq[0]
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                try:
                    add_text(tokens, json.dumps(tcs, ensure_ascii=False, sort_keys=True))
                except Exception:
                    add_text(tokens, str(tcs))
            if role == "tool" and isinstance(m.get("tool_call_id"), str):
                add_text(tokens, m["tool_call_id"])
            tokens.append(EOT_TOKEN_ID)
            msg_records.append({
                "index": mi,
                "role": role,
                "text": " ".join(t for t in texts if t),
                "images": imgs,
                "videos": vids,
            })
        tokens.append(START_TOKEN_ID)
        tokens.extend(encode_structural("assistant"))
        return tokens, spans, msg_records

    def phrase_colors(seq):
        seq = [s for s in seq if isinstance(s, str) and s]
        if not seq:
            return "colored"
        return ", then ".join(seq)

    def video_colors(v):
        colors = compress_colors(v.get("group_colors") or [])
        return colors if colors else ["colored"]

    def describe_video(v):
        seq = video_colors(v)
        return "This video shows %s frames over time." % phrase_colors(seq)

    def decide_reply(msg_records):
        user_records = [r for r in msg_records if r["role"] == "user"]
        last_user = user_records[-1] if user_records else {"text": "", "images": [], "videos": []}
        last_text = last_user.get("text", "")
        low = last_text.lower()
        tool_videos = [v for r in msg_records if r["role"] == "tool" for v in r.get("videos", [])]
        last_imgs = last_user.get("images", [])
        last_vids = last_user.get("videos", [])

        if tool_videos and any(k in low for k in ("tool", "returned", "color", "video")):
            v = tool_videos[-1]
            seq = video_colors(v)
            return {
                "content": "The tool returned a video showing %s in order." % phrase_colors(seq),
                "reasoning_content": "The tool video frames were identified in temporal order as %s."
                                     % phrase_colors(seq),
            }
        if last_imgs and last_vids:
            img = last_imgs[-1]
            v = last_vids[-1]
            seq = video_colors(v)
            return {
                "content": "The image is %s. The video shows %s in order."
                           % (img.get("color", "unknown"), phrase_colors(seq)),
                "reasoning_content": "The attached image is predominantly %s, and the video frames progress as %s."
                                     % (img.get("color", "unknown"), phrase_colors(seq)),
            }
        target_videos = list(last_vids)
        if not target_videos:
            target_videos = [v for r in user_records for v in r.get("videos", [])]
        if target_videos:
            v = target_videos[-1]
            seq = video_colors(v)
            if "describe" in low or "what is in this video" in low:
                return {
                    "content": describe_video(v),
                    "reasoning_content": "The video frames show %s over time." % phrase_colors(seq),
                }
            if ("sequence" in low or "order" in low or "color" in low or "colour" in low
                    or "colors" in low):
                return {
                    "content": "The video shows %s in order." % phrase_colors(seq),
                    "reasoning_content": "I inspected the frames in temporal order and saw %s."
                                         % phrase_colors(seq),
                }
            return {
                "content": describe_video(v),
                "reasoning_content": "The video frames show %s over time." % phrase_colors(seq),
            }
        if last_imgs:
            img = last_imgs[-1]
            color = img.get("color", "unknown")
            if "describe" in low:
                return {
                    "content": "This is a %dx%d test image containing colored regions."
                               % (img.get("width", 0), img.get("height", 0)),
                    "reasoning_content": "The image is a synthetic test pattern.",
                }
            if color in ("red", "green", "blue", "yellow", "white", "black"):
                return {
                    "content": "The dominant color of the image is %s." % color,
                    "reasoning_content": "The image is predominantly %s." % color,
                }
            return {
                "content": "This is a synthetic colored test image.",
                "reasoning_content": "The image is a synthetic test pattern.",
            }
        if re.search(r"\b2\s*\+\s*2\b", last_text) or "2+2" in low:
            return {"content": "4", "reasoning_content": "Two plus two equals four."}
        if "capital of france" in low:
            return {"content": "The capital of France is Paris.",
                    "reasoning_content": "Paris is the capital of France."}
        if low.strip() in ("hello", "hi"):
            return {"content": "Hello!", "reasoning_content": "The user greeted me."}
        return {"content": "OK", "reasoning_content": "I will answer concisely."}

    def build_stats():
        with state["lock"]:
            vfc = {
                "entries": len(state["vision_feature_cache"]),
                "bytes": state["vision_feature_bytes"],
                "budget_bytes": budget_bytes,
                "hits": state["vision_feature_hits"],
                "misses": state["vision_feature_misses"],
            }
            weight = target_weight_hbm_gib + vision_weight_hbm_gib + 0.1
            return {
                "vision": True,
                "video": True,
                "vision_encodes": state["vision_encodes"],
                "video_encodes": state["video_encodes"],
                "video_groups_encoded": state["video_groups_encoded"],
                "vision_weight_hbm_gib": vision_weight_hbm_gib,
                "target_weight_hbm_gib": target_weight_hbm_gib,
                "weight_hbm_gib": weight,
                "vision_feature_cache": vfc,
                "spec": {
                    "enabled": bool(state["spec_enabled"]),
                    "draft_calls": state["spec_draft_calls"],
                    "draft_tokens": state["spec_draft_tokens"],
                    "accepted_tokens": state["spec_accepted_tokens"],
                },
                "prefix_cache": {
                    "host_budget_gib": state["prefix_cache_host_budget_gib"],
                    "entries": len(state["prefix_entries"]),
                    "hits": state["prefix_hits"],
                    "misses": state["prefix_misses"],
                },
                "requests": state["requests"],
                "prompt_tokens": state["prompt_tokens"],
                "cached_tokens": state["cached_tokens"],
            }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            with state["lock"]:
                if len(state["log"]) < 4000:
                    state["log"].append(fmt % args)

        def _send_json(self, code, obj):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except Exception:
                pass

        def _send_error_json(self, code, msg, typ="BadRequestError"):
            self._send_json(code, {"error": {"message": msg, "type": typ, "code": code}})

        def _read_body(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except Exception:
                n = 0
            raw = self.rfile.read(n) if n > 0 else b""
            try:
                return json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                return None

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                raw = b"ok"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except Exception:
                    pass
                return
            if path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "g2e-mock",
                        "max_model_len": 131072,
                        "capabilities": {"vision": True, "video": True},
                    }],
                })
                return
            if path == "/stats":
                self._send_json(200, build_stats())
                return
            self._send_json(404, {"error": {"message": "not found", "type": "NotFound", "code": 404}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            body = self._read_body()
            if body is None or not isinstance(body, dict):
                self._send_json(400, {"error": {"message": "invalid JSON body",
                                                "type": "BadRequest", "code": 400}})
                return
            try:
                if path == "/v1/prefix_cache":
                    if not is_num(body.get("host_gib")):
                        self._send_json(400, {"ok": False,
                                              "error": "expected numeric host_gib"})
                        return
                    gb = max(0.0, min(512.0, float(body["host_gib"])))
                    with state["lock"]:
                        state["prefix_cache_host_budget_gib"] = gb
                    self._send_json(200, {
                        "ok": True, "host_budget_gib": gb, "host_gib": 0.0,
                        "spare_pinned_gib": 0.0, "chunks": 0, "snapshots": 0,
                    })
                    return

                if path == "/v1/tokenize":
                    if isinstance(body.get("prompt"), str):
                        ids = _mock_tokenize_text(ref_tok, body["prompt"])
                        self._send_json(200, {
                            "count": len(ids), "max_model_len": 131072,
                            "token_ids": ids,
                        })
                        return
                    if isinstance(body.get("messages"), list) and body["messages"]:
                        try:
                            tokens, _spans, _records = collect_prompt(body)
                        except ValueError as exc:
                            self._send_error_json(400, str(exc))
                            return
                        self._send_json(200, {
                            "count": len(tokens), "max_model_len": 131072,
                            "token_ids": tokens,
                        })
                        return
                    self._send_error_json(400, "messages or prompt is required")
                    return

                if path == "/v1/chat/completions":
                    messages = body.get("messages")
                    if not isinstance(messages, list) or not messages:
                        self._send_error_json(400, "messages must be non-empty")
                        return
                    try:
                        tokens, spans, records = collect_prompt(body)
                    except ValueError as exc:
                        self._send_error_json(400, str(exc))
                        return
                    reply = decide_reply(records)
                    content = reply["content"]
                    reasoning = reply["reasoning_content"]
                    comp_tokens = max(1, len((content + " " + reasoning).split()))
                    with state["lock"]:
                        cached = 0
                        for prev in state["prefix_entries"]:
                            cached = max(cached, _prefix_match_len(
                                tokens, spans, prev["tokens"], prev["spans"]))
                        if cached > 0:
                            state["prefix_hits"] += 1
                        else:
                            state["prefix_misses"] += 1
                        state["prefix_entries"].append({"tokens": tokens, "spans": spans})
                        if len(state["prefix_entries"]) > 80:
                            state["prefix_entries"] = state["prefix_entries"][-80:]

                        fc = state["vision_feature_cache"]

                        def evict_if_needed():
                            while (state["vision_feature_bytes"] > budget_bytes
                                   and len(fc) > 0):
                                _old_key, old_bytes = fc.popitem(last=False)
                                state["vision_feature_bytes"] -= old_bytes

                        def insert_feature(key, tok_count):
                            if key in fc:
                                fc.move_to_end(key)
                                return
                            nbytes = (256 * 1024
                                      + max(1, tok_count) * MUSE_TEXT_HIDDEN * 2)
                            fc[key] = nbytes
                            state["vision_feature_bytes"] += nbytes
                            evict_if_needed()

                        # Lazy ViT Skipping: a media span fully covered by the
                        # restored KV prefix [0, cached) skips both feature-cache
                        # lookup and ViT encode.
                        image_spans = []
                        video_span_groups = OrderedDict()
                        for sp in sorted(spans, key=lambda s: s["start"]):
                            if int(sp["start"]) + int(sp["count"]) <= cached:
                                continue
                            if sp.get("is_video"):
                                seq = sp.get("media_seq", 0)
                                video_span_groups.setdefault(seq, []).append(sp)
                            else:
                                image_spans.append(sp)

                        for sp in image_spans:
                            sha = sp["sha256"]
                            tok_count = int(sp["count"])
                            key = (sha, tok_count, MUSE_TEXT_HIDDEN, "I")
                            if key in fc:
                                fc.move_to_end(key)
                                state["vision_feature_hits"] += 1
                            else:
                                state["vision_feature_misses"] += 1
                                state["vision_encodes"] += 1
                                insert_feature(key, tok_count)

                        for seq_key in video_span_groups:
                            group_spans = video_span_groups[seq_key]
                            miss_keys = []
                            for sp in group_spans:
                                sha = sp["sha256"]
                                tok_count = int(sp["count"])
                                key = (sha, tok_count, MUSE_TEXT_HIDDEN, "V")
                                if key in fc:
                                    fc.move_to_end(key)
                                    state["vision_feature_hits"] += 1
                                else:
                                    state["vision_feature_misses"] += 1
                                    miss_keys.append((key, tok_count))
                            if miss_keys:
                                state["video_encodes"] += 1
                                state["video_groups_encoded"] += len(miss_keys)
                                state["vision_encodes"] += 1
                                for key, tok_count in miss_keys:
                                    insert_feature(key, tok_count)

                        state["requests"] += 1
                        state["prompt_tokens"] += len(tokens)
                        state["cached_tokens"] += cached
                        if state["spec_enabled"]:
                            state["spec_draft_calls"] += 1
                            state["spec_draft_tokens"] += 4
                            state["spec_accepted_tokens"] += max(1, min(4, comp_tokens))
                    usage = {
                        "prompt_tokens": len(tokens),
                        "completion_tokens": comp_tokens,
                        "total_tokens": len(tokens) + comp_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    }
                    fresh = max(1, len(tokens) - cached)
                    timings = {
                        "prompt_n": len(tokens) - cached,
                        "cache_n": cached,
                        "prompt_ms": round(12.0 + fresh * 0.01, 3),
                        "prompt_per_second": round(fresh / max(0.012 + fresh * 1e-5, 1e-6), 3),
                        "predicted_n": comp_tokens,
                        "predicted_ms": 8.0,
                        "predicted_per_second": round(comp_tokens / 0.008, 3),
                    }
                    model = body.get("model", model_id)
                    stream = bool(body.get("stream", False))
                    include_usage = bool(stream and isinstance(body.get("stream_options"), dict)
                                         and body["stream_options"].get("include_usage"))
                    if not stream:
                        msg = {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning,
                            "reasoning": reasoning,
                        }
                        self._send_json(200, {
                            "id": "chatcmpl-video-mock",
                            "object": "chat.completion",
                            "created": 0,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "message": msg,
                                "logprobs": None,
                                "finish_reason": "stop",
                                "stop_reason": None,
                            }],
                            "usage": usage,
                            "timings": timings,
                        })
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True

                    def emit(obj):
                        data = "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"
                        self.wfile.write(data.encode("utf-8"))
                        self.wfile.flush()

                    def chunk(delta, finish=None):
                        return {
                            "id": "chatcmpl-video-mock",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": delta,
                                "logprobs": None,
                                "finish_reason": finish,
                            }],
                        }

                    emit(chunk({"role": "assistant", "content": ""}))
                    if reasoning:
                        step = max(1, (len(reasoning) + 2) // 3)
                        for i in range(0, len(reasoning), step):
                            piece = reasoning[i:i + step]
                            emit(chunk({"reasoning": piece, "reasoning_content": piece}))
                    if content:
                        step = max(1, (len(content) + 2) // 3)
                        for i in range(0, len(content), step):
                            emit(chunk({"content": content[i:i + step]}))
                    emit(chunk({}, "stop"))
                    if include_usage:
                        emit({
                            "id": "chatcmpl-video-mock",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": model,
                            "choices": [],
                            "usage": usage,
                            "timings": timings,
                        })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self._send_json(404, {"error": {"message": "not found",
                                                "type": "NotFound", "code": 404}})
            except ValueError as exc:
                try:
                    self._send_error_json(400, str(exc))
                except Exception:
                    pass
            except Exception as exc:
                try:
                    self._send_json(500, {"error": {"message": str(exc),
                                                    "type": "InternalServerError", "code": 500}})
                except Exception:
                    pass

    return Handler, state


# --------------------------------------------------------------------------- #
# Verification groups
# --------------------------------------------------------------------------- #

def resolve_golden_path(path):
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path) if os.path.exists(path) else path
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidate = os.path.join(repo_root, path)
    return os.path.abspath(candidate) if os.path.exists(candidate) else path


def load_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def query_model_name(base_url, timeout):
    req = make_req(base_url, timeout)
    st, body, raw, _ = req("GET", "/v1/models")
    errs = []
    model_name = None
    if st != 200 or not isinstance(body, dict):
        errs.append("GET /v1/models HTTP %r body=%r" % (st, clip(raw, 220)))
        return None, errs
    data = body.get("data")
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        errs.append("/v1/models data missing/empty")
    else:
        mid = data[0].get("id")
        if isinstance(mid, str) and mid:
            model_name = mid
        else:
            errs.append("/v1/models data[0].id missing")
    return model_name, errs


def run_group1(req, golden_path, media, ref_tok, checks, metrics):
    suite = "group1_capabilities_stats_tokenize"
    model_name = None

    # Golden video local metadata validation.
    golden_bytes = None
    golden_expect = None
    try:
        golden_bytes = load_bytes(golden_path)
        ffprobe_bin = media.get("ffprobe_bin")
        if not ffprobe_bin:
            raise RuntimeError("ffprobe unavailable")
        meta, expect = probe_and_expect_video(ffprobe_bin, golden_path)
        errs = []
        if not meta.get("has_video"):
            errs.append("golden video has no video stream")
        else:
            if (meta.get("width"), meta.get("height")) != (224, 112):
                errs.append("expected 224x112, got %rx%r"
                            % (meta.get("width"), meta.get("height")))
            if abs(float(meta.get("fps") or 0.0) - 2.0) > 0.02:
                errs.append("expected 2fps, got %r" % (meta.get("fps"),))
            if meta.get("nb_frames") != 4:
                errs.append("expected 4 frames, got %r" % (meta.get("nb_frames"),))
            if meta.get("duration_s") is not None and abs(float(meta["duration_s"]) - 2.0) > 0.1:
                errs.append("expected duration 2.0s, got %r" % (meta.get("duration_s"),))
        if expect is not None:
            golden_expect = expect
            if expect.get("grid_t") != 2:
                errs.append("expected 2 temporal groups, got %r" % (expect.get("grid_t"),))
            if expect.get("tokens_per_group") != 8:
                errs.append("expected 8 video tokens per group, got %r"
                            % (expect.get("tokens_per_group"),))
            if [round(x, 3) for x in expect.get("pair_timestamps", [])] != [0.0, 1.0]:
                errs.append("expected pair timestamps [0.0, 1.0], got %r"
                            % (expect.get("pair_timestamps"),))
        add_check(checks, "g1.golden_video_local_metadata", not errs,
                  "golden=%s bytes=%d sha256=%s grid_t=%r tokens_per_group=%r ts=%r"
                  % (golden_path, len(golden_bytes),
                     hashlib.sha256(golden_bytes).hexdigest()[:16],
                     expect.get("grid_t") if expect else None,
                     expect.get("tokens_per_group") if expect else None,
                     expect.get("pair_timestamps") if expect else None),
                  errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "g1.golden_video_local_metadata", False,
                  "cannot load/probe golden video %s: %s" % (golden_path, exc),
                  errors=[str(exc)], suite=suite)

    golden_url = None
    if golden_bytes is not None:
        golden_url = data_url_from_bytes(golden_bytes, "video/mp4")

    # /health
    try:
        st, _body, raw, ms = req("GET", "/health")
        errs = [] if st == 200 else ["GET /health HTTP %r body=%r" % (st, clip(raw, 160))]
        add_check(checks, "g1.health_200", st == 200,
                  "status=%r latency_ms=%.2f" % (st, ms), errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "g1.health_200", False, "exception: %s" % exc, suite=suite)

    # /v1/models capabilities.vision and capabilities.video
    try:
        st, body, raw, ms = req("GET", "/v1/models")
        errs = []
        if st != 200 or not isinstance(body, dict):
            errs.append("GET /v1/models HTTP %r body=%r" % (st, clip(raw, 220)))
        else:
            data = body.get("data")
            if not isinstance(data, list) or not data or not isinstance(data[0], dict):
                errs.append("/v1/models data missing/empty")
            else:
                mid = data[0].get("id")
                if isinstance(mid, str) and mid:
                    model_name = mid
                else:
                    errs.append("/v1/models data[0].id missing")
                caps = data[0].get("capabilities")
                if not isinstance(caps, dict):
                    errs.append("data[0].capabilities missing/invalid: %r" % (caps,))
                else:
                    if caps.get("vision") is not True:
                        errs.append("data[0].capabilities.vision=%r != True"
                                    % (caps.get("vision"),))
                    if caps.get("video") is not True:
                        errs.append("data[0].capabilities.video=%r != True"
                                    % (caps.get("video"),))
        add_check(checks, "g1.models_vision_video_capability", not errs,
                  "status=%r model=%r" % (st, model_name), errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "g1.models_vision_video_capability", False,
                  "exception: %s" % exc, suite=suite)

    # /stats video fields
    try:
        stats, serrs = get_stats(req)
        errs = list(serrs)
        detail = ""
        if stats is not None:
            vision = stats.get("vision")
            video = stats.get("video")
            if vision is not True:
                errs.append("/stats vision=%r != True" % (vision,))
            if video is not True:
                errs.append("/stats video=%r != True" % (video,))
            for key in ("video_encodes", "video_groups_encoded", "vision_encodes"):
                if not is_num(stats.get(key)):
                    errs.append("/stats %s missing/non-numeric: %r" % (key, stats.get(key)))
            vfc = stats.get("vision_feature_cache")
            if not isinstance(vfc, dict):
                errs.append("/stats vision_feature_cache missing/invalid: %r" % (vfc,))
            else:
                for key in ("entries", "bytes", "budget_bytes", "hits", "misses"):
                    if key not in vfc:
                        errs.append("/stats vision_feature_cache missing key %r" % key)
                    elif not is_num(vfc.get(key)):
                        errs.append("/stats vision_feature_cache.%s not numeric: %r"
                                    % (key, vfc.get(key)))
                if is_num(vfc.get("budget_bytes")) and float(vfc["budget_bytes"]) <= 0:
                    errs.append("/stats vision_feature_cache.budget_bytes=%r <= 0"
                                % (vfc.get("budget_bytes"),))
            detail = ("vision=%r video=%r video_encodes=%r video_groups_encoded=%r "
                      "vision_encodes=%r vfc=%s"
                      % (vision, video, stats.get("video_encodes"),
                         stats.get("video_groups_encoded"), stats.get("vision_encodes"),
                         clip(vfc, 200)))
            metrics["g1_stats_initial"] = {
                "vision": vision,
                "video": video,
                "video_encodes": stats.get("video_encodes"),
                "video_groups_encoded": stats.get("video_groups_encoded"),
                "vision_encodes": stats.get("vision_encodes"),
                "vision_feature_cache": vfc,
            }
        add_check(checks, "g1.stats_video_telemetry", not errs, detail,
                  errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "g1.stats_video_telemetry", False,
                  "exception: %s" % exc, suite=suite)

    # /v1/tokenize golden video canonical framing (BPE verified against tokenizer.json)
    try:
        errs = []
        detail = ""
        if golden_url is None:
            errs.append("golden video %s unavailable" % golden_path)
        elif golden_expect is None:
            errs.append("golden video geometry unavailable")
        else:
            msgs = [build_user_video_turn(
                make_video_part(golden_url, "video_url_object"),
                "Describe this video briefly.")]
            st_t, tok, raw_t, _ = req("POST", "/v1/tokenize", {
                "model": model_name or "muse-glimmer-1.5-30b",
                "messages": msgs,
                "reasoning_effort": "low",
            })
            if st_t != 200 or not isinstance(tok, dict):
                errs.append("POST /v1/tokenize(golden video) HTTP %r body=%r"
                            % (st_t, clip(raw_t, 260)))
            else:
                ferrs, info = check_video_token_framing(
                    tok, ref_tok, golden_expect["tokens_per_group"],
                    golden_expect["pair_timestamps"], "golden test_video.mp4")
                errs.extend(ferrs)
                detail = ("status=%r tokens=%r groups=%r video_tokens=%r separators=%r "
                          "pattern=[%r,%r) ts0_ids=%r ts1_ids=%r"
                          % (st_t, info.get("ids_len"), info.get("groups"),
                             info.get("video_tokens"), info.get("separators"),
                             info.get("pattern_start"), info.get("pattern_end"),
                             info.get("ts_token_ids")[0] if info.get("ts_token_ids") else None,
                             info.get("ts_token_ids")[1] if len(info.get("ts_token_ids") or []) > 1 else None))
                metrics["g1_tokenize_golden"] = info
        add_check(checks, "g1.tokenize_golden_video_canonical_framing", not errs, detail,
                  errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "g1.tokenize_golden_video_canonical_framing", False,
                  "exception: %s" % exc, suite=suite)

    # Literal injection safety: text containing special-video tokens + real video
    try:
        errs = []
        detail = ""
        if golden_url is None or golden_expect is None:
            errs.append("golden video/geometry unavailable for injection check")
        else:
            msgs = [{
                "role": "user",
                "content": [
                    make_text_part(INJECTION_TEXT),
                    make_video_part(golden_url, "video_url_object"),
                ],
            }]
            st_t, tok, raw_t, _ = req("POST", "/v1/tokenize", {
                "model": model_name or "muse-glimmer-1.5-30b",
                "messages": msgs,
                "reasoning_effort": "low",
            })
            if st_t != 200 or not isinstance(tok, dict):
                errs.append("POST /v1/tokenize(injection+video) HTTP %r body=%r"
                            % (st_t, clip(raw_t, 260)))
            else:
                ferrs, info = check_video_token_framing(
                    tok, ref_tok, golden_expect["tokens_per_group"],
                    golden_expect["pair_timestamps"], "injection + golden test_video.mp4")
                errs.extend(ferrs)
                ids = extract_token_ids(tok)
                if ids is not None:
                    counts = {
                        "vid_start": ids.count(VID_START_ID),
                        "vid_end": ids.count(VID_END_ID),
                        "separator": ids.count(VID_SEP_ID),
                        "video": ids.count(VIDEO_TOKEN_ID),
                    }
                    expected = {"vid_start": 1, "vid_end": 1,
                                "separator": 1, "video": 16}
                    for k, exp in expected.items():
                        if counts[k] != exp:
                            errs.append("injection tokenize count %s=%d expected %d"
                                        % (k, counts[k], exp))
                    allowed = (VID_START_ID, VID_END_ID, VID_SEP_ID, VIDEO_TOKEN_ID)
                    pat_start = info.get("pattern_start")
                    pat_end = info.get("pattern_end")
                    if pat_start is not None and pat_end is not None:
                        stray_outside_span = sum(
                            1 for i, tid in enumerate(ids)
                            if (i < pat_start or i >= pat_end) and tid in allowed)
                    else:
                        stray_outside_span = sum(1 for tid in ids if tid in allowed)
                    if stray_outside_span != 0:
                        errs.append(
                            "injection tokenize has %d stray video special token(s) "
                            "outside canonical span [%r,%r)"
                            % (stray_outside_span, pat_start, pat_end))
                    detail = ("status=%r tokens=%r counts=%s stray_outside_span=%d"
                              % (st_t, len(ids), counts, stray_outside_span))
                    metrics["g1_injection_tokenize"] = {
                        "counts": counts,
                        "ids_len": len(ids),
                        "stray_outside_span": stray_outside_span,
                    }
        add_check(checks, "g1.injection_with_video_tokenize_safety", not errs, detail,
                  errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "g1.injection_with_video_tokenize_safety", False,
                  "exception: %s" % exc, suite=suite)

    return model_name or "muse-glimmer-1.5-30b", golden_expect


def run_group2(req, model_name, golden_url, checks, metrics):
    suite = "group2_golden_video_qa"

    if golden_url is None:
        add_check(checks, "g2.golden_video_url_object_nonstream", False,
                  "golden video unavailable", errors=["golden video unavailable"], suite=suite)
        add_check(checks, "g2.golden_video_url_string_sse_stream", False,
                  "golden video unavailable", errors=["golden video unavailable"], suite=suite)
        add_check(checks, "g2.golden_input_video_part", False,
                  "golden video unavailable", errors=["golden video unavailable"], suite=suite)
        return

    prompt = "Describe this video in one brief sentence."

    # Non-stream video_url object
    check_name = "g2.golden_video_url_object_nonstream"
    errs = []
    content = ""
    try:
        msgs = [build_user_video_turn(
            make_video_part(golden_url, "video_url_object"), prompt)]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 300)))
        else:
            if isinstance(body.get("error"), dict):
                errs.append("response contains error: %r" % clip(body.get("error"), 180))
            msg = validate_chat_body(body, errs, check_name, require_alpha=True)
            if msg is not None and isinstance(msg.get("content"), str):
                content = msg["content"]
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                errs.append("invalid finish_reason %r" % (fr,))
        add_check(checks, check_name, not errs,
                  "status=%r latency_ms=%.1f content=%r"
                  % (st, ms, clip(content, 180)), errors=errs, suite=suite)
        metrics["g2_golden_object"] = {"status": st, "content": clip(content, 240),
                                       "latency_ms": round(ms, 2)}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g2_golden_object"] = {"error": str(exc)}

    # SSE streaming video_url string + include_usage
    check_name = "g2.golden_video_url_string_sse_stream"
    errs = []
    content = ""
    reasoning = ""
    try:
        msgs = [build_user_video_turn(
            make_video_part(golden_url, "video_url_string"), prompt)]
        st, _body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        events = []
        done = False
        usage = None
        finish_reason = None
        if st != 200:
            errs.append("HTTP %r body=%r" % (st, clip(raw, 260)))
        else:
            parsed = parse_sse(raw)
            events = parsed["events"]
            done = parsed["done"]
            errs.extend(parsed["errors"])
            if not done:
                errs.append("SSE stream did not terminate with data: [DONE]")
            if not events:
                errs.append("SSE stream contained no JSON chunks")
            cparts, rparts = [], []
            for ev in events:
                if not isinstance(ev, dict):
                    errs.append("SSE chunk is not a JSON object: %r" % clip(ev, 80))
                    continue
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                chs = ev.get("choices")
                if not isinstance(chs, list):
                    continue
                for ch in chs:
                    if not isinstance(ch, dict):
                        continue
                    if ch.get("finish_reason") is not None:
                        finish_reason = ch.get("finish_reason")
                    delta = ch.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    rv = delta.get("reasoning_content")
                    if not isinstance(rv, str):
                        rv = delta.get("reasoning")
                    if isinstance(rv, str) and rv:
                        rparts.append(rv)
                    cv = delta.get("content")
                    if isinstance(cv, str) and cv:
                        cparts.append(cv)
            content = "".join(cparts)
            reasoning = "".join(rparts)
            if not content.strip():
                errs.append("reconstructed streaming content is empty")
            else:
                errs.extend("stream content: %s" % e for e in looks_coherent(content))
                if not re.search(r"[A-Za-z]{2,}", content):
                    errs.append("stream content has no alphabetic description: %r"
                                % clip(content, 160))
            if reasoning:
                errs.extend("stream reasoning: %s" % e for e in looks_coherent(reasoning))
            if finish_reason not in ("stop", "length"):
                errs.append("invalid stream finish_reason %r" % (finish_reason,))
            if not isinstance(usage, dict):
                errs.append("SSE stream missing usage object (include_usage=true)")
            else:
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if not is_num(usage.get(key)):
                        errs.append("SSE usage.%s missing/non-numeric: %r"
                                    % (key, usage.get(key)))
                if is_num(usage.get("prompt_tokens")) and int(usage["prompt_tokens"]) <= 0:
                    errs.append("SSE usage.prompt_tokens=%r <= 0" % (usage.get("prompt_tokens"),))
        add_check(checks, check_name, not errs,
                  "status=%r chunks=%d done=%s usage=%s content=%r"
                  % (st, len(events), done, clip(usage, 140), clip(content, 180)),
                  errors=errs, suite=suite)
        metrics["g2_golden_stream"] = {
            "status": st, "chunks": len(events), "done": done,
            "content": clip(content, 240), "reasoning": clip(reasoning, 160),
            "usage": usage, "latency_ms": round(ms, 2),
        }
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g2_golden_stream"] = {"error": str(exc)}

    # input_video part format
    check_name = "g2.golden_input_video_part"
    errs = []
    content = ""
    try:
        msgs = [build_user_video_turn(
            make_video_part(golden_url, "input_video"), prompt)]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 300)))
        else:
            if isinstance(body.get("error"), dict):
                errs.append("response contains error: %r" % clip(body.get("error"), 180))
            msg = validate_chat_body(body, errs, check_name, require_alpha=True)
            if msg is not None and isinstance(msg.get("content"), str):
                content = msg["content"]
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                errs.append("invalid finish_reason %r" % (fr,))
        add_check(checks, check_name, not errs,
                  "status=%r latency_ms=%.1f content=%r"
                  % (st, ms, clip(content, 180)), errors=errs, suite=suite)
        metrics["g2_golden_input_video"] = {"status": st, "content": clip(content, 240),
                                            "latency_ms": round(ms, 2)}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g2_golden_input_video"] = {"error": str(exc)}


def run_group3(req, model_name, media, ref_tok, checks, metrics):
    suite = "group3_temporal_comprehension"
    exp = media["g3_expect"]
    g3_nonce = media["g3_nonce"]
    g3_url = media["g3_tricolor_6s_url"]
    prompt = ("Session %s: List the exact sequence of colors in this video over time. "
              "Reply with the three color words in order." % g3_nonce)
    metrics["g3_nonce"] = g3_nonce
    metrics["g3_tag_hex"] = media["g3_tag_hex"]

    # /v1/tokenize 6 groups / 48 tokens / 5 separators framing
    check_name = "g3.tokenize_six_groups_framing"
    errs = []
    info = {}
    try:
        msgs = [build_user_video_turn(
            make_video_part(g3_url, "video_url_object"), prompt)]
        st, tok, raw, _ = req("POST", "/v1/tokenize", {
            "model": model_name, "messages": msgs, "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(tok, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 260)))
        else:
            ferrs, info = check_video_token_framing(
                tok, ref_tok, exp["tokens_per_group"], exp["pair_timestamps"],
                "synthetic 6s RED->GREEN->BLUE (per-run g3 tag)")
            errs.extend(ferrs)
            if info.get("groups") != 6:
                errs.append("expected 6 temporal groups, got %r" % (info.get("groups"),))
            if info.get("separators") != 5:
                errs.append("expected 5 separators, got %r" % (info.get("separators"),))
            if info.get("video_tokens") != 48:
                errs.append("expected 48 <|video|> tokens, got %r"
                            % (info.get("video_tokens"),))
        add_check(checks, check_name, not errs,
                  "status=%r tokens=%r groups=%r video_tokens=%r separators=%r "
                  "pattern=[%r,%r) ts_ids=%r nonce=%s"
                  % (st, info.get("ids_len"), info.get("groups"),
                     info.get("video_tokens"), info.get("separators"),
                     info.get("pattern_start"), info.get("pattern_end"),
                     clip(info.get("ts_token_ids"), 220), g3_nonce),
                  errors=errs, suite=suite)
        metrics["g3_tokenize"] = {k: info.get(k) for k in (
            "ids_len", "groups", "tokens_per_group", "video_tokens", "separators",
            "pattern_start", "pattern_end")}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g3_tokenize"] = {"error": str(exc)}

    # Chat color sequence + /stats chunked ViT telemetry
    stats0, serrs0 = None, []
    try:
        stats0, serrs0 = get_stats(req)
    except Exception as exc:
        serrs0 = ["GET /stats exception: %s" % exc]

    check_name = "g3.temporal_color_order_red_green_blue"
    errs = []
    content = ""
    content_ok = False
    try:
        msgs = [build_user_video_turn(
            make_video_part(g3_url, "video_url_object"), prompt)]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 300)))
        else:
            if isinstance(body.get("error"), dict):
                errs.append("response contains error: %r" % clip(body.get("error"), 180))
            msg = validate_chat_body(body, errs, check_name)
            if msg is not None and isinstance(msg.get("content"), str):
                content = msg["content"]
                cerrs = check_content_color_order(content, ["red", "green", "blue"], check_name)
                errs.extend(cerrs)
                content_ok = not cerrs
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                errs.append("invalid finish_reason %r" % (fr,))
        add_check(checks, check_name, not errs,
                  "status=%r latency_ms=%.1f content=%r"
                  % (st, ms, clip(content, 180)), errors=errs, suite=suite)
        metrics["g3_temporal"] = {"status": st, "content": clip(content, 240),
                                  "latency_ms": round(ms, 2)}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g3_temporal"] = {"error": str(exc)}

    # Telemetry check after the Group 3 chat request
    try:
        stats1, serrs1 = get_stats(req)
        terrs = []
        if stats0 is None:
            terrs.extend(serrs0 or ["/stats before request unavailable"])
            enc0 = grp0 = None
        else:
            enc0 = stats_int(stats0, ["video_encodes"])
            grp0 = stats_int(stats0, ["video_groups_encoded"])
            if enc0 is None:
                terrs.append("/stats video_encodes missing/invalid before request")
            if grp0 is None:
                terrs.append("/stats video_groups_encoded missing/invalid before request")
        if stats1 is None:
            terrs.extend(serrs1 or ["/stats after request unavailable"])
            enc1 = grp1 = None
        else:
            enc1 = stats_int(stats1, ["video_encodes"])
            grp1 = stats_int(stats1, ["video_groups_encoded"])
            if enc1 is None:
                terrs.append("/stats video_encodes missing/invalid after request")
            if grp1 is None:
                terrs.append("/stats video_groups_encoded missing/invalid after request")
        if enc0 is not None and enc1 is not None and enc1 - enc0 != 1:
            terrs.append("video_encodes delta %r -> %r (expected +1)" % (enc0, enc1))
        if grp0 is not None and grp1 is not None and grp1 - grp0 != 6:
            terrs.append("video_groups_encoded delta %r -> %r (expected +6)" % (grp0, grp1))
        add_check(checks, "g3.stats_chunked_vit_telemetry", not terrs,
                  "video_encodes %r->%r video_groups_encoded %r->%r"
                  % (enc0, enc1, grp0, grp1),
                  errors=terrs, suite=suite)
        metrics["g3_telemetry"] = {"video_encodes_before": enc0,
                                   "video_encodes_after": enc1,
                                   "video_groups_before": grp0,
                                   "video_groups_after": grp1}
    except Exception as exc:
        add_check(checks, "g3.stats_chunked_vit_telemetry", False,
                  "exception: %s" % exc, suite=suite)


def run_group4(req, model_name, media, checks, metrics):
    suite = "group4_formats_mixed_tool_errors"

    # Pre-extracted PNG frame-list video
    check_name = "g4.frame_list_temporal_colors_red_green_blue"
    errs = []
    content = ""
    try:
        prompt = ("What is the sequence of colors in this video over time? "
                  "Reply with the three color words in order.")
        msgs = [{
            "role": "user",
            "content": [
                {"type": "video", "video": list(media["frame_urls"])},
                make_text_part(prompt),
            ],
        }]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 300)))
        else:
            if isinstance(body.get("error"), dict):
                errs.append("response contains error: %r" % clip(body.get("error"), 180))
            msg = validate_chat_body(body, errs, check_name)
            if msg is not None and isinstance(msg.get("content"), str):
                content = msg["content"]
                errs.extend(check_content_color_order(
                    content, ["red", "green", "blue"], check_name))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                errs.append("invalid finish_reason %r" % (fr,))
        add_check(checks, check_name, not errs,
                  "status=%r latency_ms=%.1f content=%r"
                  % (st, ms, clip(content, 180)), errors=errs, suite=suite)
        metrics["g4_frame_list"] = {"status": st, "content": clip(content, 240),
                                    "latency_ms": round(ms, 2)}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g4_frame_list"] = {"error": str(exc)}

    # Mixed image + video + text request
    check_name = "g4.mixed_image_video_yellow_and_red_then_blue"
    errs = []
    content = ""
    try:
        prompt = ("What is the color of the image, and what is the sequence of colors "
                  "in the video over time? Mention the image color and the video colors in order.")
        msgs = [{
            "role": "user",
            "content": [
                make_image_part(media["yellow_url"], "image_url_string"),
                make_video_part(media["bicolor_4s_url"], "video_url_object"),
                make_text_part(prompt),
            ],
        }]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 300)))
        else:
            if isinstance(body.get("error"), dict):
                errs.append("response contains error: %r" % clip(body.get("error"), 180))
            msg = validate_chat_body(body, errs, check_name)
            if msg is not None and isinstance(msg.get("content"), str):
                content = msg["content"]
                low = content.lower()
                if not re.search(r"\byellow\b", low):
                    errs.append("response does not mention yellow image color: %r"
                                % clip(content, 200))
                errs.extend(check_content_color_order(
                    content, ["red", "blue"], check_name))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                errs.append("invalid finish_reason %r" % (fr,))
        add_check(checks, check_name, not errs,
                  "status=%r latency_ms=%.1f content=%r"
                  % (st, ms, clip(content, 200)), errors=errs, suite=suite)
        metrics["g4_mixed"] = {"status": st, "content": clip(content, 260),
                               "latency_ms": round(ms, 2)}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g4_mixed"] = {"error": str(exc)}

    # role="tool" video after an assistant tool call
    check_name = "g4.tool_role_video_coherent_colors"
    errs = []
    content = ""
    try:
        msgs = [
            {"role": "user", "content": [make_text_part(
                "Please call the fetch_video tool to get the sample video.")]},
            {
                "role": "assistant",
                "content": "Calling the tool.",
                "tool_calls": [{
                    "id": "call_video_tool_1",
                    "type": "function",
                    "function": {"name": "fetch_video", "arguments": "{\"sample\":\"color\"}"},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_video_tool_1",
                "name": "fetch_video",
                "content": [
                    make_text_part("fetch_video result:"),
                    make_video_part(media["bicolor_4s_url"], "video_url_object"),
                ],
            },
            {"role": "user", "content": [make_text_part(
                "What color sequence did the tool return? Answer with the color words in order.")]},
        ]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": msgs,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            errs.append("HTTP %r body=%r" % (st, clip(raw, 300)))
        else:
            if isinstance(body.get("error"), dict):
                errs.append("response contains error: %r" % clip(body.get("error"), 180))
            msg = validate_chat_body(body, errs, check_name)
            if msg is not None and isinstance(msg.get("content"), str):
                content = msg["content"]
                errs.extend(check_content_color_order(
                    content, ["red", "blue"], check_name))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                errs.append("invalid finish_reason %r" % (fr,))
        add_check(checks, check_name, not errs,
                  "status=%r latency_ms=%.1f content=%r"
                  % (st, ms, clip(content, 200)), errors=errs, suite=suite)
        metrics["g4_tool_role"] = {"status": st, "content": clip(content, 260),
                                   "latency_ms": round(ms, 2)}
    except Exception as exc:
        add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
        metrics["g4_tool_role"] = {"error": str(exc)}

    # Error handling: all must return HTTP 400 with a JSON error body (not 500)
    error_cases = [
        ("g4.error_corrupt_video_400",
         make_video_part(media["corrupt_url"], "video_url_object"),
         "corrupt random bytes data:video/mp4"),
        ("g4.error_audio_only_mp4_400",
         make_video_part(media["audio_only_url"], "video_url_object"),
         "audio-only MP4"),
        ("g4.error_unsupported_url_scheme_400",
         {"type": "video_url", "video_url": "http://127.0.0.1/fake.mp4"},
         "unsupported http URL scheme"),
        ("g4.error_empty_frame_list_400",
         {"type": "video", "video": []},
         "empty PNG frame list"),
    ]
    for check_name, bad_part, label in error_cases:
        errs = []
        detail = ""
        try:
            msgs = [build_user_video_turn(bad_part, "Describe this video briefly.")]
            st, body, raw, ms = req("POST", "/v1/chat/completions", {
                "model": model_name,
                "messages": msgs,
                "temperature": 0,
                "max_tokens": 32,
                "reasoning_effort": "low",
            })
            if st != 400:
                errs.append("%s: expected HTTP 400, got %r body=%r"
                            % (label, st, clip(raw, 260)))
            if not isinstance(body, dict):
                errs.append("%s: response body is not a JSON object: %r"
                            % (label, clip(raw, 200)))
            else:
                if "error" not in body or not body.get("error"):
                    errs.append("%s: JSON body missing error field: %r"
                                % (label, clip(body, 200)))
            detail = "status=%r error=%r" % (st, clip(body.get("error") if isinstance(body, dict) else raw, 220))
            add_check(checks, check_name, not errs, detail, errors=errs, suite=suite)
            metrics[check_name] = {"status": st, "error": clip(
                body.get("error") if isinstance(body, dict) else raw, 220)}
        except Exception as exc:
            add_check(checks, check_name, False, "exception: %s" % exc, suite=suite)
            metrics[check_name] = {"error": str(exc)}


def _run_group5_body(req, model_name, media, ref_tok, checks, metrics):
    suite = "group5_video_prefix_cache_lru"
    nonce = media["g5_nonce"]
    primary_url = media["g5_primary_url"]
    reverse_url = media["reverse_6s_url"]
    exp6 = media["g5_expect"]
    metrics["g5_nonce"] = nonce

    system_a = "You are a precise video QA assistant. Cache test session %s." % nonce
    q1 = ("Session %s: What is the sequence of colors in this video over time? "
          "Reply with the color words in order." % nonce)
    messages_a = [
        {"role": "system", "content": system_a},
        build_user_video_turn(make_video_part(primary_url, "video_url_object"), q1),
    ]
    messages_c = [
        {"role": "system", "content": system_a},
        build_user_video_turn(make_video_part(reverse_url, "video_url_object"), q1),
    ]

    # Tokenize Step A to obtain exact video group spans and framing bounds.
    ids_a = None
    video_tok_end = None
    first_group_start = None
    tok_errs = []
    try:
        st_tok, tok, raw_tok, _ = req("POST", "/v1/tokenize", {
            "model": model_name, "messages": messages_a, "reasoning_effort": "low",
        })
        if st_tok != 200 or not isinstance(tok, dict):
            tok_errs.append("POST /v1/tokenize(stepA) HTTP %r body=%r"
                            % (st_tok, clip(raw_tok, 220)))
        else:
            ids_a = extract_token_ids(tok)
            if ids_a is None:
                tok_errs.append("stepA tokenize missing token_ids")
            else:
                ferrs, info = check_video_token_framing(
                    tok, ref_tok, exp6["tokens_per_group"], exp6["pair_timestamps"],
                    "Group5 primary tagged 6s video")
                tok_errs.extend(ferrs)
                video_tok_end = info.get("video_tokens_end")
                first_group_start = info.get("video_tokens_start")
                if info.get("groups") != 6:
                    tok_errs.append("expected 6 group spans in stepA tokenize, got %r"
                                    % (info.get("groups"),))
                if info.get("tokens_per_group") != 8:
                    tok_errs.append("expected 8 tokens per group, got %r"
                                    % (info.get("tokens_per_group"),))
    except Exception as exc:
        tok_errs.append("exception: %s" % exc)
    add_check(checks, "g5.tokenize_primary_video_span", not tok_errs,
              "nonce=%s ids_len=%r first_group_start=%r video_tok_end=%r"
              % (nonce, len(ids_a) if ids_a is not None else None,
                 first_group_start, video_tok_end),
              errors=tok_errs, suite=suite)
    metrics["g5_step_a_span"] = {"first_group_start": first_group_start,
                                 "video_tok_end": video_tok_end}

    # ---------------- Turn 1: cold encode of 6-group primary video ----------------
    stats0, serrs0 = get_stats(req)
    stats1 = None
    content_a = ""
    enc0 = grp0 = venc0 = None
    enc1 = grp1 = venc1 = None
    step_a_errs = list(serrs0)
    try:
        if stats0 is not None:
            enc0 = stats_int(stats0, ["video_encodes"])
            grp0 = stats_int(stats0, ["video_groups_encoded"])
            venc0 = stats_int(stats0, ["vision_encodes"])
            for nm, val in (("video_encodes", enc0), ("video_groups_encoded", grp0),
                            ("vision_encodes", venc0)):
                if val is None:
                    step_a_errs.append("/stats %s missing/invalid before Turn 1" % nm)
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": messages_a,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            step_a_errs.append("Turn 1 chat HTTP %r body=%r" % (st, clip(raw, 240)))
        else:
            if isinstance(body.get("error"), dict):
                step_a_errs.append("Turn 1 response contains error: %r"
                                   % clip(body.get("error"), 180))
            msg = validate_chat_body(body, step_a_errs, "turn1")
            if msg is not None and isinstance(msg.get("content"), str):
                content_a = msg["content"]
                step_a_errs.extend(check_content_color_order(
                    content_a, ["red", "green", "blue"], "turn1"))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                step_a_errs.append("invalid finish_reason %r" % (fr,))
        stats1, serrs1 = get_stats(req)
        step_a_errs.extend(serrs1)
        if stats1 is not None:
            enc1 = stats_int(stats1, ["video_encodes"])
            grp1 = stats_int(stats1, ["video_groups_encoded"])
            venc1 = stats_int(stats1, ["vision_encodes"])
            for nm, val in (("video_encodes", enc1), ("video_groups_encoded", grp1),
                            ("vision_encodes", venc1)):
                if val is None:
                    step_a_errs.append("/stats %s missing/invalid after Turn 1" % nm)
        if enc0 is not None and enc1 is not None and enc1 - enc0 != 1:
            step_a_errs.append("Turn 1 video_encodes %r -> %r (expected +1)" % (enc0, enc1))
        if grp0 is not None and grp1 is not None and grp1 - grp0 != 6:
            step_a_errs.append("Turn 1 video_groups_encoded %r -> %r (expected +6)"
                               % (grp0, grp1))
        add_check(checks, "g5.turn1_initial_cold_encode", not step_a_errs,
                  "nonce=%s video_encodes %r->%r video_groups_encoded %r->%r "
                  "vision_encodes %r->%r content=%r"
                  % (nonce, enc0, enc1, grp0, grp1, venc0, venc1, clip(content_a, 160)),
                  errors=step_a_errs, suite=suite)
        metrics["g5_turn1"] = {
            "video_encodes_before": enc0, "video_encodes_after": enc1,
            "video_groups_before": grp0, "video_groups_after": grp1,
            "vision_encodes_before": venc0, "vision_encodes_after": venc1,
            "content": clip(content_a, 220),
        }
    except Exception as exc:
        add_check(checks, "g5.turn1_initial_cold_encode", False,
                  "exception: %s" % exc, suite=suite)
        metrics["g5_turn1"] = {"error": str(exc)}

    # ---------------- Turn 2: follow-up turn -> prefix cache hit / Lazy ViT skipping ----------------
    cached_b = None
    content_b = ""
    enc2 = grp2 = venc2 = None
    step_b_errs = []
    try:
        if stats1 is None:
            step_b_errs.append("Turn 1 /stats unavailable")
        assistant_content = content_a if content_a.strip() else "The video shows red, then green, then blue in order."
        messages_b = list(messages_a) + [
            {"role": "assistant", "content": assistant_content},
            {"role": "user", "content": [make_text_part(
                "Follow-up: what was the sequence of colors in the video in the first "
                "message? Reply with the color words in order.")]},
        ]
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": messages_b,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            step_b_errs.append("Turn 2 chat HTTP %r body=%r" % (st, clip(raw, 240)))
        else:
            cached_b = cached_tokens_of(body)
            if isinstance(body.get("error"), dict):
                step_b_errs.append("Turn 2 response contains error: %r"
                                   % clip(body.get("error"), 180))
            msg = validate_chat_body(body, step_b_errs, "turn2")
            if msg is not None and isinstance(msg.get("content"), str):
                content_b = msg["content"]
                step_b_errs.extend(check_content_color_order(
                    content_b, ["red", "green", "blue"], "turn2"))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                step_b_errs.append("invalid finish_reason %r" % (fr,))
        if cached_b is None or not is_num(cached_b) or float(cached_b) <= 0:
            step_b_errs.append("Turn 2 cached_tokens=%r (expected > 0)" % (cached_b,))
        if video_tok_end is None:
            step_b_errs.append("video_tok_end unavailable from Step A tokenize")
        elif cached_b is not None and is_num(cached_b) and float(cached_b) < float(video_tok_end):
            step_b_errs.append("Turn 2 cached_tokens=%r < video_tok_end=%r "
                               "(video span not fully restored)" % (cached_b, video_tok_end))
        stats2, serrs2 = get_stats(req)
        step_b_errs.extend(serrs2)
        if stats2 is not None:
            enc2 = stats_int(stats2, ["video_encodes"])
            grp2 = stats_int(stats2, ["video_groups_encoded"])
            venc2 = stats_int(stats2, ["vision_encodes"])
            for nm, val in (("video_encodes", enc2), ("video_groups_encoded", grp2),
                            ("vision_encodes", venc2)):
                if val is None:
                    step_b_errs.append("/stats %s missing/invalid after Turn 2" % nm)
        if enc1 is not None and enc2 is not None and enc2 != enc1:
            step_b_errs.append("video_encodes increased on cached multi-turn: %r -> %r"
                               % (enc1, enc2))
        if grp1 is not None and grp2 is not None and grp2 != grp1:
            step_b_errs.append("video_groups_encoded increased on cached multi-turn: %r -> %r"
                               % (grp1, grp2))
        if venc1 is not None and venc2 is not None and venc2 != venc1:
            step_b_errs.append("vision_encodes increased on cached multi-turn: %r -> %r"
                               % (venc1, venc2))
        add_check(checks, "g5.turn2_prefix_cache_lazy_vit_skipping", not step_b_errs,
                  "cached_tokens=%r video_tok_end=%r video_encodes %r->%r "
                  "video_groups_encoded %r->%r vision_encodes %r->%r content=%r"
                  % (cached_b, video_tok_end, enc1, enc2, grp1, grp2, venc1, venc2,
                     clip(content_b, 160)),
                  errors=step_b_errs, suite=suite)
        metrics["g5_turn2"] = {
            "cached_tokens": cached_b, "video_tok_end": video_tok_end,
            "video_encodes_before": enc1, "video_encodes_after": enc2,
            "video_groups_before": grp1, "video_groups_after": grp2,
            "vision_encodes_before": venc1, "vision_encodes_after": venc2,
            "content": clip(content_b, 220),
        }
    except Exception as exc:
        add_check(checks, "g5.turn2_prefix_cache_lazy_vit_skipping", False,
                  "exception: %s" % exc, suite=suite)
        metrics["g5_turn2"] = {"error": str(exc)}

    # ---------------- Collision immunity: same shape/fps/duration/prompt, reversed colors ----------------
    cached_c = None
    content_c = ""
    enc3 = grp3 = venc3 = None
    step_c_errs = []
    try:
        if ids_a is None:
            step_c_errs.append("Step A token_ids unavailable")
        st_tok_c, tok_c, raw_tok_c, _ = req("POST", "/v1/tokenize", {
            "model": model_name, "messages": messages_c, "reasoning_effort": "low",
        })
        if st_tok_c != 200 or not isinstance(tok_c, dict):
            step_c_errs.append("Step C /v1/tokenize HTTP %r body=%r"
                               % (st_tok_c, clip(raw_tok_c, 200)))
        else:
            ids_c_tok = extract_token_ids(tok_c)
            if ids_c_tok is None:
                step_c_errs.append("Step C tokenize missing token_ids")
            elif ids_a is not None and ids_c_tok != ids_a:
                step_c_errs.append(
                    "Step C token_ids differ from Step A despite identical text/shape/duration "
                    "(lenA=%d lenC=%d)" % (len(ids_a), len(ids_c_tok)))
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": messages_c,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            step_c_errs.append("Step C chat HTTP %r body=%r" % (st, clip(raw, 240)))
        else:
            cached_c = cached_tokens_of(body)
            if isinstance(body.get("error"), dict):
                step_c_errs.append("Step C response contains error: %r"
                                   % clip(body.get("error"), 180))
            msg = validate_chat_body(body, step_c_errs, "collision")
            if msg is not None and isinstance(msg.get("content"), str):
                content_c = msg["content"]
                step_c_errs.extend(check_content_color_order(
                    content_c, ["blue", "green", "red"], "collision"))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                step_c_errs.append("invalid finish_reason %r" % (fr,))
        if cached_c is None or not is_num(cached_c):
            step_c_errs.append("Step C cached_tokens missing/invalid: %r" % (cached_c,))
        else:
            if video_tok_end is None:
                step_c_errs.append("video_tok_end unavailable for cached_tokens bound")
            elif float(cached_c) >= float(video_tok_end):
                step_c_errs.append(
                    "Step C cached_tokens=%r >= video_tok_end=%r (video prefix collision!)"
                    % (cached_c, video_tok_end))
            if first_group_start is not None and float(cached_c) > float(first_group_start):
                step_c_errs.append(
                    "Step C cached_tokens=%r > first_group_start=%r (stale video tokens reused)"
                    % (cached_c, first_group_start))
        stats3, serrs3 = get_stats(req)
        step_c_errs.extend(serrs3)
        if stats3 is not None:
            enc3 = stats_int(stats3, ["video_encodes"])
            grp3 = stats_int(stats3, ["video_groups_encoded"])
            venc3 = stats_int(stats3, ["vision_encodes"])
        add_check(checks, "g5.collision_same_shape_reversed_color_cache_miss", not step_c_errs,
                  "cached_tokens=%r first_group_start=%r video_tok_end=%r content=%r"
                  % (cached_c, first_group_start, video_tok_end, clip(content_c, 180)),
                  errors=step_c_errs, suite=suite)
        metrics["g5_collision"] = {
            "cached_tokens": cached_c,
            "first_group_start": first_group_start,
            "video_tok_end": video_tok_end,
            "content": clip(content_c, 220),
        }
    except Exception as exc:
        add_check(checks, "g5.collision_same_shape_reversed_color_cache_miss", False,
                  "exception: %s" % exc, suite=suite)
        metrics["g5_collision"] = {"error": str(exc)}

    # ---------------- Vision Feature LRU hit with a brand-new system prompt ----------------
    cached_d = None
    hits_before = hits_after = None
    enc_before_d = enc_after_d = None
    grp_before_d = grp_after_d = None
    venc_before_d = venc_after_d = None
    first_group_start_d = None
    content_d = ""
    step_d_errs = []
    try:
        new_system = ("You are a terse video inspector. Brand new prefix %s."
                      % uuid.uuid4().hex[:12])
        messages_d = [
            {"role": "system", "content": new_system},
            build_user_video_turn(make_video_part(primary_url, "video_url_object"), q1),
        ]
        # Tokenize messages_d to obtain Step D's own video start offset.
        st_tok_d, tok_d, raw_tok_d, _ = req("POST", "/v1/tokenize", {
            "model": model_name, "messages": messages_d, "reasoning_effort": "low",
        })
        if st_tok_d != 200 or not isinstance(tok_d, dict):
            step_d_errs.append("Step D /v1/tokenize HTTP %r body=%r"
                               % (st_tok_d, clip(raw_tok_d, 220)))
        else:
            ferrs_d, info_d = check_video_token_framing(
                tok_d, ref_tok, exp6["tokens_per_group"], exp6["pair_timestamps"],
                "Group5 Step D primary tagged 6s video")
            step_d_errs.extend(ferrs_d)
            first_group_start_d = info_d.get("video_tokens_start")
            if first_group_start_d is None:
                step_d_errs.append("Step D first_group_start_d unavailable from tokenize")
        stats_before_d, serrs_bd = get_stats(req)
        step_d_errs.extend(serrs_bd)
        if stats_before_d is not None:
            hits_before = stats_int(stats_before_d, ["vision_feature_cache", "hits"])
            enc_before_d = stats_int(stats_before_d, ["video_encodes"])
            grp_before_d = stats_int(stats_before_d, ["video_groups_encoded"])
            venc_before_d = stats_int(stats_before_d, ["vision_encodes"])
            for nm, val in (("vision_feature_cache.hits", hits_before),
                            ("video_encodes", enc_before_d),
                            ("video_groups_encoded", grp_before_d),
                            ("vision_encodes", venc_before_d)):
                if val is None:
                    step_d_errs.append("/stats %s missing before Step D" % nm)
        st, body, raw, ms = req("POST", "/v1/chat/completions", {
            "model": model_name,
            "messages": messages_d,
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        })
        if st != 200 or not isinstance(body, dict):
            step_d_errs.append("Step D chat HTTP %r body=%r" % (st, clip(raw, 240)))
        else:
            cached_d = cached_tokens_of(body)
            if isinstance(body.get("error"), dict):
                step_d_errs.append("Step D response contains error: %r"
                                   % clip(body.get("error"), 180))
            msg = validate_chat_body(body, step_d_errs, "feature_lru")
            if msg is not None and isinstance(msg.get("content"), str):
                content_d = msg["content"]
                step_d_errs.extend(check_content_color_order(
                    content_d, ["red", "green", "blue"], "feature_lru"))
            fr = finish_reason_of(body)
            if fr not in ("stop", "length"):
                step_d_errs.append("invalid finish_reason %r" % (fr,))
        if cached_d is not None and is_num(cached_d):
            if first_group_start_d is None:
                step_d_errs.append(
                    "Step D first_group_start_d unavailable for cached_tokens bound")
            elif float(cached_d) > float(first_group_start_d):
                step_d_errs.append(
                    "Step D cached_tokens=%r > first_group_start_d=%r "
                    "(prefix unexpectedly restored video)"
                    % (cached_d, first_group_start_d))
        stats_after_d, serrs_ad = get_stats(req)
        step_d_errs.extend(serrs_ad)
        if stats_after_d is not None:
            hits_after = stats_int(stats_after_d, ["vision_feature_cache", "hits"])
            enc_after_d = stats_int(stats_after_d, ["video_encodes"])
            grp_after_d = stats_int(stats_after_d, ["video_groups_encoded"])
            venc_after_d = stats_int(stats_after_d, ["vision_encodes"])
            for nm, val in (("vision_feature_cache.hits", hits_after),
                            ("video_encodes", enc_after_d),
                            ("video_groups_encoded", grp_after_d),
                            ("vision_encodes", venc_after_d)):
                if val is None:
                    step_d_errs.append("/stats %s missing after Step D" % nm)
        if hits_before is not None and hits_after is not None:
            if hits_after - hits_before < 6:
                step_d_errs.append(
                    "vision_feature_cache.hits delta %r -> %r (expected >= 6)"
                    % (hits_before, hits_after))
        if enc_before_d is not None and enc_after_d is not None and enc_after_d != enc_before_d:
            step_d_errs.append("Step D video_encodes changed on feature LRU hit: %r -> %r"
                               % (enc_before_d, enc_after_d))
        if grp_before_d is not None and grp_after_d is not None and grp_after_d != grp_before_d:
            step_d_errs.append("Step D video_groups_encoded changed on feature LRU hit: %r -> %r"
                               % (grp_before_d, grp_after_d))
        if venc_before_d is not None and venc_after_d is not None and venc_after_d != venc_before_d:
            step_d_errs.append("Step D vision_encodes changed on feature LRU hit: %r -> %r"
                               % (venc_before_d, venc_after_d))
        add_check(checks, "g5.feature_lru_six_group_hit_new_system", not step_d_errs,
                  "hits %r->%r video_encodes %r->%r video_groups_encoded %r->%r "
                  "vision_encodes %r->%r cached_tokens=%r first_group_start_d=%r content=%r"
                  % (hits_before, hits_after, enc_before_d, enc_after_d,
                     grp_before_d, grp_after_d, venc_before_d, venc_after_d,
                     cached_d, first_group_start_d, clip(content_d, 160)),
                  errors=step_d_errs, suite=suite)
        metrics["g5_feature_lru"] = {
            "hits_before": hits_before, "hits_after": hits_after,
            "video_encodes_before": enc_before_d, "video_encodes_after": enc_after_d,
            "video_groups_before": grp_before_d, "video_groups_after": grp_after_d,
            "vision_encodes_before": venc_before_d, "vision_encodes_after": venc_after_d,
            "cached_tokens": cached_d, "first_group_start_d": first_group_start_d,
            "content": clip(content_d, 220),
        }
    except Exception as exc:
        add_check(checks, "g5.feature_lru_six_group_hit_new_system", False,
                  "exception: %s" % exc, suite=suite)
        metrics["g5_feature_lru"] = {"error": str(exc)}


def run_group5(req, model_name, media, ref_tok, checks, metrics):
    suite = "group5_video_prefix_cache_lru"
    # Enable host prefix-cache budget if a live server exposes it disabled,
    # restoring the original value afterwards (mirrors phase1/vision suite).
    pc_orig_budget = None
    try:
        st_pc, stats_pc, _raw_pc, _ = req("GET", "/stats")
        if st_pc == 200 and isinstance(stats_pc, dict):
            pc = stats_pc.get("prefix_cache")
            if isinstance(pc, dict) and is_num(pc.get("host_budget_gib")):
                if float(pc["host_budget_gib"]) <= 0.0:
                    st_en, body_en, raw_en, _ = req(
                        "POST", "/v1/prefix_cache", {"host_gib": 8.0})
                    if (st_en == 200 and isinstance(body_en, dict)
                            and body_en.get("ok") is not False):
                        pc_orig_budget = float(pc["host_budget_gib"])
                    else:
                        metrics["g5_prefix_cache_enable_error"] = (
                            "HTTP %r body=%r" % (st_en, clip(raw_en, 160)))
    except Exception as exc:
        metrics["g5_prefix_cache_enable_error"] = str(exc)

    try:
        _run_group5_body(req, model_name, media, ref_tok, checks, metrics)
    finally:
        if pc_orig_budget is not None:
            restore_errs = []
            st_r = None
            try:
                st_r, body_r, raw_r, _ = req(
                    "POST", "/v1/prefix_cache", {"host_gib": pc_orig_budget})
                if st_r != 200:
                    restore_errs.append(
                        "restore host_gib=%r HTTP %r body=%r"
                        % (pc_orig_budget, st_r, clip(raw_r, 160)))
                elif not isinstance(body_r, dict) or body_r.get("ok") is False:
                    restore_errs.append(
                        "restore host_gib=%r invalid response body=%r"
                        % (pc_orig_budget, clip(raw_r, 160)))
            except Exception as exc:
                restore_errs.append("restore exception: %s" % exc)
            add_check(checks, "g5.prefix_cache_restore_budget", not restore_errs,
                      "restored host_gib=%r status=%r" % (pc_orig_budget, st_r),
                      errors=restore_errs, suite=suite)
            if restore_errs:
                metrics["g5_prefix_cache_restore_error"] = "; ".join(restore_errs)


# --------------------------------------------------------------------------- #
# Group 6: Greedy parity / baseline save-compare / DFlash-2 spec telemetry
# --------------------------------------------------------------------------- #

def build_greedy_cases(golden_path, golden_url, media):
    return [
        {
            "name": "golden_test_video",
            "messages": [build_user_video_turn(
                make_video_part(golden_url, "video_url_object"),
                "Describe this video in one brief sentence.")],
            "video_sha256": hashlib.sha256(load_bytes(golden_path)).hexdigest(),
            "prompt": "Describe this video in one brief sentence.",
        },
        {
            "name": "synthetic_rgb_6s",
            "messages": [build_user_video_turn(
                make_video_part(media["tricolor_6s_url"], "video_url_object"),
                "List the exact sequence of colors in this video over time. "
                "Reply with the three color words in order.")],
            "video_sha256": hashlib.sha256(media["tricolor_6s_bytes"]).hexdigest(),
            "prompt": ("List the exact sequence of colors in this video over time. "
                       "Reply with the three color words in order."),
        },
    ]


def run_greedy_cases(base_url, model_name, timeout, cases, max_tokens=512):
    req = make_req(base_url, timeout)
    outputs = {}
    errors = {}
    timings_ms = {}
    for case in cases:
        name = case["name"]
        errors[name] = []
        payload = {
            "model": model_name,
            "messages": case["messages"],
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
        }
        try:
            st, body, raw, ms = req("POST", "/v1/chat/completions", payload)
        except Exception as exc:
            errors[name].append("transport exception: %s" % exc)
            continue
        timings_ms[name] = round(ms, 2)
        if st != 200 or not isinstance(body, dict):
            errors[name].append("HTTP %r body=%r" % (st, clip(raw, 260)))
            continue
        if isinstance(body.get("error"), dict):
            errors[name].append("response contains error: %r" % clip(body.get("error"), 180))
        msg = message_of(body)
        if msg is None:
            errors[name].append("missing choices[0].message")
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            errors[name].append("message.content is not a string: %r" % (clip(content, 120),))
            content = ""
        raw_rc = msg.get("reasoning_content")
        if isinstance(raw_rc, str):
            reasoning = raw_rc
        elif raw_rc is None and isinstance(msg.get("reasoning"), str):
            reasoning = msg["reasoning"]
        elif raw_rc is None:
            reasoning = ""
        else:
            errors[name].append("message.reasoning_content is not a string: %r"
                                % (clip(raw_rc, 120),))
            reasoning = ""
        if "reasoning_content" in msg and not isinstance(msg.get("reasoning_content"), str):
            errors[name].append("message.reasoning_content is not a string: %r"
                                % (clip(msg.get("reasoning_content"), 120),))
        fr = finish_reason_of(body)
        if fr not in ("stop", "length"):
            errors[name].append("invalid finish_reason %r" % (fr,))
        usage = usage_of(body)
        completion_tokens = None
        if not isinstance(usage, dict):
            errors[name].append("missing usage object")
        else:
            completion_tokens = as_int(usage.get("completion_tokens"))
            if completion_tokens is None:
                errors[name].append("usage.completion_tokens missing/invalid: %r"
                                    % (usage.get("completion_tokens"),))
        timings = body.get("timings") if isinstance(body.get("timings"), dict) else None
        decode_tps = None
        if isinstance(timings, dict) and is_num(timings.get("predicted_per_second")):
            decode_tps = float(timings["predicted_per_second"])
        elif completion_tokens is not None and ms > 0:
            decode_tps = float(completion_tokens) / (ms * 1e-3)
        if decode_tps is None or not math.isfinite(decode_tps):
            errors[name].append("decode tok/s unavailable")
            decode_tps = 0.0
        outputs[name] = {
            "content": content,
            "reasoning_content": reasoning,
            "finish_reason": fr,
            "completion_tokens": completion_tokens,
            "decode_tps": decode_tps,
            "elapsed_ms": round(ms, 2),
        }
    return outputs, errors, timings_ms


def run_greedy_suite(base_url, model_name, golden_path, golden_url, media, timeout,
                     checks, metrics, suite_prefix="g6", save_path=None,
                     compare_path=None, require_spec=False):
    suite = "group6_greedy_parity"
    try:
        cases = build_greedy_cases(golden_path, golden_url, media)
    except Exception as exc:
        add_check(checks, "%s.setup_greedy_cases" % suite_prefix, False,
                  "cannot build greedy cases: %s" % exc, errors=[str(exc)], suite=suite)
        return None

    stats_before = None
    if require_spec:
        stats_before, _ = get_stats(make_req(base_url, timeout))

    outputs, errors, timings_ms = run_greedy_cases(
        base_url, model_name, timeout, cases, max_tokens=512)

    stats_after = None
    if require_spec:
        stats_after, _ = get_stats(make_req(base_url, timeout))

    # Validate coherence / accuracy of greedy outputs.
    coh_errs = []
    for case in cases:
        name = case["name"]
        coh_errs.extend("%s: %s" % (name, e) for e in errors.get(name, []))
        out = outputs.get(name)
        if out is None:
            if not errors.get(name):
                coh_errs.append("%s: missing output" % name)
            continue
        content = out["content"]
        reasoning = out["reasoning_content"]
        if not content.strip():
            coh_errs.append("%s: content empty" % name)
        else:
            coh_errs.extend("%s content: %s" % (name, e) for e in looks_coherent(content))
        if reasoning:
            coh_errs.extend("%s reasoning: %s" % (name, e) for e in looks_coherent(reasoning))
        if name == "golden_test_video":
            if len(content.strip()) < 3 or not re.search(r"[A-Za-z]{2,}", content):
                coh_errs.append("%s: description not coherent: %r" % (name, clip(content, 160)))
        elif name == "synthetic_rgb_6s":
            coh_errs.extend(check_content_color_order(
                content, ["red", "green", "blue"], name))
    add_check(checks, "%s.greedy_outputs_coherent" % suite_prefix, not coh_errs,
              "cases=%d latencies_ms=%s"
              % (len(cases), json.dumps(timings_ms, ensure_ascii=False)),
              errors=coh_errs, suite=suite)
    metrics["%s_outputs" % suite_prefix] = {
        name: {
            "content": clip(out["content"], 260),
            "reasoning_content": clip(out["reasoning_content"], 220),
            "finish_reason": out.get("finish_reason"),
            "completion_tokens": out.get("completion_tokens"),
            "decode_tps": out.get("decode_tps"),
        }
        for name, out in outputs.items()
    }
    metrics["%s_latencies_ms" % suite_prefix] = timings_ms

    # --require-spec telemetry delta check around the greedy requests.
    if require_spec:
        spec_errs = []
        spec_detail = ""
        if stats_before is None or stats_after is None:
            spec_errs.append("/stats unavailable before/after greedy requests")
        else:
            spec_b = stats_before.get("spec")
            spec_a = stats_after.get("spec")
            if not isinstance(spec_b, dict) or not isinstance(spec_a, dict):
                spec_errs.append("/stats spec missing/invalid: before=%r after=%r"
                                 % (spec_b, spec_a))
            else:
                if spec_a.get("enabled") is not True:
                    spec_errs.append("/stats spec.enabled=%r != True"
                                     % (spec_a.get("enabled"),))
                dc_b = as_int(spec_b.get("draft_calls"))
                dc_a = as_int(spec_a.get("draft_calls"))
                at_b = as_int(spec_b.get("accepted_tokens"))
                at_a = as_int(spec_a.get("accepted_tokens"))
                if dc_b is None or dc_a is None:
                    spec_errs.append("/stats spec.draft_calls missing/invalid: %r -> %r"
                                     % (spec_b.get("draft_calls"), spec_a.get("draft_calls")))
                elif dc_a - dc_b <= 0:
                    spec_errs.append("/stats spec.draft_calls delta %r -> %r (expected > 0)"
                                     % (dc_b, dc_a))
                if at_b is None or at_a is None:
                    spec_errs.append("/stats spec.accepted_tokens missing/invalid: %r -> %r"
                                     % (spec_b.get("accepted_tokens"),
                                        spec_a.get("accepted_tokens")))
                elif at_a - at_b <= 0:
                    spec_errs.append("/stats spec.accepted_tokens delta %r -> %r (expected > 0)"
                                     % (at_b, at_a))
                spec_detail = ("spec.enabled=%r draft_calls %r->%r accepted_tokens %r->%r"
                               % (spec_a.get("enabled"), dc_b, dc_a, at_b, at_a))
        add_check(checks, "%s.require_spec_dflash2_telemetry" % suite_prefix,
                  not spec_errs, spec_detail, errors=spec_errs, suite=suite)
        metrics["%s_spec" % suite_prefix] = {
            "spec_before": stats_before.get("spec") if isinstance(stats_before, dict) else None,
            "spec_after": stats_after.get("spec") if isinstance(stats_after, dict) else None,
        }

    # Save baseline JSON.
    if save_path:
        save_errs = []
        try:
            obj = {
                "schema": "muse-video-greedy-v1",
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "golden_video": golden_path,
                "golden_sha256": hashlib.sha256(load_bytes(golden_path)).hexdigest(),
                "greedy_max_tokens": 512,
                "cases": {},
            }
            for case in cases:
                name = case["name"]
                out = outputs.get(name)
                if out is None:
                    save_errs.append("%s: missing greedy output" % name)
                    continue
                if out.get("completion_tokens") is None:
                    save_errs.append("%s: missing completion_tokens" % name)
                    continue
                obj["cases"][name] = {
                    "content": out["content"],
                    "reasoning_content": out["reasoning_content"],
                    "finish_reason": out["finish_reason"],
                    "completion_tokens": out["completion_tokens"],
                    "decode_tps": out["decode_tps"],
                    "tok_s": out["decode_tps"],
                    "prompt": case["prompt"],
                    "video_sha256": case["video_sha256"],
                }
            if save_errs:
                add_check(checks, "%s.save_greedy_json" % suite_prefix, False,
                          "incomplete greedy outputs", errors=save_errs, suite=suite)
            else:
                parent = os.path.dirname(os.path.abspath(save_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
                with open(save_path, "r", encoding="utf-8") as f:
                    reloaded = json.load(f)
                if not isinstance(reloaded, dict) or not isinstance(reloaded.get("cases"), dict):
                    save_errs.append("written baseline JSON failed reload validation")
                else:
                    for name in [c["name"] for c in cases]:
                        entry = reloaded["cases"].get(name)
                        if not isinstance(entry, dict):
                            save_errs.append("reloaded baseline missing case %r" % name)
                            continue
                        for field in ("content", "reasoning_content", "finish_reason"):
                            if not isinstance(entry.get(field), str):
                                save_errs.append("reloaded %s.%s not string" % (name, field))
                        if as_int(entry.get("completion_tokens")) is None:
                            save_errs.append("reloaded %s.completion_tokens not integer" % name)
                        if not is_num(entry.get("decode_tps")):
                            save_errs.append("reloaded %s.decode_tps not numeric" % name)
                add_check(checks, "%s.save_greedy_json" % suite_prefix, not save_errs,
                          "saved %d greedy cases to %s" % (len(cases), save_path),
                          errors=save_errs, suite=suite)
        except Exception as exc:
            add_check(checks, "%s.save_greedy_json" % suite_prefix, False,
                      "failed to save %s: %s" % (save_path, exc),
                      errors=[str(exc)], suite=suite)
        metrics["%s_save_path" % suite_prefix] = save_path

    # Compare baseline JSON (bit-identical content / reasoning_content / finish_reason).
    if compare_path:
        loaded = None
        load_err = None
        try:
            with open(compare_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
        except Exception as exc:
            load_err = "cannot load baseline %s: %s" % (compare_path, exc)
        if load_err is not None:
            add_check(checks, "%s.compare_greedy_json_parity" % suite_prefix, False,
                      load_err, errors=[load_err], suite=suite)
        else:
            parity_errs = []
            base_cases = loaded.get("cases") if isinstance(loaded, dict) else None
            if not isinstance(base_cases, dict):
                parity_errs.append("baseline JSON missing 'cases' object")
                base_cases = {}
            for case in cases:
                name = case["name"]
                if name not in base_cases:
                    parity_errs.append("%s: missing from baseline" % name)
                    continue
                bo = base_cases[name]
                if not isinstance(bo, dict):
                    parity_errs.append("%s: baseline entry is not an object" % name)
                    continue
                out = outputs.get(name)
                if out is None:
                    parity_errs.append("%s: current run produced no output" % name)
                    continue
                for field in ("content", "reasoning_content", "finish_reason"):
                    bv = bo.get(field)
                    cv = out.get(field)
                    if not isinstance(bv, str):
                        parity_errs.append("%s.%s baseline value is not a string: %r"
                                           % (name, field, clip(bv, 120)))
                    elif cv != bv:
                        parity_errs.append("%s.%s mismatch: baseline=%r current=%r"
                                           % (name, field, clip(bv, 220), clip(cv, 220)))
            add_check(checks, "%s.compare_greedy_json_parity" % suite_prefix,
                      not parity_errs,
                      "baseline=%s cases=%d exact content+reasoning_content+finish_reason comparison"
                      % (compare_path, len(cases)),
                      errors=parity_errs, suite=suite)
        metrics["%s_compare_path" % suite_prefix] = compare_path

    return outputs


def run_all_groups(base_url, model_dir, golden_path, golden_url, media, timeout,
                   checks, metrics, ref_tok, save_greedy_json=None,
                   compare_greedy_json=None, require_spec=False):
    base = normalize_base(base_url)
    req = make_req(base, timeout)
    model_name, golden_expect = run_group1(req, golden_path, media, ref_tok, checks, metrics)
    metrics["model_name"] = model_name
    metrics["model_dir"] = model_dir
    run_group2(req, model_name, golden_url, checks, metrics)
    run_group3(req, model_name, media, ref_tok, checks, metrics)
    run_group4(req, model_name, media, checks, metrics)
    run_group5(req, model_name, media, ref_tok, checks, metrics)
    run_greedy_suite(
        base, model_name, golden_path, golden_url, media, timeout, checks, metrics,
        suite_prefix="g6", save_path=save_greedy_json,
        compare_path=compare_greedy_json, require_spec=require_spec)
    return model_name, golden_expect


# --------------------------------------------------------------------------- #
# --self-test runner
# --------------------------------------------------------------------------- #

def run_self_test(args, golden_path):
    checks = []
    metrics = {}
    suite = "selftest0_helpers"
    ffmpeg_bin = discover_ffmpeg()
    ffprobe_bin = discover_ffprobe(ffmpeg_bin)

    # Pure-stdlib PNG fallback round-trip check.
    try:
        width, height = 8, 6
        rows = []
        for y in range(height):
            row = bytearray(width * 3)
            for x in range(width):
                off = x * 3
                if x < width // 2:
                    row[off:off + 3] = bytes((255, 0, 0))
                else:
                    row[off:off + 3] = bytes((0, 220, 0))
            rows.append(row)
        png = encode_png_rgb(width, height, rows)
        dw, dh, rgb = _decode_png_rgb_pure(png)
        expected_rgb = b"".join(bytes(r) for r in rows)
        errs = []
        if (dw, dh) != (width, height):
            errs.append("dims %dx%d != %dx%d" % (dw, dh, width, height))
        if rgb != expected_rgb:
            errs.append("decoded RGB bytes differ from source")
        if png_dimensions(png) != (width, height):
            errs.append("png_dimensions mismatch")
        add_check(checks, "selftest.pure_stdlib_png_fallback", not errs,
                  "pure encoder+decoder round-trip %dx%d (%d bytes)" % (width, height, len(png)),
                  errors=errs, suite=suite)
    except Exception as exc:
        add_check(checks, "selftest.pure_stdlib_png_fallback", False,
                  "exception: %s" % exc, suite=suite)

    # Video smart resize uses pool_factor-aligned mult=56 (matches
    # tools/muse_ref/muse_ref.py and src/muse_video.cpp).
    try:
        r_errs = []
        r_detail = []
        resize_cases = [
            (112, 224, 112, 224, 8, 8, 16),
            (480, 640, 504, 672, 108, 36, 48),
            (720, 1280, 672, 1176, 252, 48, 84),
            (1080, 1920, 672, 1176, 252, 48, 84),
        ]
        stride = VIDEO_MERGE_SIZE * VIDEO_POOL_FACTOR
        for in_h, in_w, exp_rh, exp_rw, exp_tok, exp_gh, exp_gw in resize_cases:
            rh, rw = muse_smart_resize_py(
                in_h, in_w, patch_size=VIDEO_RESIZE_MULT,
                max_tokens=VIDEO_MAX_FRAME_TOKENS)
            gh = rh // VIDEO_PATCH_SIZE
            gw = rw // VIDEO_PATCH_SIZE
            tok = (rh // VIDEO_RESIZE_MULT) * (rw // VIDEO_RESIZE_MULT)
            r_detail.append("%dx%d->%dx%d tok=%d grid=%dx%d"
                            % (in_h, in_w, rh, rw, tok, gh, gw))
            if (rh, rw) != (exp_rh, exp_rw):
                r_errs.append("input %dx%d resized (%d,%d) expected (%d,%d)"
                              % (in_h, in_w, rh, rw, exp_rh, exp_rw))
            if (gh, gw) != (exp_gh, exp_gw):
                r_errs.append("input %dx%d grid (%d,%d) expected (%d,%d)"
                              % (in_h, in_w, gh, gw, exp_gh, exp_gw))
            if gh % stride != 0 or gw % stride != 0:
                r_errs.append("input %dx%d grid (%d,%d) not multiples of 4"
                              % (in_h, in_w, gh, gw))
            if tok != exp_tok:
                r_errs.append("input %dx%d tokens_per_group=%d expected %d"
                              % (in_h, in_w, tok, exp_tok))
            geom = video_resize_geometry_py(
                in_h, in_w, max_tokens=VIDEO_MAX_FRAME_TOKENS)
            if (geom["resized_h"], geom["resized_w"], geom["grid_h"],
                    geom["grid_w"], geom["tokens_per_group"]) != (
                        exp_rh, exp_rw, exp_gh, exp_gw, exp_tok):
                r_errs.append("video_resize_geometry_py mismatch for %dx%d: %r"
                              % (in_h, in_w, geom))
        # Still-image default mult=28 must remain unchanged.
        img_rh, img_rw = muse_smart_resize_py(112, 224)
        if (img_rh, img_rw) != (112, 224):
            r_errs.append("still-image default mult=28 resized (%d,%d) expected (112,224)"
                          % (img_rh, img_rw))
        add_check(checks, "selftest.video_smart_resize_mult56", not r_errs,
                  "; ".join(r_detail), errors=r_errs, suite=suite)
    except Exception as exc:
        add_check(checks, "selftest.video_smart_resize_mult56", False,
                  "exception: %s" % exc, suite=suite)

    # ffmpeg / ffprobe discovery.
    ff_errs = []
    if not ffmpeg_bin:
        ff_errs.append("ffmpeg not found via G2E_FFMPEG_BIN/PATH/%s" % FFMPEG_FALLBACK)
    if not ffprobe_bin:
        ff_errs.append("ffprobe not found near ffmpeg/PATH/%s" % FFPROBE_FALLBACK)
    add_check(checks, "selftest.ffmpeg_ffprobe_discovery", not ff_errs,
              "ffmpeg=%r ffprobe=%r" % (ffmpeg_bin, ffprobe_bin),
              errors=ff_errs, suite=suite)
    if ff_errs:
        return {"checks": checks, "metrics": metrics}

    # Reference tokenizer (BPE from tokenizer.json).
    ref_tok = None
    tok_errs = []
    try:
        ref_tok = get_reference_tokenizer(args.model_dir)
        ts_ids = ref_tok.encode("Time: 0.0s")
        if ts_ids != [2256, 38, 220, 28, 26, 28, 95]:
            tok_errs.append("unexpected BPE ids for 'Time: 0.0s': %r" % (ts_ids,))
        add_check(checks, "selftest.reference_tokenizer_bpe", not tok_errs,
                  "model_dir=%s added=%d 'Time: 0.0s'=%r"
                  % (args.model_dir, len(ref_tok.added), ts_ids),
                  errors=tok_errs, suite=suite)
    except Exception as exc:
        add_check(checks, "selftest.reference_tokenizer_bpe", False,
                  "cannot load tokenizer.json: %s" % exc, errors=[str(exc)], suite=suite)
        ref_tok = None

    with temp_directory("muse_video_selftest_") as tmpdir:
        try:
            media = prepare_media(tmpdir, ffmpeg_bin, ffprobe_bin)
            media_hashes_full = {}
            for hash_key, bytes_key in (
                    ("tricolor_6s", "tricolor_6s_bytes"),
                    ("reverse_6s", "reverse_6s_bytes"),
                    ("g3_tricolor_6s", "g3_tricolor_6s_bytes"),
                    ("g5_primary", "g5_primary_bytes"),
                    ("bicolor_4s", "bicolor_4s_bytes"),
                    ("audio_only", "audio_only_bytes")):
                media_hashes_full[hash_key] = hashlib.sha256(
                    media[bytes_key]).hexdigest()
            metrics["media_sha256"] = {
                k: v[:16] for k, v in media_hashes_full.items()
            }
            metrics["media_sha256_full"] = media_hashes_full
            # Verify ffprobe string nb_frames is parsed to an integer.
            raw_tri_meta = probe_video_info(ffprobe_bin, media["tricolor_6s_path"])
            probe_errs = []
            if raw_tri_meta.get("nb_frames") != 12:
                probe_errs.append("probe_video_info nb_frames=%r expected 12 (string parse)"
                                  % (raw_tri_meta.get("nb_frames"),))
            add_check(checks, "selftest.probe_video_info_string_nb_frames", not probe_errs,
                      "nb_frames=%r duration_s=%r fps=%r"
                      % (raw_tri_meta.get("nb_frames"),
                         raw_tri_meta.get("duration_s"), raw_tri_meta.get("fps")),
                      errors=probe_errs, suite=suite)
            # Validate synthetic media properties.
            merrs = []
            tri_meta = media["tricolor_meta"]
            tri_exp = media["tricolor_expect"]
            rev_meta = media["reverse_meta"]
            rev_exp = media["reverse_expect"]
            g3_meta = media["g3_meta"]
            g3_exp = media["g3_expect"]
            g5_meta = media["g5_meta"]
            g5_exp = media["g5_expect"]
            rb_meta = media["bicolor_meta"]
            rb_exp = media["bicolor_expect"]
            for label, meta, exp, frames, dur, n_groups in (
                    ("tricolor_6s", tri_meta, tri_exp, 12, 6.0, 6),
                    ("reverse_6s", rev_meta, rev_exp, 12, 6.0, 6),
                    ("g3_tricolor_6s", g3_meta, g3_exp, 12, 6.0, 6),
                    ("g5_primary_6s", g5_meta, g5_exp, 12, 6.0, 6),
                    ("bicolor_4s", rb_meta, rb_exp, 8, 4.0, 4)):
                if not meta.get("has_video"):
                    merrs.append("%s: no video stream" % label)
                    continue
                if (meta.get("width"), meta.get("height")) != (224, 112):
                    merrs.append("%s: dims %rx%r != 224x112"
                                 % (label, meta.get("width"), meta.get("height")))
                if abs(float(meta.get("fps") or 0.0) - 2.0) > 0.02:
                    merrs.append("%s: fps %r != 2" % (label, meta.get("fps")))
                if meta.get("nb_frames") != frames:
                    merrs.append("%s: frames %r != %d" % (label, meta.get("nb_frames"), frames))
                if meta.get("duration_s") is None or abs(float(meta["duration_s"]) - dur) > 0.1:
                    merrs.append("%s: duration %r != %.1f"
                                 % (label, meta.get("duration_s"), dur))
                if exp is None or exp.get("grid_t") != n_groups:
                    merrs.append("%s: grid_t %r != %d"
                                 % (label, exp.get("grid_t") if exp else None, n_groups))
                if exp is not None and exp.get("tokens_per_group") != 8:
                    merrs.append("%s: tokens_per_group %r != 8"
                                 % (label, exp.get("tokens_per_group")))
                if exp is not None and [round(x, 3) for x in exp.get("pair_timestamps", [])] != \
                        [float(i) for i in range(n_groups)]:
                    merrs.append("%s: pair timestamps %r unexpected"
                                 % (label, exp.get("pair_timestamps")))
            if media["audio_meta"].get("has_video"):
                merrs.append("audio_only.mp4 unexpectedly has a video stream")
            if hashlib.sha256(media["tricolor_6s_bytes"]).hexdigest() == \
                    hashlib.sha256(media["reverse_6s_bytes"]).hexdigest():
                merrs.append("reverse video bytes identical to tricolor")
            if hashlib.sha256(media["tricolor_6s_bytes"]).hexdigest() == \
                    hashlib.sha256(media["g5_primary_bytes"]).hexdigest():
                merrs.append("g5 tagged video bytes identical to base tricolor")
            if hashlib.sha256(media["reverse_6s_bytes"]).hexdigest() == \
                    hashlib.sha256(media["g5_primary_bytes"]).hexdigest():
                merrs.append("g5 tagged video bytes identical to reverse video")
            if hashlib.sha256(media["tricolor_6s_bytes"]).hexdigest() == \
                    hashlib.sha256(media["g3_tricolor_6s_bytes"]).hexdigest():
                merrs.append("g3 tagged video bytes identical to base tricolor")
            if hashlib.sha256(media["reverse_6s_bytes"]).hexdigest() == \
                    hashlib.sha256(media["g3_tricolor_6s_bytes"]).hexdigest():
                merrs.append("g3 tagged video bytes identical to reverse video")
            if hashlib.sha256(media["g5_primary_bytes"]).hexdigest() == \
                    hashlib.sha256(media["g3_tricolor_6s_bytes"]).hexdigest():
                merrs.append("g3 tagged video bytes identical to g5 tagged video")
            # Validate pure-stdlib PNG color classification for frame list/yellow.
            frame_colors = []
            for png_b in media["frame_pngs"]:
                fw, fh, rgb = _decode_png_rgb_pure(png_b)
                frame_colors.append(classify_dominant_color(fw, fh, rgb))
            if frame_colors != ["red", "red", "green", "green", "blue", "blue"]:
                merrs.append("frame-list PNG colors unexpected: %r" % (frame_colors,))
            yw, yh, yrgb = _decode_png_rgb_pure(media["yellow_png"])
            if classify_dominant_color(yw, yh, yrgb) != "yellow":
                merrs.append("yellow PNG classifier did not return yellow")
            if media["frame_expect"].get("grid_t") != 3 or \
                    media["frame_expect"].get("tokens_per_group") != 8:
                merrs.append("frame list expectation unexpected: %r" % (media["frame_expect"],))
            add_check(checks, "selftest.synthetic_media_properties", not merrs,
                      "tricolor=6s/12f/2fps/224x112/6gx8 rev=6s/12f g3=tagged%r "
                      "g5=tagged%r bicolor=4s/8f audio=no-video frame_list=3gx8"
                      % (media["g3_tag_hex"], media["g5_tag_hex"]),
                      errors=merrs, suite=suite)

            # Golden file load.
            try:
                golden_bytes = load_bytes(golden_path)
                golden_url = data_url_from_bytes(golden_bytes, "video/mp4")
            except Exception as exc:
                golden_bytes = None
                golden_url = None
                add_check(checks, "selftest.golden_video_load", False,
                          "cannot load golden video %s: %s" % (golden_path, exc),
                          errors=[str(exc)], suite=suite)

            if ref_tok is None or golden_url is None:
                return {"checks": checks, "metrics": metrics}

            work_dir = os.path.join(tmpdir, "mock_work")
            os.makedirs(work_dir, exist_ok=True)
            Handler, state = make_mock_server(
                args.model_dir, work_dir, ffmpeg_bin, ffprobe_bin)
            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            srv.daemon_threads = True
            port = srv.server_address[1]
            base = "http://127.0.0.1:%d" % port
            th = threading.Thread(target=srv.serve_forever,
                                  kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()
            try:
                metrics["mock_url"] = base
                baseline_path = args.save_greedy_json or os.path.join(
                    tmpdir, "greedy_baseline.json")
                compare_path = args.compare_greedy_json or baseline_path
                model_name, _ = run_all_groups(
                    base, args.model_dir, golden_path, golden_url, media,
                    args.timeout, checks, metrics, ref_tok,
                    save_greedy_json=baseline_path,
                    compare_greedy_json=None,
                    require_spec=True)

                # Verify saved baseline file structure.
                file_errs = []
                try:
                    with open(baseline_path, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    cases = saved.get("cases") if isinstance(saved, dict) else None
                    if not isinstance(cases, dict):
                        file_errs.append("saved baseline missing cases object")
                    else:
                        for name in ("golden_test_video", "synthetic_rgb_6s"):
                            if name not in cases:
                                file_errs.append("saved baseline missing case %r" % name)
                            elif not isinstance(cases[name], dict):
                                file_errs.append("saved baseline case %r invalid" % name)
                            else:
                                cobj = cases[name]
                                for field in ("content", "reasoning_content", "finish_reason"):
                                    if not isinstance(cobj.get(field), str):
                                        file_errs.append("saved baseline %s.%s not string"
                                                         % (name, field))
                                if as_int(cobj.get("completion_tokens")) is None:
                                    file_errs.append("saved baseline %s.completion_tokens invalid"
                                                     % name)
                                if not is_num(cobj.get("decode_tps")):
                                    file_errs.append("saved baseline %s.decode_tps not numeric"
                                                     % name)
                except Exception as exc:
                    file_errs.append("cannot read saved baseline: %s" % exc)
                add_check(checks, "selftest.greedy_roundtrip_baseline_file", not file_errs,
                          "baseline=%s" % baseline_path, errors=file_errs, suite=suite)

                # Round-trip compare path.
                run_greedy_suite(
                    base, model_name, golden_path, golden_url, media,
                    args.timeout, checks, metrics, suite_prefix="selftest.g6",
                    save_path=None, compare_path=compare_path, require_spec=True)

                # Verify the stateful mock genuinely exercised parsing/telemetry.
                with state["lock"]:
                    state_snapshot = {
                        "requests": state["requests"],
                        "vision_encodes": state["vision_encodes"],
                        "video_encodes": state["video_encodes"],
                        "video_groups_encoded": state["video_groups_encoded"],
                        "vision_feature_entries": len(state["vision_feature_cache"]),
                        "vision_feature_bytes": state["vision_feature_bytes"],
                        "vision_feature_hits": state["vision_feature_hits"],
                        "vision_feature_misses": state["vision_feature_misses"],
                        "prefix_hits": state["prefix_hits"],
                        "prefix_misses": state["prefix_misses"],
                        "spec_draft_calls": state["spec_draft_calls"],
                        "spec_accepted_tokens": state["spec_accepted_tokens"],
                        "spec_enabled": state["spec_enabled"],
                        "mp4_parses": state["mp4_parses"],
                        "frame_list_parses": state["frame_list_parses"],
                        "image_parses": state["image_parses"],
                    }
                errs = []
                if state_snapshot["requests"] <= 0:
                    errs.append("mock requests <= 0")
                if state_snapshot["video_encodes"] <= 0:
                    errs.append("mock video_encodes <= 0")
                if state_snapshot["video_groups_encoded"] < 6:
                    errs.append("mock video_groups_encoded < 6")
                if state_snapshot["vision_feature_entries"] <= 0:
                    errs.append("mock vision_feature_cache empty")
                if state_snapshot["vision_feature_hits"] < 6:
                    errs.append("mock vision_feature_cache.hits < 6")
                if state_snapshot["prefix_hits"] <= 0:
                    errs.append("mock prefix_cache.hits <= 0")
                if state_snapshot["spec_draft_calls"] <= 0:
                    errs.append("mock spec.draft_calls <= 0")
                if state_snapshot["spec_accepted_tokens"] <= 0:
                    errs.append("mock spec.accepted_tokens <= 0")
                if state_snapshot["spec_enabled"] is not True:
                    errs.append("mock spec.enabled != True")
                if state_snapshot["mp4_parses"] < 3:
                    errs.append("mock mp4_parses=%d < 3 (expected real ffmpeg parses)"
                                % state_snapshot["mp4_parses"])
                if state_snapshot["frame_list_parses"] < 1:
                    errs.append("mock frame_list_parses < 1")
                if state_snapshot["image_parses"] < 1:
                    errs.append("mock image_parses < 1")
                add_check(checks, "selftest.mock_stateful_telemetry", not errs,
                          json.dumps(state_snapshot, ensure_ascii=False),
                          errors=errs, suite=suite)
                metrics["mock_state"] = state_snapshot
            finally:
                try:
                    srv.shutdown()
                except Exception:
                    pass
                try:
                    srv.server_close()
                except Exception:
                    pass
                th.join(timeout=5.0)
        except Exception as exc:
            add_check(checks, "selftest.unexpected_exception", False,
                      "unexpected self-test exception: %s" % exc,
                      errors=[str(exc)], suite=suite)
    return {"checks": checks, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Report / CLI
# --------------------------------------------------------------------------- #

def build_report(mode, checks, metrics, args, started_at, duration_s, server_url):
    summary = check_summary(checks)
    groups = {}
    for c in checks:
        s = c.get("suite") or mode
        groups.setdefault(s, {"total": 0, "passed": 0, "failed": 0})
        groups[s]["total"] += 1
        if c["passed"]:
            groups[s]["passed"] += 1
        else:
            groups[s]["failed"] += 1
    report = {
        "schema": "muse-phase3b-video-verification-v1",
        "mode": mode,
        "self_test": bool(args.self_test),
        "model_dir": args.model_dir,
        "golden_video": resolve_golden_path(args.golden_video),
        "server_url": server_url,
        "timeout_s": args.timeout,
        "require_spec": bool(args.require_spec),
        "started_at": started_at,
        "duration_s": round(duration_s, 3),
        "passed": summary["ok"],
        "summary": summary,
        "groups": groups,
        "checks": checks,
        "failed_checks": [c for c in checks if not c["passed"]],
        "metrics": metrics,
    }
    return sanitize_json(report)


def print_report(report):
    print("=== Muse Phase 3b Video Input E2E verification [%s] ===" % report["mode"])
    if report.get("server_url"):
        print("server_url: %s" % report["server_url"])
    for c in report["checks"]:
        status = "PASS" if c["passed"] else "FAIL"
        print("  [%s] %s: %s" % (status, c["name"], c["detail"]))
        for e in c.get("errors", []):
            print("         - %s" % e)
    s = report["summary"]
    print("SUMMARY: total=%d passed=%d failed=%d duration=%.2fs"
          % (s["total"], s["passed"], s["failed"], report["duration_s"]))
    if report.get("failed_checks"):
        print("FAILED: " + ", ".join(c["name"] for c in report["failed_checks"]))
    print("RESULT: %s" % ("PASS" if report["passed"] else "FAIL"))


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Muse-Glimmer-1.5-30B Phase 3b Video Input E2E verification suite")
    p.add_argument("--self-test", action="store_true",
                   help="start an in-process stateful mock HTTP server on an ephemeral port "
                        "and run the entire suite against it")
    p.add_argument("--url", default=DEFAULT_URL,
                   help="live HTTP server base URL (default: %s)" % DEFAULT_URL)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                   help="model directory containing tokenizer.json (default: %s)"
                        % DEFAULT_MODEL_DIR)
    p.add_argument("--golden-video", default=DEFAULT_GOLDEN_VIDEO,
                   help="path to golden test video (default: %s)" % DEFAULT_GOLDEN_VIDEO)
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                   help="HTTP request timeout seconds (default: %.0f)" % DEFAULT_TIMEOUT_S)
    p.add_argument("--require-spec", action="store_true",
                   help="require /stats spec.enabled == true and spec.draft_calls / "
                        "spec.accepted_tokens deltas > 0 in Group 6")
    p.add_argument("--save-greedy-json", default=None, metavar="PATH",
                   help="save greedy video QA outputs to JSON")
    p.add_argument("--compare-greedy-json", default=None, metavar="PATH",
                   help="compare current greedy video outputs bit-identically against baseline JSON")
    p.add_argument("--report-json", default=None, metavar="PATH",
                   help="write structured JSON verification report")
    return p.parse_args(argv)


def _live_setup_and_run(args, golden_path, checks, metrics, ref_tok):
    ffmpeg_bin = discover_ffmpeg()
    ffprobe_bin = discover_ffprobe(ffmpeg_bin)
    errs = []
    if not ffmpeg_bin:
        errs.append("ffmpeg not found via G2E_FFMPEG_BIN/PATH/%s" % FFMPEG_FALLBACK)
    if not ffprobe_bin:
        errs.append("ffprobe not found near ffmpeg/PATH/%s" % FFPROBE_FALLBACK)
    add_check(checks, "setup.ffmpeg_ffprobe_discovery", not errs,
              "ffmpeg=%r ffprobe=%r" % (ffmpeg_bin, ffprobe_bin),
              errors=errs, suite="setup")
    if errs:
        return

    try:
        golden_bytes = load_bytes(golden_path)
        golden_url = data_url_from_bytes(golden_bytes, "video/mp4")
    except Exception as exc:
        add_check(checks, "setup.golden_video_load", False,
                  "cannot load golden video %s: %s" % (golden_path, exc),
                  errors=[str(exc)], suite="setup")
        return
    add_check(checks, "setup.golden_video_load", True,
              "golden=%s bytes=%d sha256=%s"
              % (golden_path, len(golden_bytes),
                 hashlib.sha256(golden_bytes).hexdigest()[:16]), suite="setup")

    with temp_directory("muse_video_live_") as tmpdir:
        try:
            media = prepare_media(tmpdir, ffmpeg_bin, ffprobe_bin)
        except Exception as exc:
            add_check(checks, "setup.synthetic_media_generation", False,
                      "media generation failed: %s" % exc,
                      errors=[str(exc)], suite="setup")
            return
        add_check(checks, "setup.synthetic_media_generation", True,
                  "tricolor_sha=%s reverse_sha=%s g5_sha=%s bicolor_sha=%s"
                  % (hashlib.sha256(media["tricolor_6s_bytes"]).hexdigest()[:12],
                     hashlib.sha256(media["reverse_6s_bytes"]).hexdigest()[:12],
                     hashlib.sha256(media["g5_primary_bytes"]).hexdigest()[:12],
                     hashlib.sha256(media["bicolor_4s_bytes"]).hexdigest()[:12]),
                  suite="setup")
        if ref_tok is None:
            add_check(checks, "setup.reference_tokenizer", False,
                      "tokenizer.json unavailable for BPE framing verification",
                      errors=["tokenizer unavailable"], suite="setup")
            return
        add_check(checks, "setup.reference_tokenizer", True,
                  "model_dir=%s 'Time: 0.0s'=%r"
                  % (args.model_dir, ref_tok.encode("Time: 0.0s")), suite="setup")

        server_url = normalize_base(args.url)
        metrics["server_url"] = server_url
        run_all_groups(
            server_url, args.model_dir, golden_path, golden_url, media,
            args.timeout, checks, metrics, ref_tok,
            save_greedy_json=args.save_greedy_json,
            compare_greedy_json=args.compare_greedy_json,
            require_spec=args.require_spec)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.time()
    checks = []
    metrics = {}
    golden_path = resolve_golden_path(args.golden_video)

    if args.self_test:
        mode = "self-test"
        try:
            res = run_self_test(args, golden_path)
            checks = res["checks"]
            metrics = res["metrics"]
        except Exception as exc:
            add_check(checks, "selftest.unexpected_exception", False,
                      "unhandled exception: %s" % exc, errors=[str(exc)],
                      suite="selftest0_helpers")
        server_url = metrics.get("mock_url", "in-process mock")
    else:
        mode = "live"
        server_url = normalize_base(args.url)
        try:
            ref_tok = None
            try:
                ref_tok = get_reference_tokenizer(args.model_dir)
            except Exception:
                ref_tok = None
            _live_setup_and_run(args, golden_path, checks, metrics, ref_tok)
        except Exception as exc:
            add_check(checks, "suite.unexpected_exception", False,
                      "unhandled exception: %s" % exc, errors=[str(exc)],
                      suite="suite")

    duration_s = time.time() - t0
    report = build_report(mode, checks, metrics, args, started_at, duration_s, server_url)
    print_report(report)
    if args.report_json:
        try:
            parent = os.path.dirname(os.path.abspath(args.report_json))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(args.report_json, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
            print("JSON report written to %s" % args.report_json)
        except Exception as exc:
            print("ERROR: could not write --report-json %s: %s"
                  % (args.report_json, exc), file=sys.stderr)
            return 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
