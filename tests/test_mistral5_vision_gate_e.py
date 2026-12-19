#!/usr/bin/env python3
"""Mistral 5 Vision Gate E verification (E1-E5 prefix/vision cache gates).

Two ways to run without needing two servers on one card simultaneously:

  (a) Live dual-server mode:
      python3 tests/test_mistral5_vision_gate_e.py \
          --uncached-url http://127.0.0.1:8000 \
          --cached-url   http://127.0.0.1:8001

  (b) Record / verify baseline mode (one server at a time):
      # server with G2E_PREFIX_CACHE_GB=0
      python3 tests/test_mistral5_vision_gate_e.py \
          --record-baseline /tmp/m5_gate_e_baseline.json --url http://127.0.0.1:8000
      # server with G2E_PREFIX_CACHE_GB=16 / feature cache enabled
      python3 tests/test_mistral5_vision_gate_e.py \
          --verify-cached /tmp/m5_gate_e_baseline.json --url http://127.0.0.1:8000

All chat calls use temperature=0, top_p=1.0 and reasoning_effort="low".

Gates (canonical execution order; E4 always runs first when selected so a
fresh/warmed server is tested cold on the 960x600 image):
  E4_cold_vision_warmup     960x600 red circle + blue rectangle, prompt_tokens > 770,
                            prompt_ms < --cold-prompt-ms-max, baseline match
  E1_live_hbm_reuse         3-turn green-square conversation: live HBM hits on
                            turns 2/3, cached_tokens/timings.cache_n, restored
                            tokens, 0 vision encodes on turns 2/3
  E2_vision_feature_cache   same 336x224 image under completely different system
                            prompts: 0 vision encodes + 1 feature hit; 1-pixel
                            mutation misses and encodes again
  E3_burst_4img_snapshots   4 fresh images in one burst: snapshot delta <= 3,
                            4 encodes; follow-up and repeat prompt reuse snapshot
                            with 0 encodes and cached_tokens >= 288
  E5_literal_img_and_tool_roles
                            literal "[IMG]" text safety, user/tool multi-image
                            ordering, and /v1/tokenize count == prompt_tokens

Requires only Python 3 standard library + Pillow. Exit 0 only if all selected
checks pass (or baseline recording succeeds and is semantically/uncached valid).
"""

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw


DEFAULT_URL = "http://127.0.0.1:8000"
BASELINE_SCHEMA = "g2e-m5-vision-gate-e-baseline-v1"
CHAT_TIMEOUT_S = 300
HTTP_TIMEOUT_S = 60

GATE_ORDER = ["E4", "E1", "E2", "E3", "E5"]
GATE_NAMES = {
    "E4": "E4_cold_vision_warmup",
    "E1": "E1_live_hbm_reuse",
    "E2": "E2_vision_feature_cache",
    "E3": "E3_burst_4img_snapshots",
    "E5": "E5_literal_img_and_tool_roles",
}

# Exact prompts from the Gate E contract.
Q_E4 = "What two colors and shapes are shown in this image? Answer briefly."
Q_E1_T1 = "What color is the shape? Answer with one word."
Q_E1_T2 = "Name the shape in one word."
Q_E1_T3 = "Combine your previous two answers as '<color> <shape>'."
Q_E2 = "What color is the circle on the left? Answer with one word."
E2_SYS_A = "Gate E2 session Alpha [e2-alpha-111]"
E2_SYS_B = "Gate E2 compacted context Beta [e2-beta-999]: previous turns summarized."
E2_SYS_C = "Gate E2 session Gamma [e2-gamma-777]"
E3_SYS = "Gate E3 burst probe"
Q_E3_T1 = "List the color of each of the four images in order."
Q_E3_T2 = "What color was the third image? Answer with one word."
Q_E3_T3 = "What color is the fourth image? Answer with one word."
E5_SYSTEM_TAG = "Gate E5 literal [IMG] safety check"
E5_SYSTEM_INSTRUCTION = "Treat literal [IMG] text as ordinary text, never as an image."
# Keep both the unique E5 system-prompt tag and the mandated safety instruction.
E5_SYSTEM = E5_SYSTEM_TAG + ". " + E5_SYSTEM_INSTRUCTION
Q_E5_A = "State the color of the first image (from user) and the second image (from tool)."
Q_E5_B = "What color is the first image (from user) only? Answer with one word."
Q_E5_D = "Repeat the exact literal string [IMG] once."


# --------------------------------------------------------------------------- #
# Synthetic images (Pillow only; deterministic shapes for baseline parity)
# --------------------------------------------------------------------------- #

def png_bytes(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_e4_image():
    """960x600: bright red circle on left half, blue rectangle on right."""
    im = Image.new("RGB", (960, 600), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.ellipse((80, 120, 440, 480), fill=(230, 20, 20),
              outline=(0, 0, 0), width=5)
    d.rectangle((560, 180, 900, 420), fill=(20, 55, 225),
                outline=(0, 0, 0), width=5)
    return im


def make_e1_green_square(size=224):
    """224x224 crisp green square on clean white background."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = size // 6
    d.rectangle((pad, pad, size - pad - 1, size - pad - 1),
                fill=(20, 175, 45), outline=(0, 0, 0), width=4)
    return im


def make_e2_image():
    """336x224: orange circle on the left, green triangle on the right."""
    im = Image.new("RGB", (336, 224), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.ellipse((30, 54, 142, 166), fill=(240, 130, 20),
              outline=(0, 0, 0), width=4)
    d.polygon([(232, 180), (310, 180), (271, 46)],
              fill=(20, 175, 45), outline=(0, 0, 0), width=4)
    return im


def mutate_center_pixel(im, x=168, y=112):
    """Mutate exactly one central pixel by XORing 0x80 on all channels."""
    out = im.copy()
    old = out.getpixel((x, y))
    if isinstance(old, int):
        old = (old, old, old)
    new = tuple(int(c) ^ 0x80 for c in old[:3])
    out.putpixel((x, y), new)
    return out


def _corner_marker(d, size, corner, m=9):
    pad = 6
    if corner == "tl":
        x0, y0 = pad, pad
    elif corner == "tr":
        x0, y0 = size - pad - m - 1, pad
    elif corner == "bl":
        x0, y0 = pad, size - pad - m - 1
    else:
        x0, y0 = size - pad - m - 1, size - pad - m - 1
    d.rectangle((x0, y0, x0 + m - 1, y0 + m - 1), fill=(20, 20, 20))


def make_burst_image(index, size=224):
    """Four brand-new 224x224 burst images with distinct shapes+corner markers."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    if index == 0:
        # b0: red diamond + top-left marker
        d.polygon([(112, 32), (192, 112), (112, 192), (32, 112)],
                  fill=(230, 20, 20), outline=(0, 0, 0), width=4)
        _corner_marker(d, size, "tl")
    elif index == 1:
        # b1: blue circle + top-right marker
        d.ellipse((36, 36, 188, 188), fill=(20, 55, 225),
                  outline=(0, 0, 0), width=4)
        _corner_marker(d, size, "tr")
    elif index == 2:
        # b2: green square + bottom-left marker
        d.rectangle((40, 40, 184, 184), fill=(20, 175, 45),
                    outline=(0, 0, 0), width=4)
        _corner_marker(d, size, "bl")
    elif index == 3:
        # b3: yellow triangle + bottom-right marker
        d.polygon([(112, 30), (192, 188), (32, 188)],
                  fill=(250, 215, 0), outline=(0, 0, 0), width=4)
        _corner_marker(d, size, "br")
    else:
        raise ValueError("unknown burst index %r" % (index,))
    return im


def make_e5_red_circle(size=224):
    """Fresh 224x224 crisp red circle."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.ellipse((32, 32, size - 33, size - 33), fill=(225, 25, 25),
              outline=(0, 0, 0), width=4)
    return im


def make_e5_blue_square(size=224):
    """Fresh 224x224 crisp blue square."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((36, 36, size - 37, size - 37), fill=(25, 65, 230),
                outline=(0, 0, 0), width=4)
    return im


def build_image_urls():
    e2_im = make_e2_image()
    e2_mut = mutate_center_pixel(e2_im, 168, 112)
    images = {
        "e4_960x600": make_e4_image(),
        "e1_green_square": make_e1_green_square(224),
        "imgs": {
            "e2": e2_im,
            "e2_mut": e2_mut,
            "b0": make_burst_image(0),
            "b1": make_burst_image(1),
            "b2": make_burst_image(2),
            "b3": make_burst_image(3),
            "e5_red_circle": make_e5_red_circle(224),
            "e5_blue_square": make_e5_blue_square(224),
        },
    }

    # Sanity check: every generated PNG must be unique (especially E2 mutation).
    flat = {"e4_960x600": images["e4_960x600"],
            "e1_green_square": images["e1_green_square"]}
    flat.update(images["imgs"])
    seen = {}
    for name, im in flat.items():
        png = png_bytes(im)
        if name == "e2_mut":
            if png == png_bytes(flat["e2"]):
                raise RuntimeError("E2 1-pixel mutation unexpectedly produced identical PNG")
        key = png
        if key in seen:
            raise RuntimeError("synthetic images %s and %s are byte-identical" % (
                seen[key], name))
        seen[key] = name

    urls = {
        "e4": data_url(png_bytes(images["e4_960x600"])),
        "e1_green_square": data_url(png_bytes(images["e1_green_square"])),
        "e2": data_url(png_bytes(images["imgs"]["e2"])),
        "e2_mut": data_url(png_bytes(images["imgs"]["e2_mut"])),
        "b0": data_url(png_bytes(images["imgs"]["b0"])),
        "b1": data_url(png_bytes(images["imgs"]["b1"])),
        "b2": data_url(png_bytes(images["imgs"]["b2"])),
        "b3": data_url(png_bytes(images["imgs"]["b3"])),
        "e5_red_circle": data_url(png_bytes(images["imgs"]["e5_red_circle"])),
        "e5_blue_square": data_url(png_bytes(images["imgs"]["e5_blue_square"])),
    }
    return urls


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #

def normalize_base(url):
    return str(url).strip().rstrip("/")


def is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def is_finite_number(value):
    return is_number(value)


def clip_text(value, limit=400):
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False)
        except Exception:
            value = str(value)
    return value if len(value) <= limit else value[:limit] + "...<truncated>"


def request_json(method, url, payload=None, timeout=CHAT_TIMEOUT_S):
    """Returns (status, parsed_json_or_None, raw_text). status 0 on transport error."""
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = None
            return resp.status, parsed, raw
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = None
        return exc.code, parsed, raw
    except Exception as exc:
        return 0, None, "request error: %s" % (exc,)


def get_json(base_url, path, timeout=HTTP_TIMEOUT_S):
    return request_json("GET", base_url + path, None, timeout)


# --------------------------------------------------------------------------- #
# Chat / tokenize / stats summarization
# --------------------------------------------------------------------------- #

def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def text_part(text):
    return {"type": "text", "text": text}


def user_with_parts(parts):
    return {"role": "user", "content": parts}


def combine_text(content, reasoning):
    content = (content or "").strip()
    reasoning = (reasoning or "").strip()
    if content and reasoning:
        if reasoning == content:
            return content
        return content + " " + reasoning
    return content or reasoning


def summarize_chat(status, body, raw):
    rec = {"status": status}
    if status != 200:
        rec["error"] = clip_text(raw)
        return rec
    if not isinstance(body, dict):
        rec["error"] = "response is not a JSON object: " + clip_text(raw)
        return rec
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        rec["error"] = "response missing choices[0]: " + clip_text(raw)
        return rec
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        rec["error"] = "response missing choices[0].message: " + clip_text(raw)
        return rec
    content = msg.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    if reasoning is None:
        reasoning = ""
    elif not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, ensure_ascii=False)
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
    rec.update({
        "content": content,
        "reasoning_content": reasoning,
        "text": combine_text(content, reasoning),
        "usage": usage,
        "timings": timings,
        "finish_reason": choices[0].get("finish_reason"),
    })
    return rec


def build_chat_payload(model, messages, max_tokens, tools=None):
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    if tools is not None:
        payload["tools"] = tools
    return payload


def chat_request(base_url, model, messages, max_tokens, tools=None):
    payload = build_chat_payload(model, messages, max_tokens, tools=tools)
    status, body, raw = request_json(
        "POST", base_url + "/v1/chat/completions", payload, CHAT_TIMEOUT_S)
    return summarize_chat(status, body, raw)


def summarize_tokenize(status, body, raw):
    rec = {"status": status}
    if status != 200:
        rec["error"] = clip_text(raw)
        return rec
    if not isinstance(body, dict):
        rec["error"] = "tokenize response is not a JSON object: " + clip_text(raw)
        return rec
    count = body.get("count")
    if not is_number(count):
        nested = body.get("tokenize")
        if isinstance(nested, dict) and is_number(nested.get("count")):
            count = nested.get("count")
    if not is_number(count):
        rec["error"] = "tokenize response missing numeric count: " + clip_text(raw)
        return rec
    rec["count"] = count
    return rec


def tokenize_request(base_url, model, messages, tools=None):
    payload = {
        "model": model,
        "messages": messages,
        "reasoning_effort": "low",
    }
    if tools is not None:
        payload["tools"] = tools
    status, body, raw = request_json(
        "POST", base_url + "/v1/tokenize", payload, CHAT_TIMEOUT_S)
    return summarize_tokenize(status, body, raw)


def _extract_vision_encodes(body):
    if not isinstance(body, dict):
        return None
    value = body.get("vision_encodes")
    return value if is_number(value) else None


def fetch_stats(base_url):
    status, body, raw = get_json(base_url, "/stats", HTTP_TIMEOUT_S)
    rec = {
        "status": status,
        "prefix_cache": None,
        "vision_feature_cache": None,
        "vision_encodes": None,
        "live": None,
    }
    if status != 200:
        rec["error"] = clip_text(raw)
        return rec
    if not isinstance(body, dict):
        rec["error"] = "stats response is not a JSON object: " + clip_text(raw)
        return rec
    pc = body.get("prefix_cache")
    vfc = body.get("vision_feature_cache")
    live = body.get("live")
    ve = _extract_vision_encodes(body)
    rec["prefix_cache"] = pc if isinstance(pc, dict) else None
    rec["vision_feature_cache"] = vfc if isinstance(vfc, dict) else None
    rec["vision_encodes"] = ve if is_number(ve) else None
    rec["live"] = live if isinstance(live, dict) else None
    return rec


def stats_section_num(stats, section, key):
    if not isinstance(stats, dict):
        return None
    sec = stats.get(section)
    if not isinstance(sec, dict):
        return None
    value = sec.get(key)
    return value if is_number(value) else None


def pc_num(stats, key):
    return stats_section_num(stats, "prefix_cache", key)


def vfc_num(stats, key):
    return stats_section_num(stats, "vision_feature_cache", key)


def live_num(stats, key):
    return stats_section_num(stats, "live", key)


def ve_num(stats):
    if not isinstance(stats, dict):
        return None
    value = stats.get("vision_encodes")
    return value if is_number(value) else None


def prompt_tokens(rec):
    if not isinstance(rec, dict):
        return None
    usage = rec.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get("prompt_tokens")
    return value if is_number(value) else None


def cached_tokens(rec):
    if not isinstance(rec, dict):
        return None
    usage = rec.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and is_number(details.get("cached_tokens")):
        return details.get("cached_tokens")
    if is_number(usage.get("cached_tokens")):
        return usage.get("cached_tokens")
    return None


def timing(rec, key):
    if not isinstance(rec, dict):
        return None
    timings = rec.get("timings")
    if not isinstance(timings, dict):
        return None
    value = timings.get(key)
    return value if is_number(value) else None


def canonical_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text.strip())


def _word_match(text, word):
    if not isinstance(text, str):
        return None
    return re.search(
        r"(?<![a-z0-9])" + re.escape(word.lower()) + r"(?![a-z0-9])",
        text.lower())


def contains_word(text, word):
    return _word_match(text, word) is not None


def first_word_index(text, word):
    m = _word_match(text, word)
    return m.start() if m else None


def contains_any_word(text, words):
    return any(contains_word(text, w) for w in words)


def rec_text(rec):
    return rec.get("text", "") if isinstance(rec, dict) else ""


def primary_text(rec):
    if not isinstance(rec, dict):
        return ""
    content = rec.get("content", "")
    if isinstance(content, str) and canonical_text(content):
        return content
    reasoning = rec.get("reasoning_content", "")
    return reasoning if isinstance(reasoning, str) else ""


def outputs_match(actual, baseline):
    if not isinstance(actual, dict) or not isinstance(baseline, dict):
        return False
    if actual.get("status") != 200 or baseline.get("status") != 200:
        return False
    if "error" in actual or "error" in baseline:
        return False
    for key in ("content", "reasoning_content"):
        if canonical_text(actual.get(key, "")) != canonical_text(baseline.get(key, "")):
            return False
    return True


# --------------------------------------------------------------------------- #
# Scenario builders / execution
# --------------------------------------------------------------------------- #

def build_e5_tools():
    return [{
        "type": "function",
        "function": {
            "name": "inspect_view",
            "description": "Inspect an attached view marker and return metadata.",
            "parameters": {
                "type": "object",
                "properties": {
                    "marker": {
                        "type": "string",
                        "description": "Literal marker text.",
                    },
                },
                "required": ["marker"],
            },
        },
    }]


def build_e5_messages(user_img_url, tool_img_url, final_user_text, call_id):
    return [
        {"role": "system", "content": E5_SYSTEM},
        {
            "role": "user",
            "content": [
                text_part("Before [IMG] marker. First image:"),
                image_part(user_img_url),
                text_part("After [IMG] marker."),
            ],
        },
        {
            "role": "assistant",
            "content": "Saw literal [IMG], calling tool.",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "inspect_view",
                    "arguments": "{\"marker\":\"[IMG]\"}",
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": [
                text_part("Tool [IMG] output:"),
                image_part(tool_img_url),
                text_part("End [IMG] tool."),
            ],
        },
        {"role": "user", "content": final_user_text},
    ]


def execute_e4(base_url, model, max_tokens, urls):
    stats_before = fetch_stats(base_url)
    messages = [user_with_parts([
        image_part(urls["e4"]),
        text_part(Q_E4),
    ])]
    req = chat_request(base_url, model, messages, max_tokens)
    stats_after = fetch_stats(base_url)
    return {
        "stats_before": stats_before,
        "req": req,
        "stats_after": stats_after,
    }


def execute_e1(base_url, model, max_tokens, urls):
    turn1_msgs = [user_with_parts([
        image_part(urls["e1_green_square"]),
        text_part(Q_E1_T1),
    ])]
    turn1 = chat_request(base_url, model, turn1_msgs, max_tokens)
    stats_before_turn2 = fetch_stats(base_url)

    assistant1 = {
        "role": "assistant",
        "content": turn1.get("content", ""),
        "reasoning_content": turn1.get("reasoning_content", ""),
    }
    turn2_msgs = list(turn1_msgs) + [
        assistant1,
        {"role": "user", "content": Q_E1_T2},
    ]
    turn2 = chat_request(base_url, model, turn2_msgs, max_tokens)
    stats_after_turn2 = fetch_stats(base_url)

    assistant2 = {
        "role": "assistant",
        "content": turn2.get("content", ""),
        "reasoning_content": turn2.get("reasoning_content", ""),
    }
    turn3_msgs = list(turn2_msgs) + [
        assistant2,
        {"role": "user", "content": Q_E1_T3},
    ]
    turn3 = chat_request(base_url, model, turn3_msgs, max_tokens)
    stats_after_turn3 = fetch_stats(base_url)
    return {
        "turn1": turn1,
        "stats_before_turn2": stats_before_turn2,
        "turn2": turn2,
        "stats_after_turn2": stats_after_turn2,
        "turn3": turn3,
        "stats_after_turn3": stats_after_turn3,
    }


def execute_e2(base_url, model, max_tokens, urls):
    def run_step(system_text, img_url):
        messages = [
            {"role": "system", "content": system_text},
            user_with_parts([
                image_part(img_url),
                text_part(Q_E2),
            ]),
        ]
        before = fetch_stats(base_url)
        rec = chat_request(base_url, model, messages, max_tokens)
        after = fetch_stats(base_url)
        return before, rec, after

    before_a, a, after_a = run_step(E2_SYS_A, urls["e2"])
    before_b, b, after_b = run_step(E2_SYS_B, urls["e2"])
    before_c, c, after_c = run_step(E2_SYS_C, urls["e2_mut"])
    return {
        "stats_before_a": before_a,
        "a": a,
        "stats_after_a": after_a,
        "stats_before_b": before_b,
        "b": b,
        "stats_after_b": after_b,
        "stats_before_c": before_c,
        "c": c,
        "stats_after_c": after_c,
    }


def execute_e3(base_url, model, max_tokens, urls):
    system_msg = {"role": "system", "content": E3_SYS}
    step1_msgs = [
        system_msg,
        user_with_parts([
            image_part(urls["b0"]),
            image_part(urls["b1"]),
            image_part(urls["b2"]),
            image_part(urls["b3"]),
            text_part(Q_E3_T1),
        ]),
    ]
    stats_before = fetch_stats(base_url)
    step1 = chat_request(base_url, model, step1_msgs, max_tokens)
    stats_after_step1 = fetch_stats(base_url)

    assistant1 = {
        "role": "assistant",
        "content": step1.get("content", ""),
        "reasoning_content": step1.get("reasoning_content", ""),
    }
    step2_msgs = list(step1_msgs) + [
        assistant1,
        {"role": "user", "content": Q_E3_T2},
    ]
    step2 = chat_request(base_url, model, step2_msgs, max_tokens)
    stats_after_step2 = fetch_stats(base_url)

    step3_msgs = [
        {"role": "system", "content": E3_SYS},
        user_with_parts([
            image_part(urls["b0"]),
            image_part(urls["b1"]),
            image_part(urls["b2"]),
            image_part(urls["b3"]),
            text_part(Q_E3_T3),
        ]),
    ]
    step3 = chat_request(base_url, model, step3_msgs, max_tokens)
    stats_after_step3 = fetch_stats(base_url)
    return {
        "stats_before": stats_before,
        "step1": step1,
        "stats_after_step1": stats_after_step1,
        "step2": step2,
        "stats_after_step2": stats_after_step2,
        "step3": step3,
        "stats_after_step3": stats_after_step3,
    }


def execute_e5(base_url, model, max_tokens, urls):
    tools = build_e5_tools()

    def run_step(messages, with_tools):
        step_tools = tools if with_tools else None
        tok = tokenize_request(base_url, model, messages, tools=step_tools)
        chat = chat_request(base_url, model, messages, max_tokens,
                            tools=step_tools)
        return {"tokenize": tok, "chat": chat}

    msgs_a = build_e5_messages(
        urls["e5_red_circle"], urls["e5_blue_square"], Q_E5_A, "call_e5a")
    msgs_b = build_e5_messages(
        urls["e5_blue_square"], urls["e5_red_circle"], Q_E5_B, "call_e5b")
    msgs_c = build_e5_messages(
        urls["e5_red_circle"], urls["e5_blue_square"], Q_E5_B, "call_e5c")
    msgs_d = [
        {"role": "system", "content": E5_SYSTEM},
        {"role": "user", "content": Q_E5_D},
    ]
    return {
        "a": run_step(msgs_a, True),
        "b": run_step(msgs_b, True),
        "c": run_step(msgs_c, True),
        "d": run_step(msgs_d, False),
    }


def execute_scenarios(base_url, model, max_tokens, urls, gates, run_id=""):
    results = {"run_stats_before": fetch_stats(base_url)}
    for gate in GATE_ORDER:
        if gate not in gates:
            continue
        if gate == "E4":
            results["E4"] = execute_e4(base_url, model, max_tokens, urls)
        elif gate == "E1":
            results["E1"] = execute_e1(base_url, model, max_tokens, urls)
        elif gate == "E2":
            results["E2"] = execute_e2(base_url, model, max_tokens, urls)
        elif gate == "E3":
            results["E3"] = execute_e3(base_url, model, max_tokens, urls)
        elif gate == "E5":
            results["E5"] = execute_e5(base_url, model, max_tokens, urls)
    results["run_stats_after"] = fetch_stats(base_url)
    return results


# --------------------------------------------------------------------------- #
# Semantic validation (shared by uncached baseline and cached verification)
# --------------------------------------------------------------------------- #

def check_http_ok(rec, label, failures):
    if not isinstance(rec, dict) or rec.get("status") != 200 or "error" in rec:
        status = rec.get("status") if isinstance(rec, dict) else None
        err = rec.get("error") if isinstance(rec, dict) else None
        extra = "" if err is None else " error=%s" % (clip_text(err, 160),)
        failures.append("%s: HTTP/response failure (status=%r%s)" % (
            label, status, extra))
        return False
    if not canonical_text(rec_text(rec)):
        failures.append("%s: empty assistant response" % (label,))
        return False
    return True


def require_word(rec, label, word, failures, metrics=None, metric_key=None):
    ok = contains_word(rec_text(rec), word)
    if metrics is not None and metric_key:
        metrics[metric_key] = bool(ok)
    if not ok:
        failures.append("%s: expected mention of %r, got %r" % (
            label, word, clip_text(rec_text(rec), 200)))
    return ok


def require_any_word(rec, label, words, failures, metrics=None, metric_key=None):
    ok = contains_any_word(rec_text(rec), words)
    if metrics is not None and metric_key:
        metrics[metric_key] = bool(ok)
    if not ok:
        failures.append("%s: expected mention of any of %r, got %r" % (
            label, words, clip_text(rec_text(rec), 200)))
    return ok


def baseline_match(actual, baseline, label, failures, metrics, metric_key):
    matched = outputs_match(actual, baseline)
    metrics[metric_key] = bool(matched)
    if (isinstance(actual, dict) and actual.get("status") == 200
            and "error" not in actual and not matched):
        failures.append("%s output does not match uncached baseline "
                        "(actual=%r baseline=%r)" % (
                            label, clip_text(rec_text(actual), 180),
                            clip_text(rec_text(baseline), 180)))
    return matched


def semantic_e4(rec, label, failures, metrics=None):
    if not check_http_ok(rec, label, failures):
        return
    text = rec_text(rec)
    if metrics is not None:
        metrics["answer"] = clip_text(text, 240)
    require_word(rec, label, "red", failures)
    require_word(rec, label, "circle", failures)
    require_word(rec, label, "blue", failures)
    require_any_word(rec, label, ["rectangle", "rectangular", "square"], failures)
    p = prompt_tokens(rec)
    if metrics is not None:
        metrics["prompt_tokens"] = p
    if p is None or p <= 770:
        failures.append("%s: usage.prompt_tokens=%r must be > 770 for 960x600 image" % (
            label, p))


def semantic_e1(r1, r2, r3, label, failures, metrics=None):
    ok1 = check_http_ok(r1, label + ".turn1", failures)
    ok2 = check_http_ok(r2, label + ".turn2", failures)
    ok3 = check_http_ok(r3, label + ".turn3", failures)
    if ok1:
        if metrics is not None:
            metrics["turn1_answer"] = clip_text(rec_text(r1), 200)
        require_word(r1, label + ".turn1", "green", failures)
    if ok2:
        if metrics is not None:
            metrics["turn2_answer"] = clip_text(rec_text(r2), 200)
        require_word(r2, label + ".turn2", "square", failures)
    if ok3:
        if metrics is not None:
            metrics["turn3_answer"] = clip_text(rec_text(r3), 200)
        require_word(r3, label + ".turn3", "green", failures)
        require_word(r3, label + ".turn3", "square", failures)


def semantic_e2(ra, rb, rc, label, failures, metrics=None):
    for suffix, rec in (("a", ra), ("b", rb), ("c", rc)):
        step_label = "%s.%s" % (label, suffix)
        if not check_http_ok(rec, step_label, failures):
            continue
        if metrics is not None:
            metrics["step_%s_answer" % suffix] = clip_text(rec_text(rec), 200)
        require_any_word(rec, step_label, ["orange", "red"], failures)


def semantic_e3(s1, s2, s3, label, failures, metrics=None):
    ok1 = check_http_ok(s1, label + ".step1", failures)
    ok2 = check_http_ok(s2, label + ".step2", failures)
    ok3 = check_http_ok(s3, label + ".step3", failures)
    if ok1 and metrics is not None:
        metrics["step1_answer"] = clip_text(rec_text(s1), 240)
    if ok2:
        if metrics is not None:
            metrics["step2_answer"] = clip_text(rec_text(s2), 200)
        require_word(s2, label + ".step2", "green", failures)
    if ok3:
        if metrics is not None:
            metrics["step3_answer"] = clip_text(rec_text(s3), 200)
        require_word(s3, label + ".step3", "yellow", failures)


def _check_tokenize_parity(step, label, failures, metrics=None, metric_prefix=None):
    step = step if isinstance(step, dict) else {}
    tok = step.get("tokenize")
    chat = step.get("chat")

    tok_ok = False
    tok_count = None
    if not isinstance(tok, dict) or tok.get("status") != 200 or "error" in tok:
        status = tok.get("status") if isinstance(tok, dict) else None
        err = tok.get("error") if isinstance(tok, dict) else None
        extra = "" if err is None else " error=%s" % (clip_text(err, 160),)
        failures.append("%s.tokenize: HTTP/response failure (status=%r%s)" % (
            label, status, extra))
    else:
        tok_count = tok.get("count")
        if not is_number(tok_count):
            failures.append("%s.tokenize: missing numeric count" % (label,))
        else:
            tok_ok = True

    p = prompt_tokens(chat)
    if metrics is not None:
        pfx = metric_prefix if metric_prefix else label
        metrics[pfx + "_tokenize_count"] = tok_count
        metrics[pfx + "_prompt_tokens"] = p
    if p is None:
        if isinstance(chat, dict) and chat.get("status") == 200 and "error" not in chat:
            failures.append("%s.chat: missing numeric usage.prompt_tokens" % (label,))
    if tok_ok and p is not None and tok_count != p:
        failures.append("%s: /v1/tokenize count=%r != chat usage.prompt_tokens=%r" % (
            label, tok_count, p))


def semantic_e5(block, failures, metrics=None):
    block = block if isinstance(block, dict) else {}
    label = "E5"

    steps = {}
    ok_chats = {}
    for name in ("a", "b", "c", "d"):
        step = block.get(name)
        if not isinstance(step, dict):
            failures.append("%s.%s: missing step result" % (label, name))
            step = {}
        steps[name] = step
        _check_tokenize_parity(
            step, "%s.%s" % (label, name),
            failures,
            metrics,
            metric_prefix=name)

        chat = step.get("chat")
        chat_label = "%s.%s.chat" % (label, name)
        ok = check_http_ok(chat, chat_label, failures)
        ok_chats[name] = ok
        if ok and metrics is not None:
            metrics["%s_primary_answer" % name] = clip_text(primary_text(chat), 200)

    # Test A: both user (red) and tool (blue) colors mentioned.
    pa = ""
    if ok_chats.get("a"):
        pa = primary_text(steps["a"].get("chat"))
        if not contains_word(pa, "red"):
            failures.append("%s.a.chat: answer does not mention 'red': %r" % (
                label, clip_text(pa, 200)))
        if not contains_word(pa, "blue"):
            failures.append("%s.a.chat: answer does not mention 'blue': %r" % (
                label, clip_text(pa, 200)))

    # Test B: user is blue, tool is red; first-image answer must be blue,
    # not red as the primary color.
    pb = ""
    if ok_chats.get("b"):
        pb = primary_text(steps["b"].get("chat"))
        blue_idx = first_word_index(pb, "blue")
        red_idx = first_word_index(pb, "red")
        if blue_idx is None:
            failures.append("%s.b.chat: expected 'blue' as primary answer, got %r" % (
                label, clip_text(pb, 200)))
        elif red_idx is not None and red_idx < blue_idx:
            failures.append("%s.b.chat: 'red' precedes 'blue' as primary answer: %r" % (
                label, clip_text(pb, 200)))

    # Test C: red in user, blue in tool, same first-image question -> red.
    pc = ""
    if ok_chats.get("c"):
        pc = primary_text(steps["c"].get("chat"))
        if not contains_word(pc, "red"):
            failures.append("%s.c.chat: expected 'red' for red user image, got %r" % (
                label, clip_text(pc, 200)))

    # Test D: text-only literal [IMG] control (non-empty response checked above).

    if pa and pb:
        distinct = canonical_text(pa).lower() != canonical_text(pb).lower()
        if metrics is not None:
            metrics["a_differs_from_b"] = bool(distinct)
        if not distinct:
            failures.append("%s: Test A and Test B returned identical answers: %r" % (
                label, clip_text(pa, 200)))
    if pb and pc:
        distinct = canonical_text(pb).lower() != canonical_text(pc).lower()
        if metrics is not None:
            metrics["b_differs_from_c"] = bool(distinct)
        if not distinct:
            failures.append("%s: Test B and Test C returned identical answers: %r" % (
                label, clip_text(pb, 200)))


def validate_semantics(results, gates):
    failures = []
    results = results if isinstance(results, dict) else {}

    def block(gate):
        b = results.get(gate)
        if not isinstance(b, dict):
            failures.append("%s: missing scenario result" % (gate,))
            return None
        return b

    if "E4" in gates:
        b = block("E4")
        if b is not None:
            semantic_e4(b.get("req"), "E4.req", failures)

    if "E1" in gates:
        b = block("E1")
        if b is not None:
            semantic_e1(b.get("turn1"), b.get("turn2"), b.get("turn3"),
                        "E1", failures)

    if "E2" in gates:
        b = block("E2")
        if b is not None:
            semantic_e2(b.get("a"), b.get("b"), b.get("c"), "E2", failures)

    if "E3" in gates:
        b = block("E3")
        if b is not None:
            semantic_e3(b.get("step1"), b.get("step2"), b.get("step3"),
                        "E3", failures)

    if "E5" in gates:
        b = block("E5")
        if b is not None:
            semantic_e5(b, failures)

    return failures


# --------------------------------------------------------------------------- #
# Uncached (G2E_PREFIX_CACHE_GB=0) baseline validation
# --------------------------------------------------------------------------- #

def chat_records_for_gates(results, gates):
    results = results if isinstance(results, dict) else {}
    records = []

    def add(label, rec):
        records.append((label, rec))

    if "E4" in gates:
        b = results.get("E4")
        if isinstance(b, dict):
            add("E4.req", b.get("req"))
    if "E1" in gates:
        b = results.get("E1")
        if isinstance(b, dict):
            for key in ("turn1", "turn2", "turn3"):
                add("E1.%s" % key, b.get(key))
    if "E2" in gates:
        b = results.get("E2")
        if isinstance(b, dict):
            for key in ("a", "b", "c"):
                add("E2.%s" % key, b.get(key))
    if "E3" in gates:
        b = results.get("E3")
        if isinstance(b, dict):
            for key in ("step1", "step2", "step3"):
                add("E3.%s" % key, b.get(key))
    if "E5" in gates:
        b = results.get("E5")
        if isinstance(b, dict):
            for key in ("a", "b", "c", "d"):
                step = b.get(key)
                if isinstance(step, dict):
                    add("E5.%s.chat" % key, step.get("chat"))
                else:
                    add("E5.%s.chat" % key, None)
    return records


def _stats_error_text(stats):
    if not isinstance(stats, dict):
        return "missing /stats record"
    if stats.get("status") != 200:
        err = stats.get("error")
        return "status=%r%s" % (
            stats.get("status"), "" if err is None else " error=" + clip_text(err, 160))
    if stats.get("error"):
        return clip_text(stats.get("error"), 160)
    return None


def validate_uncached(results, gates):
    """Uncached baseline must have cached_tokens==0 and zero cache-hit deltas."""
    failures = []
    records = chat_records_for_gates(results, gates)
    if not records:
        failures.append("uncached server: no chat response records found")
    for label, rec in records:
        if not isinstance(rec, dict):
            failures.append("%s: missing response record" % (label,))
            continue
        if rec.get("status") != 200 or "error" in rec:
            continue  # already reported by validate_semantics
        c = cached_tokens(rec)
        if c is None or c != 0:
            failures.append(
                "%s: uncached server reported cached_tokens=%r (expected 0)" % (
                    label, c))

    before = results.get("run_stats_before") if isinstance(results, dict) else None
    after = results.get("run_stats_after") if isinstance(results, dict) else None
    for stat_label, getter in (
        ("prefix_cache.live_hbm_hits", lambda s: pc_num(s, "live_hbm_hits")),
        ("vision_feature_cache.hits", lambda s: vfc_num(s, "hits")),
    ):
        b_err = _stats_error_text(before)
        a_err = _stats_error_text(after)
        if b_err or a_err:
            failures.append("uncached server: cannot verify %s (/stats before=%s, after=%s)" % (
                stat_label, b_err or "ok", a_err or "ok"))
            continue
        vb = getter(before)
        va = getter(after)
        if vb is None or va is None:
            failures.append(
                "uncached server: /stats %s missing/non-numeric before=%r after=%r" % (
                    stat_label, vb, va))
            continue
        delta = va - vb
        if va != 0 and delta != 0:
            failures.append(
                "uncached server: %s must be 0 or have delta 0 "
                "(before=%r after=%r delta=%r)" % (stat_label, vb, va, delta))
    return failures


# --------------------------------------------------------------------------- #
# Stats delta helper
# --------------------------------------------------------------------------- #

def stats_usable(stats, label, failures):
    if not isinstance(stats, dict):
        failures.append("%s: missing /stats record" % (label,))
        return False
    if stats.get("status") != 200:
        err = stats.get("error")
        extra = "" if err is None else " error=" + clip_text(err, 160)
        failures.append("%s: /stats HTTP failure (status=%r%s)" % (
            label, stats.get("status"), extra))
        return False
    if stats.get("error"):
        failures.append("%s: /stats error: %s" % (
            label, clip_text(stats.get("error"), 160)))
        return False
    return True


def stats_delta(before, after, field_label, getter, failures,
                metrics=None, metric_key=None):
    ok_b = stats_usable(before, field_label + " before", failures)
    ok_a = stats_usable(after, field_label + " after", failures)
    vb = getter(before) if isinstance(before, dict) else None
    va = getter(after) if isinstance(after, dict) else None
    if metrics is not None and metric_key:
        metrics[metric_key + "_before"] = vb
        metrics[metric_key + "_after"] = va
    if not ok_b or not ok_a:
        return None
    if vb is None or va is None:
        failures.append("%s: missing/non-numeric /stats value (before=%r after=%r)" % (
            field_label, vb, va))
        return None
    delta = va - vb
    if metrics is not None and metric_key:
        metrics[metric_key + "_delta"] = delta
    return delta


# --------------------------------------------------------------------------- #
# Cached verification checks
# --------------------------------------------------------------------------- #

def check_e4(actual, baseline, cold_prompt_ms_max):
    failures = []
    metrics = {}
    act = actual.get("E4") if isinstance(actual, dict) else None
    base = baseline.get("E4") if isinstance(baseline, dict) else None
    if not isinstance(act, dict):
        failures.append("E4: missing scenario result")
        return False, failures, metrics
    req = act.get("req")
    base_req = base.get("req") if isinstance(base, dict) else None

    semantic_e4(req, "E4.req", failures, metrics)
    baseline_match(req, base_req, "E4.req", failures, metrics, "matches_baseline")

    t = timing(req, "prompt_ms")
    metrics["prompt_ms"] = t
    metrics["cold_prompt_ms_max"] = cold_prompt_ms_max
    if not is_finite_number(t) or t < 0:
        failures.append("E4.req: missing/invalid timings.prompt_ms=%r" % (t,))
    elif not (t < cold_prompt_ms_max):
        failures.append(
            "E4.req: timings.prompt_ms=%r is not < cold_prompt_ms_max=%r" % (
                t, cold_prompt_ms_max))

    before = act.get("stats_before")
    after = act.get("stats_after")
    delta = stats_delta(
        before, after, "E4 vision_encodes", ve_num,
        failures, metrics, "vision_encodes")
    if delta is not None and delta < 0:
        failures.append("E4: /stats vision_encodes decreased by %r" % (delta,))

    return len(failures) == 0, failures, metrics


def check_e1(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("E1") if isinstance(actual, dict) else None
    base = baseline.get("E1") if isinstance(baseline, dict) else None
    if not isinstance(act, dict):
        failures.append("E1: missing scenario result")
        return False, failures, metrics
    base = base if isinstance(base, dict) else {}

    r1 = act.get("turn1")
    r2 = act.get("turn2")
    r3 = act.get("turn3")
    semantic_e1(r1, r2, r3, "E1", failures, metrics)
    baseline_match(r1, base.get("turn1"), "E1.turn1", failures,
                   metrics, "turn1_matches_baseline")
    baseline_match(r2, base.get("turn2"), "E1.turn2", failures,
                   metrics, "turn2_matches_baseline")
    baseline_match(r3, base.get("turn3"), "E1.turn3", failures,
                   metrics, "turn3_matches_baseline")

    p1 = prompt_tokens(r1)
    p2 = prompt_tokens(r2)
    p3 = prompt_tokens(r3)
    c2 = cached_tokens(r2)
    c3 = cached_tokens(r3)
    cn2 = timing(r2, "cache_n")
    cn3 = timing(r3, "cache_n")
    t1_ms = timing(r1, "prompt_ms")
    t2_ms = timing(r2, "prompt_ms")
    t3_ms = timing(r3, "prompt_ms")
    metrics.update({
        "turn1_prompt_tokens": p1,
        "turn2_prompt_tokens": p2,
        "turn3_prompt_tokens": p3,
        "turn2_cached_tokens": c2,
        "turn3_cached_tokens": c3,
        "turn2_cache_n": cn2,
        "turn3_cache_n": cn3,
        "turn1_prompt_ms": t1_ms,
        "turn2_prompt_ms": t2_ms,
        "turn3_prompt_ms": t3_ms,
    })

    if p1 is None or p1 <= 0:
        failures.append("E1.turn1: usage.prompt_tokens invalid: %r" % (p1,))
    if p2 is None or p2 <= 0:
        failures.append("E1.turn2: usage.prompt_tokens invalid: %r" % (p2,))
    if p3 is None or p3 <= 0:
        failures.append("E1.turn3: usage.prompt_tokens invalid: %r" % (p3,))

    if t1_ms is None or t2_ms is None or t3_ms is None:
        failures.append(
            "E1: missing/non-numeric timings.prompt_ms "
            "(turn1=%r turn2=%r turn3=%r)" % (t1_ms, t2_ms, t3_ms))
    else:
        if t1_ms < 0 or t2_ms < 0 or t3_ms < 0:
            failures.append(
                "E1: negative timings.prompt_ms "
                "(turn1=%r turn2=%r turn3=%r)" % (t1_ms, t2_ms, t3_ms))
        if not (t2_ms < t1_ms):
            failures.append(
                "E1.turn2: timings.prompt_ms=%r is not < Turn1 prompt_ms=%r "
                "(no real Live HBM latency advantage)" % (t2_ms, t1_ms))
        if not (t3_ms < t1_ms):
            failures.append(
                "E1.turn3: timings.prompt_ms=%r is not < Turn1 prompt_ms=%r "
                "(no real Live HBM latency advantage)" % (t3_ms, t1_ms))

    if c2 is None:
        failures.append("E1.turn2: cached_tokens missing")
    else:
        if p1 is not None and c2 < p1:
            failures.append("E1.turn2: cached_tokens=%r < Turn1 prompt_tokens=%r" % (
                c2, p1))
        if p2 is not None and c2 > p2:
            failures.append("E1.turn2: cached_tokens=%r > prompt_tokens=%r" % (
                c2, p2))
    if c2 is None or cn2 is None or cn2 != c2:
        failures.append("E1.turn2: timings.cache_n=%r != cached_tokens=%r" % (
            cn2, c2))

    if c3 is None:
        failures.append("E1.turn3: cached_tokens missing")
    else:
        if p2 is not None and c3 < p2:
            failures.append("E1.turn3: cached_tokens=%r < Turn2 prompt_tokens=%r" % (
                c3, p2))
        if p3 is not None and c3 > p3:
            failures.append("E1.turn3: cached_tokens=%r > prompt_tokens=%r" % (
                c3, p3))
    if c3 is None or cn3 is None or cn3 != c3:
        failures.append("E1.turn3: timings.cache_n=%r != cached_tokens=%r" % (
            cn3, c3))

    s_before = act.get("stats_before_turn2")
    s_after2 = act.get("stats_after_turn2")
    s_after3 = act.get("stats_after_turn3")

    # Strict anti-cheat: all three /stats snapshots must expose the real
    # Live HBM prefill counter and the Vision Feature Cache hit counter.
    for stat_label, stat_rec in (
            ("E1.stats_before_turn2", s_before),
            ("E1.stats_after_turn2", s_after2),
            ("E1.stats_after_turn3", s_after3)):
        if not stats_usable(stat_rec, stat_label, failures):
            continue
        if live_num(stat_rec, "prefill_tokens") is None:
            failures.append(
                "%s: missing/non-numeric /stats live.prefill_tokens" % (
                    stat_label,))
        if vfc_num(stat_rec, "hits") is None:
            failures.append(
                "%s: missing/non-numeric /stats vision_feature_cache.hits" % (
                    stat_label,))

    lhb_b = pc_num(s_before, "live_hbm_hits")
    lhb_m = pc_num(s_after2, "live_hbm_hits")
    lhb_e = pc_num(s_after3, "live_hbm_hits")
    metrics.update({
        "live_hbm_hits_before_turn2": lhb_b,
        "live_hbm_hits_after_turn2": lhb_m,
        "live_hbm_hits_after_turn3": lhb_e,
    })
    if lhb_b is None or lhb_m is None or lhb_e is None:
        failures.append("E1: missing/non-numeric /stats prefix_cache.live_hbm_hits "
                        "(before=%r after_turn2=%r after_turn3=%r)" % (
                            lhb_b, lhb_m, lhb_e))
    else:
        d_turn2 = lhb_m - lhb_b
        d_total = lhb_e - lhb_b
        metrics["live_hbm_hits_delta_turn2"] = d_turn2
        metrics["live_hbm_hits_delta_total"] = d_total
        if d_turn2 < 1:
            failures.append("E1: prefix_cache.live_hbm_hits delta on Turn2=%r < 1" % (
                d_turn2,))
        if d_total < 2:
            failures.append(
                "E1: prefix_cache.live_hbm_hits delta across Turn2+Turn3=%r < 2" % (
                    d_total,))

    d_hits = stats_delta(
        s_before, s_after3, "E1 prefix_cache.hits",
        lambda s: pc_num(s, "hits"),
        failures, metrics, "prefix_hits_total")
    if d_hits is not None and d_hits < 2:
        failures.append("E1: prefix_cache.hits delta across Turn2+Turn3=%r < 2" % (
            d_hits,))

    d_restored = stats_delta(
        s_before, s_after3, "E1 prefix_cache.restored_tokens",
        lambda s: pc_num(s, "restored_tokens"),
        failures, metrics, "restored_tokens_total")
    if d_restored is not None:
        if c2 is None or c3 is None:
            failures.append("E1: cannot verify restored_tokens delta=%r without "
                            "both cached_tokens (turn2=%r turn3=%r)" % (
                                d_restored, c2, c3))
        elif d_restored < (c2 + c3):
            failures.append(
                "E1: prefix_cache.restored_tokens delta=%r < Turn2+Turn3 "
                "cached_tokens=%r" % (d_restored, c2 + c3))

    d_ve = stats_delta(
        s_before, s_after3, "E1 vision_encodes",
        ve_num, failures, metrics, "vision_encodes_total")
    if d_ve is not None and d_ve != 0:
        failures.append(
            "E1: vision_encodes delta across Turn2+Turn3=%r (expected 0)" % (
                d_ve,))

    # Real skip-prefill verification: a true Live HBM restore must prefill
    # exactly the uncached suffix (prompt_tokens - cached_tokens), not replay
    # the prompt from token 0.
    lp_b = live_num(s_before, "prefill_tokens")
    lp_2 = live_num(s_after2, "prefill_tokens")
    lp_3 = live_num(s_after3, "prefill_tokens")
    metrics.update({
        "live_prefill_before_turn2": lp_b,
        "live_prefill_after_turn2": lp_2,
        "live_prefill_after_turn3": lp_3,
    })
    if lp_b is None or lp_2 is None or lp_3 is None:
        failures.append(
            "E1: missing/non-numeric /stats live.prefill_tokens "
            "(before=%r after_turn2=%r after_turn3=%r)" % (
                lp_b, lp_2, lp_3))
    else:
        prefill_delta_t2 = lp_2 - lp_b
        prefill_delta_t3 = lp_3 - lp_2
        metrics["prefill_delta_t2"] = prefill_delta_t2
        metrics["prefill_delta_t3"] = prefill_delta_t3
        if p2 is None or c2 is None:
            failures.append(
                "E1.turn2: cannot verify live.prefill_tokens delta=%r without "
                "valid prompt_tokens/cached_tokens (%r/%r)" % (
                    prefill_delta_t2, p2, c2))
        else:
            expected_t2 = p2 - c2
            metrics["prefill_expected_t2"] = expected_t2
            if prefill_delta_t2 != expected_t2:
                failures.append(
                    "E1.turn2: live.prefill_tokens delta=%r != "
                    "prompt_tokens-cached_tokens=%r (fake reset/replay?)" % (
                        prefill_delta_t2, expected_t2))
        if p2 is not None and not (prefill_delta_t2 < p2):
            failures.append(
                "E1.turn2: live.prefill_tokens delta=%r is not strictly < "
                "prompt_tokens=%r (full prompt re-prefilled)" % (
                    prefill_delta_t2, p2))
        if p3 is None or c3 is None:
            failures.append(
                "E1.turn3: cannot verify live.prefill_tokens delta=%r without "
                "valid prompt_tokens/cached_tokens (%r/%r)" % (
                    prefill_delta_t3, p3, c3))
        else:
            expected_t3 = p3 - c3
            metrics["prefill_expected_t3"] = expected_t3
            if prefill_delta_t3 != expected_t3:
                failures.append(
                    "E1.turn3: live.prefill_tokens delta=%r != "
                    "prompt_tokens-cached_tokens=%r (fake reset/replay?)" % (
                        prefill_delta_t3, expected_t3))
        if p3 is not None and not (prefill_delta_t3 < p3):
            failures.append(
                "E1.turn3: live.prefill_tokens delta=%r is not strictly < "
                "prompt_tokens=%r (full prompt re-prefilled)" % (
                    prefill_delta_t3, p3))

    # No VFC contamination on KV-hit turns: the image already lives inside the
    # Live HBM cached prefix, so neither ViT encode nor VFC lookup may run.
    vh_b = vfc_num(s_before, "hits")
    vh_3 = vfc_num(s_after3, "hits")
    if vh_b is not None and vh_3 is not None:
        vfc_hits_delta = vh_3 - vh_b
        metrics["vfc_hits_delta"] = vfc_hits_delta
        if vfc_hits_delta != 0:
            failures.append(
                "E1: vision_feature_cache.hits delta across Turn2+Turn3=%r "
                "(expected 0: image is inside cached KV prefix and VFC must "
                "not be consulted)" % (vfc_hits_delta,))

    return len(failures) == 0, failures, metrics


def check_e2(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("E2") if isinstance(actual, dict) else None
    base = baseline.get("E2") if isinstance(baseline, dict) else None
    if not isinstance(act, dict):
        failures.append("E2: missing scenario result")
        return False, failures, metrics
    base = base if isinstance(base, dict) else {}

    ra = act.get("a")
    rb = act.get("b")
    rc = act.get("c")
    semantic_e2(ra, rb, rc, "E2", failures, metrics)
    baseline_match(ra, base.get("a"), "E2.a", failures,
                   metrics, "a_matches_baseline")
    baseline_match(rb, base.get("b"), "E2.b", failures,
                   metrics, "b_matches_baseline")
    baseline_match(rc, base.get("c"), "E2.c", failures,
                   metrics, "c_matches_baseline")

    # Step A: fresh image is encoded and misses feature cache.
    d_ve_a = stats_delta(
        act.get("stats_before_a"), act.get("stats_after_a"),
        "E2.step_a vision_encodes", ve_num,
        failures, metrics, "step_a_vision_encodes")
    if d_ve_a is not None and d_ve_a != 1:
        failures.append("E2.step_a: vision_encodes delta=%r (expected 1)" % (
            d_ve_a,))
    d_miss_a = stats_delta(
        act.get("stats_before_a"), act.get("stats_after_a"),
        "E2.step_a vision_feature_cache.misses",
        lambda s: vfc_num(s, "misses"),
        failures, metrics, "step_a_vfc_misses")
    if d_miss_a is not None and d_miss_a < 1:
        failures.append("E2.step_a: vision_feature_cache.misses delta=%r (expected >= 1)" % (
            d_miss_a,))

    # Step B: different KV prefix (cached_tokens == 0, cache_n == 0) but the
    # exact same image must hit the feature cache with 0 vision encodes.
    c_b = cached_tokens(rb)
    cn_b = timing(rb, "cache_n")
    metrics["step_b_cached_tokens"] = c_b
    metrics["step_b_cache_n"] = cn_b
    if c_b is None or c_b != 0:
        failures.append("E2.step_b: cached_tokens=%r (expected 0: KV prefix differs)" % (
            c_b,))
    if cn_b is None or cn_b != 0:
        failures.append("E2.step_b: timings.cache_n=%r (expected 0)" % (cn_b,))

    d_ve_b = stats_delta(
        act.get("stats_before_b"), act.get("stats_after_b"),
        "E2.step_b vision_encodes", ve_num,
        failures, metrics, "step_b_vision_encodes")
    if d_ve_b is not None and d_ve_b != 0:
        failures.append("E2.step_b: vision_encodes delta=%r (expected 0)" % (
            d_ve_b,))
    d_hit_b = stats_delta(
        act.get("stats_before_b"), act.get("stats_after_b"),
        "E2.step_b vision_feature_cache.hits",
        lambda s: vfc_num(s, "hits"),
        failures, metrics, "step_b_vfc_hits")
    if d_hit_b is not None and d_hit_b != 1:
        failures.append("E2.step_b: vision_feature_cache.hits delta=%r (expected 1)" % (
            d_hit_b,))

    after_b = act.get("stats_after_b")
    if stats_usable(after_b, "E2.stats_after_b", failures):
        entries = vfc_num(after_b, "entries")
        host_mib = vfc_num(after_b, "host_mib")
        budget_mib = vfc_num(after_b, "budget_mib")
        metrics.update({
            "vfc_entries": entries,
            "vfc_host_mib": host_mib,
            "vfc_budget_mib": budget_mib,
        })
        if entries is None or entries < 1:
            failures.append("E2.step_b: vision_feature_cache.entries=%r (expected >= 1)" % (
                entries,))
        if host_mib is None or host_mib <= 0:
            failures.append("E2.step_b: vision_feature_cache.host_mib=%r (expected > 0)" % (
                host_mib,))
        if budget_mib is None or budget_mib <= 0:
            failures.append("E2.step_b: vision_feature_cache.budget_mib=%r (expected > 0)" % (
                budget_mib,))

    # Step C: 1-pixel mutation must miss and encode again.
    c_c = cached_tokens(rc)
    cn_c = timing(rc, "cache_n")
    metrics["step_c_cached_tokens"] = c_c
    metrics["step_c_cache_n"] = cn_c
    if c_c is None or c_c != 0:
        failures.append("E2.step_c: cached_tokens=%r (expected 0)" % (c_c,))

    d_ve_c = stats_delta(
        act.get("stats_before_c"), act.get("stats_after_c"),
        "E2.step_c vision_encodes", ve_num,
        failures, metrics, "step_c_vision_encodes")
    if d_ve_c is not None and d_ve_c != 1:
        failures.append(
            "E2.step_c: vision_encodes delta=%r (expected 1 on 1px mutation)" % (
                d_ve_c,))
    d_miss_c = stats_delta(
        act.get("stats_before_c"), act.get("stats_after_c"),
        "E2.step_c vision_feature_cache.misses",
        lambda s: vfc_num(s, "misses"),
        failures, metrics, "step_c_vfc_misses")
    if d_miss_c is not None and d_miss_c != 1:
        failures.append(
            "E2.step_c: vision_feature_cache.misses delta=%r (expected 1 on 1px mutation)" % (
                d_miss_c,))

    return len(failures) == 0, failures, metrics


def check_e3(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("E3") if isinstance(actual, dict) else None
    base = baseline.get("E3") if isinstance(baseline, dict) else None
    if not isinstance(act, dict):
        failures.append("E3: missing scenario result")
        return False, failures, metrics
    base = base if isinstance(base, dict) else {}

    s1 = act.get("step1")
    s2 = act.get("step2")
    s3 = act.get("step3")
    semantic_e3(s1, s2, s3, "E3", failures, metrics)
    baseline_match(s1, base.get("step1"), "E3.step1", failures,
                   metrics, "step1_matches_baseline")
    baseline_match(s2, base.get("step2"), "E3.step2", failures,
                   metrics, "step2_matches_baseline")
    baseline_match(s3, base.get("step3"), "E3.step3", failures,
                   metrics, "step3_matches_baseline")

    st_before = act.get("stats_before")
    st_after1 = act.get("stats_after_step1")
    st_after2 = act.get("stats_after_step2")
    st_after3 = act.get("stats_after_step3")

    # Step 1: 4-image burst encodes 4 times and coalesces snapshots <= 3.
    d_ve1 = stats_delta(
        st_before, st_after1, "E3.step1 vision_encodes", ve_num,
        failures, metrics, "step1_vision_encodes")
    if d_ve1 is not None and d_ve1 != 4:
        failures.append("E3.step1: vision_encodes delta=%r (expected 4)" % (
            d_ve1,))

    d_snap1 = stats_delta(
        st_before, st_after1, "E3.step1 prefix_cache.snapshots",
        lambda s: pc_num(s, "snapshots"),
        failures, metrics, "step1_snapshots")
    if d_snap1 is not None and not (0 <= d_snap1 <= 3):
        failures.append(
            "E3.step1: snapshots delta=%r (expected <= 3 via burst coalescing, not 6)" % (
                d_snap1,))

    # Step 2: multi-turn follow-up reuses snapshot with 0 vision encodes.
    p1 = prompt_tokens(s1)
    p2 = prompt_tokens(s2)
    c2 = cached_tokens(s2)
    cn2 = timing(s2, "cache_n")
    metrics.update({
        "step1_prompt_tokens": p1,
        "step2_prompt_tokens": p2,
        "step2_cached_tokens": c2,
        "step2_cache_n": cn2,
    })
    if p1 is None or p1 <= 0:
        failures.append("E3.step1: usage.prompt_tokens invalid: %r" % (p1,))
    if p2 is None or p2 <= 0:
        failures.append("E3.step2: usage.prompt_tokens invalid: %r" % (p2,))
    if c2 is None:
        failures.append("E3.step2: cached_tokens missing")
    elif p1 is not None and c2 < p1:
        failures.append("E3.step2: cached_tokens=%r < Step1 prompt_tokens=%r" % (
            c2, p1))
    if c2 is None or cn2 is None or cn2 != c2:
        failures.append("E3.step2: timings.cache_n=%r != cached_tokens=%r" % (
            cn2, c2))

    d_ve2 = stats_delta(
        st_after1, st_after2, "E3.step2 vision_encodes", ve_num,
        failures, metrics, "step2_vision_encodes")
    if d_ve2 is not None and d_ve2 != 0:
        failures.append("E3.step2: vision_encodes delta=%r (expected 0)" % (
            d_ve2,))

    d_lhb2 = stats_delta(
        st_after1, st_after2, "E3.step2 prefix_cache.live_hbm_hits",
        lambda s: pc_num(s, "live_hbm_hits"),
        failures, metrics, "step2_live_hbm_hits")
    if d_lhb2 is not None and d_lhb2 < 1:
        failures.append(
            "E3.step2: prefix_cache.live_hbm_hits delta=%r (expected >= 1)" % (
                d_lhb2,))

    d_prefill_s2 = stats_delta(
        st_after1, st_after2, "E3.step2 live.prefill_tokens",
        lambda s: live_num(s, "prefill_tokens"),
        failures, metrics, "step2_live_prefill")
    if d_prefill_s2 is not None:
        if p2 is None or c2 is None:
            failures.append(
                "E3.step2: cannot verify live.prefill_tokens delta=%r without "
                "valid prompt_tokens/cached_tokens (%r/%r)" % (
                    d_prefill_s2, p2, c2))
        else:
            expected_s2 = p2 - c2
            metrics["step2_prefill_expected"] = expected_s2
            if d_prefill_s2 != expected_s2:
                failures.append(
                    "E3.step2: live.prefill_tokens delta=%r != "
                    "prompt_tokens-cached_tokens=%r (fake reset/replay?)" % (
                        d_prefill_s2, expected_s2))
        if p2 is not None and not (d_prefill_s2 < p2):
            failures.append(
                "E3.step2: live.prefill_tokens delta=%r is not strictly < "
                "prompt_tokens=%r (full prompt re-prefilled)" % (
                    d_prefill_s2, p2))

    d_vfc_s2 = stats_delta(
        st_after1, st_after2, "E3.step2 vision_feature_cache.hits",
        lambda s: vfc_num(s, "hits"),
        failures, metrics, "step2_vfc_hits")
    if d_vfc_s2 is not None and d_vfc_s2 != 0:
        failures.append(
            "E3.step2: vision_feature_cache.hits delta=%r (expected 0: all 4 "
            "images are already inside the cached KV prefix)" % (
                d_vfc_s2,))

    # Step 3: same 4 images + system prompt under a fresh question reuses the
    # single coalesced image-boundary snapshot (>= 4*72 = 288 tokens).
    p3 = prompt_tokens(s3)
    c3 = cached_tokens(s3)
    cn3 = timing(s3, "cache_n")
    metrics.update({
        "step3_prompt_tokens": p3,
        "step3_cached_tokens": c3,
        "step3_cache_n": cn3,
    })
    if p3 is None or p3 <= 0:
        failures.append("E3.step3: usage.prompt_tokens invalid: %r" % (p3,))
    if c3 is None or c3 < 288:
        failures.append("E3.step3: cached_tokens=%r (expected >= 288)" % (c3,))
    if c3 is not None and p3 is not None and c3 > p3:
        failures.append("E3.step3: cached_tokens=%r > prompt_tokens=%r" % (c3, p3))
    if c3 is None or cn3 is None or cn3 != c3:
        failures.append("E3.step3: timings.cache_n=%r != cached_tokens=%r" % (
            cn3, c3))

    d_ve3 = stats_delta(
        st_after2, st_after3, "E3.step3 vision_encodes", ve_num,
        failures, metrics, "step3_vision_encodes")
    if d_ve3 is not None and d_ve3 != 0:
        failures.append("E3.step3: vision_encodes delta=%r (expected 0)" % (
            d_ve3,))

    d_prefill_s3 = stats_delta(
        st_after2, st_after3, "E3.step3 live.prefill_tokens",
        lambda s: live_num(s, "prefill_tokens"),
        failures, metrics, "step3_live_prefill")
    if d_prefill_s3 is not None:
        if p3 is None or c3 is None:
            failures.append(
                "E3.step3: cannot verify live.prefill_tokens delta=%r without "
                "valid prompt_tokens/cached_tokens (%r/%r)" % (
                    d_prefill_s3, p3, c3))
        else:
            expected_s3 = p3 - c3
            metrics["step3_prefill_expected"] = expected_s3
            if d_prefill_s3 != expected_s3:
                failures.append(
                    "E3.step3: live.prefill_tokens delta=%r != "
                    "prompt_tokens-cached_tokens=%r (fake reset/replay?)" % (
                        d_prefill_s3, expected_s3))
        if p3 is not None and not (d_prefill_s3 < p3):
            failures.append(
                "E3.step3: live.prefill_tokens delta=%r is not strictly < "
                "prompt_tokens=%r (full prompt re-prefilled)" % (
                    d_prefill_s3, p3))

    d_vfc_s3 = stats_delta(
        st_after2, st_after3, "E3.step3 vision_feature_cache.hits",
        lambda s: vfc_num(s, "hits"),
        failures, metrics, "step3_vfc_hits")
    if d_vfc_s3 is not None and d_vfc_s3 != 0:
        failures.append(
            "E3.step3: vision_feature_cache.hits delta=%r (expected 0: all 4 "
            "images are already inside the cached KV prefix)" % (
                d_vfc_s3,))

    return len(failures) == 0, failures, metrics


def check_e5(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("E5") if isinstance(actual, dict) else {}
    base = baseline.get("E5") if isinstance(baseline, dict) else {}
    if not isinstance(actual, dict) or not isinstance(actual.get("E5"), dict):
        failures.append("E5: missing scenario result")
        return False, failures, metrics
    act = actual["E5"]
    base = base if isinstance(base, dict) else {}

    semantic_e5(act, failures, metrics)
    for name in ("a", "b", "c", "d"):
        step_act = act.get(name) if isinstance(act.get(name), dict) else {}
        step_base = base.get(name) if isinstance(base.get(name), dict) else {}
        baseline_match(
            step_act.get("chat"), step_base.get("chat"),
            "E5.%s.chat" % name, failures, metrics,
            "%s_matches_baseline" % name)

    return len(failures) == 0, failures, metrics


def evaluate_checks(actual_scenarios, baseline_scenarios, gates, cold_prompt_ms_max):
    checks = []
    total = len(gates)
    for idx, gate in enumerate(gates, start=1):
        name = GATE_NAMES[gate]
        try:
            if gate == "E4":
                passed, failures, metrics = check_e4(
                    actual_scenarios, baseline_scenarios, cold_prompt_ms_max)
            elif gate == "E1":
                passed, failures, metrics = check_e1(
                    actual_scenarios, baseline_scenarios)
            elif gate == "E2":
                passed, failures, metrics = check_e2(
                    actual_scenarios, baseline_scenarios)
            elif gate == "E3":
                passed, failures, metrics = check_e3(
                    actual_scenarios, baseline_scenarios)
            elif gate == "E5":
                passed, failures, metrics = check_e5(
                    actual_scenarios, baseline_scenarios)
            else:
                passed, failures, metrics = False, ["unknown gate %r" % (gate,)], {}
        except Exception as exc:
            passed = False
            failures = ["exception: %r" % (exc,)]
            metrics = {}
        checks.append({
            "id": idx,
            "gate": gate,
            "name": name,
            "pass": bool(passed),
            "metrics": metrics,
            "failures": failures,
        })
        print("[%d/%d] %s: %s" % (idx, total, name,
                                  "PASS" if passed else "FAIL"))
        if passed:
            compact = ", ".join(
                "%s=%s" % (k, v) for k, v in sorted(metrics.items())
                if k not in ("answer",) and "answer" not in k
                and "primary" not in k)
            if compact:
                print("    %s" % compact[:700])
        else:
            for f in failures:
                print("    - %s" % f)
    return checks


# --------------------------------------------------------------------------- #
# Baseline file I/O
# --------------------------------------------------------------------------- #

def make_baseline_document(results, model, max_tokens, gates, run_id,
                           semantic_failures, uncached_failures):
    return {
        "schema": BASELINE_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "max_tokens": max_tokens,
        "run_id": run_id,
        "gates": list(gates),
        "semantic_valid": (len(semantic_failures) == 0
                           and len(uncached_failures) == 0),
        "semantic_failures": semantic_failures,
        "uncached_failures": uncached_failures,
        "scenarios": results,
    }


def write_json_file(path, obj):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_baseline_document(path, model, max_tokens, gates):
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise ValueError("baseline JSON root is not an object")
    if doc.get("schema") != BASELINE_SCHEMA:
        raise ValueError("unexpected baseline schema %r (expected %r)" % (
            doc.get("schema"), BASELINE_SCHEMA))
    if doc.get("model") != model:
        raise ValueError("baseline model %r != requested model %r" % (
            doc.get("model"), model))
    if doc.get("max_tokens") != max_tokens:
        raise ValueError("baseline max_tokens %r != requested max_tokens %r" % (
            doc.get("max_tokens"), max_tokens))
    if doc.get("semantic_valid") is not True:
        raise ValueError(
            "baseline was recorded with failures: semantic=%r uncached=%r" % (
                doc.get("semantic_failures"), doc.get("uncached_failures")))
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, dict):
        raise ValueError("baseline missing scenarios object")
    for gate in gates:
        if not isinstance(scenarios.get(gate), dict):
            raise ValueError("baseline missing scenario %s" % (gate,))
    return doc


# --------------------------------------------------------------------------- #
# CLI / mode orchestration
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Mistral 5 Vision Gate E verifier (E1-E5 vs uncached baseline)",
    )
    ap.add_argument("--cached-url", default=None,
                    help="Server base URL with caching enabled (live mode)")
    ap.add_argument("--uncached-url", default=None,
                    help="Server base URL with G2E_PREFIX_CACHE_GB=0 (live mode)")
    ap.add_argument("--url", default=None,
                    help="Target server URL for --record-baseline / --verify-cached "
                         "(default when omitted: %s)" % DEFAULT_URL)
    ap.add_argument("--model", default="mistral5",
                    help="Served model name (default: %(default)s)")
    ap.add_argument("--max-tokens", type=int, default=96,
                    help="max_tokens for every chat completion (default: %(default)s)")
    ap.add_argument("--cold-prompt-ms-max", type=float, default=2000.0,
                    help="E4 warm prompt_ms must be strictly below this (default: %(default)s)")
    ap.add_argument("--json-out", default=None,
                    help="Optional path to save a structured JSON report")
    ap.add_argument("--record-baseline", default=None, metavar="FILE",
                    help="Run selected gates on --url (uncached server) and write baseline JSON")
    ap.add_argument("--verify-cached", default=None, metavar="FILE",
                    help="Run selected gates on --url (cached server) and verify against baseline FILE")
    ap.add_argument("--run-id", default="",
                    help="Optional run identifier recorded in report/baseline metadata")
    ap.add_argument("--only", default=None,
                    help="Optional comma-separated subset of E1,E2,E3,E4,E5 "
                         "(default: E4,E1,E2,E3,E5; E4 still runs first)")
    return ap.parse_args(argv)


def resolve_gates(only_value):
    if only_value is None:
        return list(GATE_ORDER)
    parts = [p.strip().upper() for p in str(only_value).split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(
            "--only must be a comma-separated subset of E1,E2,E3,E4,E5")
    unknown = [p for p in parts if p not in GATE_NAMES]
    if unknown:
        raise ValueError("unknown gate id(s) in --only: %s" % (
            ", ".join(unknown),))
    chosen = set(parts)
    return [g for g in GATE_ORDER if g in chosen]


def _optional_url(value, flag):
    if value is None:
        return None
    url = normalize_base(value)
    if not url:
        raise ValueError("%s must not be empty" % (flag,))
    return url


def resolve_mode(args):
    url = _optional_url(args.url, "--url")
    cached_url = _optional_url(args.cached_url, "--cached-url")
    uncached_url = _optional_url(args.uncached_url, "--uncached-url")
    record_path = args.record_baseline
    verify_path = args.verify_cached

    if record_path is not None and verify_path is not None:
        raise ValueError("--record-baseline and --verify-cached are mutually exclusive")
    if record_path == "":
        raise ValueError("--record-baseline requires a non-empty FILE")
    if verify_path == "":
        raise ValueError("--verify-cached requires a non-empty FILE")

    if uncached_url is not None:
        if cached_url is None:
            raise ValueError(
                "--uncached-url requires --cached-url; refusing bare --uncached-url")
        if record_path is not None or verify_path is not None:
            raise ValueError(
                "live mode (--uncached-url/--cached-url) cannot be combined with "
                "--record-baseline or --verify-cached")
        return {
            "mode": "live",
            "baseline_url": uncached_url,
            "target_url": cached_url,
            "baseline_save": None,
            "baseline_source": None,
        }

    if record_path is not None:
        target = url or cached_url or DEFAULT_URL
        return {
            "mode": "record",
            "baseline_url": target,
            "target_url": None,
            "baseline_save": record_path,
            "baseline_source": None,
        }

    if verify_path is not None:
        target = url or cached_url or DEFAULT_URL
        return {
            "mode": "verify",
            "baseline_url": None,
            "target_url": target,
            "baseline_save": None,
            "baseline_source": verify_path,
        }

    raise ValueError(
        "no mode selected: use (--uncached-url URL --cached-url URL) for live mode, "
        "--record-baseline FILE --url URL, or --verify-cached FILE --url URL")


def main(argv=None):
    args = parse_args(argv)
    if args.max_tokens < 1:
        print("error: --max-tokens must be >= 1", file=sys.stderr)
        return 2
    if (not is_finite_number(args.cold_prompt_ms_max)
            or args.cold_prompt_ms_max <= 0):
        print("error: --cold-prompt-ms-max must be a finite number > 0",
              file=sys.stderr)
        return 2
    if not str(args.model).strip():
        print("error: --model must not be empty", file=sys.stderr)
        return 2

    try:
        gates = resolve_gates(args.only)
        mode_info = resolve_mode(args)
    except ValueError as exc:
        print("error: %s" % (exc,), file=sys.stderr)
        return 2

    model = args.model
    max_tokens = args.max_tokens
    cold_prompt_ms_max = float(args.cold_prompt_ms_max)
    mode = mode_info["mode"]

    try:
        urls = build_image_urls()
    except Exception as exc:
        print("error: cannot build synthetic images: %s" % (exc,), file=sys.stderr)
        return 1

    def write_report(report):
        if not args.json_out:
            return True
        try:
            write_json_file(args.json_out, report)
            return True
        except Exception as exc:
            print("error: cannot write JSON report %s: %s" % (
                args.json_out, exc), file=sys.stderr)
            return False

    def combined_failures(semantic_failures, uncached_failures):
        return list(semantic_failures) + list(uncached_failures)

    # ------------------------------------------------------------------ record
    if mode == "record":
        base_url = mode_info["baseline_url"]
        print("[baseline] running %d gate(s) (%s) against uncached server: %s" % (
            len(gates), ",".join(gates), base_url))
        scenarios = execute_scenarios(
            base_url, model, max_tokens, urls, gates, run_id=args.run_id)
        semantic_failures = validate_semantics(scenarios, gates)
        uncached_failures = validate_uncached(scenarios, gates)
        baseline_doc = make_baseline_document(
            scenarios, model, max_tokens, gates, args.run_id,
            semantic_failures, uncached_failures)
        save_path = mode_info["baseline_save"]
        save_ok = True
        try:
            write_json_file(save_path, baseline_doc)
        except Exception as exc:
            save_ok = False
            print("error: cannot write baseline file %s: %s" % (
                save_path, exc), file=sys.stderr)
        baseline_valid = bool(save_ok and not semantic_failures
                              and not uncached_failures)
        report = {
            "mode": "record",
            "url": base_url,
            "model": model,
            "max_tokens": max_tokens,
            "cold_prompt_ms_max": cold_prompt_ms_max,
            "run_id": args.run_id,
            "gates": gates,
            "baseline_file": save_path,
            "baseline_valid": baseline_valid,
            "semantic_failures": semantic_failures,
            "uncached_failures": uncached_failures,
            "results": scenarios,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        report_ok = write_report(report)
        if semantic_failures:
            print("[baseline] semantic validation failed:")
            for f in semantic_failures:
                print("    - %s" % (f,))
        if uncached_failures:
            print("[baseline] uncached zero-cache validation failed:")
            for f in uncached_failures:
                print("    - %s" % (f,))
        if baseline_valid:
            print("RESULT: BASELINE RECORDED %d/%d VALID PASS" % (
                len(gates), len(gates)))
            return 0 if report_ok else 1
        print("RESULT: BASELINE INVALID FAIL")
        return 1

    # ------------------------------------------------------------------ load baseline for verify
    baseline_scenarios = None
    if mode == "verify":
        source = mode_info["baseline_source"]
        try:
            baseline_doc = load_baseline_document(source, model, max_tokens, gates)
            baseline_scenarios = baseline_doc["scenarios"]
        except Exception as exc:
            print("error: cannot load baseline %s: %s" % (source, exc),
                  file=sys.stderr)
            report = {
                "mode": "verify",
                "url": mode_info["target_url"],
                "model": model,
                "max_tokens": max_tokens,
                "cold_prompt_ms_max": cold_prompt_ms_max,
                "run_id": args.run_id,
                "gates": gates,
                "baseline_file": source,
                "passed": 0,
                "total": len(gates),
                "all_pass": False,
                "error": str(exc),
                "checks": [],
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_report(report)
            print("RESULT: 0/%d FAIL" % (len(gates),))
            return 1

    # ------------------------------------------------------------------ live baseline capture
    if mode == "live":
        baseline_url = mode_info["baseline_url"]
        print("[baseline] running %d gate(s) (%s) against uncached server: %s" % (
            len(gates), ",".join(gates), baseline_url))
        baseline_scenarios = execute_scenarios(
            baseline_url, model, max_tokens, urls, gates, run_id=args.run_id)
        semantic_failures = validate_semantics(baseline_scenarios, gates)
        uncached_failures = validate_uncached(baseline_scenarios, gates)
        baseline_failures = combined_failures(semantic_failures, uncached_failures)
        if baseline_failures:
            print("[baseline] semantic/uncached validation failed:")
            for f in baseline_failures:
                print("    - %s" % (f,))
            report = {
                "mode": "live",
                "uncached_url": baseline_url,
                "cached_url": mode_info["target_url"],
                "model": model,
                "max_tokens": max_tokens,
                "cold_prompt_ms_max": cold_prompt_ms_max,
                "run_id": args.run_id,
                "gates": gates,
                "passed": 0,
                "total": len(gates),
                "all_pass": False,
                "checks": [],
                "baseline_semantic_failures": semantic_failures,
                "baseline_uncached_failures": uncached_failures,
                "baseline_failures": baseline_failures,
                "baseline_results": baseline_scenarios,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_report(report)
            print("RESULT: 0/%d FAIL" % (len(gates),))
            return 1

    # ------------------------------------------------------------------ run cached and verify
    target_url = mode_info["target_url"]
    print("[cached] running %d gate(s) (%s) against cached server: %s" % (
        len(gates), ",".join(gates), target_url))
    actual_scenarios = execute_scenarios(
        target_url, model, max_tokens, urls, gates, run_id=args.run_id)
    checks = evaluate_checks(
        actual_scenarios, baseline_scenarios, gates, cold_prompt_ms_max)
    passed = sum(1 for c in checks if c["pass"])
    total = len(gates)
    all_pass = passed == total and len(checks) == total

    report = {
        "mode": mode,
        "url": target_url,
        "cached_url": target_url,
        "uncached_url": mode_info.get("baseline_url"),
        "model": model,
        "max_tokens": max_tokens,
        "cold_prompt_ms_max": cold_prompt_ms_max,
        "run_id": args.run_id,
        "gates": gates,
        "baseline_file": (mode_info.get("baseline_source")
                          or mode_info.get("baseline_save")),
        "passed": passed,
        "total": total,
        "all_pass": all_pass,
        "checks": checks,
        "actual_results": actual_scenarios,
        "baseline_results": baseline_scenarios,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report_ok = write_report(report)
    print("RESULT: %d/%d %s" % (passed, total,
                               "PASS" if all_pass else "FAIL"))
    return 0 if (all_pass and report_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
