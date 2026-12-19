#!/usr/bin/env python3
"""Mistral 5 Vision Prefix Cache verification (Gate C: 5 lossless / 0-collision scenarios).

Two ways to run without needing two servers on one card simultaneously:

  (a) Live dual-server mode:
      python3 tests/test_mistral5_vision_prefix_cache.py \
          --uncached-url http://127.0.0.1:8000 \
          --cached-url   http://127.0.0.1:8001

  (b) Record / verify baseline mode (one server at a time):
      # server with G2E_PREFIX_CACHE_GB=0
      python3 tests/test_mistral5_vision_prefix_cache.py \
          --record-baseline /tmp/m5_baseline.json --url http://127.0.0.1:8000
      # server with G2E_PREFIX_CACHE_GB=16 on the same card
      python3 tests/test_mistral5_vision_prefix_cache.py \
          --verify-cached /tmp/m5_baseline.json --url http://127.0.0.1:8000

  --baseline-file FILE is also accepted: if FILE exists it verifies the cached
  target against it, otherwise it records the uncached baseline to FILE.

Scenarios (all chat calls use temperature=0, top_p=1.0, reasoning_effort="low"):
  S1_same_img_same_q         identical red circle + question twice -> Req2 full cache hit,
                             timings.cache_n == prompt_tokens, /stats hits + restored_tokens,
                             Req2 prompt_ms < 0.5*Req1 prompt_ms or < 400 ms, matches baseline
  S2_same_img_diff_q         same red circle + different shape question -> cached_tokens >= 72,
                             timings.cache_n == cached_tokens, /stats hits, answers circle,
                             matches baseline
  S3_multiturn_vision        Turn1 blue square + color Q -> assistant reply -> Turn2 same user,
                             assistant {content, reasoning_content}, next user shape Q;
                             Turn2 cached_tokens >= Turn1 prompt_tokens, /stats hits,
                             answers square, both turns match baseline
  S4_multi_img_incremental   Part A: 1-image turn then 2-image turn reuses imgA (cached_tokens > 0,
                             fresh tokens only for imgB), recognizes green and yellow.
                             Part B: multi-turn adds imgB in Turn2, cached_tokens >= Turn1
                             prompt_tokens, recognizes yellow. Both match baseline.
  S5_same_res_diff_img_no_collision
                             Two 224x224 images (same 72 image tokens) with fresh unique prefix:
                             imgX orange/red circle + black cross, imgY bright blue triangle +
                             diagonal stripe. Send imgX then imgY with same Q and prefix:
                             reqY cached_tokens == 0, reqY timings.cache_n == 0, answers
                             correctly distinguish red/circle vs blue/triangle, both match baseline.

Requires only Python 3 standard library + Pillow. Exit 0 only if all 5 scenarios pass
(or baseline recording succeeds and is semantically valid).
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw


DEFAULT_URL = "http://127.0.0.1:8000"
BASELINE_SCHEMA = "g2e-m5-vision-prefix-baseline-v1"
CHAT_TIMEOUT_S = 300
HTTP_TIMEOUT_S = 60

# Exact question strings from the Gate C contract (plus explicit one-word prompts).
Q_COLOR_CIRCLE = "What color is the circle in the image? Answer with one word."
Q_SHAPE = "What geometric shape is in the image? Answer with one word."
Q_COLOR_SQUARE = "What color is the square in the image? Answer with one word."
Q_TURN2_SHAPE = "What shape is it? Answer with one word."
Q_S4A1 = "Describe."
Q_S4A2 = "What colors are the first and second images?"
Q_S4B1 = "What color is this?"
Q_S4B2 = "What color is this second image?"
Q_S5 = "What color and shape is shown in the image? Answer with the color and shape."


# --------------------------------------------------------------------------- #
# Synthetic images
# --------------------------------------------------------------------------- #

def png_bytes(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _outline(size, div=56):
    return max(2, size // div)


def make_red_circle(size=224):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = max(6, size // 7)
    d.ellipse((pad, pad, size - pad - 1, size - pad - 1),
              fill=(220, 20, 20), outline=(0, 0, 0), width=_outline(size))
    return im


def make_blue_square(size=224):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = max(6, size // 7)
    d.rectangle((pad, pad, size - pad - 1, size - pad - 1),
                fill=(20, 55, 225), outline=(0, 0, 0), width=_outline(size))
    return im


def make_green_triangle(size=224):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    margin = max(4, size // 12)
    pts = [(size // 2, margin),
           (size - margin, size - margin),
           (margin, size - margin)]
    d.polygon(pts, fill=(20, 175, 45), outline=(0, 0, 0), width=4)
    return im


def make_yellow_circle(size=224):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = max(6, size // 7)
    d.ellipse((pad, pad, size - pad - 1, size - pad - 1),
              fill=(245, 215, 20), outline=(0, 0, 0), width=_outline(size))
    return im


def make_img_x(size=224):
    """imgX: orange/red circle with a black cross, 224x224."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = max(6, size // 9)
    d.ellipse((pad, pad, size - pad - 1, size - pad - 1),
              fill=(238, 90, 20), outline=(0, 0, 0), width=4)
    cross_pad = size // 4
    width = max(8, size // 18)
    d.line((cross_pad, cross_pad, size - cross_pad - 1, size - cross_pad - 1),
           fill=(0, 0, 0), width=width)
    d.line((cross_pad, size - cross_pad - 1, size - cross_pad - 1, cross_pad),
           fill=(0, 0, 0), width=width)
    return im


def make_img_y(size=224):
    """imgY: bright blue triangle with a diagonal stripe, 224x224."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    margin = max(4, size // 12)
    pts = [(size // 2, margin),
           (size - margin, size - margin),
           (margin, size - margin)]
    d.polygon(pts, fill=(20, 110, 240), outline=(0, 0, 0), width=3)
    # Diagonal yellow stripe well inside the triangle.
    d.line((size * 22 // 100, size * 78 // 100,
            size * 59 // 100, size * 37 // 100),
           fill=(255, 230, 0), width=max(10, size // 16))
    return im


def build_image_urls():
    return {
        "red_circle": data_url(png_bytes(make_red_circle(224))),
        "blue_square": data_url(png_bytes(make_blue_square(224))),
        "imgA": data_url(png_bytes(make_green_triangle(224))),
        "imgB": data_url(png_bytes(make_yellow_circle(224))),
        "imgX": data_url(png_bytes(make_img_x(224))),
        "imgY": data_url(png_bytes(make_img_y(224))),
    }


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #

def normalize_base(url):
    return str(url).rstrip("/")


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
# Chat message / summarization helpers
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
        rec["error"] = "response missing choices[0]"
        return rec
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        rec["error"] = "response missing choices[0].message"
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


def build_chat_payload(model, messages, max_tokens):
    return {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }


def chat_request(base_url, model, messages, max_tokens):
    payload = build_chat_payload(model, messages, max_tokens)
    status, body, raw = request_json(
        "POST", base_url + "/v1/chat/completions", payload, CHAT_TIMEOUT_S)
    return summarize_chat(status, body, raw)


def fetch_prefix_stats(base_url):
    status, body, raw = get_json(base_url, "/stats", HTTP_TIMEOUT_S)
    pc = None
    if status == 200 and isinstance(body, dict):
        if isinstance(body.get("prefix_cache"), dict):
            pc = body["prefix_cache"]
    return {
        "status": status,
        "prefix_cache": pc,
        "error": None if status == 200 else clip_text(raw),
    }


def pc_num(stats, key):
    if not isinstance(stats, dict):
        return None
    pc = stats.get("prefix_cache")
    if not isinstance(pc, dict):
        return None
    v = pc.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    return None


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def prompt_tokens(rec):
    if not isinstance(rec, dict):
        return None
    usage = rec.get("usage")
    if not isinstance(usage, dict):
        return None
    v = usage.get("prompt_tokens")
    return v if is_number(v) else None


def cached_tokens(rec):
    if not isinstance(rec, dict):
        return None
    usage = rec.get("usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    v = details.get("cached_tokens")
    return v if is_number(v) else None


def timing(rec, key):
    if not isinstance(rec, dict):
        return None
    timings = rec.get("timings")
    if not isinstance(timings, dict):
        return None
    v = timings.get(key)
    return v if is_number(v) else None


def canonical_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return re.sub(r"\s+", " ", text.strip())


def contains_word(text, word):
    if not isinstance(text, str):
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(word.lower()) + r"(?![a-z0-9])",
                     text.lower()) is not None


def contains_any_word(text, words):
    return any(contains_word(text, w) for w in words)


def rec_text(rec):
    return rec.get("text", "") if isinstance(rec, dict) else ""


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
# Execute all 5 scenarios against one server
# --------------------------------------------------------------------------- #

def execute_scenarios(base_url, model, max_tokens, urls, run_id=""):
    results = {}

    # ---- S1: same image, same question twice ----
    s1 = {}
    s1["stats_before"] = fetch_prefix_stats(base_url)
    s1_msgs = [user_with_parts([
        image_part(urls["red_circle"]),
        text_part(Q_COLOR_CIRCLE),
    ])]
    s1["req1"] = chat_request(base_url, model, s1_msgs, max_tokens)
    s1["req2"] = chat_request(base_url, model, s1_msgs, max_tokens)
    s1["stats_after"] = fetch_prefix_stats(base_url)
    results["S1"] = s1

    # ---- S2: same image, different question ----
    s2 = {}
    s2["stats_before"] = fetch_prefix_stats(base_url)
    s2_msgs = [user_with_parts([
        image_part(urls["red_circle"]),
        text_part(Q_SHAPE),
    ])]
    s2["req"] = chat_request(base_url, model, s2_msgs, max_tokens)
    s2["stats_after"] = fetch_prefix_stats(base_url)
    results["S2"] = s2

    # ---- S3: multi-turn with the same blue square ----
    s3 = {}
    turn1_msgs = [user_with_parts([
        image_part(urls["blue_square"]),
        text_part(Q_COLOR_SQUARE),
    ])]
    s3["turn1"] = chat_request(base_url, model, turn1_msgs, max_tokens)
    assistant_turn1 = {
        "role": "assistant",
        "content": s3["turn1"].get("content", ""),
        "reasoning_content": s3["turn1"].get("reasoning_content", ""),
    }
    turn2_msgs = [
        {
            "role": "user",
            "content": [
                image_part(urls["blue_square"]),
                text_part(Q_COLOR_SQUARE),
            ],
        },
        assistant_turn1,
        {"role": "user", "content": Q_TURN2_SHAPE},
    ]
    s3["stats_before_turn2"] = fetch_prefix_stats(base_url)
    s3["turn2"] = chat_request(base_url, model, turn2_msgs, max_tokens)
    s3["stats_after_turn2"] = fetch_prefix_stats(base_url)
    results["S3"] = s3

    # ---- S4 Part A: single-turn 1 image extending to 2 images ----
    s4 = {}
    a1_msgs = [user_with_parts([
        image_part(urls["imgA"]),
        text_part(Q_S4A1),
    ])]
    s4["a1"] = chat_request(base_url, model, a1_msgs, max_tokens)
    a2_msgs = [user_with_parts([
        image_part(urls["imgA"]),
        image_part(urls["imgB"]),
        text_part(Q_S4A2),
    ])]
    s4["a_stats_before2"] = fetch_prefix_stats(base_url)
    s4["a2"] = chat_request(base_url, model, a2_msgs, max_tokens)
    s4["a_stats_after2"] = fetch_prefix_stats(base_url)

    # ---- S4 Part B: multi-turn adding imgB in Turn 2 ----
    b1_user_content = [
        image_part(urls["imgA"]),
        text_part(Q_S4B1),
    ]
    b1_msgs = [{"role": "user", "content": b1_user_content}]
    s4["b1"] = chat_request(base_url, model, b1_msgs, max_tokens)
    assistant_b1 = {
        "role": "assistant",
        "content": s4["b1"].get("content", ""),
        "reasoning_content": s4["b1"].get("reasoning_content", ""),
    }
    b2_msgs = [
        {
            "role": "user",
            "content": [
                image_part(urls["imgA"]),
                text_part(Q_S4B1),
            ],
        },
        assistant_b1,
        {
            "role": "user",
            "content": [
                image_part(urls["imgB"]),
                text_part(Q_S4B2),
            ],
        },
    ]
    s4["b_stats_before2"] = fetch_prefix_stats(base_url)
    s4["b2"] = chat_request(base_url, model, b2_msgs, max_tokens)
    s4["b_stats_after2"] = fetch_prefix_stats(base_url)
    results["S4"] = s4

    # ---- S5: same resolution (224x224) different image content, fresh prefix ----
    s5 = {}
    fresh_prefix = "S5 vision collision isolation probe [fresh-prefix-7f3a9c]: "
    if run_id:
        fresh_prefix += "[run-id-%s]: " % (run_id,)
    s5["stats_before"] = fetch_prefix_stats(base_url)
    msg_x = [user_with_parts([
        text_part(fresh_prefix),
        image_part(urls["imgX"]),
        text_part(Q_S5),
    ])]
    msg_y = [user_with_parts([
        text_part(fresh_prefix),
        image_part(urls["imgY"]),
        text_part(Q_S5),
    ])]
    s5["reqX"] = chat_request(base_url, model, msg_x, max_tokens)
    s5["reqY"] = chat_request(base_url, model, msg_y, max_tokens)
    s5["stats_after"] = fetch_prefix_stats(base_url)
    results["S5"] = s5

    return results


# --------------------------------------------------------------------------- #
# Baseline semantic validation (uncached server sanity)
# --------------------------------------------------------------------------- #

def validate_semantics(results):
    failures = []

    def rec(scenario, key):
        block = results.get(scenario) if isinstance(results, dict) else None
        if not isinstance(block, dict):
            failures.append("%s: missing scenario result" % scenario)
            return None
        r = block.get(key)
        label = "%s.%s" % (scenario, key)
        if not isinstance(r, dict) or r.get("status") != 200 or "error" in r:
            status = r.get("status") if isinstance(r, dict) else None
            failures.append("%s: HTTP/response failure (status=%r)" % (label, status))
            return None
        if not canonical_text(rec_text(r)):
            failures.append("%s: empty assistant response" % label)
            return None
        return r

    def need_word(label, r, word):
        if r is not None and not contains_word(rec_text(r), word):
            failures.append("%s: expected mention of %r, got %r" % (
                label, word, clip_text(rec_text(r))))

    r = rec("S1", "req1"); need_word("S1.req1", r, "red")
    r = rec("S1", "req2"); need_word("S1.req2", r, "red")

    r = rec("S2", "req"); need_word("S2.req", r, "circle")

    r = rec("S3", "turn1"); need_word("S3.turn1", r, "blue")
    r = rec("S3", "turn2"); need_word("S3.turn2", r, "square")

    r = rec("S4", "a1")
    r = rec("S4", "a2")
    need_word("S4.a2", r, "green")
    need_word("S4.a2", r, "yellow")
    r = rec("S4", "b1"); need_word("S4.b1", r, "green")
    r = rec("S4", "b2"); need_word("S4.b2", r, "yellow")

    rx = rec("S5", "reqX")
    ry = rec("S5", "reqY")
    if rx is not None:
        if not contains_any_word(rec_text(rx), ["red", "orange"]):
            failures.append("S5.reqX: expected red/orange color, got %r" % clip_text(rec_text(rx)))
        if not contains_any_word(rec_text(rx), ["circle", "circular", "round"]):
            failures.append("S5.reqX: expected circle shape, got %r" % clip_text(rec_text(rx)))
    if ry is not None:
        if not contains_word(rec_text(ry), "blue"):
            failures.append("S5.reqY: expected blue color, got %r" % clip_text(rec_text(ry)))
        if not contains_any_word(rec_text(ry), ["triangle", "triangular"]):
            failures.append("S5.reqY: expected triangle shape, got %r" % clip_text(rec_text(ry)))
    if rx is not None and ry is not None:
        if canonical_text(rec_text(rx)).lower() == canonical_text(rec_text(ry)).lower():
            failures.append("S5.reqX and S5.reqY returned identical answers: %r" % (
                clip_text(rec_text(rx)),))

    if not failures:
        # Every scenario must at least provide all 11 HTTP-200 responses.
        statuses = [
            ("S1.req1", results.get("S1", {}).get("req1")),
            ("S1.req2", results.get("S1", {}).get("req2")),
            ("S2.req", results.get("S2", {}).get("req")),
            ("S3.turn1", results.get("S3", {}).get("turn1")),
            ("S3.turn2", results.get("S3", {}).get("turn2")),
            ("S4.a1", results.get("S4", {}).get("a1")),
            ("S4.a2", results.get("S4", {}).get("a2")),
            ("S4.b1", results.get("S4", {}).get("b1")),
            ("S4.b2", results.get("S4", {}).get("b2")),
            ("S5.reqX", results.get("S5", {}).get("reqX")),
            ("S5.reqY", results.get("S5", {}).get("reqY")),
        ]
        for label, r in statuses:
            if not isinstance(r, dict) or r.get("status") != 200 or "error" in r:
                failures.append("%s: baseline request failed (status=%r)" % (
                    label, r.get("status") if isinstance(r, dict) else None))
    return failures


# --------------------------------------------------------------------------- #
# Gate C verification against uncached baseline
# --------------------------------------------------------------------------- #

def uncached_response_records(scenarios):
    if not isinstance(scenarios, dict):
        return []
    refs = [
        ("S1", "req1"), ("S1", "req2"),
        ("S2", "req"),
        ("S3", "turn1"), ("S3", "turn2"),
        ("S4", "a1"), ("S4", "a2"), ("S4", "b1"), ("S4", "b2"),
        ("S5", "reqX"), ("S5", "reqY"),
    ]
    records = []
    for scenario, key in refs:
        block = scenarios.get(scenario)
        if isinstance(block, dict) and isinstance(block.get(key), dict):
            records.append(("%s.%s" % (scenario, key), block[key]))
    return records


def validate_uncached_zero_cache(scenarios):
    """Uncached (G2E_PREFIX_CACHE_GB=0) responses must report cached_tokens == 0."""
    failures = []
    records = uncached_response_records(scenarios)
    if not records:
        failures.append("uncached server: no response records found for cached_tokens check")
        return failures
    for label, rec in records:
        if rec.get("status") != 200 or "error" in rec:
            continue  # already reported by validate_semantics
        c = cached_tokens(rec)
        if c is None or c != 0:
            failures.append("%s: uncached server reported cached_tokens=%r (expected 0)" % (
                label, c))
    return failures


def stats_delta(before_stats, after_stats, key):
    a = pc_num(before_stats, key)
    b = pc_num(after_stats, key)
    if a is None or b is None:
        return None, a, b
    return b - a, a, b


def check_s1(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("S1", {}) if isinstance(actual, dict) else {}
    base = baseline.get("S1", {}) if isinstance(baseline, dict) else {}
    r1 = act.get("req1")
    r2 = act.get("req2")

    if not isinstance(r1, dict) or r1.get("status") != 200:
        failures.append("Req1 HTTP failure: status=%r" % (
            r1.get("status") if isinstance(r1, dict) else None))
    if not isinstance(r2, dict) or r2.get("status") != 200:
        failures.append("Req2 HTTP failure: status=%r" % (
            r2.get("status") if isinstance(r2, dict) else None))

    m1 = outputs_match(r1, base.get("req1"))
    m2 = outputs_match(r2, base.get("req2"))
    metrics["req1_matches_baseline"] = bool(m1)
    metrics["req2_matches_baseline"] = bool(m2)
    if isinstance(r1, dict) and r1.get("status") == 200 and not m1:
        failures.append("Req1 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(r1), 160),
            clip_text(rec_text(base.get("req1")), 160)))
    if isinstance(r2, dict) and r2.get("status") == 200 and not m2:
        failures.append("Req2 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(r2), 160),
            clip_text(rec_text(base.get("req2")), 160)))

    p1 = prompt_tokens(r1)
    p2 = prompt_tokens(r2)
    c2 = cached_tokens(r2)
    cache_n2 = timing(r2, "cache_n")
    t1 = timing(r1, "prompt_ms")
    t2 = timing(r2, "prompt_ms")
    metrics.update({
        "req1_prompt_tokens": p1,
        "req2_prompt_tokens": p2,
        "req2_cached_tokens": c2,
        "req2_timings_cache_n": cache_n2,
        "req1_prompt_ms": t1,
        "req2_prompt_ms": t2,
    })

    if p2 is None or p2 <= 0:
        failures.append("Req2 usage.prompt_tokens invalid: %r" % (p2,))
    if c2 is None or c2 <= 0:
        failures.append("Req2 cached_tokens must be > 0: %r" % (c2,))
    elif p2 is not None and c2 != p2:
        failures.append("Req2 cached_tokens=%r != prompt_tokens=%r" % (c2, p2))
    if p2 is None or cache_n2 is None or cache_n2 != p2:
        failures.append("Req2 timings.cache_n=%r != prompt_tokens=%r" % (cache_n2, p2))
    if t1 is None or t2 is None:
        failures.append("missing timings.prompt_ms (req1=%r req2=%r)" % (t1, t2))
    else:
        fast = (t2 < 0.5 * t1) or (t2 < 400.0)
        metrics["req2_faster_condition"] = bool(fast)
        if not fast:
            failures.append("Req2 prompt_ms=%r not dramatically faster than Req1 prompt_ms=%r "
                            "(need < 0.5*Req1 or < 400 ms)" % (t2, t1))

    hits_d, hits_b, hits_a = stats_delta(act.get("stats_before"), act.get("stats_after"), "hits")
    rest_d, rest_b, rest_a = stats_delta(
        act.get("stats_before"), act.get("stats_after"), "restored_tokens")
    metrics.update({
        "hits_before": hits_b, "hits_after": hits_a, "hits_delta": hits_d,
        "restored_before": rest_b, "restored_after": rest_a, "restored_delta": rest_d,
    })
    if hits_d is None or hits_d < 1:
        failures.append("/stats prefix_cache.hits did not increase by >= 1 "
                        "(before=%r after=%r)" % (hits_b, hits_a))
    if p2 is not None:
        if rest_d is None or rest_d < p2:
            failures.append("/stats prefix_cache.restored_tokens did not increase by prompt_tokens=%r "
                            "(before=%r after=%r delta=%r)" % (p2, rest_b, rest_a, rest_d))
    elif rest_d is None:
        failures.append("/stats prefix_cache.restored_tokens missing")

    return len(failures) == 0, failures, metrics


def check_s2(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("S2", {}) if isinstance(actual, dict) else {}
    base = baseline.get("S2", {}) if isinstance(baseline, dict) else {}
    r = act.get("req")
    b = base.get("req")

    if not isinstance(r, dict) or r.get("status") != 200:
        failures.append("S2 HTTP failure: status=%r" % (
            r.get("status") if isinstance(r, dict) else None))
        return False, failures, metrics

    text = rec_text(r)
    metrics["answer"] = clip_text(text)
    metrics["mentions_circle"] = bool(contains_word(text, "circle"))
    if not contains_word(text, "circle"):
        failures.append("S2 answer does not mention 'circle': %r" % (clip_text(text),))

    match = outputs_match(r, b)
    metrics["matches_baseline"] = bool(match)
    if not match:
        failures.append("S2 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(text, 160), clip_text(rec_text(b), 160)))

    c = cached_tokens(r)
    cache_n = timing(r, "cache_n")
    p = prompt_tokens(r)
    metrics.update({
        "prompt_tokens": p,
        "cached_tokens": c,
        "timings_cache_n": cache_n,
    })
    if c is None or c <= 0:
        failures.append("S2 cached_tokens must be > 0: %r" % (c,))
    elif c < 72:
        failures.append("S2 cached_tokens=%r < 72 (224x224 image span is 72 tokens)" % (c,))
    if c is None or cache_n is None or cache_n != c:
        failures.append("S2 timings.cache_n=%r != cached_tokens=%r" % (cache_n, c))

    hits_d, hits_b, hits_a = stats_delta(act.get("stats_before"), act.get("stats_after"), "hits")
    metrics.update({"hits_before": hits_b, "hits_after": hits_a, "hits_delta": hits_d})
    if hits_d is None or hits_d < 1:
        failures.append("/stats prefix_cache.hits did not increase by >= 1 "
                        "(before=%r after=%r)" % (hits_b, hits_a))

    return len(failures) == 0, failures, metrics


def check_s3(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("S3", {}) if isinstance(actual, dict) else {}
    base = baseline.get("S3", {}) if isinstance(baseline, dict) else {}
    t1 = act.get("turn1")
    t2 = act.get("turn2")

    if not isinstance(t1, dict) or t1.get("status") != 200:
        failures.append("Turn1 HTTP failure: status=%r" % (
            t1.get("status") if isinstance(t1, dict) else None))
    if not isinstance(t2, dict) or t2.get("status") != 200:
        failures.append("Turn2 HTTP failure: status=%r" % (
            t2.get("status") if isinstance(t2, dict) else None))

    m1 = outputs_match(t1, base.get("turn1"))
    m2 = outputs_match(t2, base.get("turn2"))
    metrics["turn1_matches_baseline"] = bool(m1)
    metrics["turn2_matches_baseline"] = bool(m2)
    if isinstance(t1, dict) and t1.get("status") == 200 and not m1:
        failures.append("Turn1 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(t1), 160), clip_text(rec_text(base.get("turn1")), 160)))
    if isinstance(t2, dict) and t2.get("status") == 200 and not m2:
        failures.append("Turn2 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(t2), 160), clip_text(rec_text(base.get("turn2")), 160)))

    if isinstance(t2, dict):
        text2 = rec_text(t2)
        metrics["turn2_answer"] = clip_text(text2)
        metrics["turn2_mentions_square"] = bool(contains_word(text2, "square"))
        if t2.get("status") == 200 and not contains_word(text2, "square"):
            failures.append("Turn2 answer does not mention 'square': %r" % (clip_text(text2),))

    p_t1 = prompt_tokens(t1)
    p_t2 = prompt_tokens(t2)
    c_t2 = cached_tokens(t2)
    cache_n_t2 = timing(t2, "cache_n")
    metrics.update({
        "turn1_prompt_tokens": p_t1,
        "turn2_prompt_tokens": p_t2,
        "turn2_cached_tokens": c_t2,
        "turn2_timings_cache_n": cache_n_t2,
    })
    if p_t1 is None or p_t1 <= 0:
        failures.append("Turn1 usage.prompt_tokens invalid: %r" % (p_t1,))
    if c_t2 is None:
        failures.append("Turn2 cached_tokens missing")
    elif p_t1 is not None and c_t2 < p_t1:
        failures.append("Turn2 cached_tokens=%r < Turn1 prompt_tokens=%r" % (c_t2, p_t1))
    if c_t2 is None or cache_n_t2 is None or cache_n_t2 != c_t2:
        failures.append("Turn2 timings.cache_n=%r != cached_tokens=%r" % (cache_n_t2, c_t2))
    if p_t2 is None or p_t2 <= 0:
        failures.append("Turn2 usage.prompt_tokens invalid: %r" % (p_t2,))
    elif c_t2 is not None and c_t2 > p_t2:
        failures.append("Turn2 cached_tokens=%r > prompt_tokens=%r" % (c_t2, p_t2))

    hits_d, hits_b, hits_a = stats_delta(
        act.get("stats_before_turn2"), act.get("stats_after_turn2"), "hits")
    metrics.update({"hits_before_turn2": hits_b, "hits_after_turn2": hits_a,
                    "hits_delta": hits_d})
    if hits_d is None or hits_d < 1:
        failures.append("/stats prefix_cache.hits did not increase by >= 1 across Turn2 "
                        "(before=%r after=%r)" % (hits_b, hits_a))

    rest_d, _, _ = stats_delta(
        act.get("stats_before_turn2"), act.get("stats_after_turn2"), "restored_tokens")
    metrics["restored_delta"] = rest_d
    return len(failures) == 0, failures, metrics


def check_s4(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("S4", {}) if isinstance(actual, dict) else {}
    base = baseline.get("S4", {}) if isinstance(baseline, dict) else {}

    # ---- Part A ----
    a1 = act.get("a1")
    a2 = act.get("a2")
    if not isinstance(a1, dict) or a1.get("status") != 200:
        failures.append("PartA Step1 HTTP failure: status=%r" % (
            a1.get("status") if isinstance(a1, dict) else None))
    if not isinstance(a2, dict) or a2.get("status") != 200:
        failures.append("PartA Step2 HTTP failure: status=%r" % (
            a2.get("status") if isinstance(a2, dict) else None))

    a_m1 = outputs_match(a1, base.get("a1"))
    a_m2 = outputs_match(a2, base.get("a2"))
    metrics["partA_step1_matches_baseline"] = bool(a_m1)
    metrics["partA_step2_matches_baseline"] = bool(a_m2)
    if isinstance(a1, dict) and a1.get("status") == 200 and not a_m1:
        failures.append("PartA Step1 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(a1), 160), clip_text(rec_text(base.get("a1")), 160)))
    if isinstance(a2, dict) and a2.get("status") == 200 and not a_m2:
        failures.append("PartA Step2 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(a2), 160), clip_text(rec_text(base.get("a2")), 160)))

    if isinstance(a2, dict):
        a2_text = rec_text(a2)
        a2_green = contains_word(a2_text, "green")
        a2_yellow = contains_word(a2_text, "yellow")
        metrics["partA_step2_answer"] = clip_text(a2_text)
        metrics["partA_step2_mentions_green"] = bool(a2_green)
        metrics["partA_step2_mentions_yellow"] = bool(a2_yellow)
        if a2.get("status") == 200:
            if not a2_green:
                failures.append("PartA Step2 answer does not mention 'green': %r" % (
                    clip_text(a2_text),))
            if not a2_yellow:
                failures.append("PartA Step2 answer does not mention 'yellow': %r" % (
                    clip_text(a2_text),))

    p_a2 = prompt_tokens(a2)
    c_a2 = cached_tokens(a2)
    metrics.update({
        "partA_step2_prompt_tokens": p_a2,
        "partA_step2_cached_tokens": c_a2,
        "partA_step2_timings_cache_n": timing(a2, "cache_n"),
    })
    if c_a2 is None or c_a2 <= 0:
        failures.append("PartA Step2 cached_tokens must be > 0 (reuse imgA): %r" % (c_a2,))
    elif p_a2 is not None and c_a2 >= p_a2:
        failures.append("PartA Step2 cached_tokens=%r >= prompt_tokens=%r (no fresh tokens for imgB)" % (
            c_a2, p_a2))
    if p_a2 is None or p_a2 <= 0:
        failures.append("PartA Step2 usage.prompt_tokens invalid: %r" % (p_a2,))

    hits_a_d, hits_a_b, hits_a_a = stats_delta(
        act.get("a_stats_before2"), act.get("a_stats_after2"), "hits")
    metrics["partA_stats_hits_delta"] = hits_a_d
    if hits_a_d is None or hits_a_d < 1:
        failures.append("PartA /stats prefix_cache.hits did not increase by >= 1 "
                        "(before=%r after=%r)" % (hits_a_b, hits_a_a))

    # ---- Part B ----
    b1 = act.get("b1")
    b2 = act.get("b2")
    if not isinstance(b1, dict) or b1.get("status") != 200:
        failures.append("PartB Turn1 HTTP failure: status=%r" % (
            b1.get("status") if isinstance(b1, dict) else None))
    if not isinstance(b2, dict) or b2.get("status") != 200:
        failures.append("PartB Turn2 HTTP failure: status=%r" % (
            b2.get("status") if isinstance(b2, dict) else None))

    b_m1 = outputs_match(b1, base.get("b1"))
    b_m2 = outputs_match(b2, base.get("b2"))
    metrics["partB_turn1_matches_baseline"] = bool(b_m1)
    metrics["partB_turn2_matches_baseline"] = bool(b_m2)
    if isinstance(b1, dict) and b1.get("status") == 200 and not b_m1:
        failures.append("PartB Turn1 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(b1), 160), clip_text(rec_text(base.get("b1")), 160)))
    if isinstance(b2, dict) and b2.get("status") == 200 and not b_m2:
        failures.append("PartB Turn2 output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(b2), 160), clip_text(rec_text(base.get("b2")), 160)))

    if isinstance(b2, dict):
        b2_text = rec_text(b2)
        metrics["partB_turn2_answer"] = clip_text(b2_text)
        metrics["partB_turn2_mentions_yellow"] = bool(contains_word(b2_text, "yellow"))
        if b2.get("status") == 200 and not contains_word(b2_text, "yellow"):
            failures.append("PartB Turn2 answer does not mention 'yellow': %r" % (
                clip_text(b2_text),))

    p_b1 = prompt_tokens(b1)
    p_b2 = prompt_tokens(b2)
    c_b2 = cached_tokens(b2)
    cache_n_b2 = timing(b2, "cache_n")
    metrics.update({
        "partB_turn1_prompt_tokens": p_b1,
        "partB_turn2_prompt_tokens": p_b2,
        "partB_turn2_cached_tokens": c_b2,
        "partB_turn2_timings_cache_n": cache_n_b2,
    })
    if p_b1 is None or p_b1 <= 0:
        failures.append("PartB Turn1 usage.prompt_tokens invalid: %r" % (p_b1,))
    if c_b2 is None:
        failures.append("PartB Turn2 cached_tokens missing")
    elif p_b1 is not None and c_b2 < p_b1:
        failures.append("PartB Turn2 cached_tokens=%r < Turn1 prompt_tokens=%r" % (c_b2, p_b1))
    if c_b2 is None or cache_n_b2 is None or cache_n_b2 != c_b2:
        failures.append("PartB Turn2 timings.cache_n=%r != cached_tokens=%r" % (
            cache_n_b2, c_b2))
    if p_b2 is None or p_b2 <= 0:
        failures.append("PartB Turn2 usage.prompt_tokens invalid: %r" % (p_b2,))
    elif c_b2 is not None and c_b2 > p_b2:
        failures.append("PartB Turn2 cached_tokens=%r > prompt_tokens=%r" % (c_b2, p_b2))

    hits_b_d, hits_b_b, hits_b_a = stats_delta(
        act.get("b_stats_before2"), act.get("b_stats_after2"), "hits")
    metrics["partB_stats_hits_delta"] = hits_b_d
    if hits_b_d is None or hits_b_d < 1:
        failures.append("PartB /stats prefix_cache.hits did not increase by >= 1 "
                        "(before=%r after=%r)" % (hits_b_b, hits_b_a))

    return len(failures) == 0, failures, metrics


def check_s5(actual, baseline):
    failures = []
    metrics = {}
    act = actual.get("S5", {}) if isinstance(actual, dict) else {}
    base = baseline.get("S5", {}) if isinstance(baseline, dict) else {}
    rx = act.get("reqX")
    ry = act.get("reqY")

    if not isinstance(rx, dict) or rx.get("status") != 200:
        failures.append("reqX HTTP failure: status=%r" % (
            rx.get("status") if isinstance(rx, dict) else None))
    if not isinstance(ry, dict) or ry.get("status") != 200:
        failures.append("reqY HTTP failure: status=%r" % (
            ry.get("status") if isinstance(ry, dict) else None))

    mx = outputs_match(rx, base.get("reqX"))
    my = outputs_match(ry, base.get("reqY"))
    metrics["reqX_matches_baseline"] = bool(mx)
    metrics["reqY_matches_baseline"] = bool(my)
    if isinstance(rx, dict) and rx.get("status") == 200 and not mx:
        failures.append("reqX output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(rx), 160), clip_text(rec_text(base.get("reqX")), 160)))
    if isinstance(ry, dict) and ry.get("status") == 200 and not my:
        failures.append("reqY output does not match uncached baseline (actual=%r baseline=%r)" % (
            clip_text(rec_text(ry), 160), clip_text(rec_text(base.get("reqY")), 160)))

    cx = cached_tokens(rx)
    cy = cached_tokens(ry)
    cache_n_x = timing(rx, "cache_n")
    cache_n_y = timing(ry, "cache_n")
    p_x = prompt_tokens(rx)
    p_y = prompt_tokens(ry)
    metrics.update({
        "reqX_prompt_tokens": p_x,
        "reqY_prompt_tokens": p_y,
        "reqX_cached_tokens": cx,
        "reqY_cached_tokens": cy,
        "reqX_timings_cache_n": cache_n_x,
        "reqY_timings_cache_n": cache_n_y,
    })

    if cy is None or cy != 0:
        failures.append("reqY cached_tokens=%r (expected exactly 0: same-resolution image must not collide)"
                        % (cy,))
    if cache_n_y is None or cache_n_y != 0:
        failures.append("reqY timings.cache_n=%r (expected exactly 0)" % (cache_n_y,))

    if isinstance(rx, dict) and rx.get("status") == 200:
        tx = rec_text(rx)
        metrics["reqX_answer"] = clip_text(tx)
        if not contains_any_word(tx, ["red", "orange"]):
            failures.append("reqX answer does not identify red/orange color: %r" % (clip_text(tx),))
        if not contains_any_word(tx, ["circle", "circular", "round"]):
            failures.append("reqX answer does not identify circle shape: %r" % (clip_text(tx),))
    if isinstance(ry, dict) and ry.get("status") == 200:
        ty = rec_text(ry)
        metrics["reqY_answer"] = clip_text(ty)
        if not contains_word(ty, "blue"):
            failures.append("reqY answer does not identify blue color: %r" % (clip_text(ty),))
        if not contains_any_word(ty, ["triangle", "triangular"]):
            failures.append("reqY answer does not identify triangle shape: %r" % (clip_text(ty),))
        if isinstance(rx, dict) and rx.get("status") == 200:
            if canonical_text(rec_text(rx)).lower() == canonical_text(ty).lower():
                failures.append("reqX and reqY answers are identical: %r" % (clip_text(ty),))
                metrics["answers_distinct"] = False
            else:
                metrics["answers_distinct"] = True

    return len(failures) == 0, failures, metrics


SCENARIO_CHECKS = [
    ("S1_same_img_same_q", check_s1),
    ("S2_same_img_diff_q", check_s2),
    ("S3_multiturn_vision", check_s3),
    ("S4_multi_img_incremental", check_s4),
    ("S5_same_res_diff_img_no_collision", check_s5),
]


def evaluate_checks(actual_scenarios, baseline_scenarios):
    checks = []
    for idx, (name, fn) in enumerate(SCENARIO_CHECKS, start=1):
        try:
            passed, failures, metrics = fn(actual_scenarios, baseline_scenarios)
        except Exception as exc:
            passed, failures, metrics = False, ["exception: %r" % (exc,)], {}
        checks.append({
            "id": idx,
            "name": name,
            "pass": bool(passed),
            "metrics": metrics,
            "failures": failures,
        })
        print("[%d/5] %s: %s" % (idx, name, "PASS" if passed else "FAIL"))
        if passed:
            compact = ", ".join("%s=%s" % (k, v) for k, v in sorted(metrics.items())
                                if k not in ("answer", "reqX_answer", "reqY_answer",
                                             "partA_step2_answer", "partB_turn2_answer",
                                             "turn2_answer"))
            if compact:
                print("    %s" % compact[:500])
        else:
            for f in failures:
                print("    - %s" % f)
    return checks


# --------------------------------------------------------------------------- #
# Baseline file I/O
# --------------------------------------------------------------------------- #

def make_baseline_document(results, model, max_tokens, semantic_failures):
    return {
        "schema": BASELINE_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "max_tokens": max_tokens,
        "semantic_valid": len(semantic_failures) == 0,
        "semantic_failures": semantic_failures,
        "scenarios": results,
    }


def write_json_file(path, obj):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_baseline_document(path, model, max_tokens):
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
        raise ValueError("baseline was recorded with semantic failures: %r" % (
            doc.get("semantic_failures"),))
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, dict):
        raise ValueError("baseline missing scenarios object")
    for key in ("S1", "S2", "S3", "S4", "S5"):
        if not isinstance(scenarios.get(key), dict):
            raise ValueError("baseline missing scenario %s" % (key,))
    return doc


# --------------------------------------------------------------------------- #
# CLI / mode orchestration
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Mistral 5 Vision Prefix Cache Gate C verifier (5 scenarios vs uncached baseline)",
    )
    ap.add_argument("--cached-url", default=None,
                    help="Server base URL with G2E_PREFIX_CACHE_GB=16 (for live mode)")
    ap.add_argument("--uncached-url", default=None,
                    help="Server base URL with G2E_PREFIX_CACHE_GB=0 (for live mode)")
    ap.add_argument("--url", default=None,
                    help="Target server URL for --record-baseline / --verify-cached "
                         "(default when omitted: http://127.0.0.1:8000)")
    ap.add_argument("--model", default="mistral5",
                    help="Served model name (default: %(default)s)")
    ap.add_argument("--max-tokens", type=int, default=32,
                    help="max_tokens for every chat completion (default: %(default)s)")
    ap.add_argument("--json-out", default=None,
                    help="Optional path to save a structured JSON report")
    ap.add_argument("--baseline-file", default=None, metavar="FILE",
                    help="Auto mode: if FILE exists verify cached target against it; "
                         "otherwise record an uncached baseline to FILE")
    ap.add_argument("--record-baseline", default=None, metavar="FILE",
                    help="Run all 5 scenarios on --url (uncached server) and write baseline JSON to FILE")
    ap.add_argument("--verify-cached", default=None, metavar="FILE",
                    help="Run all 5 scenarios on --url (cached server) and verify against baseline FILE")
    ap.add_argument("--run-id", default="",
                    help="Optional run identifier appended to the S5 fresh prefix so repeated "
                         "runs against a long-lived server do not collide (default: empty)")
    return ap.parse_args(argv)


def resolve_mode(args):
    url = normalize_base(args.url) if args.url else None
    cached_url = normalize_base(args.cached_url) if args.cached_url else None
    uncached_url = normalize_base(args.uncached_url) if args.uncached_url else None
    record_path = args.record_baseline
    verify_path = args.verify_cached
    alias = args.baseline_file

    if record_path and verify_path:
        raise ValueError("--record-baseline and --verify-cached are mutually exclusive")
    if uncached_url and verify_path and not cached_url and not url:
        raise ValueError("--verify-cached cannot be combined with --uncached-url only")

    # Live dual-server mode: explicit uncached endpoint plus a cached target.
    # Also allow "--uncached-url + --record-baseline FILE" (no cached target) to mean record-only.
    if uncached_url and not (record_path and not cached_url and not url) and not verify_path:
        target = cached_url or url
        if not target:
            raise ValueError(
                "--uncached-url requires --cached-url (or an explicit --url target); "
                "refusing to fall back to %s" % DEFAULT_URL)
        baseline_save = record_path or alias
        return {
            "mode": "live",
            "baseline_url": uncached_url,
            "target_url": target,
            "baseline_save": baseline_save,
            "baseline_source": None,
        }

    if record_path:
        target = url or uncached_url or cached_url or DEFAULT_URL
        return {
            "mode": "record",
            "baseline_url": target,
            "target_url": None,
            "baseline_save": record_path,
            "baseline_source": None,
        }

    if verify_path:
        target = url or cached_url or DEFAULT_URL
        return {
            "mode": "verify",
            "baseline_url": None,
            "target_url": target,
            "baseline_save": None,
            "baseline_source": verify_path,
        }

    if alias:
        if os.path.exists(alias):
            target = url or cached_url or DEFAULT_URL
            return {
                "mode": "verify",
                "baseline_url": None,
                "target_url": target,
                "baseline_save": None,
                "baseline_source": alias,
            }
        target = url or uncached_url or cached_url or DEFAULT_URL
        return {
            "mode": "record",
            "baseline_url": target,
            "target_url": None,
            "baseline_save": alias,
            "baseline_source": None,
        }

    raise ValueError(
        "no mode selected: use (--uncached-url URL --cached-url URL) for live mode, "
        "--record-baseline FILE --url URL, --verify-cached FILE --url URL, "
        "or --baseline-file FILE with --url/--cached-url")


def main(argv=None):
    args = parse_args(argv)
    if args.max_tokens < 1:
        print("error: --max-tokens must be >= 1", file=sys.stderr)
        return 2
    try:
        mode_info = resolve_mode(args)
    except ValueError as exc:
        print("error: %s" % (exc,), file=sys.stderr)
        return 2

    model = args.model
    max_tokens = args.max_tokens
    urls = build_image_urls()
    mode = mode_info["mode"]

    def write_report(report):
        if not args.json_out:
            return True
        try:
            write_json_file(args.json_out, report)
            return True
        except Exception as exc:
            print("error: cannot write JSON report %s: %s" % (args.json_out, exc),
                  file=sys.stderr)
            return False

    # ------------------------------------------------------------------ record
    if mode == "record":
        base_url = mode_info["baseline_url"]
        print("[baseline] running 5 scenarios against uncached server: %s" % base_url)
        scenarios = execute_scenarios(
            base_url, model, max_tokens, urls, run_id=args.run_id)
        sem_failures = validate_semantics(scenarios)
        baseline_doc = make_baseline_document(scenarios, model, max_tokens, sem_failures)
        save_path = mode_info["baseline_save"]
        save_ok = True
        try:
            write_json_file(save_path, baseline_doc)
        except Exception as exc:
            save_ok = False
            print("error: cannot write baseline file %s: %s" % (save_path, exc),
                  file=sys.stderr)
        report = {
            "mode": "record",
            "url": base_url,
            "model": model,
            "max_tokens": max_tokens,
            "baseline_file": save_path,
            "baseline_valid": bool(save_ok and not sem_failures),
            "semantic_failures": sem_failures,
            "results": scenarios,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        ok = write_report(report)
        if sem_failures:
            print("[baseline] semantic validation failed:")
            for f in sem_failures:
                print("    - %s" % f)
        if save_ok and not sem_failures:
            print("RESULT: BASELINE RECORDED 5/5 VALID PASS")
            return 0 if ok else 1
        print("RESULT: BASELINE INVALID FAIL")
        return 1

    # ------------------------------------------------------------------ load baseline for verify/live
    baseline_scenarios = None
    baseline_source = mode_info.get("baseline_source")
    if mode == "verify":
        try:
            baseline_doc = load_baseline_document(
                mode_info["baseline_source"], model, max_tokens)
            baseline_scenarios = baseline_doc["scenarios"]
        except Exception as exc:
            print("error: cannot load baseline %s: %s" % (
                mode_info["baseline_source"], exc), file=sys.stderr)
            report = {
                "mode": "verify",
                "url": mode_info["target_url"],
                "model": model,
                "max_tokens": max_tokens,
                "baseline_file": mode_info["baseline_source"],
                "passed": 0,
                "total": 5,
                "all_pass": False,
                "error": str(exc),
                "checks": [],
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_report(report)
            print("RESULT: 0/5 FAIL")
            return 1

    # ------------------------------------------------------------------ live baseline capture
    if mode == "live":
        baseline_url = mode_info["baseline_url"]
        print("[baseline] running 5 scenarios against uncached server: %s" % baseline_url)
        baseline_scenarios = execute_scenarios(
            baseline_url, model, max_tokens, urls, run_id=args.run_id)
        sem_failures = validate_semantics(baseline_scenarios)
        uncached_cache_failures = validate_uncached_zero_cache(baseline_scenarios)
        sem_failures = list(sem_failures) + uncached_cache_failures
        baseline_doc = make_baseline_document(
            baseline_scenarios, model, max_tokens, sem_failures)
        if mode_info.get("baseline_save"):
            try:
                write_json_file(mode_info["baseline_save"], baseline_doc)
            except Exception as exc:
                print("error: cannot write baseline file %s: %s" % (
                    mode_info["baseline_save"], exc), file=sys.stderr)
                sem_failures = list(sem_failures) + ["cannot write baseline file: %s" % (exc,)]
        if sem_failures:
            print("[baseline] semantic validation failed:")
            for f in sem_failures:
                print("    - %s" % f)
            report = {
                "mode": "live",
                "uncached_url": baseline_url,
                "cached_url": mode_info["target_url"],
                "model": model,
                "max_tokens": max_tokens,
                "baseline_file": mode_info.get("baseline_save"),
                "passed": 0,
                "total": 5,
                "all_pass": False,
                "checks": [],
                "baseline_failures": sem_failures,
                "uncached_cached_tokens_failures": uncached_cache_failures,
                "baseline_results": baseline_scenarios,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            write_report(report)
            print("RESULT: 0/5 FAIL")
            return 1

    # ------------------------------------------------------------------ run cached and verify
    target_url = mode_info["target_url"]
    print("[cached] running 5 scenarios against cached server: %s" % target_url)
    actual_scenarios = execute_scenarios(
        target_url, model, max_tokens, urls, run_id=args.run_id)
    checks = evaluate_checks(actual_scenarios, baseline_scenarios)
    passed = sum(1 for c in checks if c["pass"])
    total = len(SCENARIO_CHECKS)
    all_pass = passed == total and len(checks) == total

    report = {
        "mode": mode,
        "url": target_url,
        "cached_url": target_url,
        "uncached_url": mode_info.get("baseline_url"),
        "model": model,
        "max_tokens": max_tokens,
        "baseline_file": baseline_source or mode_info.get("baseline_save"),
        "passed": passed,
        "total": total,
        "all_pass": all_pass,
        "checks": checks,
        "actual_results": actual_scenarios,
        "baseline_results": baseline_scenarios,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ok = write_report(report)
    print("RESULT: %d/%d %s" % (passed, total, "PASS" if all_pass else "FAIL"))
    return 0 if (all_pass and ok) else 1


if __name__ == "__main__":
    sys.exit(main())
