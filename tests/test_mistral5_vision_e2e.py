#!/usr/bin/env python3
"""Mistral 5 Vision API end-to-end verification (Gate B 11/11 + Gate D no-vision).

Usage:
  python3 tests/test_mistral5_vision_e2e.py --url http://127.0.0.1:8000
  python3 tests/test_mistral5_vision_e2e.py --url http://127.0.0.1:8000 --mode no-vision
  python3 tests/test_mistral5_vision_e2e.py --url ... --json-out report.json

Gate B (--mode vision) runs 11 explicit numbered checks:
  1. models_vision_cap          /v1/models capabilities.vision == true and /stats vision == true (if present)
  2. single_red                 224x224 red circle -> HTTP 200, answer mentions red
  3. single_blue                224x224 blue circle -> HTTP 200, mentions blue, differs from single_red
  4. multi_red_blue             2 images [red, blue], asks first -> HTTP 200, mentions red
  5. multi_blue_red             2 images [blue, red], asks first -> HTTP 200, mentions blue, differs from 4
  6. landscape_aspect           336x224 green rectangle -> HTTP 200, mentions green
  7. non_mult28_portrait        150x210 yellow square (non-multiple-of-28) -> HTTP 200, mentions yellow
  8. highres_448                448x448 red square (256 IMG + 272 expanded tokens) -> HTTP 200, mentions red
  9. interleaved_and_tokenize   interleaved [text, red, text, blue, text] -> HTTP 200 mentions blue;
                                /v1/tokenize with the same 224x224-image messages count == usage.prompt_tokens
 10. streaming_sse              224x224 blue circle stream=True include_usage -> SSE until [DONE],
                                mentions blue, matches non-streaming, final usage prompt_tokens > 70
 11. controls_and_400           text-only 200 non-empty; corrupt image 400; https image URL 400

Gate D (--mode no-vision):
  - /v1/models capabilities.vision == false
  - repeated text-only completion -> HTTP 200 valid non-empty (if prefix cache appears enabled, second request hits)
  - image request -> HTTP 400

Requires only the Python 3 standard library and Pillow (PIL). No third-party HTTP client.
Exit status: 0 when every check passes, 1 otherwise (also 2 for CLI usage errors).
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
CHAT_TIMEOUT_S = 300
HTTP_TIMEOUT_S = 60

Q_COLOR_CIRCLE = "What color is the circle in the image? Answer with one word."
Q_COLOR_IMAGE = "What color is the shape in the image? Answer with one word."
Q_FIRST_IMAGE = "What color is the first image? Answer with one word."
Q_SECOND_IMAGE = "What color is the second image? Answer with one word."


# --------------------------------------------------------------------------- #
# Synthetic images (crisp, unambiguous colors and shapes on white)
# --------------------------------------------------------------------------- #

def png_bytes(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_red_circle(size=224):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = max(6, size // 7)
    outline = max(2, size // 56)
    d.ellipse((pad, pad, size - pad - 1, size - pad - 1),
              fill=(220, 20, 20), outline=(0, 0, 0), width=outline)
    return im


def make_blue_circle(size=224):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = max(6, size // 7)
    outline = max(2, size // 56)
    d.ellipse((pad, pad, size - pad - 1, size - pad - 1),
              fill=(20, 55, 225), outline=(0, 0, 0), width=outline)
    return im


def make_green_rectangle(width=336, height=224):
    im = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(im)
    mx = max(10, width // 8)
    my = max(10, height // 7)
    d.rectangle((mx, my, width - mx - 1, height - my - 1),
                fill=(20, 170, 45), outline=(0, 0, 0), width=4)
    return im


def make_yellow_square(width=150, height=210):
    """Portrait image whose sides are not multiples of 28 (150x210)."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(im)
    side = min(width, height) - 40
    x0 = (width - side) // 2
    y0 = (height - side) // 2
    d.rectangle((x0, y0, x0 + side - 1, y0 + side - 1),
                fill=(245, 215, 20), outline=(0, 0, 0), width=3)
    return im


def make_red_square(size=448):
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    pad = size // 8
    d.rectangle((pad, pad, size - pad - 1, size - pad - 1),
                fill=(220, 20, 20), outline=(0, 0, 0), width=6)
    return im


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


def request_stream(base_url, payload, timeout=CHAT_TIMEOUT_S):
    """POST /v1/chat/completions with stream=true; returns (status, raw_sse_text_or_body, error)."""
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, raw, None
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", "replace")
        except Exception:
            raw = ""
        return exc.code, raw, None
    except Exception as exc:
        return 0, "", "request error: %s" % (exc,)


def get_json(base_url, path, timeout=HTTP_TIMEOUT_S):
    return request_json("GET", base_url + path, None, timeout)


# --------------------------------------------------------------------------- #
# Chat / response helpers
# --------------------------------------------------------------------------- #

def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def text_part(text):
    return {"type": "text", "text": text}


def user_with_parts(parts):
    return {"role": "user", "content": parts}


def build_chat_body(model, messages, max_tokens, stream=False, include_usage=False):
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    if stream:
        body["stream"] = True
        if include_usage:
            body["stream_options"] = {"include_usage": True}
    return body


def post_chat(base_url, model, messages, max_tokens):
    payload = build_chat_body(model, messages, max_tokens, stream=False)
    return request_json("POST", base_url + "/v1/chat/completions", payload, CHAT_TIMEOUT_S)


def response_message(body):
    if not isinstance(body, dict):
        return None
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    msg = choices[0].get("message")
    return msg if isinstance(msg, dict) else None


def _string_or_empty(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def extract_text(msg):
    """Combine content and reasoning_content cleanly.

    Content is placed first; identical reasoning is not duplicated. Mention checks
    use this combined text while exact-answer comparisons use preferred_answer().
    """
    content, reasoning = split_message_text(msg)
    if content and reasoning:
        if reasoning == content:
            return content
        return content + " " + reasoning
    return content or reasoning


def split_message_text(msg):
    """Return stripped (content, reasoning_content) separately."""
    if not isinstance(msg, dict):
        return "", ""
    content = _string_or_empty(msg.get("content")).strip()
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    reasoning = _string_or_empty(reasoning).strip()
    return content, reasoning


def preferred_answer(msg):
    """Content when present (preferred for exact answer checks), else combined fallback."""
    if isinstance(msg, dict):
        content = _string_or_empty(msg.get("content")).strip()
        if content:
            return content
    return extract_text(msg)


def canonical_text(text):
    return re.sub(r"\s+", " ", _string_or_empty(text).strip())


def answer_key(msg):
    return canonical_text(preferred_answer(msg)).lower()


def contains_word(text, word):
    if not isinstance(text, str):
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(word.lower()) + r"(?![a-z0-9])",
                     text.lower()) is not None


def parse_sse_stream(raw):
    parsed = {
        "content": [],
        "reasoning": [],
        "usage": None,
        "done": False,
        "chunks": 0,
        "finish_reason": None,
        "parse_errors": 0,
    }
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            parsed["done"] = True
            break
        try:
            chunk = json.loads(payload)
        except Exception:
            parsed["parse_errors"] += 1
            continue
        if not isinstance(chunk, dict):
            parsed["parse_errors"] += 1
            continue
        parsed["chunks"] += 1
        if isinstance(chunk.get("usage"), dict):
            parsed["usage"] = chunk["usage"]
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                parsed["finish_reason"] = choice.get("finish_reason")
            delta = choice.get("delta")
            if isinstance(delta, dict):
                if isinstance(delta.get("content"), str):
                    parsed["content"].append(delta["content"])
                rc = delta.get("reasoning_content")
                if isinstance(rc, str):
                    parsed["reasoning"].append(rc)
                elif isinstance(delta.get("reasoning"), str):
                    parsed["reasoning"].append(delta["reasoning"])
    return {
        "content": "".join(parsed["content"]),
        "reasoning_content": "".join(parsed["reasoning"]),
        "usage": parsed["usage"],
        "done": parsed["done"],
        "chunks": parsed["chunks"],
        "finish_reason": parsed["finish_reason"],
        "parse_errors": parsed["parse_errors"],
    }


def usage_prompt_tokens(body):
    if isinstance(body, dict) and isinstance(body.get("usage"), dict):
        v = body["usage"].get("prompt_tokens")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return None


def usage_cached_tokens(body):
    if isinstance(body, dict) and isinstance(body.get("usage"), dict):
        details = body["usage"].get("prompt_tokens_details")
        if isinstance(details, dict):
            v = details.get("cached_tokens")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
    return None


def prefix_cache_stats(base_url):
    status, body, raw = get_json(base_url, "/stats")
    pc = body.get("prefix_cache") if isinstance(body, dict) else None
    return {
        "status": status,
        "prefix_cache": pc if isinstance(pc, dict) else None,
        "error": None if status == 200 else clip_text(raw),
    }


def prefix_cache_is_enabled(stats):
    if not isinstance(stats, dict):
        return False
    pc = stats.get("prefix_cache")
    if not isinstance(pc, dict):
        return False
    if "enabled" in pc:
        return pc.get("enabled") is True
    budget = pc.get("host_budget_gib")
    if isinstance(budget, (int, float)) and not isinstance(budget, bool):
        return budget > 0
    return False


# --------------------------------------------------------------------------- #
# Gate B: vision mode
# --------------------------------------------------------------------------- #

def run_vision(args, base_url):
    model = args.model
    max_tokens = args.max_tokens
    checks = []
    state = {}

    urls = {
        "red_circle_224": data_url(png_bytes(make_red_circle(224))),
        "blue_circle_224": data_url(png_bytes(make_blue_circle(224))),
        "green_rect_336x224": data_url(png_bytes(make_green_rectangle(336, 224))),
        "yellow_square_150x210": data_url(png_bytes(make_yellow_square(150, 210))),
        "red_square_448": data_url(png_bytes(make_red_square(448))),
    }

    def make_msg(parts):
        return [user_with_parts(parts)]

    def record_check(num, name, passed, details):
        details = details if isinstance(details, dict) else {"value": details}
        checks.append({"id": num, "name": name, "pass": bool(passed), "details": details})
        print("[%d/11] %s: %s" % (num, name, "PASS" if passed else "FAIL"))
        for err in details.get("errors", []) if isinstance(details.get("errors"), list) else []:
            print("    - %s" % err)
        return bool(passed)

    def safe_check(num, name, fn):
        try:
            result = fn()
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("check returned invalid result")
            passed, details = result
        except Exception as exc:
            passed, details = False, {"errors": ["exception: %r" % (exc,)]}
        return record_check(num, name, passed, details)

    def simple_chat_check(parts, question, expected_color, save_msg_key=None):
        status, body, raw = post_chat(base_url, model, make_msg(parts + [text_part(question)]), max_tokens)
        msg = response_message(body)
        errors = []
        if status != 200:
            errors.append("HTTP %s: %s" % (status, clip_text(raw)))
        if msg is None:
            errors.append("missing choices[0].message in response")
            return False, {
                "status": status,
                "raw_excerpt": clip_text(raw),
                "errors": errors,
            }, None, body
        text = extract_text(msg)
        if not contains_word(text, expected_color):
            errors.append("answer does not mention %r: %r" % (expected_color, clip_text(text)))
        if save_msg_key:
            state[save_msg_key] = msg
        details = {
            "status": status,
            "answer": clip_text(preferred_answer(msg)),
            "combined_excerpt": clip_text(text),
            "prompt_tokens": usage_prompt_tokens(body),
            "errors": errors,
        }
        return len(errors) == 0, details, msg, body

    # 1. models_vision_cap
    def check_01():
        errors = []
        st_models, models, raw_models = get_json(base_url, "/v1/models")
        model_entry = None
        if st_models != 200 or not isinstance(models, dict):
            errors.append("GET /v1/models failed: HTTP %s %s" % (st_models, clip_text(raw_models)))
        else:
            data = models.get("data")
            if isinstance(data, list):
                for m in data:
                    if isinstance(m, dict) and m.get("id") == model:
                        model_entry = m
                        break
            if model_entry is None:
                errors.append("model %r not found in /v1/models" % (model,))
        vision_cap = None
        if model_entry is not None:
            caps = model_entry.get("capabilities")
            if isinstance(caps, dict):
                vision_cap = caps.get("vision")
            if vision_cap is not True:
                errors.append("capabilities.vision is %r, expected true" % (vision_cap,))

        st_stats, stats, raw_stats = get_json(base_url, "/stats")
        stats_vision_present = False
        stats_vision = None
        if st_stats != 200 or not isinstance(stats, dict):
            errors.append("GET /stats failed: HTTP %s %s" % (st_stats, clip_text(raw_stats)))
        elif "vision" in stats:
            stats_vision_present = True
            stats_vision = stats.get("vision")
            if stats_vision is not True:
                errors.append("/stats vision is %r, expected true" % (stats_vision,))

        details = {
            "models_status": st_models,
            "model_found": model_entry is not None,
            "vision_capability": vision_cap,
            "stats_status": st_stats,
            "stats_vision_present": stats_vision_present,
            "stats_vision": stats_vision,
            "errors": errors,
        }
        return len(errors) == 0, details
    safe_check(1, "models_vision_cap", check_01)

    # 2. single_red
    def check_02():
        passed, details, msg, body = simple_chat_check(
            [image_part(urls["red_circle_224"])], Q_COLOR_CIRCLE, "red", "single_red_msg")
        state["single_red_ok"] = passed and msg is not None
        state["single_red_prompt_tokens"] = usage_prompt_tokens(body)
        return passed, details
    safe_check(2, "single_red", check_02)

    # 3. single_blue
    def check_03():
        passed, details, msg, _ = simple_chat_check(
            [image_part(urls["blue_circle_224"])], Q_COLOR_CIRCLE, "blue", "single_blue_msg")
        errors = list(details.get("errors", []))
        red_msg = state.get("single_red_msg")
        if msg is None or red_msg is None:
            errors.append("missing single_red or single_blue response for difference check")
        elif answer_key(msg) == answer_key(red_msg):
            errors.append("single_blue answer equals single_red answer: %r" % (answer_key(msg),))
        details["errors"] = errors
        details["differs_from_single_red"] = bool(
            msg is not None and red_msg is not None and answer_key(msg) != answer_key(red_msg))
        if msg is not None and passed:
            state["single_blue_msg"] = msg
        return len(errors) == 0, details
    safe_check(3, "single_blue", check_03)

    # 4. multi_red_blue
    def check_04():
        parts = [image_part(urls["red_circle_224"]), image_part(urls["blue_circle_224"])]
        passed, details, msg, _ = simple_chat_check(parts, Q_FIRST_IMAGE, "red")
        state["multi_red_blue_msg"] = msg
        return passed, details
    safe_check(4, "multi_red_blue", check_04)

    # 5. multi_blue_red
    def check_05():
        parts = [image_part(urls["blue_circle_224"]), image_part(urls["red_circle_224"])]
        passed, details, msg, _ = simple_chat_check(parts, Q_FIRST_IMAGE, "blue")
        errors = list(details.get("errors", []))
        prev = state.get("multi_red_blue_msg")
        if msg is None or prev is None:
            errors.append("missing multi_red_blue or multi_blue_red response for difference check")
        elif answer_key(msg) == answer_key(prev):
            errors.append("multi_blue_red answer equals multi_red_blue answer: %r" % (answer_key(msg),))
        details["errors"] = errors
        details["differs_from_multi_red_blue"] = bool(
            msg is not None and prev is not None and answer_key(msg) != answer_key(prev))
        return len(errors) == 0, details
    safe_check(5, "multi_blue_red", check_05)

    # 6. landscape_aspect
    def check_06():
        passed, details, _, _ = simple_chat_check(
            [image_part(urls["green_rect_336x224"])], Q_COLOR_IMAGE, "green")
        return passed, details
    safe_check(6, "landscape_aspect", check_06)

    # 7. non_mult28_portrait
    def check_07():
        passed, details, _, _ = simple_chat_check(
            [image_part(urls["yellow_square_150x210"])], Q_COLOR_IMAGE, "yellow")
        return passed, details
    safe_check(7, "non_mult28_portrait", check_07)

    # 8. highres_448
    def check_08():
        passed, details, msg, body = simple_chat_check(
            [image_part(urls["red_square_448"])], Q_COLOR_IMAGE, "red")
        prompt_tokens = usage_prompt_tokens(body)
        errors = list(details.get("errors", []))
        if prompt_tokens is None or prompt_tokens < 272:
            errors.append(
                "usage.prompt_tokens=%r < 272 (expected full 16x16 Pixtral expansion: "
                "16*(16+1)=272 tokens)" % (prompt_tokens,))
        details["prompt_tokens"] = prompt_tokens
        details["image_tokens_expected"] = 256
        details["expanded_image_tokens_expected"] = 272
        details["prompt_tokens_at_least_272"] = bool(
            prompt_tokens is not None and prompt_tokens >= 272)
        details["errors"] = errors
        return (passed and len(errors) == 0), details
    safe_check(8, "highres_448", check_08)

    # 9. interleaved_and_tokenize
    def check_09():
        errors = []
        parts = [
            text_part("First image:"),
            image_part(urls["red_circle_224"]),
            text_part(" Second image:"),
            image_part(urls["blue_circle_224"]),
            text_part(" What color is the second image? Answer with one word."),
        ]
        messages = make_msg(parts)
        status, body, raw = post_chat(base_url, model, messages, max_tokens)
        msg = response_message(body)
        chat_ok = False
        if status != 200:
            errors.append("interleaved chat HTTP %s: %s" % (status, clip_text(raw)))
        if msg is None:
            errors.append("interleaved chat missing message")
        else:
            text = extract_text(msg)
            chat_ok = contains_word(text, "blue")
            if not chat_ok:
                errors.append("interleaved answer does not mention blue: %r" % (clip_text(text),))
        prompt_tokens = usage_prompt_tokens(body)
        details = {
            "status": status,
            "answer": clip_text(preferred_answer(msg)) if msg is not None else None,
            "chat_mentions_blue": chat_ok,
            "usage_prompt_tokens": prompt_tokens,
        }

        tok_payload = {"model": model, "messages": messages, "reasoning_effort": "low"}
        tok_status, tok_body, tok_raw = request_json(
            "POST", base_url + "/v1/tokenize", tok_payload, HTTP_TIMEOUT_S)
        count = tok_body.get("count") if isinstance(tok_body, dict) else None
        count_ok = isinstance(count, int) and not isinstance(count, bool)
        tokenize_ok = (tok_status == 200 and count_ok and prompt_tokens is not None and
                       prompt_tokens > 0 and count == prompt_tokens)
        if tok_status != 200:
            errors.append("POST /v1/tokenize HTTP %s: %s" % (tok_status, clip_text(tok_raw)))
        elif not tokenize_ok:
            errors.append("/v1/tokenize count %r != usage.prompt_tokens %r" % (count, prompt_tokens))

        # Also verify a single 224x224 image tokenize count against its chat completion.
        single_messages = make_msg([
            image_part(urls["red_circle_224"]),
            text_part(Q_COLOR_CIRCLE),
        ])
        single_expected = state.get("single_red_prompt_tokens")
        single_tok_status, single_tok_body, single_tok_raw = request_json(
            "POST", base_url + "/v1/tokenize",
            {"model": model, "messages": single_messages, "reasoning_effort": "low"},
            HTTP_TIMEOUT_S)
        single_count = single_tok_body.get("count") if isinstance(single_tok_body, dict) else None
        single_count_ok = isinstance(single_count, int) and not isinstance(single_count, bool)
        single_tokenize_ok = (
            single_tok_status == 200 and single_count_ok and
            isinstance(single_expected, int) and single_expected > 0 and
            single_count == single_expected)
        if single_tok_status != 200:
            errors.append("single-image POST /v1/tokenize HTTP %s: %s" % (
                single_tok_status, clip_text(single_tok_raw)))
        elif not single_tokenize_ok:
            errors.append("single 224x224 /v1/tokenize count %r != single_red usage.prompt_tokens %r" % (
                single_count, single_expected))

        details.update({
            "tokenize_status": tok_status,
            "tokenize_count": count,
            "tokenize_matches_prompt_tokens": bool(tokenize_ok),
            "single_224_tokenize_status": single_tok_status,
            "single_224_tokenize_count": single_count,
            "single_red_prompt_tokens": single_expected,
            "single_224_tokenize_matches_prompt_tokens": bool(single_tokenize_ok),
            "errors": errors,
        })
        return len(errors) == 0, details
    safe_check(9, "interleaved_and_tokenize", check_09)

    # 10. streaming_sse
    def check_10():
        errors = []
        messages = make_msg([image_part(urls["blue_circle_224"]), text_part(Q_COLOR_CIRCLE)])
        payload = build_chat_body(model, messages, max_tokens, stream=True, include_usage=True)
        status, raw, err = request_stream(base_url, payload, CHAT_TIMEOUT_S)
        if err:
            errors.append(err)
        parsed = parse_sse_stream(raw) if status == 200 else None
        stream_msg = {
            "content": parsed["content"] if parsed else "",
            "reasoning_content": parsed["reasoning_content"] if parsed else "",
        }
        stream_text = extract_text(stream_msg)
        mentions_blue = contains_word(stream_text, "blue")
        nonstream_msg = state.get("single_blue_msg")
        nonstream_content, nonstream_reasoning = split_message_text(nonstream_msg)
        matches_nonstream = False
        matches_nonstream_content = False
        matches_nonstream_reasoning = False
        if nonstream_msg is not None:
            matches_nonstream = (
                canonical_text(stream_text) == canonical_text(extract_text(nonstream_msg)))
            matches_nonstream_content = (
                canonical_text(stream_msg["content"]) == canonical_text(nonstream_content))
            matches_nonstream_reasoning = (
                canonical_text(stream_msg["reasoning_content"]) ==
                canonical_text(nonstream_reasoning))
        usage = parsed.get("usage") if isinstance(parsed, dict) else None
        prompt_tokens = None
        if isinstance(usage, dict):
            v = usage.get("prompt_tokens")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                prompt_tokens = int(v)

        if status != 200:
            errors.append("streaming HTTP %s: %s" % (status, clip_text(raw)))
        if parsed is None:
            errors.append("no SSE chunk parsed")
        else:
            if not parsed.get("done"):
                errors.append("SSE stream did not terminate with data: [DONE]")
            if parsed.get("chunks", 0) <= 0:
                errors.append("SSE stream contained no JSON chunks")
            if parsed.get("parse_errors", 0):
                errors.append("SSE stream had %d unparseable data chunk(s)" % parsed["parse_errors"])
            if not mentions_blue:
                errors.append("streamed answer does not mention blue: %r" % (clip_text(stream_text),))
            if nonstream_msg is None:
                errors.append("missing non-streaming single_blue response for comparison")
            else:
                if not matches_nonstream:
                    errors.append("streamed answer differs from non-streaming single_blue answer")
                if not matches_nonstream_content:
                    errors.append(
                        "streamed content differs from non-streaming content: %r vs %r" % (
                            clip_text(stream_msg["content"]), clip_text(nonstream_content)))
                if not matches_nonstream_reasoning:
                    errors.append(
                        "streamed reasoning_content differs from non-streaming "
                        "reasoning_content: %r vs %r" % (
                            clip_text(stream_msg["reasoning_content"]),
                            clip_text(nonstream_reasoning)))
            if prompt_tokens is None:
                errors.append("final usage chunk missing prompt_tokens")
            elif prompt_tokens <= 70:
                errors.append("final usage prompt_tokens=%d, expected > 70" % (prompt_tokens,))
        details = {
            "status": status,
            "streamed_answer": clip_text(stream_text),
            "streamed_content": clip_text(stream_msg["content"]),
            "streamed_reasoning": clip_text(stream_msg["reasoning_content"]),
            "mentions_blue": bool(mentions_blue),
            "matches_nonstream": bool(matches_nonstream),
            "matches_nonstream_content": bool(matches_nonstream_content),
            "matches_nonstream_reasoning": bool(matches_nonstream_reasoning),
            "saw_done": bool(parsed.get("done")) if parsed else False,
            "chunk_count": parsed.get("chunks") if parsed else 0,
            "usage_prompt_tokens": prompt_tokens,
            "errors": errors,
        }
        return len(errors) == 0, details
    safe_check(10, "streaming_sse", check_10)

    # 11. controls_and_400
    def check_11():
        errors = []
        details = {}
        # (a) text-only control
        text_messages = [{"role": "user", "content": "Say hello in one short sentence."}]
        st_a, body_a, raw_a = post_chat(base_url, model, text_messages, max_tokens)
        msg_a = response_message(body_a)
        text_a = extract_text(msg_a) if msg_a is not None else ""
        text_ok = (st_a == 200 and isinstance(body_a, dict) and msg_a is not None and
                   bool(text_a.strip()))
        if not text_ok:
            errors.append("text-only control failed: HTTP %s msg=%s %s" % (
                st_a, msg_a is not None, clip_text(raw_a)))
        details["text_only"] = {
            "status": st_a,
            "valid_non_empty": bool(text_ok),
            "answer": clip_text(preferred_answer(msg_a)) if msg_a is not None else None,
        }

        # (b) corrupt base64 PNG
        bad_messages = make_msg([
            image_part("data:image/png;base64,AAAA"),
            text_part("What color is in the image?"),
        ])
        st_b, _, raw_b = post_chat(base_url, model, bad_messages, max_tokens)
        if st_b != 400:
            errors.append("corrupt base64 image returned HTTP %s, expected 400: %s" % (
                st_b, clip_text(raw_b)))
        details["corrupt_base64"] = {"status": st_b, "expected": 400}

        # (c) unsupported https image URL
        https_messages = make_msg([
            image_part("https://example.com/a.png"),
            text_part("What color is in the image?"),
        ])
        st_c, _, raw_c = post_chat(base_url, model, https_messages, max_tokens)
        if st_c != 400:
            errors.append("https image URL returned HTTP %s, expected 400: %s" % (
                st_c, clip_text(raw_c)))
        details["unsupported_https"] = {"status": st_c, "expected": 400}
        details["errors"] = errors
        return len(errors) == 0, details
    safe_check(11, "controls_and_400", check_11)

    passed = sum(1 for c in checks if c["pass"])
    total = 11
    all_pass = passed == total and len(checks) == total
    print("RESULT: %d/%d %s" % (passed, total, "PASS" if all_pass else "FAIL"))
    report = {
        "mode": "vision",
        "url": base_url,
        "model": model,
        "max_tokens": max_tokens,
        "passed": passed,
        "total": total,
        "all_pass": all_pass,
        "checks": checks,
    }
    return all_pass, report


# --------------------------------------------------------------------------- #
# Gate D: no-vision mode
# --------------------------------------------------------------------------- #

def run_no_vision(args, base_url):
    model = args.model
    max_tokens = args.max_tokens
    checks = []

    def record(num, name, passed, details):
        checks.append({"id": num, "name": name, "pass": bool(passed), "details": details})
        print("[%d/3] %s: %s" % (num, name, "PASS" if passed else "FAIL"))
        for err in details.get("errors", []):
            print("    - %s" % err)

    # 1. models vision capability must be false (and /stats vision, if present, false)
    errors = []
    st_models, models, raw_models = get_json(base_url, "/v1/models")
    model_entry = None
    vision_cap = None
    if st_models != 200 or not isinstance(models, dict):
        errors.append("GET /v1/models failed: HTTP %s %s" % (st_models, clip_text(raw_models)))
    else:
        data = models.get("data")
        if isinstance(data, list):
            for m in data:
                if isinstance(m, dict) and m.get("id") == model:
                    model_entry = m
                    break
        if model_entry is None:
            errors.append("model %r not found in /v1/models" % (model,))
        else:
            caps = model_entry.get("capabilities")
            vision_cap = caps.get("vision") if isinstance(caps, dict) else None
            if vision_cap is not False:
                errors.append("capabilities.vision is %r, expected false" % (vision_cap,))
    st_stats, stats, raw_stats = get_json(base_url, "/stats")
    stats_vision = None
    if st_stats == 200 and isinstance(stats, dict) and "vision" in stats:
        stats_vision = stats.get("vision")
        if stats_vision is not False:
            errors.append("/stats vision is %r, expected false" % (stats_vision,))
    record(1, "models_vision_false", len(errors) == 0, {
        "models_status": st_models,
        "model_found": model_entry is not None,
        "vision_capability": vision_cap,
        "stats_status": st_stats,
        "stats_vision": stats_vision,
        "expected": False,
        "errors": errors,
    })

    # 2. text-only completion, repeated prompt exercises text prefix cache if enabled
    errors = []
    before_stats = prefix_cache_stats(base_url)
    cache_enabled = prefix_cache_is_enabled(before_stats)
    filler = "The quick brown fox jumps over the lazy dog near the quiet river. " * 14
    long_prompt = ("Read the filler text and reply with the single word ready.\n" +
                   filler + "\nReply:")
    text_messages = [{"role": "user", "content": long_prompt}]
    results = []
    for _ in range(2):
        st, body, raw = post_chat(base_url, model, text_messages, max_tokens)
        msg = response_message(body)
        text = extract_text(msg) if msg is not None else ""
        valid = (st == 200 and msg is not None and bool(text.strip()))
        if st != 200:
            errors.append("text-only HTTP %s: %s" % (st, clip_text(raw)))
        elif msg is None:
            errors.append("text-only response missing choices[0].message")
        elif not text.strip():
            errors.append("text-only response text is empty")
        results.append({
            "status": st,
            "valid": bool(valid),
            "answer": clip_text(preferred_answer(msg)) if msg is not None else None,
            "prompt_tokens": usage_prompt_tokens(body),
            "cached_tokens": usage_cached_tokens(body),
        })
    second_cached = results[1].get("cached_tokens")
    cache_ok = True
    if cache_enabled:
        cache_ok = isinstance(second_cached, int) and second_cached > 0
        if not cache_ok:
            errors.append("prefix cache enabled but repeated text prompt cached_tokens=%r (expected > 0)"
                          % (second_cached,))
    record(2, "text_only_ok_and_prefix_repeat", len(errors) == 0, {
        "prefix_cache_enabled_detected": bool(cache_enabled),
        "requests": results,
        "second_cached_tokens": second_cached,
        "errors": errors,
    })

    # 3. image request must be rejected with HTTP 400
    errors = []
    red_url = data_url(png_bytes(make_red_circle(224)))
    image_messages = [user_with_parts([
        image_part(red_url),
        text_part("What color is the circle in the image? Answer with one word."),
    ])]
    st_img, _, raw_img = post_chat(base_url, model, image_messages, max_tokens)
    if st_img != 400:
        errors.append("image request returned HTTP %s, expected 400: %s" % (
            st_img, clip_text(raw_img)))
    record(3, "image_request_400", len(errors) == 0, {
        "status": st_img,
        "expected": 400,
        "errors": errors,
    })

    passed = sum(1 for c in checks if c["pass"])
    total = 3
    all_pass = passed == total and len(checks) == total
    print("RESULT: %d/%d %s" % (passed, total, "PASS" if all_pass else "FAIL"))
    report = {
        "mode": "no-vision",
        "url": base_url,
        "model": model,
        "max_tokens": max_tokens,
        "passed": passed,
        "total": total,
        "all_pass": all_pass,
        "checks": checks,
    }
    return all_pass, report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Mistral 5 Vision API E2E suite (Gate B 11/11 + Gate D no-vision)",
    )
    ap.add_argument("--url", default=DEFAULT_URL,
                    help="Server base URL (default: %(default)s)")
    ap.add_argument("--model", default="mistral5",
                    help="Served model name (default: %(default)s)")
    ap.add_argument("--max-tokens", type=int, default=32,
                    help="max_tokens for every chat completion (default: %(default)s)")
    ap.add_argument("--mode", choices=["vision", "no-vision"], default="vision",
                    help="vision = Gate B 11 checks; no-vision = Gate D (default: %(default)s)")
    ap.add_argument("--json-out", default=None,
                    help="Optional path to save a structured JSON report")
    return ap.parse_args(argv)


def write_json_report(path, report):
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
        return True
    except Exception as exc:
        print("error: cannot write JSON report %s: %s" % (path, exc), file=sys.stderr)
        return False


def main(argv=None):
    args = parse_args(argv)
    if args.max_tokens < 1:
        print("error: --max-tokens must be >= 1", file=sys.stderr)
        return 2
    base_url = normalize_base(args.url)
    if args.mode == "vision":
        all_pass, report = run_vision(args, base_url)
    else:
        all_pass, report = run_no_vision(args, base_url)
    report["url"] = base_url
    report["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if args.json_out:
        if not write_json_report(args.json_out, report):
            return 1
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
