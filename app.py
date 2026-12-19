"""
MathMate AI — exam-prep tutor for BS Computing math & statistics
=================================================================
Calculus · Linear Algebra · Discrete Math · Probability · Statistics

Pages
  🏠 Home ............. dashboard: exam countdown, plan progress, quiz scores
  📅 Exam Planner ..... day-by-day schedule, weak topics first, spaced revision
  📂 Study Pack ....... upload PDF / PPTX (typed or SCANNED), photos of notes
                         (AI vision OCR, camera too) or typed/pasted text -> summary, concepts, formulas,
                         solved examples, NEW similar practice problems
                         (same style, a bit more technical, with solutions),
                         quiz, flashcards, likely questions, "ask your notes"
  🧮 Solver ........... step-by-step solutions + "check my solution";
                         answers verified with SymPy / SciPy;
                         🎓 voice teacher EXPLAINS every step aloud (why, rule,
                         common mistakes) with the free browser voice
  📐 Cheat Sheet ...... searchable formulas (math + stats), printable
  🎲 Probability Lab .. Normal, Binomial, Poisson, t, Chi-square, ... with graphs
  📋 Stat Tables ...... Z, t, Chi-square and F tables (exact, SciPy) with look-up
                         and highlighting; printable
  📊 Stats Lab ........ upload CSV -> descriptive stats, charts, hypothesis tests
  📝 Exam Mode ........ timed mock test, score, weak-topic report

Run:   pip install -r requirements.txt
       streamlit run app.py
Key:   GROQ_API_KEY in .streamlit/secrets.toml, Streamlit Cloud Secrets,
       or an environment variable (free key: https://console.groq.com/keys).
       Planner, Cheat Sheet, Probability Lab and Stats Lab work without a key.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Friendly checks first
# --------------------------------------------------------------------------- #
try:
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st
    import sympy as sp
    from groq import Groq
    from scipy import stats
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
except ImportError as _missing:
    print(f"\nMissing library: {_missing.name}\nInstall everything first:  pip install -r requirements.txt\n")
    raise SystemExit(1)

try:
    from streamlit import runtime as _rt

    if not _rt.exists():
        print("\nThis is a Streamlit app. Start it with:\n    streamlit run app.py\n")
        raise SystemExit(0)
except ImportError:
    pass

import concurrent.futures as cf
import datetime as dt
import html
import io
import json
import os
import random
import re
import time
import zlib

st.set_page_config(page_title="MathMate AI", page_icon="🧮", layout="wide")


def _new_width_api() -> bool:
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except Exception:
        return False


WIDE = {"width": "stretch"} if _new_width_api() else {"use_container_width": True}

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
SUBJECTS = ["Calculus", "Linear Algebra", "Discrete Math", "Probability", "Statistics"]
FALLBACK_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
NON_CHAT_HINTS = ("whisper", "guard", "tts", "playai", "orpheus", "distil", "compound")
CHUNK_CHARS = 6000


def _has_secrets() -> bool:
    try:
        return bool(st.secrets.load_if_toml_exists())
    except Exception:
        return False


def cfg(name: str, default: str = "") -> str:
    """Read a setting from Streamlit Secrets, then environment variables."""
    if _has_secrets():
        try:
            if name in st.secrets:
                return str(st.secrets[name]).strip()
        except Exception:
            pass
    return os.getenv(name, default).strip()


def init_state() -> None:
    defaults = {
        "topics_df": pd.DataFrame(
            [
                ["Calculus", "Limits & continuity", "Okay"],
                ["Calculus", "Integration techniques", "Weak"],
                ["Linear Algebra", "Eigenvalues & eigenvectors", "Weak"],
                ["Discrete Math", "Combinatorics", "Okay"],
                ["Probability", "Bayes' theorem", "Weak"],
                ["Statistics", "Hypothesis testing", "Weak"],
                ["Statistics", "Regression & correlation", "Okay"],
            ],
            columns=["Subject", "Topic", "Confidence"],
        ),
        "topics_ver": 0,
        "plan": None,
        "plan_ver": 0,
        "plan_current": None,
        "exam_date": dt.date.today() + dt.timedelta(days=10),
        "start_date": dt.date.today(),
        "hours": 3.0,
        "quiz_history": [],
        "weak_topics": [],
        "my_formulas": [],
        "study_pack": None,
        "study_chunks": [],
        "exam_qs": None,
        "exam_end": None,
        "solver_out": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# --------------------------------------------------------------------------- #
# Groq helpers
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=3600, show_spinner=False)
def list_models(api_key: str) -> list:
    try:
        data = Groq(api_key=api_key).models.list().data
        ids = sorted(m.id for m in data if getattr(m, "active", True) and not any(h in m.id.lower() for h in NON_CHAT_HINTS))
        pref = [m for m in FALLBACK_MODELS if m in ids]
        return (pref + [m for m in ids if m not in pref]) or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


# --------------------------------------------------------------------------- #
# 🔍 Reading scanned pages and photos with a free Groq vision model
# --------------------------------------------------------------------------- #
VISION_CANDIDATES = ["qwen/qwen3.8-27b", "qwen/qwen3.6-27b",
                     "meta-llama/llama-4-scout-17b-16e-instruct", "meta-llama/llama-4-maverick-17b-128e-instruct"]
OCR_PROMPT = ("You are an OCR engine for university math and statistics notes (typed, scanned or handwritten). "
              "Transcribe ALL the text on this page exactly, in reading order. Write every math expression in "
              "LaTeX inside $...$ (e.g. $\\bar{x}=\\frac{1}{n}\\sum x_i$). Keep headings, question numbers and "
              "tables (as markdown tables). If a word is unreadable write [unclear]. Do NOT solve, explain or add "
              "anything. Output only the transcription.")


@st.cache_data(ttl=3600, show_spinner=False)
def vision_models(api_key: str) -> list:
    """Vision-capable models this key can use, best first (falls back to the known list)."""
    try:
        ids = {m.id for m in Groq(api_key=api_key).models.list().data}
    except Exception:
        ids = set()
    found = [m for m in VISION_CANDIDATES if m in ids]
    found += sorted(m for m in ids if m not in found and re.search(r"vision|llama-4|qwen3\.\d+-\d+b|-vl", m.lower()))
    return found or VISION_CANDIDATES


def image_to_b64(data: bytes, max_side: int = 1600) -> str:
    """Shrink/convert an image to a compact JPEG (base64) suitable for the vision API."""
    import base64
    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def pdf_page_images(data: bytes, page_numbers: list) -> list:
    """Render chosen PDF pages (0-based) to PNG bytes with pypdfium2 (free, no system install)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    out = []
    for i in page_numbers:
        if 0 <= i < len(pdf):
            pil = pdf[i].render(scale=2).to_pil()
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            out.append(buf.getvalue())
    return out


def ocr_image(data: bytes) -> str:
    """Read one page image with the first vision model that works."""
    key = st.session_state.get("groq_key", "")
    if not key:
        raise RuntimeError("Add your Groq API key in the sidebar to use AI features.")
    client = Groq(api_key=key, max_retries=3)
    b64 = image_to_b64(data)
    content = [{"type": "text", "text": OCR_PROMPT},
               {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]
    last = None
    models = vision_models(key)
    preferred = st.session_state.get("vision_model")
    if preferred in models:
        models = [preferred] + [m for m in models if m != preferred]
    for model in models:
        for extra in ({"reasoning_effort": "none"}, {}):
            try:
                resp = client.chat.completions.create(model=model, messages=[{"role": "user", "content": content}],
                                                      temperature=0, max_tokens=4000, **extra)
                text = resp.choices[0].message.content or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                st.session_state.vision_model = model
                return text
            except Exception as e:
                last = e
                low = str(e).lower()
                if "reasoning" in low and extra:
                    continue  # this model doesn't accept reasoning_effort: retry without it
                if "401" in str(e) or "invalid api key" in low or "429" in str(e) or "rate limit" in low:
                    raise
                break  # try the next model
    raise RuntimeError(f"No vision model could read the image ({str(last)[:150]}).")


def ocr_many(images: list, labels: list) -> list:
    """OCR a list of images with a progress bar. Returns [(label, text)]."""
    pages = []
    bar = st.progress(0.0, text="Reading pages with AI…")
    for i, (img, label) in enumerate(zip(images, labels)):
        bar.progress(i / len(images), text=f"Reading {label} ({i + 1} of {len(images)})…")
        pages.append((label, ocr_image(img)))
    bar.progress(1.0, text="All pages read.")
    return pages


def lang_rule() -> str:
    if st.session_state.get("language") == "Roman Urdu":
        return ("Write every explanation in simple Roman Urdu (Urdu written with English letters). "
                "Keep math terms, formulas and LaTeX in English.")
    return "Write explanations in simple, clear English for undergraduate students."


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            raise ValueError("The AI did not return valid JSON. Please try again or choose another model.")
        return json.loads(m.group(0))


MATH_RULE = ("\nFORMATTING RULE: in every text field, put ALL math inside dollar signs, e.g. "
             "$\\mu_{\\bar{x}} = \\mu$ or $\\sigma^2/n$. Never write a LaTeX command outside $...$. "
             "Fields named math, latex or final_latex hold LaTeX WITHOUT dollar signs.")


def llm_json(system: str, user: str, temperature: float = 0.3, max_tokens: int = 6000) -> dict:
    key = st.session_state.get("groq_key", "")
    if not key:
        raise RuntimeError("Add your Groq API key in the sidebar to use AI features.")
    client = Groq(api_key=key, max_retries=4)
    messages = [
        {"role": "system", "content": system + "\n" + lang_rule() + MATH_RULE + "\nReturn ONLY valid JSON."},
        {"role": "user", "content": user},
    ]
    kwargs = dict(model=st.session_state.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    try:
        resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except Exception as e:
        if "response_format" not in str(e).lower() and "json" not in str(e).lower():
            raise
        resp = client.chat.completions.create(**kwargs)
    return fix_math_all(_parse_json(resp.choices[0].message.content))


def ai_error(e: Exception) -> str:
    msg, low = str(e), str(e).lower()
    if "groq api key" in low:
        return msg
    if "401" in msg or "invalid api key" in low:
        return "Groq rejected the API key. Check GROQ_API_KEY (it starts with gsk_)."
    if "429" in msg or "rate limit" in low:
        return "Groq's free-tier limit was reached. Wait a minute, or pick llama-3.1-8b-instant in the sidebar."
    if "model" in low and ("not found" in low or "decommissioned" in low or "does not exist" in low):
        return "That model is not available any more. Pick another model in the sidebar."
    return f"Something went wrong: {msg[:400]}"


# --------------------------------------------------------------------------- #
# Math display helpers
# --------------------------------------------------------------------------- #
def clean_latex(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"^\$+|\$+$", "", s)
    s = re.sub(r"^\\\[|\\\]$", "", s)
    s = re.sub(r"^\\\(|\\\)$", "", s)
    return s.strip()


def show_latex(s: str) -> None:
    s = clean_latex(s)
    if s:
        try:
            st.latex(s)
        except Exception:
            st.code(s)


# --------------------------------------------------------------------------- #
# 🔊 Voice tutor: reads explanations aloud with the browser's free built-in voice
# --------------------------------------------------------------------------- #
import streamlit.components.v1 as components  # noqa: E402

_SPOKEN_WORDS = {
    "int": " the integral of ", "iint": " the double integral of ", "sum": " the sum of ", "prod": " the product of ",
    "lim": " the limit ", "to": " tends to ", "infty": " infinity ", "leq": " is less than or equal to ",
    "le": " is less than or equal to ", "geq": " is greater than or equal to ", "ge": " is greater than or equal to ",
    "neq": " is not equal to ", "ne": " is not equal to ", "approx": " is approximately ", "pm": " plus or minus ",
    "times": " times ", "cdot": " times ", "div": " divided by ", "sin": " sine ", "cos": " cosine ",
    "tan": " tan ", "sec": " sec ", "ln": " natural log of ", "log": " log of ", "exp": " e to the ",
    "det": " the determinant of ", "Rightarrow": " which gives ", "implies": " which implies ", "mid": " given ",
    "cap": " intersect ", "cup": " union ", "neg": " not ", "land": " and ", "lor": " or ", "in": " in ",
    "partial": " partial ", "nabla": " gradient ", "equiv": " is equivalent to ", "therefore": " therefore ",
    "sim": " follows ", "dots": " and so on ", "ldots": " and so on ", "cdots": " and so on ",
    "alpha": " alpha ", "beta": " beta ", "gamma": " gamma ", "delta": " delta ", "Delta": " delta ",
    "theta": " theta ", "lambda": " lambda ", "mu": " mu ", "sigma": " sigma ", "Sigma": " sigma ",
    "pi": " pi ", "rho": " rho ", "epsilon": " epsilon ", "phi": " phi ", "Phi": " phi ", "chi": " chi ",
    "omega": " omega ", "tau": " tau ", "hat": "", "bar": "",
}


def math_to_words(m: str) -> str:
    """Turn LaTeX / math notation into words a voice can read."""
    t = str(m or "").replace("\\\\", " next row ")
    t = re.sub(r"\\(left|right|big|Big|bigg|displaystyle|limits)", "", t)
    t = re.sub(r"\\[,;:! ]|\\q?quad", " ", t)
    t = re.sub(r"\\(text|mathrm|mathbf|mathit|operatorname|textbf)\{([^{}]*)\}", r" \2 ", t)
    t = re.sub(r"\\begin\{[a-z]*matrix\}(.*?)\\end\{[a-z]*matrix\}", r" the matrix \1 ", t, flags=re.S)
    t = re.sub(r"\\[dt]frac", r"\\frac", t)
    lim = r"(?:\{([^{}]*)\}|([^\s{}\\^_]+))"
    t = re.sub(r"\\int\s*_" + lim + r"\s*\^" + lim, lambda m: f" the integral from {m.group(1) or m.group(2)} to {m.group(3) or m.group(4)} of ", t)
    t = re.sub(r"\\sum\s*_" + lim + r"\s*\^" + lim, lambda m: f" the sum from {m.group(1) or m.group(2)} to {m.group(3) or m.group(4)} of ", t)
    t = re.sub(r"\\prod\s*_" + lim + r"\s*\^" + lim, lambda m: f" the product from {m.group(1) or m.group(2)} to {m.group(3) or m.group(4)} of ", t)
    t = re.sub(r"\\lim\s*_" + lim, lambda m: f" the limit as {m.group(1) or m.group(2)} of ", t)
    t = re.sub(r"\)\s*\(", ") times (", t)
    t = re.sub(r"(\d)\s*\(", r"\1 times (", t)
    t = re.sub(r"(\\binom\{[^{}]*\}\{[^{}]*\})\s*\(", r"\1 times (", t)
    for _ in range(4):  # innermost first, a few levels deep
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r" (\1) over (\2) ", t)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", r" the square root of (\1) ", t)
        t = re.sub(r"\\binom\{([^{}]*)\}\{([^{}]*)\}", r" \1 choose \2 ", t)
        t = re.sub(r"\\(bar|overline)\{([^{}]*)\}", r" \2 bar ", t)
        t = re.sub(r"\\hat\{([^{}]*)\}", r" \1 hat ", t)
        t = re.sub(r"\^\{?\s*2\s*\}?(?![0-9])", " squared ", t)
        t = re.sub(r"\^\{?\s*3\s*\}?(?![0-9])", " cubed ", t)
        t = re.sub(r"\^\{([^{}]*)\}", r" to the power \1 ", t)
        t = re.sub(r"_\{([^{}]*)\}", r" sub \1 ", t)
    t = re.sub(r"\^(\\?\w)", r" to the power \1 ", t)
    t = re.sub(r"_(\w)", r" sub \1 ", t)
    t = re.sub(r"\\([A-Za-z]+)", lambda mm: _SPOKEN_WORDS.get(mm.group(1), " " + mm.group(1) + " "), t)
    t = t.replace("\\\\", " next row ").replace("&", " , ")
    t = (t.replace("<=", " is less than or equal to ").replace(">=", " is greater than or equal to ")
          .replace("≤", " is less than or equal to ").replace("≥", " is greater than or equal to ")
          .replace("≈", " is approximately ").replace("≠", " is not equal to "))
    t = t.replace("=", " equals ").replace("<", " is less than ").replace(">", " is greater than ")
    t = t.replace("+", " plus ").replace("*", " times ").replace("/", " over ").replace("|", " given ")
    t = re.sub(r"(?<=[\w)\s])[-−](?=[\s\w(.])", " minus ", t)
    t = re.sub(r"^\s*[-−]", " minus ", t)
    t = t.replace("%", " percent ").replace("'", " prime ")
    t = re.sub(r"[{}$\\]", " ", t)
    t = re.sub(r"\(\s*([\w.]+)\s*\)", r" \1 ", t)  # (x) -> x
    return re.sub(r"\s+", " ", t).strip()


def speakable(text: str) -> str:
    """Plain text with inline $math$ turned into words; markdown removed."""
    t = str(text or "")
    t = re.sub(r"\$\$(.+?)\$\$", lambda m: " " + math_to_words(m.group(1)) + " ", t, flags=re.S)
    t = re.sub(r"\$(.+?)\$", lambda m: " " + math_to_words(m.group(1)) + " ", t, flags=re.S)
    t = re.sub(r"[*_`#>]", "", t)
    t = t.replace("→", " gives ").replace("✅", "").replace("❌", "")
    return re.sub(r"\s+", " ", t).strip()


def voice_player(items: list, key: str, title: str = "Listen to the explanation") -> None:
    """items: list of (label, text-to-speak). Renders Play all / Pause / Stop / Prev / Next / speed
    and a play button per step. Uses window.speechSynthesis — free, no key, runs in the browser."""
    items = [(str(a), str(b)) for a, b in items if str(b or "").strip()]
    if not items:
        return
    roman_urdu = st.session_state.get("language") == "Roman Urdu"
    data = json.dumps([{"label": a, "text": b} for a, b in items]).replace("</", "<\\/")
    pref = json.dumps(["en-PK", "en-IN", "en-GB", "en-US", "en"] if roman_urdu else ["en-US", "en-GB", "en-IN", "en"])
    rows = min(len(items), 6)
    height = 112 + 31 * rows
    components.html(f"""
<div id="vp" style="font-family:'Source Sans Pro',Arial,sans-serif;border:1px solid #d6e2f0;border-radius:10px;
     padding:10px 12px;background:#f5f9ff;color:#1a202c;font-size:14px">
  <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
    <b style="margin-right:6px">🔊 {html.escape(title)}</b>
    <button id="play">▶ Play all</button><button id="pause">⏸ Pause</button><button id="stop">⏹ Stop</button>
    <button id="prev">⏮</button><button id="next">⏭</button>
    <label style="margin-left:6px">Speed <select id="rate"><option value="0.8">Slow</option>
      <option value="1" selected>Normal</option><option value="1.2">Fast</option></select></label>
    <span id="status" style="margin-left:auto;color:#2b6cb0"></span>
  </div>
  <div id="list" style="margin-top:8px;max-height:{31 * rows + 4}px;overflow-y:auto"></div>
</div>
<style>
 #vp button{{border:1px solid #b7c9e2;background:#fff;border-radius:6px;padding:3px 8px;cursor:pointer;font-size:13px}}
 #vp button:hover{{background:#e6efff}}
 .row{{display:flex;gap:8px;align-items:center;padding:3px 6px;border-radius:6px;white-space:nowrap;overflow:hidden}}
 .row.on{{background:#dbe8ff;font-weight:600}}
 .row span{{overflow:hidden;text-overflow:ellipsis}}
</style>
<script>
const items = {data};
const pref = {pref};
const synth = window.speechSynthesis;
let cur = 0, chain = false;
const $ = id => document.getElementById(id);
function voice() {{
  if (!synth) return null;
  const vs = synth.getVoices();
  for (const p of pref) {{ const v = vs.find(v => v.lang && v.lang.replace('_','-').startsWith(p)); if (v) return v; }}
  return null;
}}
function render() {{
  $('list').innerHTML = '';
  items.forEach((it, k) => {{
    const r = document.createElement('div'); r.className = 'row' + (k === cur ? ' on' : '');
    const b = document.createElement('button'); b.textContent = '▶'; b.title = 'Play this step';
    b.onclick = () => speak(k, false);
    const s = document.createElement('span'); s.textContent = it.label + ': ' + it.text;
    r.appendChild(b); r.appendChild(s); $('list').appendChild(r);
  }});
}}
function speak(k, all) {{
  if (!synth) {{ $('status').textContent = 'Voice is not supported in this browser'; return; }}
  synth.cancel(); cur = k; chain = all; render(); $('pause').textContent = '⏸ Pause';
  const u = new SpeechSynthesisUtterance(items[k].label + '. ' + items[k].text);
  u.rate = parseFloat($('rate').value); const v = voice(); if (v) {{ u.voice = v; u.lang = v.lang; }}
  u.onend = () => {{ if (chain && cur < items.length - 1) speak(cur + 1, true); else $('status').textContent = 'Done'; }};
  $('status').textContent = 'Speaking ' + items[k].label;
  synth.speak(u);
  setTimeout(() => {{ if (!synth.speaking && !synth.pending && synth.getVoices().length === 0)
      $('status').textContent = 'No voice found on this device. Try Chrome or Edge, or turn up the volume.'; }}, 1500);
}}
$('play').onclick = () => speak(0, true);
$('pause').onclick = () => {{ if (!synth) return; if (synth.paused) {{ synth.resume(); $('pause').textContent = '⏸ Pause'; }}
                              else {{ synth.pause(); $('pause').textContent = '⏯ Resume'; }} }};
$('stop').onclick = () => {{ if (synth) synth.cancel(); chain = false; $('pause').textContent = '⏸ Pause'; $('status').textContent = 'Stopped'; }};
$('prev').onclick = () => speak(Math.max(0, cur - 1), false);
$('next').onclick = () => speak(Math.min(items.length - 1, cur + 1), false);
if (synth && synth.onvoiceschanged !== undefined) synth.onvoiceschanged = () => {{}};
window.addEventListener('pagehide', () => synth && synth.cancel());
render();
</script>""", height=height)


# --------------------------------------------------------------------------- #
# Repair AI text where LaTeX was written without $...$ (so it shows as code)
# --------------------------------------------------------------------------- #
_MATHY = re.compile(r"\\[A-Za-z]+|[\^_]\{|[A-Za-z0-9)\]}][\^_][A-Za-z0-9({\\]")
_OPS = {"=", "+", "-", "−", "<", ">", "≤", "≥", "\\le", "\\ge", "\\approx", "\\times", "\\cdot", "/"}


def _is_math_token(tok: str) -> bool:
    core = tok.strip(".,;:!?")
    if re.search(r"\\[A-Za-z]+|[\^_]\{", core):
        return True
    if re.search(r"[A-Za-z0-9)\]}][\^_][A-Za-z0-9({]", core):
        return len(core) <= 10 and not re.search(r"[A-Za-z]{3,}_|_[A-Za-z]{3,}", core)
    return False


def _simple(tok: str) -> bool:
    core = tok.rstrip(".,;:!?")
    return (len(core) <= 12 and bool(re.fullmatch(r"[A-Za-z0-9.()/+\-−*]+", core))
            and core.count("(") == core.count(")") and not re.fullmatch(r"[A-Za-z]{3,}", core))


def _wrap_run(tokens: list) -> str:
    text = " ".join(tokens)
    m = re.match(r"^(.*?)([.,;:!?]*)$", text, flags=re.S)
    core, tail = (m.group(1), m.group(2)) if m else (text, "")
    return f"${core}${tail}" if core.strip() else text


def fix_math(text) -> str:
    """Wrap bare LaTeX in $...$ so Streamlit renders it as math. Text already using $ is left alone."""
    if not isinstance(text, str) or not text or "$" in text or not _MATHY.search(text):
        return text
    toks = [t for t in re.split(r"\s+", text) if t]
    flags = [_is_math_token(t) for t in toks]
    if not any(flags):
        return text
    changed = True
    while changed:  # grow math runs over operators and the short values next to them
        changed = False
        for i, t in enumerate(toks):
            if flags[i]:
                continue
            left = i > 0 and flags[i - 1]
            right = i + 1 < len(toks) and flags[i + 1]
            if t in _OPS and (left or right):
                flags[i] = changed = True
            elif _simple(t) and ((left and (toks[i - 1] in _OPS or toks[i - 1].rstrip(".,;:").endswith(("=", "+", "-"))))
                                 or (right and toks[i + 1] in _OPS)):
                flags[i] = changed = True
    out, run = [], []
    for t, f in zip(toks, flags):
        if f:
            run.append(t)
            if re.search(r"[.,;:!?]$", t):
                out.append(_wrap_run(run))
                run = []
        else:
            if run:
                out.append(_wrap_run(run))
                run = []
            out.append(t)
    if run:
        out.append(_wrap_run(run))
    return " ".join(out)


_RAW_KEYS = {"math", "latex", "final_latex", "verify", "teach", "say", "intro_teach", "outro_teach",
             "intro", "outro", "expected", "expression", "matrix"}


def fix_math_all(obj, key: str = ""):
    """Apply fix_math to every display string in an AI reply (skips LaTeX-only and voice fields)."""
    if key in _RAW_KEYS:
        return obj
    if isinstance(obj, str):
        return fix_math(obj)
    if isinstance(obj, list):
        return [fix_math_all(x, key) for x in obj]
    if isinstance(obj, dict):
        return {k: fix_math_all(v, k) for k, v in obj.items()}
    return obj


def plain_label(text: str, n: int = 90) -> str:
    """Short plain-text label (for expander titles) with math turned into words."""
    t = speakable(fix_math(text))
    return t if len(t) <= n else t[: n - 1].rsplit(" ", 1)[0] + "…"


# --------------------------------------------------------------------------- #
# Safe SymPy parsing + verification engine
# --------------------------------------------------------------------------- #
_SAFE_RE = re.compile(r"^[0-9A-Za-z+\-*/^().,\s=<>!]*$")
_BANNED = {"import", "exec", "eval", "open", "lambda", "globals", "locals", "getattr", "setattr",
           "compile", "input", "os", "sys", "subprocess", "class", "builtins", "file", "write", "read"}
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_LOCALS = {
    **{n: getattr(sp, n) for n in [
        "sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh",
        "exp", "log", "sqrt", "Abs", "factorial", "binomial", "pi", "E", "I", "oo", "floor", "ceiling"]},
    "ln": sp.log, "abs": sp.Abs, "e": sp.E, "inf": sp.oo, "infinity": sp.oo, "arcsin": sp.asin,
    "arccos": sp.acos, "arctan": sp.atan,
}
_GLOBALS = {"__builtins__": {}, **{n: getattr(sp, n) for n in
                                   ["Integer", "Float", "Rational", "Symbol", "Function", "I", "pi", "E", "oo"]}}
_POOL = cf.ThreadPoolExecutor(max_workers=2)


def safe_sympify(s) -> sp.Expr:
    if isinstance(s, (int, float)):
        return sp.nsimplify(s) if float(s).is_integer() else sp.Float(s)
    s = str(s).strip().replace("**", "^")
    if not s or len(s) > 300 or not _SAFE_RE.match(s) or re.search(r"[A-Za-z]\s*\.", s):
        raise ValueError(f"Unsupported expression: {s[:60]}")
    if set(w.lower() for w in re.findall(r"[A-Za-z]+", s)) & _BANNED:
        raise ValueError("Unsupported expression")
    return parse_expr(s, local_dict=dict(_LOCALS), global_dict=dict(_GLOBALS), transformations=_TRANSFORMS)


def _num(v) -> float:
    return float(sp.N(safe_sympify(v)))


def _opt_num(v):
    if v is None or str(v).strip().lower() in ("", "none", "null"):
        return None
    if str(v).strip().lower() in ("-oo", "-inf", "-infinity"):
        return -np.inf
    if str(v).strip().lower() in ("oo", "inf", "infinity", "+oo"):
        return np.inf
    return _num(v)


def _compute(spec: dict):
    op = str(spec.get("operation", "none")).lower().strip()
    var_name = str(spec.get("variable") or "x").strip()
    if not re.fullmatch(r"[a-z]", var_name):
        var_name = "x"
    v = sp.Symbol(var_name)
    expr = lambda: safe_sympify(spec.get("expression", ""))

    if op == "derivative":
        return sp.simplify(sp.diff(expr(), v, int(spec.get("order") or 1)))
    if op == "integral":
        return sp.simplify(sp.integrate(expr(), v))
    if op == "definite_integral":
        return sp.simplify(sp.integrate(expr(), (v, safe_sympify(spec["lower"]), safe_sympify(spec["upper"]))))
    if op == "limit":
        d = str(spec.get("direction") or "+-")
        d = d if d in ("+", "-") else "+-"
        return sp.limit(expr(), v, safe_sympify(spec.get("point", "0")), d)
    if op == "solve":
        e = str(spec.get("expression", ""))
        if "=" in e:
            lhs, rhs = e.split("=", 1)
            eq = safe_sympify(lhs) - safe_sympify(rhs)
        else:
            eq = safe_sympify(e)
        return sp.solve(eq, v)
    if op in ("simplify", "evaluate"):
        r = sp.simplify(expr())
        return sp.N(r) if op == "evaluate" and r.is_number else r
    if op in ("determinant", "inverse", "eigenvalues", "rank", "transpose", "rref"):
        M = sp.Matrix([[safe_sympify(c) for c in row] for row in spec.get("matrix", [])])
        if op == "determinant":
            return sp.simplify(M.det())
        if op == "inverse":
            return sp.simplify(M.inv())
        if op == "eigenvalues":
            return M.eigenvals()
        if op == "rank":
            return sp.Integer(M.rank())
        if op == "transpose":
            return M.T
        return M.rref()[0]
    if op in ("binomial_pmf", "binomial_cdf"):
        n, p, k = int(_num(spec["n"])), _num(spec["p"]), int(_num(spec["k"]))
        return sp.Float(stats.binom.pmf(k, n, p) if op.endswith("pmf") else stats.binom.cdf(k, n, p))
    if op in ("poisson_pmf", "poisson_cdf"):
        lam, k = _num(spec.get("lam", spec.get("lambda"))), int(_num(spec["k"]))
        return sp.Float(stats.poisson.pmf(k, lam) if op.endswith("pmf") else stats.poisson.cdf(k, lam))
    if op == "normal_prob":
        mu, sd = _num(spec.get("mean", 0)), _num(spec.get("sd", 1))
        a, b = _opt_num(spec.get("a")), _opt_num(spec.get("b"))
        a = -np.inf if a is None else a
        b = np.inf if b is None else b
        return sp.Float(stats.norm.cdf(b, mu, sd) - stats.norm.cdf(a, mu, sd))
    if op == "z_score":
        return sp.Float((_num(spec["x"]) - _num(spec["mean"])) / _num(spec["sd"]))
    if op == "combinations":
        return sp.binomial(int(_num(spec["n"])), int(_num(spec["r"])))
    if op == "permutations":
        n, r = int(_num(spec["n"])), int(_num(spec["r"]))
        return sp.factorial(n) / sp.factorial(n - r)
    if op in ("mean", "variance", "std", "median"):
        data = np.array([_num(x) for x in spec.get("data", [])], dtype=float)
        if len(data) == 0:
            raise ValueError("No data given")
        ddof = 1 if spec.get("sample", True) not in (False, "false", "False", 0) else 0
        if op == "mean":
            return sp.Float(data.mean())
        if op == "median":
            return sp.Float(np.median(data))
        val = data.var(ddof=ddof) if op == "variance" else data.std(ddof=ddof)
        return sp.Float(val)
    if op == "expected_value":
        vals = [_num(x) for x in spec.get("values", [])]
        probs = [_num(x) for x in spec.get("probs", [])]
        if len(vals) != len(probs) or not vals:
            raise ValueError("values and probs must have the same length")
        return sp.Float(sum(a * b for a, b in zip(vals, probs)))
    return None


def _flatten(obj) -> list:
    if isinstance(obj, sp.MatrixBase):
        return list(obj)
    if isinstance(obj, dict):
        out = []
        for k, m in obj.items():
            out += [k] * int(m)
        return out
    if isinstance(obj, (list, tuple, set, sp.FiniteSet)):
        out = []
        for o in obj:
            out += _flatten(o)
        return out
    return [obj]


def _close(a, b) -> bool:
    try:
        if sp.simplify(sp.sympify(a) - sp.sympify(b)) == 0:
            return True
    except Exception:
        pass
    try:
        fa, fb = complex(sp.N(a)), complex(sp.N(b))
        return abs(fa - fb) <= 1e-3 * max(1.0, abs(fb)) + 5e-4
    except Exception:
        pass
    try:  # symbolic: compare at a few points
        syms = (sp.sympify(a) - sp.sympify(b)).free_symbols
        if not syms:
            return False
        for val in (0.37, 1.21, 2.53):
            d = complex(sp.N((sp.sympify(a) - sp.sympify(b)).subs({s: val for s in syms})))
            if abs(d) > 1e-6:
                return False
        return True
    except Exception:
        return False


def _parse_expected(expected) -> list:
    if isinstance(expected, (list, tuple)):
        items = _flatten(list(expected))
        return [safe_sympify(i) for i in items]
    s = str(expected).replace("[", " ").replace("]", " ").replace("{", " ").replace("}", " ")
    return [safe_sympify(p) for p in s.split(",") if p.strip()]


def verify(spec: dict | None):
    """Returns (status, message, result_latex). status: verified | mismatch | computed | skipped."""
    if not spec or str(spec.get("operation", "none")).lower() in ("", "none"):
        return "skipped", "This problem type can't be auto-checked yet.", ""
    try:
        result = _POOL.submit(_compute, spec).result(timeout=10)
    except cf.TimeoutError:
        return "skipped", "The checker took too long on this one.", ""
    except Exception as e:
        return "skipped", f"Couldn't auto-check this one ({str(e)[:80]}).", ""
    if result is None:
        return "skipped", "This problem type can't be auto-checked yet.", ""
    try:
        shown = sp.Float(result, 6) if isinstance(result, (float, sp.Float)) else result
        res_latex = sp.latex(shown)
    except Exception:
        res_latex = str(result)
    expected = spec.get("expected")
    if expected in (None, "", []):
        return "computed", "Computed independently with SymPy/SciPy.", res_latex
    try:
        exp_vals = _parse_expected(expected)
        op = str(spec.get("operation")).lower()
        if op == "integral":
            v = sp.Symbol(str(spec.get("variable") or "x"))
            integrand = safe_sympify(spec.get("expression", ""))
            ok = len(exp_vals) == 1 and _close(sp.diff(exp_vals[0], v), integrand)
        else:
            got = _flatten(result)
            if len(got) != len(exp_vals):
                ok = False
            elif op in ("inverse", "transpose", "rref"):
                ok = all(_close(a, b) for a, b in zip(got, exp_vals))
            else:
                remaining = list(exp_vals)
                ok = True
                for g in got:
                    idx = next((i for i, e in enumerate(remaining) if _close(g, e)), None)
                    if idx is None:
                        ok = False
                        break
                    remaining.pop(idx)
    except Exception:
        return "computed", "Computed independently with SymPy/SciPy.", res_latex
    if ok:
        return "verified", "Answer verified with SymPy/SciPy.", res_latex
    return "mismatch", "The checker got a different answer. Trust the checker's result below.", res_latex


def show_verification(spec) -> None:
    status, msg, res = verify(spec)
    if status == "verified":
        st.success(f"✅ {msg}")
        if res:
            show_latex(res)
    elif status == "mismatch":
        st.warning(f"⚠️ {msg}")
        show_latex(res)
    elif status == "computed":
        st.info(f"🧮 {msg}")
        show_latex(res)
    else:
        st.caption(f"ℹ️ {msg}")


# --------------------------------------------------------------------------- #
# Quiz rendering (shared by Study Pack and Exam Mode)
# --------------------------------------------------------------------------- #
QUIZ_SYSTEM = """[task:quiz] You write multiple-choice questions for BS Computing students in
Calculus, Linear Algebra, Discrete Math, Probability and Statistics.
Return JSON: {"questions": [{"question": "...", "options": ["...","...","...","..."],
"answer_index": 0, "explanation": "...", "topic": "short topic name"}]}
Rules: exactly 4 options, exactly one correct; plausible distractors based on common
mistakes; put math inside $...$ in questions and explanations; keep options short
(plain text or $...$). Explanations show the key step. Mix conceptual and numerical
questions. Double-check every answer."""


def clean_questions(raw: dict) -> list:
    out = []
    for q in raw.get("questions", []) if isinstance(raw, dict) else []:
        opts = [str(o) for o in q.get("options", [])][:4]
        try:
            ans = int(q.get("answer_index", -1))
        except (TypeError, ValueError):
            continue
        if len(opts) != 4 or not 0 <= ans < 4 or not str(q.get("question", "")).strip():
            continue
        order = list(range(4))
        random.shuffle(order)  # avoid "answer is always A"
        out.append({
            "question": str(q["question"]),
            "options": [opts[i] for i in order],
            "answer_index": order.index(ans),
            "explanation": str(q.get("explanation", "")),
            "topic": str(q.get("topic", "General")).strip() or "General",
        })
    return out


def generate_quiz(context: str, n: int, difficulty: str) -> list:
    raw = llm_json(QUIZ_SYSTEM, f"Make {n} {difficulty} questions.\n\nMaterial / topics:\n{context[:9000]}", 0.5)
    qs = clean_questions(raw)
    if not qs:
        raise ValueError("The AI returned no usable questions. Please try again.")
    return qs[:n]


def render_quiz(qs: list, key: str, source: str, late_check=None) -> None:
    res_key = f"{key}_result"
    with st.form(f"{key}_form"):
        for i, q in enumerate(qs):
            st.markdown(f"**Q{i + 1}.** {q['question']}")
            st.radio(f"Answer {i + 1}", list(range(4)), index=None, key=f"{key}_q{i}",
                     format_func=lambda j, o=q["options"]: f"{'ABCD'[j]}. {o[j]}", label_visibility="collapsed")
        submitted = st.form_submit_button("Submit answers", type="primary")
    if submitted:
        picks = [st.session_state.get(f"{key}_q{i}") for i in range(len(qs))]
        correct = [p == q["answer_index"] for p, q in zip(picks, qs)]
        wrong_topics = sorted({q["topic"] for q, c in zip(qs, correct) if not c})
        late = late_check() if late_check else 0
        st.session_state[res_key] = {"picks": picks, "correct": correct, "weak": wrong_topics, "late": late}
        st.session_state.quiz_history.append({
            "when": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "source": source,
            "score": sum(correct), "total": len(qs), "percent": round(100 * sum(correct) / len(qs)),
        })
        for t in wrong_topics:
            if t not in st.session_state.weak_topics:
                st.session_state.weak_topics.append(t)
    res = st.session_state.get(res_key)
    if not res:
        return
    score, total = sum(res["correct"]), len(qs)
    pct = round(100 * score / total)
    (st.success if pct >= 70 else st.warning if pct >= 40 else st.error)(f"Score: {score}/{total} ({pct}%)")
    if res.get("late"):
        st.caption(f"Submitted {res['late']} minute(s) after the time limit.")
    if res["weak"]:
        st.markdown("**Topics to revise:** " + ", ".join(res["weak"]))
    for i, q in enumerate(qs):
        pick = res["picks"][i]
        icon = "✅" if res["correct"][i] else "❌"
        with st.expander(f"{icon} Q{i + 1}: correct answer {'ABCD'[q['answer_index']]}"):
            st.markdown(q["question"])
            st.markdown(f"Your answer: **{'ABCD'[pick] + '. ' + q['options'][pick] if pick is not None else 'not answered'}**")
            st.markdown(f"Correct: **{'ABCD'[q['answer_index']]}. {q['options'][q['answer_index']]}**")
            st.markdown(q["explanation"])


# --------------------------------------------------------------------------- #
# Formula library (math + statistics)
# --------------------------------------------------------------------------- #
F = lambda name, latex, meaning, example="": {"name": name, "latex": latex, "meaning": meaning, "example": example}
FORMULAS = {
    "Calculus": [
        F("Power rule", r"\frac{d}{dx}x^{n} = n\,x^{n-1}", "Derivative of a power.", r"$\frac{d}{dx}x^3 = 3x^2$"),
        F("Product rule", r"(uv)' = u'v + uv'", "Derivative of a product.", r"$(x\sin x)' = \sin x + x\cos x$"),
        F("Quotient rule", r"\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^{2}}", "Derivative of a fraction."),
        F("Chain rule", r"\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x)", "Derivative of a function inside a function.", r"$\frac{d}{dx}\sin(x^2) = 2x\cos(x^2)$"),
        F("Exp & log derivatives", r"(e^{x})' = e^{x},\qquad (\ln x)' = \frac{1}{x}", "Memorise these."),
        F("Trig derivatives", r"(\sin x)' = \cos x,\qquad (\cos x)' = -\sin x,\qquad (\tan x)' = \sec^{2}x", "Memorise these."),
        F("Power rule (integral)", r"\int x^{n}\,dx = \frac{x^{n+1}}{n+1} + C,\quad n \neq -1", "Antiderivative of a power.", r"$\int x^2dx = \frac{x^3}{3}+C$"),
        F("Integral of 1/x", r"\int \frac{1}{x}\,dx = \ln|x| + C", "The n = −1 case."),
        F("Integration by parts", r"\int u\,dv = uv - \int v\,du", "Use for products like x·eˣ (LIATE to choose u)."),
        F("Fundamental theorem", r"\int_{a}^{b} f(x)\,dx = F(b) - F(a)", "Definite integral using an antiderivative F."),
        F("L'Hôpital's rule", r"\lim_{x\to a}\frac{f(x)}{g(x)} = \lim_{x\to a}\frac{f'(x)}{g'(x)}", "Only for 0/0 or ∞/∞ forms.", r"$\lim_{x\to0}\frac{\sin x}{x} = 1$"),
        F("Taylor series", r"f(x) = \sum_{n=0}^{\infty}\frac{f^{(n)}(a)}{n!}(x-a)^{n}", "Polynomial approximation around a."),
        F("Gradient", r"\nabla f = \left(\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}\right)", "Direction of steepest increase (used in ML)."),
    ],
    "Linear Algebra": [
        F("2×2 determinant", r"\det\begin{pmatrix}a & b\\ c & d\end{pmatrix} = ad - bc", "Zero means the matrix has no inverse."),
        F("2×2 inverse", r"A^{-1} = \frac{1}{ad-bc}\begin{pmatrix}d & -b\\ -c & a\end{pmatrix}", "Swap a,d; negate b,c; divide by det."),
        F("Matrix product", r"(AB)_{ij} = \sum_{k} a_{ik}\,b_{kj}", "Row of A times column of B."),
        F("Transpose / inverse of product", r"(AB)^{T} = B^{T}A^{T},\qquad (AB)^{-1} = B^{-1}A^{-1}", "Order reverses."),
        F("Eigenvalues", r"A\mathbf{v} = \lambda\mathbf{v},\qquad \det(A - \lambda I) = 0", "Solve the characteristic equation for λ."),
        F("Trace & determinant", r"\operatorname{tr}(A) = \sum_i \lambda_i,\qquad \det(A) = \prod_i \lambda_i", "Quick check for eigenvalues."),
        F("Dot product", r"\mathbf{u}\cdot\mathbf{v} = \sum_i u_i v_i = \|\mathbf{u}\|\,\|\mathbf{v}\|\cos\theta", "Zero means perpendicular."),
        F("Vector norm", r"\|\mathbf{v}\| = \sqrt{v_1^{2} + v_2^{2} + \dots + v_n^{2}}", "Length of a vector."),
        F("Rank–nullity", r"\operatorname{rank}(A) + \operatorname{nullity}(A) = n", "n = number of columns."),
        F("Cramer's rule", r"x_i = \frac{\det(A_i)}{\det(A)}", "Aᵢ = A with column i replaced by b."),
    ],
    "Discrete Math": [
        F("Permutations", r"P(n,r) = \frac{n!}{(n-r)!}", "Order matters.", r"$P(5,2) = 20$"),
        F("Combinations", r"\binom{n}{r} = \frac{n!}{r!\,(n-r)!}", "Order does not matter.", r"$\binom{5}{2} = 10$"),
        F("Binomial theorem", r"(x+y)^{n} = \sum_{k=0}^{n}\binom{n}{k}x^{n-k}y^{k}", "Expanding powers."),
        F("Inclusion–exclusion", r"|A\cup B| = |A| + |B| - |A\cap B|", "Avoid double counting."),
        F("Pigeonhole principle", r"\text{at least one box has} \left\lceil \tfrac{n}{k} \right\rceil \text{ items}", "n items into k boxes."),
        F("De Morgan's laws", r"\neg(p\land q) \equiv \neg p \lor \neg q,\qquad \neg(p\lor q) \equiv \neg p \land \neg q", "Negating AND/OR."),
        F("Implication", r"p \to q \;\equiv\; \neg p \lor q \;\equiv\; \neg q \to \neg p", "Contrapositive is equivalent."),
        F("Handshaking lemma", r"\sum_{v\in V}\deg(v) = 2|E|", "Sum of degrees in a graph."),
        F("Tree edges", r"|E| = |V| - 1", "Any tree with |V| vertices."),
        F("Sum of first n integers", r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}", "Proved by induction."),
        F("Geometric series", r"\sum_{i=0}^{n-1} a r^{i} = a\,\frac{1-r^{n}}{1-r},\quad r \neq 1", "Sum of a geometric sequence."),
        F("Power set", r"|\mathcal{P}(A)| = 2^{|A|}", "Number of subsets."),
    ],
    "Probability": [
        F("Classical probability", r"P(A) = \frac{\text{favourable outcomes}}{\text{total outcomes}}", "Equally likely outcomes."),
        F("Complement", r"P(A^{c}) = 1 - P(A)", "'At least one' problems."),
        F("Addition rule", r"P(A\cup B) = P(A) + P(B) - P(A\cap B)", "Either A or B."),
        F("Conditional probability", r"P(A\mid B) = \frac{P(A\cap B)}{P(B)}", "Probability of A given B happened."),
        F("Independence", r"P(A\cap B) = P(A)\,P(B)", "Only if A and B are independent."),
        F("Total probability", r"P(B) = \sum_{i} P(B\mid A_i)\,P(A_i)", "Split by cases."),
        F("Bayes' theorem", r"P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}", "Reverse a conditional (spam filters, tests)."),
        F("Expected value", r"E[X] = \sum_{x} x\,p(x)\qquad E[X] = \int x f(x)\,dx", "Long-run average."),
        F("Variance", r"\operatorname{Var}(X) = E[X^{2}] - (E[X])^{2}", "Spread of a random variable."),
        F("Linear transformation", r"E[aX+b] = aE[X]+b,\qquad \operatorname{Var}(aX+b) = a^{2}\operatorname{Var}(X)", "Adding b doesn't change variance."),
        F("Binomial", r"P(X=k) = \binom{n}{k}p^{k}(1-p)^{n-k},\quad \mu = np,\ \sigma^{2} = np(1-p)", "k successes in n trials."),
        F("Poisson", r"P(X=k) = \frac{e^{-\lambda}\lambda^{k}}{k!},\quad \mu = \sigma^{2} = \lambda", "Counts per time/space."),
        F("Geometric", r"P(X=k) = (1-p)^{k-1}p,\quad \mu = \frac{1}{p}", "Trials until first success."),
        F("Uniform (continuous)", r"f(x) = \frac{1}{b-a},\quad \mu = \frac{a+b}{2},\ \sigma^{2} = \frac{(b-a)^{2}}{12}", "Equally likely on [a, b]."),
        F("Exponential", r"f(x) = \lambda e^{-\lambda x},\quad \mu = \frac{1}{\lambda}", "Waiting times."),
        F("Normal", r"f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-\frac{(x-\mu)^{2}}{2\sigma^{2}}}", "Bell curve."),
        F("Z-score", r"z = \frac{x-\mu}{\sigma}", "How many SDs from the mean.", r"$x=85,\mu=70,\sigma=10 \Rightarrow z=1.5$"),
        F("Empirical rule", r"68\% \text{ within } 1\sigma,\quad 95\% \text{ within } 2\sigma,\quad 99.7\% \text{ within } 3\sigma", "For normal data."),
    ],
    "Statistics": [
        F("Mean", r"\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i", "Average."),
        F("Sample variance", r"s^{2} = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^{2}", "Divide by n−1 for a sample."),
        F("Population variance", r"\sigma^{2} = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^{2}", "Divide by N for a population."),
        F("Standard deviation", r"s = \sqrt{s^{2}}", "Same units as the data."),
        F("IQR & outliers", r"IQR = Q_3 - Q_1,\qquad \text{outlier if } x < Q_1 - 1.5\,IQR \text{ or } x > Q_3 + 1.5\,IQR", "Box-plot rule."),
        F("Coefficient of variation", r"CV = \frac{s}{\bar{x}}\times 100\%", "Compare spread across scales."),
        F("Standard error", r"SE = \frac{\sigma}{\sqrt{n}}", "Spread of the sample mean."),
        F("CI for mean (σ known)", r"\bar{x} \pm z_{\alpha/2}\,\frac{\sigma}{\sqrt{n}}", "z = 1.96 for 95%."),
        F("CI for mean (σ unknown)", r"\bar{x} \pm t_{\alpha/2,\,n-1}\,\frac{s}{\sqrt{n}}", "Use the t table."),
        F("CI for proportion", r"\hat{p} \pm z_{\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}", "Surveys, polls."),
        F("One-sample z test", r"z = \frac{\bar{x}-\mu_0}{\sigma/\sqrt{n}}", "σ known."),
        F("One-sample t test", r"t = \frac{\bar{x}-\mu_0}{s/\sqrt{n}},\quad df = n-1", "σ unknown."),
        F("Two-sample t (Welch)", r"t = \frac{\bar{x}_1-\bar{x}_2}{\sqrt{\frac{s_1^{2}}{n_1}+\frac{s_2^{2}}{n_2}}}", "Compare two group means."),
        F("Chi-square", r"\chi^{2} = \sum\frac{(O-E)^{2}}{E}", "Goodness of fit / independence."),
        F("Sample size (mean)", r"n = \left(\frac{z_{\alpha/2}\,\sigma}{E}\right)^{2}", "E = margin of error."),
        F("Decision rule", r"\text{Reject } H_0 \text{ if } p\text{-value} < \alpha", "Usually α = 0.05."),
        F("Covariance", r"\operatorname{cov}(X,Y) = \frac{1}{n-1}\sum (x_i-\bar{x})(y_i-\bar{y})", "Direction of joint movement."),
        F("Pearson correlation", r"r = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum (x_i-\bar{x})^{2}\,\sum (y_i-\bar{y})^{2}}}", "Between −1 and 1."),
        F("Regression slope & intercept", r"b_1 = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sum (x_i-\bar{x})^{2}},\qquad b_0 = \bar{y} - b_1\bar{x}", r"Line $\hat{y} = b_0 + b_1x$."),
        F("Coefficient of determination", r"R^{2} = 1 - \frac{SS_{res}}{SS_{tot}}", "Share of variation explained."),
    ],
}


def cheat_sheet_html(groups: dict) -> str:
    parts = []
    for subject, items in groups.items():
        if not items:
            continue
        parts.append(f"<h2>{html.escape(subject)}</h2><div class='grid'>")
        for f in items:
            parts.append(
                "<div class='card'><b>" + html.escape(f["name"]) + "</b>"
                f"<div class='m'>$${html.escape(clean_latex(f['latex']))}$$</div>"
                f"<div class='s'>{html.escape(f.get('meaning', ''))}</div></div>"
            )
        parts.append("</div>")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>MathMate AI cheat sheet</title>"
        "<script src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js'></script>"
        "<style>body{font-family:Arial,sans-serif;margin:18px;font-size:12px}h1{font-size:18px;margin:0 0 6px}"
        "h2{font-size:14px;border-bottom:2px solid #2b6cb0;color:#2b6cb0;margin:12px 0 6px}"
        ".grid{columns:2;column-gap:14px}.card{break-inside:avoid;border:1px solid #ddd;border-radius:6px;"
        "padding:6px 8px;margin:0 0 8px}.m{overflow-x:auto}.s{color:#555}"
        "@media print{body{margin:8mm}}</style></head><body>"
        "<h1>MathMate AI — Exam Cheat Sheet</h1><p>Open in a browser and press Ctrl+P to print or save as PDF.</p>"
        + "".join(parts) + "</body></html>"
    )


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
WEIGHT = {"Weak": 3, "Okay": 2, "Strong": 1}


def build_plan(topics: pd.DataFrame, start: dt.date, exam: dt.date, hours: float) -> pd.DataFrame:
    days = (exam - start).days
    if days < 1:
        raise ValueError("The exam date must be after the start date.")
    rows_t = []
    for r in topics.to_dict("records"):
        topic = str(r.get("Topic") or "").strip()
        if topic and topic.lower() != "nan":
            conf = r.get("Confidence") if r.get("Confidence") in WEIGHT else "Okay"
            rows_t.append({"Subject": str(r.get("Subject") or "General"), "Topic": topic, "Confidence": conf})
    if not rows_t:
        raise ValueError("Add at least one topic.")
    rows_t.sort(key=lambda r: -WEIGHT[r["Confidence"]])
    day_min = max(30, int(hours * 60))
    date_of = lambda d: (start + dt.timedelta(days=d)).isoformat()
    plan = []

    def add(d, subj, task, typ, mins):
        plan.append({"Day": d + 1, "Date": date_of(d), "Subject": subj, "Task": task, "Type": typ,
                     "Minutes": int(mins), "Done": False})

    if days == 1:  # exam tomorrow: crash plan for today
        per = max(15, int(day_min * 0.75 / len(rows_t)) // 5 * 5)
        for r in rows_t:
            add(0, r["Subject"], f"Quick revision: {r['Topic']} (key formulas + 2 solved examples)", "Crash revision", per)
        add(0, "All", "Read the Cheat Sheet + short mock test in Exam Mode", "Final prep", max(20, day_min - per * len(rows_t)))
        return pd.DataFrame(plan)

    study_days = days - 1  # the last day before the exam is reserved
    learn_cap = int(day_min * 0.7)
    wsum = sum(WEIGHT[r["Confidence"]] for r in rows_t)
    total = learn_cap * study_days
    alloc = [max(20, int(total * WEIGHT[r["Confidence"]] / wsum) // 5 * 5) for r in rows_t]
    used = [0] * study_days
    first_day = {}
    d = 0
    for r, mins in zip(rows_t, alloc):
        rem = mins
        part = 1
        while rem > 0:
            if d >= study_days:
                d = study_days - 1
                take = rem
            else:
                free = learn_cap - used[d]
                if free < 15:
                    d += 1
                    continue
                take = min(rem, free)
            label = f"Learn: {r['Topic']}" + (f" (part {part})" if take < mins else "")
            add(d, r["Subject"], label + " — notes, solved examples, 5 practice questions", "Learn", take)
            first_day[r["Topic"]] = (d, r["Subject"])  # last learning day
            used[d] += take
            rem -= take
            part += 1
    rev_min = max(15, min(30, (day_min - learn_cap) // 2))
    for topic, (d0, subj) in first_day.items():
        for gap in (1, 3, 7):
            if d0 + gap < study_days:
                add(d0 + gap, subj, f"Revise: {topic} — formulas + 3 quick questions", "Revise", rev_min)
    last = days - 1
    add(last, "All", "Formula revision with the Cheat Sheet", "Final prep", int(day_min * 0.35))
    add(last, "All", "Full mock test in Exam Mode (timed)", "Final prep", int(day_min * 0.4))
    weak = [r["Topic"] for r in rows_t if r["Confidence"] == "Weak"][:3]
    add(last, "All", "Light review of weak topics: " + (", ".join(weak) if weak else "mistakes from mock tests"),
        "Final prep", int(day_min * 0.25))
    order = {"Learn": 0, "Revise": 1, "Crash revision": 0, "Final prep": 2}
    df = pd.DataFrame(plan)
    df["_o"] = df["Type"].map(order)
    return df.sort_values(["Day", "_o"]).drop(columns="_o").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Document reading for Study Pack
# --------------------------------------------------------------------------- #
def extract_pages(name: str, data: bytes) -> list:
    low = name.lower()
    pages = []
    if low.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        for i, p in enumerate(reader.pages):
            try:
                pages.append((f"Page {i + 1}", p.extract_text() or ""))
            except Exception:
                pages.append((f"Page {i + 1}", ""))
    elif low.endswith(".pptx"):
        from pptx import Presentation

        prs = Presentation(io.BytesIO(data))
        for i, slide in enumerate(prs.slides):
            texts = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                    texts.append(shape.text_frame.text)
                if getattr(shape, "has_table", False) and shape.has_table:
                    for row in shape.table.rows:
                        texts.append(" | ".join(c.text for c in row.cells))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                texts.append("Notes: " + slide.notes_slide.notes_text_frame.text)
            pages.append((f"Slide {i + 1}", "\n".join(t for t in texts if t.strip())))
    elif low.endswith((".txt", ".md")):
        pages.append(("Text", data.decode("utf-8", errors="ignore")))
    else:
        raise ValueError("Please upload a .pdf, .pptx or .txt file (save old .ppt files as .pptx or PDF).")
    return pages


def make_chunks(pages: list, size: int = CHUNK_CHARS) -> list:
    chunks, cur = [], ""
    for label, text in pages:
        text = re.sub(r"[ \t]+", " ", text or "").strip()
        if not text:
            continue
        block = f"[{label}]\n{text}\n"
        while len(block) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(block[:size])
            block = block[size:]
        if len(cur) + len(block) > size and cur:
            chunks.append(cur)
            cur = ""
        cur += block
    if cur.strip():
        chunks.append(cur)
    return chunks


STUDY_SYSTEM = """[task:study_chunk] You are an expert tutor for BS Computing students in Calculus,
Linear Algebra, Discrete Mathematics, Probability and Statistics. Read the lecture material
and return JSON:
{"title": "short lecture title",
 "summary": ["5-8 short bullet points"],
 "concepts": [{"term": "...", "explanation": "1-3 simple sentences"}],
 "formulas": [{"name": "...", "latex": "LaTeX without $ signs", "meaning": "when/how to use it"}],
 "examples": [{"problem": "...", "steps": ["step 1", "step 2"], "answer": "..."}],
 "exam_questions": ["likely exam question", "..."]}
Rules: base everything on the material; include every formula that appears, written in
correct LaTeX; give 1-3 worked examples with every step shown (math inside $...$);
give 3-5 likely exam questions. Never invent facts outside the subject of the material."""


def merge_pack(parts: list) -> dict:
    pack = {"title": "", "summary": [], "concepts": [], "formulas": [], "examples": [], "exam_questions": []}
    seen_f, seen_c = set(), set()
    for p in parts:
        if not isinstance(p, dict):
            continue
        pack["title"] = pack["title"] or str(p.get("title", ""))
        pack["summary"] += [str(s) for s in p.get("summary", []) if str(s).strip()]
        for c in p.get("concepts", []):
            if isinstance(c, dict) and c.get("term") and c["term"].lower() not in seen_c:
                seen_c.add(c["term"].lower())
                pack["concepts"].append({"term": str(c["term"]), "explanation": str(c.get("explanation", ""))})
        for f in p.get("formulas", []):
            if isinstance(f, dict) and f.get("latex"):
                k = re.sub(r"\s+", "", clean_latex(f["latex"]))
                if k not in seen_f:
                    seen_f.add(k)
                    pack["formulas"].append({"name": str(f.get("name", "Formula")), "latex": clean_latex(f["latex"]),
                                             "meaning": str(f.get("meaning", ""))})
        for e in p.get("examples", []):
            if isinstance(e, dict) and e.get("problem"):
                steps = e.get("steps", [])
                pack["examples"].append({"problem": str(e["problem"]),
                                         "steps": [str(s) for s in (steps if isinstance(steps, list) else [steps])],
                                         "answer": str(e.get("answer", ""))})
        pack["exam_questions"] += [str(q) for q in p.get("exam_questions", []) if str(q).strip()]
    return pack


def pack_markdown(pack: dict) -> str:
    out = [f"# {pack.get('title') or 'Study Pack'}", "", "## Summary"] + [f"- {s}" for s in pack["summary"]]
    out += ["", "## Key concepts"] + [f"- **{c['term']}**: {c['explanation']}" for c in pack["concepts"]]
    out += ["", "## Formulas"] + [f"- **{f['name']}**: $${f['latex']}$$ — {f['meaning']}" for f in pack["formulas"]]
    out += ["", "## Solved examples"]
    for i, e in enumerate(pack["examples"], 1):
        out += [f"### Example {i}", e["problem"], ""] + [f"{j}. {s}" for j, s in enumerate(e["steps"], 1)]
        out += [f"**Answer:** {e['answer']}", ""]
    if pack.get("more_examples"):
        out += ["## More practice (new problems)"]
        for i, q in enumerate(pack["more_examples"], 1):
            out += [f"### Practice {i} ({q['level']})", q["problem"], ""] + [f"{j}. {s}" for j, s in enumerate(q["steps"], 1)]
            out += [f"**Answer:** {q['answer']}", ""]
    out += ["## Likely exam questions"] + [f"- {q}" for q in pack["exam_questions"]]
    return "\n".join(out)


def best_chunks(question: str, chunks: list, k: int = 3) -> list:
    words = {w for w in re.findall(r"[a-zA-Z]{3,}", question.lower())}
    scored = sorted(chunks, key=lambda c: -sum(c.lower().count(w) for w in words))
    return scored[:k]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["🏠 Home", "📅 Exam Planner", "📂 Study Pack", "🧮 Solver", "📐 Cheat Sheet",
         "🎲 Probability Lab", "📋 Stat Tables", "📊 Stats Lab", "📝 Exam Mode"]

with st.sidebar:
    st.title("🧮 MathMate AI")
    st.caption("Math + Stats exam prep for BS Computing")
    page = st.radio("Go to", PAGES, label_visibility="collapsed", key="nav")
    days_left = (st.session_state.exam_date - dt.date.today()).days
    if days_left >= 0:
        st.metric("Days to exam", days_left)
    st.divider()
    with st.expander("⚙️ Settings", expanded=not cfg("GROQ_API_KEY")):
        key = cfg("GROQ_API_KEY")
        if not key:
            key = st.text_input("Groq API key", type="password", help="Free at console.groq.com/keys").strip()
        else:
            st.caption("Groq key loaded ✅")
        st.session_state.groq_key = key
        st.session_state.model = st.selectbox("AI model", list_models(key) if key else FALLBACK_MODELS)
        st.session_state.language = st.radio("Explanations in", ["English", "Roman Urdu"], horizontal=True)
    with st.expander("💾 Save / load progress"):
        st.caption("Free hosting forgets data on refresh. Download your progress and load it next time.")
        plan_now = st.session_state.plan_current if st.session_state.plan_current is not None else st.session_state.plan
        progress = {
            "version": 1,
            "exam_date": st.session_state.exam_date.isoformat(),
            "start_date": st.session_state.start_date.isoformat(),
            "hours": st.session_state.hours,
            "topics": st.session_state.topics_df.to_dict("records"),
            "plan": plan_now.to_dict("records") if isinstance(plan_now, pd.DataFrame) else None,
            "quiz_history": st.session_state.quiz_history,
            "weak_topics": st.session_state.weak_topics,
            "my_formulas": st.session_state.my_formulas,
        }
        st.download_button("Download progress", json.dumps(progress, indent=1), "mathmate_progress.json", "application/json")
        up = st.file_uploader("Load progress file", type=["json"], key="progress_up")
        if up is not None and st.button("Load it"):
            try:
                d = json.loads(up.getvalue())
                st.session_state.exam_date = dt.date.fromisoformat(d["exam_date"])
                st.session_state.start_date = dt.date.fromisoformat(d.get("start_date", dt.date.today().isoformat()))
                st.session_state.hours = float(d.get("hours", 3))
                st.session_state.topics_df = pd.DataFrame(d["topics"])[["Subject", "Topic", "Confidence"]]
                st.session_state.topics_ver += 1
                st.session_state.plan = pd.DataFrame(d["plan"]) if d.get("plan") else None
                st.session_state.plan_current = None
                st.session_state.plan_ver += 1
                st.session_state.quiz_history = list(d.get("quiz_history", []))
                st.session_state.weak_topics = list(d.get("weak_topics", []))
                st.session_state.my_formulas = list(d.get("my_formulas", []))
                loaded = True
            except Exception as e:
                loaded = False
                st.error(f"That file couldn't be loaded: {e}")
            if loaded:
                st.rerun()

AI_READY = bool(st.session_state.get("groq_key"))


def need_ai() -> bool:
    if not AI_READY:
        st.warning("This page needs a Groq API key. Add it under ⚙️ Settings in the sidebar (free at console.groq.com/keys).")
    return AI_READY


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home():
    st.title("🧮 MathMate AI")
    st.markdown("#### Your exam-prep partner for **Calculus, Linear Algebra, Discrete Math, Probability & Statistics**")
    c1, c2, c3, c4 = st.columns(4)
    dl = (st.session_state.exam_date - dt.date.today()).days
    c1.metric("Days to exam", dl if dl >= 0 else "—")
    plan = st.session_state.plan_current if st.session_state.plan_current is not None else st.session_state.plan
    if isinstance(plan, pd.DataFrame) and len(plan):
        done = plan.loc[plan["Done"].astype(bool), "Minutes"].sum()
        pct = int(100 * done / max(1, plan["Minutes"].sum()))
        c2.metric("Plan completed", f"{pct}%")
    else:
        c2.metric("Plan completed", "No plan yet")
    hist = st.session_state.quiz_history
    c3.metric("Quizzes taken", len(hist))
    c4.metric("Average score", f"{round(sum(h['percent'] for h in hist) / len(hist))}%" if hist else "—")
    if hist:
        fig = go.Figure(go.Scatter(x=list(range(1, len(hist) + 1)), y=[h["percent"] for h in hist], mode="lines+markers"))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Quiz scores",
                          xaxis_title="Attempt", yaxis_title="Score %", yaxis_range=[0, 100])
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, **WIDE)
    if st.session_state.weak_topics:
        st.warning("**Weak topics found in your quizzes:** " + ", ".join(st.session_state.weak_topics))
    if isinstance(plan, pd.DataFrame) and len(plan):
        today = plan[plan["Date"] == dt.date.today().isoformat()]
        if len(today):
            st.subheader("📌 Today's tasks")
            for r in today.to_dict("records"):
                st.markdown(f"{'✅' if r['Done'] else '⬜'} **{r['Subject']}** — {r['Task']} ({r['Minutes']} min)")
    st.subheader("How to use MathMate")
    st.markdown(
        "1. **📅 Exam Planner** — enter your exam date and topics; get a day-by-day plan (weak topics first).\n"
        "2. **📂 Study Pack** — upload lecture slides or a PDF; get summary, formulas, solved examples, **new practice problems in the same style**, quiz and flashcards.\n"
        "3. **🧮 Solver** — solve any math or stats problem step by step, or check *your* working; answers are verified by SymPy/SciPy. Press **▶ Play all** and the 🎓 voice teacher explains every step: why it's done and which rule is used.\n"
        "4. **📐 Cheat Sheet** — every formula in one place; print it before the exam.\n"
        "5. **🎲 Probability Lab** / **📋 Stat Tables** / **📊 Stats Lab** — exact probabilities, printable Z, t, χ² and F tables, hypothesis tests and graphs.\n"
        "6. **📝 Exam Mode** — timed mock test; weak topics go back to your plan.\n\n"
        "💾 Free hosting forgets data on refresh: use **Save / load progress** in the sidebar."
    )


def page_planner():
    st.title("📅 Exam Crunch Planner")
    st.caption("Weak topics get more time and come first. Each topic is revised again after 1, 3 and 7 days. "
               "The day before the exam is kept for formulas and a mock test.")
    c1, c2, c3 = st.columns(3)
    st.session_state.start_date = c1.date_input("Start studying on", st.session_state.start_date)
    st.session_state.exam_date = c2.date_input("Exam date", st.session_state.exam_date)
    st.session_state.hours = c3.number_input("Study hours per day", 0.5, 14.0, float(st.session_state.hours), 0.5)

    st.markdown("**Your topics** — add rows with the ➕ at the bottom of the table; mark how confident you feel.")
    topics = st.data_editor(
        st.session_state.topics_df,
        num_rows="dynamic",
        **WIDE,
        key=f"topics_editor_{st.session_state.topics_ver}",
        column_config={
            "Subject": st.column_config.SelectboxColumn("Subject", options=SUBJECTS + ["Other"], required=True),
            "Topic": st.column_config.TextColumn("Topic", required=True),
            "Confidence": st.column_config.SelectboxColumn("Confidence", options=["Weak", "Okay", "Strong"], required=True),
        },
    )
    if st.session_state.weak_topics:
        missing = [t for t in st.session_state.weak_topics if t not in set(topics["Topic"].astype(str))]
        if missing and st.button(f"➕ Add {len(missing)} weak topic(s) from your quizzes"):
            extra = pd.DataFrame([["Other", t, "Weak"] for t in missing], columns=["Subject", "Topic", "Confidence"])
            st.session_state.topics_df = pd.concat([topics, extra], ignore_index=True)
            st.session_state.topics_ver += 1
            st.rerun()

    if st.button("🗓️ Make my study plan", type="primary"):
        try:
            st.session_state.topics_df = topics.reset_index(drop=True)
            st.session_state.plan = build_plan(topics, st.session_state.start_date, st.session_state.exam_date,
                                               st.session_state.hours)
            st.session_state.plan_current = None
            st.session_state.plan_ver += 1
            st.session_state.topics_ver += 1
            st.rerun()
        except ValueError as e:
            st.error(str(e))

    plan = st.session_state.plan
    if isinstance(plan, pd.DataFrame) and len(plan):
        st.subheader("Your plan")
        st.caption("Tick ✔ Done as you finish each task. Download it to keep your progress.")
        edited = st.data_editor(
            plan, **WIDE, hide_index=True, key=f"plan_editor_{st.session_state.plan_ver}",
            disabled=["Day", "Date", "Subject", "Task", "Type", "Minutes"],
            column_config={"Done": st.column_config.CheckboxColumn("Done"),
                           "Minutes": st.column_config.NumberColumn("Minutes", format="%d min")},
        )
        st.session_state.plan_current = edited
        done = edited.loc[edited["Done"].astype(bool), "Minutes"].sum()
        total = edited["Minutes"].sum()
        st.progress(min(1.0, done / max(1, total)))
        st.caption(f"{int(done)} of {int(total)} minutes done ({int(100 * done / max(1, total))}%).")
        per_day = edited.groupby("Day")["Minutes"].sum()
        fig = go.Figure(go.Bar(x=per_day.index, y=per_day.values))
        fig.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), title="Minutes per day",
                          xaxis_title="Day", yaxis_title="Minutes")
        st.plotly_chart(fig, **WIDE)
        st.download_button("⬇️ Download plan (CSV, opens in Excel)", edited.to_csv(index=False).encode("utf-8"),
                           "study_plan.csv", "text/csv")


SIMILAR_SYSTEM = """[task:similar] You are an experienced exam paper setter for BS Computing courses in
Calculus, Linear Algebra, Discrete Math, Probability and Statistics. You are given worked examples and
notes from the student's own lecture. Write NEW practice problems on the SAME topic(s), in the SAME
style, notation and format as the lecture's examples, but LEVEL.
Each problem must be genuinely new: different numbers and context, and where asked, one extra step or
idea (e.g. combine two rules, add a condition, ask for an interpretation, or work backwards).
Return JSON:
{"problems": [{"topic": "...", "problem": "full question (math in $...$)",
  "what_is_new": "one line: how it differs from / goes beyond the lecture example",
  "steps": ["step 1 with working (math in $...$)", "step 2", "..."],
  "answer": "final answer (math in $...$)",
  "verify": VERIFY}]}
Rules: show every step of the solution; keep it solvable by hand in an exam; do not copy the lecture's
numbers; double-check each answer before returning."""

LEVELS = {
    "Same level as the notes": "at the SAME difficulty as the lecture examples",
    "A little more technical": "a LITTLE MORE TECHNICAL than the lecture examples (one extra step or concept each)",
    "Exam-level challenging": "at a CHALLENGING final-exam level (multi-step, combining ideas)",
}


def generate_similar(pack: dict, chunks: list, n: int, level: str, topic: str) -> list:
    ex = pack.get("examples", [])
    if topic != "All topics":
        chosen = [e for e in ex if topic.lower() in (e["problem"] + " ".join(e["steps"])).lower()] or ex
    else:
        chosen = ex
    ref = "\n\n".join(
        f"EXAMPLE {i}:\n{e['problem']}\nSolution:\n" + "\n".join(e["steps"]) + f"\nAnswer: {e['answer']}"
        for i, e in enumerate(chosen[:4], 1)
    ) or "(no worked examples were found in the notes)"
    notes = "\n---\n".join(best_chunks(topic if topic != "All topics" else pack.get("title", ""), chunks, 2))
    formulas = "\n".join(f"{f['name']}: {f['latex']}" for f in pack.get("formulas", [])[:15])
    user = (f"Write exactly {n} new problems. Topic focus: {topic}.\n\nLECTURE EXAMPLES (copy this style):\n{ref}"
            f"\n\nFORMULAS FROM THE NOTES:\n{formulas}\n\nNOTES EXCERPT:\n{notes[:6000]}")
    system = SIMILAR_SYSTEM.replace("LEVEL", LEVELS[level]).replace("VERIFY", VERIFY_DOC)
    raw = llm_json(system, user, 0.6)
    out = []
    for q in raw.get("problems", []) if isinstance(raw, dict) else []:
        if not isinstance(q, dict) or not str(q.get("problem", "")).strip():
            continue
        steps = q.get("steps", [])
        out.append({
            "topic": str(q.get("topic", topic)), "problem": str(q["problem"]),
            "what_is_new": str(q.get("what_is_new", "")),
            "steps": [str(x) for x in (steps if isinstance(steps, list) else [steps])],
            "answer": str(q.get("answer", "")), "verify": q.get("verify"), "level": level,
        })
    if not out:
        raise ValueError("The AI returned no usable problems. Please try again.")
    return out[:n]


NARRATE_SYSTEM = """[task:narrate] You are a friendly, expert teacher of Calculus, Linear Algebra, Discrete Math,
Probability and Statistics, speaking to a BS Computing student. You get a problem and its written solution
steps. Do NOT just read the steps: EXPLAIN them as you would aloud in class.
Return JSON: {"intro": "2-3 sentences: what kind of problem this is, how to recognise it, and the plan",
 "steps": ["for EACH written step, in order, 2-4 sentences: why we do it, the rule or idea behind it,
            how it follows from the previous step, and what students often get wrong"],
 "outro": "2-3 sentences: what the answer means, a quick sense-check, and the key exam takeaway"}
The "steps" list must have exactly one entry per written step. Plain spoken words only: no symbols,
no LaTeX, no markdown (say 'x squared', 'mu', 'n choose k', 'the integral from 0 to 3')."""


def teacher_items(problem: str, steps: list, answer: str, cache_key: str):
    """Return voice items from the AI teacher's narration if it exists in the cache, else None."""
    n = st.session_state.setdefault("narrations", {}).get(cache_key)
    if not n:
        return None
    items = [("Introduction", speakable(n.get("intro", "")))]
    told = n.get("steps", [])
    for j, s in enumerate(steps, 1):
        items.append((f"Step {j}", speakable(told[j - 1]) if j - 1 < len(told) else speakable(s)))
    items.append(("What it means", speakable(n.get("outro", "")) or speakable(answer)))
    return items


def voice_teacher_block(problem: str, steps: list, answer: str, key: str) -> None:
    """A '🎓 Explain with voice' button; after one AI call, a player that EXPLAINS each step."""
    ck = f"{key}_{zlib.crc32((problem + '|'.join(steps)).encode())}"
    items = teacher_items(problem, steps, answer, ck)
    if items is None:
        slot = st.empty()
        if slot.button("🎓 Explain it to me with voice", key=f"btn_{ck}"):
            slot.empty()
            if need_ai():
                with st.spinner("Your voice teacher is preparing the explanation…"):
                    try:
                        user = (f"PROBLEM:\n{problem}\n\nWRITTEN STEPS:\n"
                                + "\n".join(f"{j}. {x}" for j, x in enumerate(steps, 1)) + f"\n\nANSWER: {answer}")
                        n = llm_json(NARRATE_SYSTEM, user, 0.4)
                        st.session_state.narrations[ck] = n
                        items = teacher_items(problem, steps, answer, ck)
                    except Exception as e:
                        st.error(ai_error(e))
    if items:
        voice_player(items, f"vt_{ck}", "Voice teacher: explains every step")


def more_practice_tab(pack: dict) -> None:
    st.markdown("**New practice problems in the same style as your notes, with full solutions.** "
                "Try each one yourself first, then open the solution.")
    terms = ["All topics"] + [c["term"] for c in pack.get("concepts", [])][:20]
    c1, c2, c3 = st.columns([1, 2, 2])
    n = c1.selectbox("How many", [3, 4], index=1)
    level = c2.selectbox("Difficulty", list(LEVELS), index=1)
    topic = c3.selectbox("Topic", terms)
    if st.button("🆕 Create practice problems", type="primary") and need_ai():
        with st.spinner("Writing new problems in your teacher's style…"):
            try:
                new = generate_similar(pack, st.session_state.study_chunks, n, level, topic)
                pack.setdefault("more_examples", [])
                pack["more_examples"] = new + pack["more_examples"]
                st.session_state.study_pack = pack
            except Exception as e:
                st.error(ai_error(e))
    if pack.get("more_examples") and st.button("🗑️ Clear practice problems"):
        pack["more_examples"] = []
        st.session_state.study_pack = pack
    probs = pack.get("more_examples", [])
    if not probs:
        st.info("Click the button to get new problems. Click again any time for a fresh set.")
        return
    for i, q in enumerate(probs, 1):
        with st.container(border=True):
            st.markdown(f"**Problem {i}** · {q['topic']} · *{q['level']}*")
            st.markdown(q["problem"])
            if q.get("what_is_new"):
                st.caption(f"🔺 What's new: {q['what_is_new']}")
            if st.toggle("Show solution", key=f"sol_{i}_{zlib.crc32(q['problem'].encode())}"):
                for j, s in enumerate(q["steps"], 1):
                    st.markdown(f"**Step {j}.** {s}")
                st.success(f"Answer: {q['answer']}")
                show_verification(q.get("verify"))
                voice_teacher_block(q["problem"], q["steps"], q["answer"], "mp")


def go_to_solver(text: str) -> None:
    """Button callback: open the Solver with this problem already typed in."""
    st.session_state.solver_problem = text
    st.session_state.nav = "🧮 Solver"
    st.session_state.solver_out = None


def build_pack_controls(pages: list, source_name: str) -> None:
    """Show what was read and the Build button, for any input type."""
    text_len = sum(len(t.split("\n\n", 1)[1] if t.startswith("SHORT TOPIC OR QUESTION") else t) for _, t in pages)
    chunks = make_chunks(pages)
    st.success(f"Ready: {len(pages)} page(s) · {text_len:,} characters · {len(chunks)} part(s).")
    with st.expander("👀 See the text MathMate will use"):
        for label, t in pages[:30]:
            st.markdown(f"**{label}**")
            shown = t.split("\n\n", 1)[1] if t.startswith("SHORT TOPIC OR QUESTION") else t
            st.markdown(shown[:3000].replace("\n", "  \n") if shown.strip() else "_(no text)_")
    c1, c2 = st.columns(2)
    if len(chunks) > 1:
        max_parts = c1.slider("Parts to read (more = slower on the free tier)", 1, len(chunks), min(3, len(chunks)))
    else:
        max_parts = 1
        c1.caption("Short material: it will be read in one go.")
    n_quiz = c2.slider("Quiz questions", 3, 10, 5)
    if st.button("✨ Build my study pack", type="primary") and need_ai():
        parts = []
        bar = st.progress(0.0, text="Reading…")
        try:
            for i, ch in enumerate(chunks[:max_parts]):
                bar.progress(i / (max_parts + 1), text=f"Reading part {i + 1} of {max_parts}…")
                parts.append(llm_json(STUDY_SYSTEM, ch))
            pack = merge_pack(parts)
            bar.progress(max_parts / (max_parts + 1), text="Writing your quiz…")
            context = "\n".join(pack["summary"]) + "\n" + "\n".join(
                f"{c['term']}: {c['explanation']}" for c in pack["concepts"]) + "\n" + "\n".join(
                f"{f['name']}: {f['latex']}" for f in pack["formulas"])
            try:
                pack["quiz"] = generate_quiz(context, n_quiz, "exam-level")
            except Exception as qe:
                pack["quiz"] = []
                st.warning(f"Quiz skipped: {ai_error(qe)}")
            pack["source"] = source_name
            st.session_state.study_pack = pack
            st.session_state.study_chunks = chunks
            st.session_state.pop("pack_quiz_result", None)
            for f in pack["formulas"]:
                if f["latex"] not in {m["latex"] for m in st.session_state.my_formulas}:
                    st.session_state.my_formulas.append({**f, "source": source_name})
            bar.progress(1.0, text="Done!")
        except Exception as e:
            bar.empty()
            st.error(ai_error(e))


def page_study_pack():
    st.title("📂 Study Pack from your notes")
    st.caption("Give MathMate your lecture slides, a PDF (typed or scanned), photos of your notes, or just type / "
               "paste text. It builds a summary, key concepts, formulas, solved examples, new practice problems, "
               "a quiz, flashcards and likely exam questions.")
    source = st.radio("How do you want to add your notes?",
                      ["📄 Upload PDF / slides", "📷 Photos of notes", "✍️ Type or paste text"],
                      horizontal=True, key="pack_source")
    ocr_cache = st.session_state.setdefault("ocr_cache", {})
    pages, source_name = None, ""

    if source == "📄 Upload PDF / slides":
        up = st.file_uploader("Upload a file (PDF, PowerPoint .pptx or .txt). Scanned PDFs are OK.",
                              type=["pdf", "pptx", "txt", "md"])
        if up is not None:
            data = up.getvalue()
            try:
                pages = extract_pages(up.name, data)
            except Exception as e:
                st.error(f"Couldn't read the file: {e}")
                pages = None
            if pages is not None and up.name.lower().endswith(".pdf"):
                empty = [i for i, (_, t) in enumerate(pages) if len(t.strip()) < 40]
                fid = f"{up.name}_{zlib.crc32(data)}"
                if empty:
                    scanned = len(empty) == len(pages)
                    if scanned:
                        st.warning(f"🖨️ This PDF looks **scanned** (pictures of pages, {len(pages)} page(s)). "
                                   "MathMate can read it with AI, including handwriting and formulas.")
                    else:
                        st.info(f"{len(empty)} page(s) have no typed text (pictures or scans). MathMate can read them with AI.")
                    limit = st.slider("How many of these pages to read (free tier: keep it small)", 1,
                                      min(20, len(empty)), min(5, len(empty)), key="ocr_limit") if len(empty) > 1 else 1
                    todo = empty[:limit]
                    ck = f"{fid}_{todo}"
                    if ck in ocr_cache:
                        done = dict(ocr_cache[ck])
                        pages = [(lab, done.get(lab, t)) for lab, t in pages]
                        st.success(f"✅ {len(done)} scanned page(s) read with AI.")
                    elif st.button("🔍 Read the scanned pages with AI", type="primary") and need_ai():
                        try:
                            imgs = pdf_page_images(data, todo)
                            res = ocr_many(imgs, [pages[i][0] for i in todo])
                            ocr_cache[ck] = res
                            done = dict(res)
                            pages = [(lab, done.get(lab, t)) for lab, t in pages]
                        except Exception as e:
                            st.error(ai_error(e))
                    if scanned and ck not in ocr_cache:
                        pages = None
            source_name = up.name

    elif source == "📷 Photos of notes":
        st.caption("Clear, well-lit photos work best: one page per photo, taken from straight above.")
        photos = st.file_uploader("Upload photos (JPG / PNG)", type=["jpg", "jpeg", "png", "webp"],
                                  accept_multiple_files=True)
        cam = None
        if st.toggle("📸 Use my camera instead", key="use_cam"):
            cam = st.camera_input("Take a photo of your notes")
        imgs = [(f.name, f.getvalue()) for f in (photos or [])][:12]
        if cam is not None:
            imgs.append(("Camera photo", cam.getvalue()))
        if imgs:
            st.image([d for _, d in imgs][:6], width=150, caption=[n for n, _ in imgs][:6])
            ck = "photos_" + "_".join(str(zlib.crc32(d)) for _, d in imgs)
            if ck in ocr_cache:
                pages = ocr_cache[ck]
            elif st.button(f"🔍 Read {len(imgs)} photo(s) with AI", type="primary") and need_ai():
                try:
                    pages = ocr_many([d for _, d in imgs], [f"Photo {i}" for i in range(1, len(imgs) + 1)])
                    ocr_cache[ck] = pages
                except Exception as e:
                    st.error(ai_error(e))
            source_name = "your photos"

    else:
        title = st.text_input("Topic / title (optional)", placeholder="e.g. Sampling distributions, Chapter 6")
        txt = st.text_area("Type or paste your notes, questions or a past paper", height=260,
                           placeholder="Paste lecture notes or a question set, or just type a topic or one question, "
                                       "e.g. 'find derivative of sin(x)' or 'Bayes theorem'…\n"
                                       "Math can be typed normally, e.g. mean = sum(x)/n, or in LaTeX like $\\bar{x}$.")
        t = txt.strip()
        if len(t) >= 3:
            short = len(t) < 300
            if short:
                st.info("💡 Short text: MathMate will treat it as a **topic or question** and teach it to you: "
                        "explanation, formulas, worked examples (including your question), practice and a quiz.")
                st.button("🧮 Just solve this step by step in Solver (with voice teacher)",
                          on_click=go_to_solver, args=(t,))
                body = ("SHORT TOPIC OR QUESTION FROM THE STUDENT (there are no lecture notes). Teach this topic fully "
                        "as a tutor would: explain it, give the key formulas, and include worked examples. If it is a "
                        "question, the FIRST worked example must solve exactly this question step by step.\n\n" + t)
            else:
                body = t
            pages = [(title.strip() or ("Your question" if short else "Your notes"), body)]
            source_name = title.strip() or (t[:40] + ("…" if len(t) > 40 else "") if short else "your typed notes")

    if pages is not None:
        if sum(len(t.strip()) for _, t in pages) < 3:
            st.error("No readable text found yet. For scanned files or photos, use the AI reading button above.")
        else:
            build_pack_controls(pages, source_name)

    pack = st.session_state.study_pack
    if not pack:
        return
    st.header(pack.get("title") or "Your study pack")
    st.caption(f"From: {pack.get('source', 'your file')} · formulas were added to the Cheat Sheet under “My formulas”.")
    sections = ["📝 Summary", "💡 Concepts", "📐 Formulas", "✍️ Solved examples", "🆕 More practice",
                "❓ Quiz", "🃏 Flashcards", "🎯 Likely exam questions", "💬 Ask your notes"]
    # A remembered selector (instead of st.tabs) so the page stays on the chosen section after any click.
    sec = st.radio("Section", sections, horizontal=True, key="pack_section", label_visibility="collapsed")
    st.divider()
    if sec == sections[0]:
        for s in pack["summary"]:
            st.markdown(f"- {s}")
        voice_player([(f"Point {i}", speakable(x)) for i, x in enumerate(pack["summary"], 1)],
                     "summary_voice", "Listen to the summary")
    if sec == sections[1]:
        for c in pack["concepts"]:
            st.markdown(f"**{c['term']}** — {c['explanation']}")
    if sec == sections[2]:
        if not pack["formulas"]:
            st.info("No formulas found in this material.")
        for f in pack["formulas"]:
            st.markdown(f"**{f['name']}** — {f['meaning']}")
            show_latex(f["latex"])
    if sec == sections[3]:
        for i, e in enumerate(pack["examples"], 1):
            with st.expander(f"Example {i}: {plain_label(e['problem'])}", expanded=i == 1):
                st.markdown(e["problem"])
                for j, s in enumerate(e["steps"], 1):
                    st.markdown(f"**Step {j}.** {s}")
                st.success(f"Answer: {e['answer']}")
                voice_teacher_block(e["problem"], e["steps"], e["answer"], "ex")
    if sec == sections[4]:
        more_practice_tab(pack)
    if sec == sections[5]:
        if pack.get("quiz"):
            render_quiz(pack["quiz"], "pack_quiz", f"Study pack: {pack.get('title', '')}")
        else:
            st.info("No quiz for this pack.")
    if sec == sections[6]:
        cards = [(c["term"], c["explanation"], False) for c in pack["concepts"]] + \
                [(f["name"], f["latex"], True) for f in pack["formulas"]]
        if not cards:
            st.info("No flashcards yet.")
        else:
            idx = st.number_input("Card", 1, len(cards), 1) - 1 if len(cards) > 1 else 0
            st.caption(f"Card {idx + 1} of {len(cards)}")
            front, back, is_math = cards[idx]
            st.markdown(f"### {front}")
            if st.toggle("Show answer", key=f"flip_{idx}"):
                show_latex(back) if is_math else st.markdown(back)
    if sec == sections[7]:
        for q in pack["exam_questions"]:
            st.markdown(f"- {q}")
    if sec == sections[8]:
        st.caption("Answers come only from your uploaded file.")
        with st.form("ask_notes"):
            q = st.text_input("Your question", placeholder="e.g. When do we use the t-test instead of the z-test?")
            ask = st.form_submit_button("Ask")
        if ask and q.strip() and need_ai():
            ctx = "\n---\n".join(best_chunks(q, st.session_state.study_chunks))
            with st.spinner("Looking in your notes…"):
                try:
                    a = llm_json('[task:notes_qa] Answer the student using ONLY the notes. If the notes do not '
                                 'contain the answer, say so and give a short general hint. Return JSON: '
                                 '{"answer": "markdown with $math$", "found_in_notes": true, "where": "page/slide labels"}',
                                 f"NOTES:\n{ctx[:12000]}\n\nQUESTION: {q}")
                    st.markdown(a.get("answer", ""))
                    if a.get("where"):
                        st.caption(f"Found in: {a['where']}")
                    if a.get("found_in_notes") is False:
                        st.caption("⚠️ Not clearly covered in your notes.")
                except Exception as e:
                    st.error(ai_error(e))
    st.download_button("⬇️ Download study pack (Markdown)", pack_markdown(pack).encode("utf-8"), "study_pack.md")


SOLVER_SYSTEM = """[task:solve] You are a patient math & statistics tutor for BS Computing students
(Calculus, Linear Algebra, Discrete Math, Probability, Statistics). Solve the problem step by step.
Return JSON:
{"subject": "...", "topic": "...",
 "steps": [{"explanation": "what we do and why (math inside $...$)", "math": "LaTeX for this step, no $",
            "teach": "VOICE TEACHER: 2-4 spoken sentences that EXPLAIN this step like a teacher in class: why we do it, the rule or idea behind it, how it follows from the previous step, and what to watch out for. Plain spoken words only, no symbols or LaTeX (say 'x squared', 'n choose k')."}],
 "intro_teach": "VOICE TEACHER: 2-3 spoken sentences before the steps: what kind of problem this is, how we recognise it, and the plan / formula we will use and why",
 "outro_teach": "VOICE TEACHER: 2-3 spoken sentences after the answer: what the answer means in words, a quick sense-check, and the one key takeaway for the exam",
 "final_answer": "short text with $math$", "final_latex": "LaTeX, no $",
 "tip": "one exam tip or common mistake",
 "verify": VERIFY}
"""

CHECK_SYSTEM = """[task:check] You are a strict but kind examiner. The student gives a problem and their
own working (one step per line). Find the FIRST wrong step, if any. Return JSON:
{"verdict": "correct" | "partially correct" | "incorrect",
 "first_wrong_step": 1-based line number or null,
 "student_step": "the wrong line copied", "what_went_wrong": "clear explanation (math in $...$)",
 "correct_step": "what that step should be", "correct_final_answer": "...", "hint": "how to avoid this mistake",
 "teach": ["VOICE TEACHER: 3-6 short spoken paragraphs, in order: (1) encourage and say what was done right, (2) point to the wrong line and explain WHY it is wrong and which rule was broken, (3) explain the correct reasoning step by step, (4) explain how the rest of the solution changes, (5) a tip to never make this mistake again. Plain spoken words only, no symbols or LaTeX."],
 "verify": VERIFY}
"""

VERIFY_DOC = """{"operation": one of "derivative","integral","definite_integral","limit","solve","simplify",
 "evaluate","determinant","inverse","eigenvalues","rank","binomial_pmf","binomial_cdf","poisson_pmf",
 "poisson_cdf","normal_prob","z_score","combinations","permutations","mean","median","variance","std",
 "expected_value","none",
 "expression": "plain SymPy syntax, e.g. x**2*sin(x) or x**2-5*x+6 = 0 (for solve)",
 "variable": "x", "order": 1, "lower": "0", "upper": "pi", "point": "0", "direction": "+-",
 "matrix": [["1","2"],["3","4"]],
 "n": 10, "p": 0.5, "k": 3, "r": 2, "lam": 2, "mean": 0, "sd": 1, "a": null, "b": 1.96, "x": 0,
 "data": [1,2,3], "sample": true, "values": [0,1], "probs": [0.5,0.5],
 "expected": "the final answer in plain SymPy syntax: number, expression or list like [2, 3]"}
Only include the keys the operation needs. binomial_cdf and poisson_cdf mean P(X <= k).
normal_prob is P(a <= X <= b) with null meaning infinity. Use "none" if no operation fits.
Use only letters, digits and + - * / ^ ( ) , . in expressions; no underscores."""


def page_solver():
    st.title("🧮 Step-by-step Solver")
    st.caption("Math **and** statistics problems. Final answers are re-computed with SymPy/SciPy, "
               "so you know when to trust the AI.")
    mode = st.radio("Mode", ["Solve a problem", "Check my solution"], horizontal=True)
    subject = st.selectbox("Subject", ["Auto-detect"] + SUBJECTS)
    examples = {
        "Calculus": "Find the derivative of x^2 * sin(x)",
        "Linear Algebra": "Find the eigenvalues of [[2, 1], [1, 2]]",
        "Discrete Math": "How many ways can a committee of 3 be chosen from 10 students?",
        "Probability": "A fair coin is tossed 10 times. Find P(exactly 4 heads).",
        "Statistics": "Find the sample mean and standard deviation of 12, 15, 11, 18, 14",
    }
    problem = st.text_area("Problem", placeholder=examples.get(subject, "e.g. " + examples["Probability"]),
                           height=100, key="solver_problem")
    working = ""
    if mode == "Check my solution":
        working = st.text_area("Your working (one step per line)", height=160,
                               placeholder="d/dx (x^2 sin x)\n= 2x sin x + x^2 sin x\n...")
    if st.button("Solve" if mode == "Solve a problem" else "Check my working", type="primary"):
        if not problem.strip():
            st.warning("Type a problem first.")
        elif mode == "Check my solution" and not working.strip():
            st.warning("Paste your working first.")
        elif need_ai():
            sys_prompt = (SOLVER_SYSTEM if mode == "Solve a problem" else CHECK_SYSTEM).replace("VERIFY", VERIFY_DOC)
            user = f"Subject: {subject}\nProblem: {problem}"
            if working:
                user += "\n\nStudent's working:\n" + "\n".join(f"{i}. {l}" for i, l in enumerate(working.splitlines(), 1) if l.strip())
            with st.spinner("Thinking…"):
                try:
                    st.session_state.solver_out = {"mode": mode, "data": llm_json(sys_prompt, user, 0.1)}
                except Exception as e:
                    st.error(ai_error(e))
    out = st.session_state.solver_out
    if not out or out["mode"] != mode:
        return
    d = out["data"]
    if mode == "Solve a problem":
        st.caption(f"{d.get('subject', '')} · {d.get('topic', '')}")
        for i, s in enumerate(d.get("steps", []), 1):
            if isinstance(s, dict):
                st.markdown(f"**Step {i}.** {s.get('explanation', '')}")
                show_latex(s.get("math", ""))
            else:
                st.markdown(f"**Step {i}.** {s}")
        st.subheader("Answer")
        st.markdown(d.get("final_answer", ""))
        show_latex(d.get("final_latex", ""))
        spoken = []
        if d.get("intro_teach"):
            spoken.append(("Introduction", speakable(d["intro_teach"])))
        for i, s in enumerate(d.get("steps", []), 1):
            if isinstance(s, dict):
                say = s.get("teach") or (speakable(s.get("explanation", "")) + ". " + math_to_words(s.get("math", "")))
            else:
                say = speakable(s)
            spoken.append((f"Step {i}", speakable(say)))
        spoken.append(("Answer", speakable(d.get("final_answer", ""))))
        if d.get("outro_teach"):
            spoken.append(("What it means", speakable(d["outro_teach"])))
        if d.get("tip"):
            spoken.append(("Exam tip", speakable(d["tip"])))
        voice_player(spoken, "solver_voice", "Voice teacher: explains every step")
    else:
        verdict = str(d.get("verdict", "")).lower()
        if verdict == "correct":
            st.success("✅ Your working is correct!")
        else:
            (st.warning if "partial" in verdict else st.error)(f"Verdict: {verdict or 'needs checking'}")
            if d.get("first_wrong_step"):
                st.markdown(f"**First mistake: line {d['first_wrong_step']}** — `{d.get('student_step', '')}`")
            st.markdown(f"**What went wrong:** {d.get('what_went_wrong', '')}")
            st.markdown(f"**Correct step:** {d.get('correct_step', '')}")
        st.markdown(f"**Correct final answer:** {d.get('correct_final_answer', '')}")
        d["tip"] = d.get("hint", "")
        spoken = []
        if verdict == "correct":
            spoken.append(("Verdict", "Well done. Your working is correct."))
        else:
            teach = d.get("teach")
            if isinstance(teach, str):
                teach = [teach]
            if teach:
                spoken += [(f"Part {k}", speakable(t)) for k, t in enumerate(teach, 1) if str(t).strip()]
            else:
                if d.get("first_wrong_step"):
                    spoken.append(("Mistake", f"Your first mistake is on line {d['first_wrong_step']}."))
                spoken.append(("What went wrong", speakable(d.get("what_went_wrong", ""))))
                spoken.append(("Correct step", speakable(d.get("correct_step", ""))))
        spoken.append(("Correct answer", speakable(d.get("correct_final_answer", ""))))
        if d.get("hint"):
            spoken.append(("Tip", speakable(d["hint"])))
        voice_player(spoken, "check_voice", "Voice teacher: explains your mistake and the fix")
    st.subheader("Independent check")
    show_verification(d.get("verify"))
    if d.get("tip"):
        st.info(f"💡 {d['tip']}")


def page_cheatsheet():
    st.title("📐 Formula & Cheat Sheet")
    q = st.text_input("🔎 Search formulas", placeholder="e.g. variance, Bayes, eigen, integral")
    chosen = st.multiselect("Subjects", SUBJECTS + ["My formulas"], default=SUBJECTS + ["My formulas"])
    groups = {s: FORMULAS[s] for s in SUBJECTS if s in chosen}
    if "My formulas" in chosen:
        groups["My formulas"] = st.session_state.my_formulas
    if q.strip():
        ql = q.lower()
        groups = {s: [f for f in fs if ql in (f["name"] + " " + f.get("meaning", "") + " " + f["latex"]).lower()]
                  for s, fs in groups.items()}
    st.download_button("🖨️ Download printable cheat sheet (open, then Ctrl+P)",
                       cheat_sheet_html(groups).encode("utf-8"), "cheat_sheet.html", "text/html")
    for subject, items in groups.items():
        if not items:
            continue
        st.header(subject)
        cols = st.columns(2)
        for i, f in enumerate(items):
            with cols[i % 2].container(border=True):
                st.markdown(f"**{f['name']}**")
                show_latex(f["latex"])
                cap = f.get("meaning", "")
                if f.get("example"):
                    cap += "  ·  e.g. " + f["example"]
                if f.get("source"):
                    cap += f"  ·  from {f['source']}"
                st.caption(cap)
    if not any(groups.values()):
        st.info("No formulas match your search.")
    with st.expander("➕ Add my own formula"):
        with st.form("add_formula"):
            n = st.text_input("Name")
            l = st.text_input("Formula in LaTeX", placeholder=r"\bar{x} = \frac{1}{n}\sum x_i")
            m = st.text_input("When to use it")
            if st.form_submit_button("Add") and n and l:
                st.session_state.my_formulas.append({"name": n, "latex": l, "meaning": m, "source": "added by me"})
                st.rerun()


DISTS = {
    "Normal": dict(kind="c", latex=r"f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}"),
    "Binomial": dict(kind="d", latex=r"P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}"),
    "Poisson": dict(kind="d", latex=r"P(X=k)=\frac{e^{-\lambda}\lambda^k}{k!}"),
    "Geometric": dict(kind="d", latex=r"P(X=k)=(1-p)^{k-1}p"),
    "Student t": dict(kind="c", latex=r"t=\frac{\bar{x}-\mu}{s/\sqrt{n}}\ \sim\ t_{n-1}"),
    "Chi-square": dict(kind="c", latex=r"\chi^2_{k}=\sum_{i=1}^{k}Z_i^2"),
    "Exponential": dict(kind="c", latex=r"f(x)=\lambda e^{-\lambda x},\ x\ge 0"),
    "Uniform": dict(kind="c", latex=r"f(x)=\frac{1}{b-a},\ a\le x\le b"),
}


def page_probability():
    st.title("🎲 Probability & Distributions Lab")
    st.caption("Exact probabilities and critical values with a picture: no more z/t tables.")
    name = st.selectbox("Distribution", list(DISTS))
    c = st.columns(3)
    if name == "Normal":
        mu = c[0].number_input("Mean μ", value=0.0)
        sd = c[1].number_input("Std dev σ", value=1.0, min_value=1e-6)
        dist = stats.norm(mu, sd)
    elif name == "Binomial":
        n = c[0].number_input("Trials n", 1, 10000, 10)
        p = c[1].number_input("Success prob p", 0.0, 1.0, 0.5, 0.01)
        dist = stats.binom(int(n), p)
    elif name == "Poisson":
        lam = c[0].number_input("Rate λ", value=3.0, min_value=1e-6)
        dist = stats.poisson(lam)
    elif name == "Geometric":
        p = c[0].number_input("Success prob p", 0.001, 1.0, 0.2, 0.01)
        dist = stats.geom(p)
    elif name == "Student t":
        df = c[0].number_input("Degrees of freedom", 1, 10000, 10)
        dist = stats.t(int(df))
    elif name == "Chi-square":
        df = c[0].number_input("Degrees of freedom", 1, 10000, 5)
        dist = stats.chi2(int(df))
    elif name == "Exponential":
        lam = c[0].number_input("Rate λ", value=1.0, min_value=1e-6)
        dist = stats.expon(scale=1 / lam)
    else:
        a = c[0].number_input("a", value=0.0)
        b = c[1].number_input("b", value=1.0)
        if b <= a:
            st.error("b must be greater than a.")
            return
        dist = stats.uniform(a, b - a)
    discrete = DISTS[name]["kind"] == "d"
    show_latex(DISTS[name]["latex"])
    mean, var = dist.mean(), dist.var()
    st.caption(f"Mean = {mean:.4g} · Variance = {var:.4g} · SD = {np.sqrt(var):.4g}")

    qtypes = ["P(X ≤ x)", "P(X ≥ x)", "P(a ≤ X ≤ b)", "Find x for a cumulative probability (critical value)"]
    if discrete:
        qtypes.insert(0, "P(X = k)")
    qt = st.radio("Question", qtypes, horizontal=True)
    lo_plot, hi_plot = dist.ppf(0.0005), dist.ppf(0.9995)
    shade = None
    if qt == "P(X = k)":
        k = st.number_input("k", value=int(round(mean)), step=1)
        prob = dist.pmf(k)
        shade = (k, k)
        st.success(f"P(X = {k}) = **{prob:.6f}**")
    elif qt == "P(X ≤ x)":
        x = st.number_input("x", value=float(round(mean, 2)), step=1.0 if discrete else 0.1)
        x = int(np.floor(x)) if discrete else x
        prob = dist.cdf(x)
        shade = (-np.inf, x)
        st.success(f"P(X ≤ {x}) = **{prob:.6f}**")
    elif qt == "P(X ≥ x)":
        x = st.number_input("x", value=float(round(mean, 2)), step=1.0 if discrete else 0.1)
        x = int(np.ceil(x)) if discrete else x
        prob = dist.sf(x - 1) if discrete else dist.sf(x)
        shade = (x, np.inf)
        st.success(f"P(X ≥ {x}) = **{prob:.6f}**")
    elif qt == "P(a ≤ X ≤ b)":
        cc = st.columns(2)
        a_ = cc[0].number_input("a", value=float(round(mean - np.sqrt(var), 2)), step=1.0 if discrete else 0.1)
        b_ = cc[1].number_input("b ", value=float(round(mean + np.sqrt(var), 2)), step=1.0 if discrete else 0.1)
        if b_ < a_:
            st.error("b must be ≥ a.")
            return
        if discrete:
            a_, b_ = int(np.ceil(a_)), int(np.floor(b_))
            prob = dist.cdf(b_) - dist.cdf(a_ - 1)
        else:
            prob = dist.cdf(b_) - dist.cdf(a_)
        shade = (a_, b_)
        st.success(f"P({a_} ≤ X ≤ {b_}) = **{prob:.6f}**")
    else:
        pr = st.number_input("Cumulative probability P(X ≤ x)", 0.0001, 0.9999, 0.975, 0.005, format="%.4f")
        x = dist.ppf(pr)
        shade = (-np.inf, x)
        st.success(f"x = **{x:.4f}** (so P(X ≤ x) = {pr})")
        if name in ("Normal", "Student t"):
            st.caption("Two-tailed 95% critical value: use 0.975 · 99%: use 0.995 · 90%: use 0.95")

    fig = go.Figure()
    if discrete:
        ks = np.arange(max(0, int(np.floor(lo_plot))), int(np.ceil(hi_plot)) + 1)
        if len(ks) > 400:
            ks = np.linspace(ks[0], ks[-1], 400).astype(int)
        ys = dist.pmf(ks)
        colors = ["#2b6cb0" if shade and shade[0] <= k <= shade[1] else "#cbd5e0" for k in ks]
        fig.add_bar(x=ks, y=ys, marker_color=colors)
    else:
        xs = np.linspace(lo_plot, hi_plot, 400)
        ys = dist.pdf(xs)
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#2b6cb0"))
        if shade:
            lo_s, hi_s = max(shade[0], lo_plot), min(shade[1], hi_plot)
            if hi_s > lo_s:
                xs2 = np.linspace(lo_s, hi_s, 200)
                fig.add_scatter(x=xs2, y=dist.pdf(xs2), fill="tozeroy", mode="none", fillcolor="rgba(43,108,176,0.35)")
    fig.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="x", yaxis_title="probability" if discrete else "density")
    st.plotly_chart(fig, **WIDE)


# --------------------------------------------------------------------------- #
# 📋 Statistical tables (generated exactly with SciPy)
# --------------------------------------------------------------------------- #
T_DFS = list(range(1, 31)) + [40, 50, 60, 80, 100, 120, np.inf]
T_ALPHAS = [0.25, 0.10, 0.05, 0.025, 0.01, 0.005, 0.001]
CHI_DFS = list(range(1, 31)) + [40, 50, 60, 70, 80, 90, 100]
CHI_ALPHAS = [0.995, 0.99, 0.975, 0.95, 0.90, 0.10, 0.05, 0.025, 0.01, 0.005]
F_DF1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 24, 30, 40, 60, 120, np.inf]
F_DF2 = list(range(1, 31)) + [40, 60, 120, np.inf]
BIG_DF = 1e7  # stands in for "infinity" degrees of freedom


def _df_label(d) -> str:
    return "∞" if d == np.inf else str(int(d))


@st.cache_data(show_spinner=False)
def z_table(negative: bool) -> pd.DataFrame:
    rows = [-x / 10 for x in range(34, -1, -1)] if negative else [x / 10 for x in range(0, 35)]
    data = {}
    for c in range(10):
        col = c / 100
        data[f"{col:.2f}"] = [stats.norm.cdf(r - col if negative else r + col) for r in rows]
    df = pd.DataFrame(data, index=[("-0.0" if (negative and r == 0) else f"{r:.1f}") for r in rows])
    df.index.name = "z"
    return df


@st.cache_data(show_spinner=False)
def t_table() -> pd.DataFrame:
    cols = {f"{a:g} (two-tail {2 * a:g})": [stats.t.ppf(1 - a, BIG_DF if d == np.inf else d) for d in T_DFS]
            for a in T_ALPHAS}
    df = pd.DataFrame(cols, index=[_df_label(d) for d in T_DFS])
    df.index.name = "df"
    return df


@st.cache_data(show_spinner=False)
def chi_table() -> pd.DataFrame:
    cols = {f"{a:g}": [stats.chi2.ppf(1 - a, d) for d in CHI_DFS] for a in CHI_ALPHAS}
    df = pd.DataFrame(cols, index=[str(d) for d in CHI_DFS])
    df.index.name = "df"
    return df


@st.cache_data(show_spinner=False)
def f_table(alpha: float) -> pd.DataFrame:
    cols = {_df_label(d1): [stats.f.ppf(1 - alpha, BIG_DF if d1 == np.inf else d1, BIG_DF if d2 == np.inf else d2)
                            for d2 in F_DF2] for d1 in F_DF1}
    df = pd.DataFrame(cols, index=[_df_label(d) for d in F_DF2])
    df.index.name = "df2 \\ df1"
    return df


def show_table(df: pd.DataFrame, decimals: int, hl=None, height: int = 520) -> None:
    """Show a table with an optional highlighted (row, column) cell, row and column."""
    fmt = "{:." + str(decimals) + "f}"

    def colour(data):
        css = pd.DataFrame("", index=data.index, columns=data.columns)
        if hl:
            r, c = hl
            if r in css.index:
                css.loc[r, :] = "background-color: #eef4fb"
            if c in css.columns:
                css.loc[:, c] = "background-color: #eef4fb"
            if r in css.index and c in css.columns:
                css.loc[r, c] = "background-color: #2b6cb0; color: white; font-weight: bold"
        return css

    try:
        st.dataframe(df.style.format(fmt).apply(colour, axis=None), height=height, **WIDE)
    except Exception:
        st.dataframe(df.round(decimals), height=height, **WIDE)


def show_zoom(df: pd.DataFrame, row: str, col: str, decimals: int) -> None:
    """A small strip of the table around the looked-up row, with the cell highlighted."""
    idx = list(df.index)
    if row not in idx:
        return
    i = idx.index(row)
    part = df.iloc[max(0, i - 2): i + 3]
    st.markdown("**🔍 Zoomed in on your row** (full table below)")
    show_table(part, decimals, (row, col), height=38 + 35 * len(part))


def table_html(title: str, df: pd.DataFrame, decimals: int, note: str) -> str:
    body = df.to_html(float_format=lambda v: f"{v:.{decimals}f}", border=0)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + html.escape(title) + "</title><style>"
            "body{font-family:Arial,sans-serif;margin:16px}h1{font-size:18px}p{font-size:12px;color:#444}"
            "table{border-collapse:collapse;font-size:11px}th,td{border:1px solid #ccc;padding:2px 6px;text-align:right}"
            "thead th{background:#2b6cb0;color:#fff}tbody th{background:#eef4fb}tr:nth-child(even) td{background:#fafafa}"
            "@media print{body{margin:6mm}}</style></head><body><h1>" + html.escape(title) + "</h1><p>"
            + html.escape(note) + " Generated exactly with SciPy by MathMate AI. Press Ctrl+P to print.</p>"
            + body + "</body></html>")


def page_tables():
    st.title("📋 Statistical Tables")
    st.caption("The same tables as at the back of your textbook, computed exactly with SciPy. "
               "Type your value in the look-up box and the right cell is highlighted, so you learn to read the table.")
    which = st.radio("Table", ["Z (standard normal)", "t distribution", "Chi-square (χ²)", "F distribution"],
                     horizontal=True, key="table_kind")

    if which.startswith("Z"):
        show_latex(r"\Phi(z) = P(Z \le z)\quad\text{(area to the LEFT of } z\text{)}")
        c1, c2 = st.columns([1, 2])
        z = c1.number_input("Look up z", -3.49, 3.49, 1.96, 0.01, format="%.2f")
        z = round(z, 2)
        neg = z < 0
        a = abs(z)
        hundredths = int(round(a * 100))
        row = ("-" if neg else "") + f"{hundredths // 10 / 10:.1f}"
        col = f"{hundredths % 10 / 100:.2f}"
        val = stats.norm.cdf(z)
        c2.success(f"P(Z ≤ {z:.2f}) = **{val:.4f}**   ·   P(Z ≥ {z:.2f}) = **{1 - val:.4f}**   ·   "
                   f"P(−{a:.2f} ≤ Z ≤ {a:.2f}) = **{2 * stats.norm.cdf(a) - 1:.4f}**")
        st.caption(f"How to read it: row **{row}** + column **{col}** → {val:.4f}. "
                   "Rows give z to one decimal; columns add the second decimal.")
        show_zoom(z_table(neg), row, col, 4)
        st.markdown(f"**{'Negative' if neg else 'Positive'} z table** (the other half is in the expander below)")
        show_table(z_table(neg), 4, (row, col), height=430)
        with st.expander(f"{'Positive' if neg else 'Negative'} z table"):
            show_table(z_table(not neg), 4, None, height=430)
        full = pd.concat([z_table(True), z_table(False)])
        note = "Standard normal table: each value is the area to the LEFT of z, P(Z ≤ z)."
        title, df_out, dec = "Z table (standard normal)", full, 4
    elif which.startswith("t"):
        show_latex(r"t_{\alpha,\,df}:\quad P(T > t_{\alpha,\,df}) = \alpha\quad\text{(right-tail area)}")
        c1, c2, c3 = st.columns(3)
        df_pick = c1.selectbox("Degrees of freedom (n − 1)", [_df_label(d) for d in T_DFS], index=9)
        tails = c2.radio("Test type", ["One-tailed", "Two-tailed"], horizontal=True)
        conf = c3.selectbox("Significance α", [0.10, 0.05, 0.025, 0.01, 0.005] if tails == "One-tailed" else [0.20, 0.10, 0.05, 0.02, 0.01],
                            index=1 if tails == "One-tailed" else 2)
        a_one = conf if tails == "One-tailed" else conf / 2
        col = f"{a_one:g} (two-tail {2 * a_one:g})"
        dfv = BIG_DF if df_pick == "∞" else int(df_pick)
        val = stats.t.ppf(1 - a_one, dfv)
        st.success(f"Critical value t = **{val:.3f}**  (df = {df_pick}, {tails.lower()}, α = {conf:g})"
                   + (f"  ·  {100 * (1 - conf):g}% confidence interval uses ±{val:.3f}" if tails == "Two-tailed" else ""))
        st.caption("How to read it: find your df row, then the column for the tail area. "
                   "Two-tailed tests split α between both tails, so use the column for α/2. "
                   "For df above 120, use the ∞ row (it equals the z value).")
        show_zoom(t_table(), df_pick, col, 3)
        show_table(t_table(), 3, (df_pick, col))
        note = "t table: critical values with the given right-tail area (one-tail α); two-tail α shown in brackets."
        title, df_out, dec = "t table (critical values)", t_table(), 3
    elif which.startswith("Chi"):
        show_latex(r"\chi^{2}_{\alpha,\,df}:\quad P(\chi^{2} > \chi^{2}_{\alpha,\,df}) = \alpha\quad\text{(right-tail area)}")
        c1, c2 = st.columns(2)
        df_pick = c1.selectbox("Degrees of freedom", [str(d) for d in CHI_DFS], index=4)
        a = c2.selectbox("Right-tail area α", CHI_ALPHAS, index=6)
        val = stats.chi2.ppf(1 - a, int(df_pick))
        st.success(f"Critical value χ² = **{val:.3f}**  (df = {df_pick}, right-tail α = {a:g})")
        st.caption("How to read it: tests of independence and goodness of fit use the right tail (e.g. α = 0.05). "
                   "df = (rows − 1)(columns − 1) for independence; categories − 1 for goodness of fit.")
        show_zoom(chi_table(), df_pick, f"{a:g}", 3)
        show_table(chi_table(), 3, (df_pick, f"{a:g}"))
        note = "Chi-square table: critical values with the given right-tail area α."
        title, df_out, dec = "Chi-square table (critical values)", chi_table(), 3
    else:
        c1, c2, c3 = st.columns(3)
        a = c1.selectbox("α (right tail)", [0.10, 0.05, 0.025, 0.01], index=1)
        d1 = c2.selectbox("df1 (numerator, e.g. groups − 1)", [_df_label(d) for d in F_DF1], index=2)
        d2 = c3.selectbox("df2 (denominator, e.g. N − groups)", [_df_label(d) for d in F_DF2], index=19)
        show_latex(r"F_{\alpha;\,df_1,\,df_2}:\quad P(F > F_{\alpha}) = \alpha")
        v1 = BIG_DF if d1 == "∞" else int(d1)
        v2 = BIG_DF if d2 == "∞" else int(d2)
        val = stats.f.ppf(1 - a, v1, v2)
        st.success(f"Critical value F = **{val:.3f}**  (α = {a:g}, df1 = {d1}, df2 = {d2})")
        st.caption("How to read it: columns are df1 (numerator), rows are df2 (denominator). Used in ANOVA and regression F-tests.")
        tbl = f_table(a)
        show_zoom(tbl, d2, d1, 2)
        show_table(tbl, 2, (d2, d1))
        note = f"F table for α = {a:g}: columns df1 (numerator), rows df2 (denominator)."
        title, df_out, dec = f"F table (α = {a:g})", tbl, 2

    c1, c2 = st.columns(2)
    c1.download_button("🖨️ Printable table (open, then Ctrl+P)",
                       table_html(title, df_out, dec, note).encode("utf-8"),
                       title.split(" (")[0].replace(" ", "_").lower() + ".html", "text/html")
    c2.download_button("⬇️ Download as CSV (Excel)", df_out.round(dec).to_csv().encode("utf-8"),
                       title.split(" (")[0].replace(" ", "_").lower() + ".csv", "text/csv")
    st.caption("Need an exact probability instead of a table value? Use 🎲 Probability Lab.")


def sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 60
    hours = rng.uniform(1, 10, n).round(1)
    att = rng.uniform(55, 100, n).round(0)
    marks = (30 + 5 * hours + 0.2 * att + rng.normal(0, 6, n)).clip(0, 100).round(0)
    return pd.DataFrame({
        "study_hours": hours, "attendance": att, "marks": marks,
        "section": rng.choice(["A", "B"], n),
        "passed": np.where(marks >= 60, "Yes", "No"),
        "gender": rng.choice(["Male", "Female"], n),
    })


def decision(p: float, alpha: float) -> str:
    return (f"p = {p:.4g} < α = {alpha} → **reject H₀** (statistically significant)." if p < alpha
            else f"p = {p:.4g} ≥ α = {alpha} → **fail to reject H₀** (not statistically significant).")


def page_stats_lab():
    st.title("📊 Stats Lab")
    st.caption("Upload a CSV (or use the sample) → descriptive statistics, charts and hypothesis tests, "
               "each explained in plain words, with the Python code.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Couldn't read the CSV: {e}")
            return
    else:
        st.info("Using a sample dataset (study hours vs marks). Upload your own CSV to replace it.")
        df = sample_data()
    st.dataframe(df.head(50), **WIDE)
    num = df.select_dtypes("number").columns.tolist()
    cat = [c for c in df.columns if c not in num or df[c].nunique() <= 10]
    if not num:
        st.error("The file needs at least one numeric column.")
        return
    t1, t2, t3 = st.tabs(["📋 Descriptive stats", "📈 Charts", "🧪 Hypothesis tests"])
    with t1:
        col = st.selectbox("Column", num, key="desc_col")
        x = df[col].dropna()
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        outliers = x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)]
        modes = x.mode()
        table = pd.DataFrame({
            "Statistic": ["Count n", "Mean", "Median", "Mode", "Std dev (sample)", "Variance (sample)", "Min", "Q1",
                          "Q3", "Max", "IQR", "Skewness", "Kurtosis (excess)", "Outliers (1.5×IQR rule)"],
            "Value": [len(x), x.mean(), x.median(), modes.iloc[0] if len(modes) else np.nan, x.std(), x.var(),
                      x.min(), q1, q3, x.max(), iqr, stats.skew(x), stats.kurtosis(x), len(outliers)],
        })
        table["Value"] = table["Value"].map(lambda v: f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v))
        st.table(table)
        sk = stats.skew(x)
        shape = "roughly symmetric" if abs(sk) < 0.5 else ("right-skewed (long tail to the right)" if sk > 0 else "left-skewed (long tail to the left)")
        st.markdown(f"**In plain words:** the average {col} is **{x.mean():.3g}** and a typical value is about "
                    f"**{x.std():.3g}** away from it. The distribution is {shape}; {len(outliers)} outlier(s) found.")
        with st.expander("Python code"):
            st.code(f"x = df['{col}'].dropna()\nprint(x.describe())\nprint('variance', x.var())\n"
                    f"from scipy import stats\nprint('skew', stats.skew(x))", language="python")
    with t2:
        kind = st.radio("Chart", ["Histogram", "Box plot", "Scatter + regression line"], horizontal=True)
        fig = go.Figure()
        if kind == "Histogram":
            col = st.selectbox("Column", num, key="hist_col")
            fig.add_histogram(x=df[col].dropna(), nbinsx=20)
            fig.update_layout(xaxis_title=col, yaxis_title="count")
        elif kind == "Box plot":
            col = st.selectbox("Column", num, key="box_col")
            grp = st.selectbox("Group by (optional)", ["(none)"] + cat, key="box_grp")
            if grp == "(none)":
                fig.add_box(y=df[col].dropna(), name=col, boxpoints="outliers")
            else:
                for g, sub in df.groupby(grp):
                    fig.add_box(y=sub[col].dropna(), name=str(g), boxpoints="outliers")
        else:
            cx = st.selectbox("X", num, key="sx")
            cy = st.selectbox("Y", num, index=len(num) - 1, key="sy")
            d2 = df[[cx, cy]].dropna()
            fig.add_scatter(x=d2[cx], y=d2[cy], mode="markers", name="data")
            if len(d2) > 2 and d2[cx].nunique() > 1:
                lr = stats.linregress(d2[cx], d2[cy])
                xs = np.linspace(d2[cx].min(), d2[cx].max(), 50)
                fig.add_scatter(x=xs, y=lr.intercept + lr.slope * xs, mode="lines", name="regression line")
                st.caption(f"ŷ = {lr.intercept:.3f} + {lr.slope:.3f}·x   ·   r = {lr.rvalue:.3f}   ·   R² = {lr.rvalue ** 2:.3f}")
            fig.update_layout(xaxis_title=cx, yaxis_title=cy)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, **WIDE)
    with t3:
        tests = ["One-sample t-test", "Two-sample t-test (Welch)", "Paired t-test", "One-way ANOVA",
                 "Correlation (Pearson & Spearman)", "Simple linear regression", "Chi-square test of independence"]
        test = st.selectbox("Test", tests)
        alpha = st.select_slider("Significance level α", [0.01, 0.05, 0.10], value=0.05)
        try:
            if test == "One-sample t-test":
                col = st.selectbox("Column", num, key="t1c")
                mu0 = st.number_input("Hypothesised mean μ₀", value=float(round(df[col].mean())))
                r = stats.ttest_1samp(df[col].dropna(), mu0)
                st.markdown(f"H₀: μ = {mu0}  vs  H₁: μ ≠ {mu0}")
                st.markdown(f"t = **{r.statistic:.4f}**, df = {len(df[col].dropna()) - 1}, p = **{r.pvalue:.4g}**")
                st.markdown(decision(r.pvalue, alpha))
                code = f"stats.ttest_1samp(df['{col}'].dropna(), {mu0})"
            elif test == "Two-sample t-test (Welch)":
                col = st.selectbox("Numeric column", num, key="t2c")
                g = st.selectbox("Group column", cat, key="t2g") if cat else None
                if not g:
                    st.info("Need a column with groups (e.g. section A/B).")
                    return
                levels = df[g].dropna().unique().tolist()
                pick = st.multiselect("Pick exactly 2 groups", levels, default=levels[:2])
                if len(pick) != 2:
                    st.info("Pick exactly two groups.")
                    return
                a = df.loc[df[g] == pick[0], col].dropna()
                b = df.loc[df[g] == pick[1], col].dropna()
                r = stats.ttest_ind(a, b, equal_var=False)
                st.markdown(f"Means: {pick[0]} = {a.mean():.3f}, {pick[1]} = {b.mean():.3f}")
                st.markdown(f"t = **{r.statistic:.4f}**, p = **{r.pvalue:.4g}**")
                st.markdown(decision(r.pvalue, alpha) + " H₀: the two group means are equal.")
                code = f"a = df[df['{g}']=='{pick[0]}']['{col}']\nb = df[df['{g}']=='{pick[1]}']['{col}']\nstats.ttest_ind(a, b, equal_var=False)"
            elif test == "Paired t-test":
                c1 = st.selectbox("Before / first", num, key="pt1")
                c2 = st.selectbox("After / second", num, index=len(num) - 1, key="pt2")
                d2 = df[[c1, c2]].dropna()
                r = stats.ttest_rel(d2[c1], d2[c2])
                st.markdown(f"Mean difference = {(d2[c1] - d2[c2]).mean():.4f}")
                st.markdown(f"t = **{r.statistic:.4f}**, p = **{r.pvalue:.4g}**")
                st.markdown(decision(r.pvalue, alpha) + " H₀: mean difference is 0.")
                code = f"stats.ttest_rel(df['{c1}'], df['{c2}'])"
            elif test == "One-way ANOVA":
                col = st.selectbox("Numeric column", num, key="ac")
                g = st.selectbox("Group column", cat, key="ag") if cat else None
                if not g:
                    st.info("Need a column with groups.")
                    return
                groups = [s[col].dropna() for _, s in df.groupby(g) if len(s[col].dropna()) > 1]
                if len(groups) < 2:
                    st.info("Need at least two groups with data.")
                    return
                r = stats.f_oneway(*groups)
                st.markdown(f"F = **{r.statistic:.4f}**, p = **{r.pvalue:.4g}**")
                st.markdown(decision(r.pvalue, alpha) + " H₀: all group means are equal.")
                code = f"groups = [s['{col}'] for _, s in df.groupby('{g}')]\nstats.f_oneway(*groups)"
            elif test == "Correlation (Pearson & Spearman)":
                c1 = st.selectbox("X", num, key="cx")
                c2 = st.selectbox("Y", num, index=len(num) - 1, key="cy")
                d2 = df[[c1, c2]].dropna()
                pr = stats.pearsonr(d2[c1], d2[c2])
                sr = stats.spearmanr(d2[c1], d2[c2])
                strength = abs(pr[0])
                word = "very strong" if strength > 0.8 else "strong" if strength > 0.6 else "moderate" if strength > 0.4 else "weak" if strength > 0.2 else "very weak"
                st.markdown(f"Pearson r = **{pr[0]:.4f}** (p = {pr[1]:.4g}) · Spearman ρ = **{sr[0]:.4f}** (p = {sr[1]:.4g})")
                st.markdown(f"**In plain words:** a {word} {'positive' if pr[0] > 0 else 'negative'} linear relationship. "
                            + decision(pr[1], alpha) + " Correlation does not prove causation.")
                code = f"stats.pearsonr(df['{c1}'], df['{c2}'])\nstats.spearmanr(df['{c1}'], df['{c2}'])"
            elif test == "Simple linear regression":
                cx = st.selectbox("X (predictor)", num, key="rx")
                cy = st.selectbox("Y (response)", num, index=len(num) - 1, key="ry")
                d2 = df[[cx, cy]].dropna()
                lr = stats.linregress(d2[cx], d2[cy])
                show_latex(rf"\hat{{y}} = {lr.intercept:.4f} + {lr.slope:.4f}\,x")
                st.markdown(f"R² = **{lr.rvalue ** 2:.4f}**, slope p-value = **{lr.pvalue:.4g}**, SE(slope) = {lr.stderr:.4f}")
                st.markdown(f"**In plain words:** each 1-unit increase in {cx} changes {cy} by about **{lr.slope:.3g}** on average; "
                            f"{lr.rvalue ** 2 * 100:.1f}% of the variation in {cy} is explained. " + decision(lr.pvalue, alpha)
                            + " H₀: slope = 0.")
                code = f"stats.linregress(df['{cx}'], df['{cy}'])"
            else:
                if len(cat) < 2:
                    st.info("Need two categorical columns (e.g. gender and passed).")
                    return
                c1 = st.selectbox("Variable 1", cat, key="ch1")
                c2 = st.selectbox("Variable 2", cat, index=1, key="ch2")
                table = pd.crosstab(df[c1], df[c2])
                st.dataframe(table)
                chi2, p, dof, exp = stats.chi2_contingency(table)
                st.markdown(f"χ² = **{chi2:.4f}**, df = {dof}, p = **{p:.4g}**")
                st.markdown(decision(p, alpha) + f" H₀: {c1} and {c2} are independent.")
                if (exp < 5).any():
                    st.caption("⚠️ Some expected counts are below 5, so the chi-square result may be unreliable.")
                code = f"table = pd.crosstab(df['{c1}'], df['{c2}'])\nstats.chi2_contingency(table)"
            with st.expander("Python code"):
                st.code("from scipy import stats\nimport pandas as pd\n" + code, language="python")
        except Exception as e:
            st.error(f"That test couldn't run on these columns: {e}")


def page_exam():
    st.title("📝 Exam Mode")
    st.caption("A timed mock test like the real paper. Wrong answers become weak topics in your planner.")
    if st.session_state.exam_qs is None:
        c1, c2 = st.columns(2)
        subject = c1.selectbox("Subject", SUBJECTS + ["Mixed (math + stats)"])
        diff = c2.selectbox("Difficulty", ["easy", "medium", "hard (exam level)"], index=1)
        topics = st.text_input("Topics (optional)", placeholder="e.g. Bayes' theorem, normal distribution, eigenvalues")
        c3, c4 = st.columns(2)
        n = c3.slider("Questions", 5, 20, 10)
        minutes = c4.slider("Time limit (minutes)", 5, 60, max(5, int(n * 1.5)))
        if st.button("▶️ Start exam", type="primary") and need_ai():
            started = False
            with st.spinner("Writing your paper…"):
                try:
                    ctx = f"Subject: {subject}. Topics: {topics or 'the main topics of the course'}."
                    st.session_state.exam_qs = generate_quiz(ctx, n, diff)
                    st.session_state.exam_end = time.time() + minutes * 60
                    st.session_state.exam_minutes = minutes
                    st.session_state.pop("exam_result", None)
                    for i in range(25):
                        st.session_state.pop(f"exam_q{i}", None)
                    started = True
                except Exception as e:
                    st.error(ai_error(e))
            if started:
                st.rerun()
        return

    finished = st.session_state.get("exam_result") is not None
    if not finished:
        def _timer():
            if st.session_state.get("exam_result") is not None:
                st.success("Exam submitted. See your results below.")
                return
            left = int(st.session_state.exam_end - time.time())
            if left > 0:
                st.info(f"⏱️ Time left: **{left // 60:02d}:{left % 60:02d}**")
            else:
                st.error("⏰ Time is up! Submit your answers now.")

        frag = getattr(st, "fragment", None) if _new_width_api() else None
        if frag is not None:
            try:
                frag(run_every=1)(_timer)()
            except TypeError:
                _timer()
        else:
            _timer()

    def late():
        over = time.time() - st.session_state.exam_end
        return int(over // 60) + 1 if over > 0 else 0

    render_quiz(st.session_state.exam_qs, "exam", "Exam Mode", late)
    if st.button("🔁 New exam"):
        st.session_state.exam_qs = None
        st.session_state.pop("exam_result", None)
        st.rerun()
    if finished and st.session_state.weak_topics:
        st.caption("Your weak topics were saved. Open 📅 Exam Planner to add them to your plan.")


ROUTES = dict(zip(PAGES, [page_home, page_planner, page_study_pack, page_solver, page_cheatsheet,
                          page_probability, page_tables, page_stats_lab, page_exam]))
ROUTES[page]()
st.sidebar.caption("Made with Streamlit · Groq · SymPy · SciPy — all free.")
