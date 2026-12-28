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
import functools
import html
import io
import json
import os
import random
import re
import time
import zlib

st.set_page_config(page_title="MathMate AI", page_icon="🧮", layout="wide")



BRAND_FOOTER = "MathMate AI · Dr Assad Rehman (NUML, National University of Modern Languages)"
BRAND_CLOSING = "Prepared with MathMate AI by Dr Assad Rehman · NUML (National University of Modern Languages)"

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
SUBJECTS = ["Calculus", "Linear Algebra", "Discrete Math", "Probability", "Statistics", "Numerical Methods"]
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


TOPIC_COLS = ["Subject", "Topic", "Confidence", "Importance", "Exam date"]


def normalize_topics(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure the topics table has every column with the right type (also for older saved files)."""
    df = df.copy()
    for col, default in (("Subject", "Other"), ("Topic", ""), ("Confidence", "Okay"), ("Importance", "Medium"),
                         ("Exam date", None)):
        if col not in df.columns:
            df[col] = default
    df["Exam date"] = pd.to_datetime(df["Exam date"], errors="coerce").dt.date
    df["Exam date"] = pd.to_datetime(df["Exam date"], errors="coerce")
    return df[TOPIC_COLS].reset_index(drop=True)


def init_state() -> None:
    defaults = {
        "topics_df": pd.DataFrame(
            [
                ["Calculus", "Limits & continuity", "Okay", "Medium", None],
                ["Calculus", "Integration techniques", "Weak", "High", None],
                ["Linear Algebra", "Eigenvalues & eigenvectors", "Weak", "High", None],
                ["Discrete Math", "Combinatorics", "Okay", "Medium", None],
                ["Probability", "Bayes' theorem", "Weak", "Medium", None],
                ["Statistics", "Hypothesis testing", "Weak", "High", None],
                ["Statistics", "Regression & correlation", "Okay", "Low", None],
            ],
            columns=TOPIC_COLS,
        ).pipe(normalize_topics),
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


def ocr_image(data: bytes, prompt: str = "") -> str:
    """Read one page image with the first vision model that works."""
    key = st.session_state.get("groq_key", "")
    if not key:
        raise RuntimeError("Add your Groq API key in the sidebar to use AI features.")
    client = Groq(api_key=key, max_retries=3)
    b64 = image_to_b64(data)
    content = [{"type": "text", "text": prompt or OCR_PROMPT},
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


_TEX_BFNRTU = {"bar", "beta", "binom", "bf", "big", "bigl", "bigr", "Big", "boldsymbol", "boxed", "bullet", "backslash", "bmod",
               "frac", "forall", "flat", "nabla", "ne", "neq", "neg", "nu", "not", "notin", "nolimits", "nonumber", "newline",
               "rho", "right", "rightarrow", "rangle", "rbrace", "rceil", "rfloor", "rm", "tau", "theta", "times", "text",
               "textbf", "textit", "textrm", "tilde", "to", "top", "triangle", "tfrac", "tan", "tanh", "underline",
               "underbrace", "uparrow", "upsilon", "unlhd", "vartheta"}


def _escape_tex(raw: str) -> str:
    """LaTeX inside JSON strings often arrives with single backslashes: \\bar becomes a backspace, \\alpha is invalid.
    Double the backslash before LaTeX command names (keeping real JSON escapes such as a newline)."""
    def fix(m):
        word = m.group(1)
        if word[0] not in "bfnrtu" or word in _TEX_BFNRTU:
            return "\\\\" + word
        return m.group(0)
    return re.sub(r"(?<![\\])\\([A-Za-z]+)", fix, raw)


_CTRL_FIX = [("\x08", "\\b"), ("\x0c", "\\f")]


def repair_tex_text(obj):
    """Undo JSON-escape damage in already-parsed text: backspace/form-feed/tab/CR that were really \\bar, \\frac, \\theta…"""
    if isinstance(obj, str):
        for a, b in _CTRL_FIX:
            obj = obj.replace(a, b)
        obj = re.sub(r"\t(?=(?:au|heta|imes|ext|ilde|frac|an|op|o)(?![a-z]))", lambda m: "\\t", obj)
        obj = re.sub(r"\r(?=(?:ho|ight|angle|m)(?![a-z]))", lambda m: "\\r", obj)
        return obj
    if isinstance(obj, list):
        return [repair_tex_text(x) for x in obj]
    if isinstance(obj, dict):
        return {k: repair_tex_text(v) for k, v in obj.items()}
    return obj


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    raw = _escape_tex(raw)
    try:
        return repair_tex_text(json.loads(raw))
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            raise ValueError("The AI did not return valid JSON. Please try again or choose another model.")
        return repair_tex_text(json.loads(m.group(0)))


MATH_RULE = ("\nFORMATTING RULE: in every text field, put ALL math inside dollar signs, e.g. "
             "$\\mu_{\\bar{x}} = \\mu$ or $\\sigma^2/n$. Never write a LaTeX command outside $...$. "
             "Fields named math, latex or final_latex hold LaTeX WITHOUT dollar signs.")


def llm_json(system: str, user: str, temperature: float = 0.3, max_tokens: int = 6000, plain: bool = False) -> dict:
    key = st.session_state.get("groq_key", "")
    if not key:
        raise RuntimeError("Add your Groq API key in the sidebar to use AI features.")
    client = Groq(api_key=key, max_retries=4)
    messages = [
        {"role": "system", "content": system + "\n" + ("" if plain else lang_rule() + MATH_RULE) + "\nReturn ONLY valid JSON."},
        {"role": "user", "content": user},
    ]
    kwargs = dict(model=st.session_state.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    try:
        resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except Exception as e:
        if "response_format" not in str(e).lower() and "json" not in str(e).lower():
            raise
        resp = client.chat.completions.create(**kwargs)
    out = _parse_json(resp.choices[0].message.content)
    return out if plain else fix_math_all(out)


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


def embed_html(markup: str, height: int) -> None:
    """Show a small HTML+JS widget. Uses st.iframe on new Streamlit (components.html is being removed), else the old API."""
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:
        import streamlit.components.v1 as components

        components.html(markup, height=height)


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
    embed_html(f"""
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
</script>""", height)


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
    if not isinstance(text, str) or not text or "$" in text:
        return text
    text = re.sub(r"\\(bar|hat|tilde)\s*\{?\s*([A-Za-z])\s*\}?\s*_?\{?(\d)\}?", r"\\\1{\2}_\3", text)
    text = re.sub(r"\\(bar|hat|tilde)\s+([A-Za-z])\b", r"\\\1{\2}", text)
    text = re.sub(r"(?<![A-Za-z0-9_\\])([xyszpnu])(\d)(?=\s*(?:=|<|>|\\le|\\ge)\s*-?\d)", r"\1_\2", text)
    if not _MATHY.search(text):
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


_RAW_KEYS = {"work", "math", "latex", "final_latex", "verify", "teach", "say", "intro_teach", "outro_teach", "symbol",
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
# ✍️ Worked solutions written like a full-marks exam answer
# --------------------------------------------------------------------------- #
WORKED_RULE = r"""
HOW TO WRITE EVERY WORKED SOLUTION (like a top student's full-marks exam answer, nothing skipped):
- "given": the data in the question (math in $...$). "find": exactly what is asked (all parts).
- "concept": the definition, theorem or formula used (math in $...$), e.g. "$\text{Nul}(A)=\{x : Ax=0\}$; Rank-Nullity: $\text{rank}(A)+\text{nullity}(A)=n$".
- "steps": 4-10 steps. Each step is an object
  {"title": "short action, e.g. Row-reduce A to RREF",
   "why": "1-2 sentences: why we do this step and which rule it uses (math in $...$)",
   "work": ["EVERY line of working as its own line of pure LaTeX WITHOUT $ signs, e.g. 'R_2 \\to R_2 - 2R_1', then the matrix after that operation, each substitution, each arithmetic simplification, each equation, the parametric/vector form, the basis set. Never jump from the question straight to a result: show the in-between lines a student must write. Use \\text{...} for words inside work lines."]}
- Show every row operation separately with the matrix after it; write the equations from the reduced form; write the general solution as a vector; state every part of the final answer.
- "answer": the complete final answer to every part (math in $...$).
- "check": one line that checks the answer (e.g. rank + nullity = number of columns, or substitute back)."""

WORKED_JSON = ('{"problem": "full question (math in $...$)", "given": "...", "find": "...", "concept": "...", '
               '"steps": [{"title": "...", "why": "...", "work": ["LaTeX line", "LaTeX line"]}], '
               '"answer": "...", "check": "..."}')

STEP_COLORS = ["#6D28D9", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#EC4899", "#14B8A6", "#8B5CF6"]
SOL_CSS = """<style>
.mm-tag{display:inline-block;padding:4px 14px;border-radius:999px;color:#fff;font-weight:700;font-size:.82rem;
letter-spacing:.06em;margin:6px 0 2px}
.mm-stepno{display:inline-block;padding:2px 11px;border-radius:8px;color:#fff;font-weight:700;font-size:.85rem;margin-right:8px}
</style>"""


def norm_step(s) -> dict:
    """Any step shape (plain text, Solver step, worked step) -> {'title', 'why', 'work'}."""
    if isinstance(s, dict):
        work = s.get("work")
        if isinstance(work, str):
            work = [work]
        if not work and s.get("math"):
            work = [s["math"]]
        return {"title": str(s.get("title") or ""), "why": str(s.get("why") or s.get("explanation") or ""),
                "work": [str(w) for w in (work or []) if str(w).strip()]}
    return {"title": "", "why": str(s or ""), "work": []}


def step_text(s) -> str:
    """One plain line for a step (used for voice, search and downloads)."""
    d = norm_step(s)
    parts = [d["title"], d["why"]] + [f"${w.strip('$')}$" for w in d["work"]]
    return " — ".join(p for p in parts if p.strip())


def _work_line(line: str) -> None:
    s = line.strip()
    core = s.strip("$").strip()
    plain_words = re.findall(r"(?<![\\A-Za-z{])[A-Za-z]{3,}(?![A-Za-z])", re.sub(r"\\text\{[^{}]*\}", "", core))
    if "$" in core or len(plain_words) > 4:
        st.markdown(fix_math(s))
        return
    try:
        st.latex(clean_latex(core))
    except Exception:
        st.markdown(fix_math(s))


def render_solution(problem: str, steps: list, answer: str = "", given: str = "", find: str = "",
                    concept: str = "", check: str = "", show_question: bool = True) -> None:
    """Colourful exam-style answer: Question → Given / To find → Concept → numbered steps with full working →
    Final answer → Check."""
    st.markdown(SOL_CSS, unsafe_allow_html=True)
    if show_question and str(problem).strip():
        st.markdown("<span class='mm-tag' style='background:linear-gradient(90deg,#4f46e5,#7c3aed)'>📝 QUESTION</span>",
                    unsafe_allow_html=True)
        st.info(fix_math(problem))
    st.markdown("<span class='mm-tag' style='background:linear-gradient(90deg,#0ea5e9,#10b981)'>✍️ SOLUTION</span>",
                unsafe_allow_html=True)
    if str(given).strip() or str(find).strip():
        c1, c2 = st.columns(2)
        if str(given).strip():
            c1.markdown(f"**Given:** {fix_math(given)}")
        if str(find).strip():
            c2.markdown(f"**To find:** {fix_math(find)}")
    if str(concept).strip():
        st.warning(f"**📘 Concept / formula used:** {fix_math(concept)}")
    for j, s in enumerate(steps or [], 1):
        d = norm_step(s)
        col = STEP_COLORS[(j - 1) % len(STEP_COLORS)]
        with st.container(border=True):
            head = f"<span class='mm-stepno' style='background:{col}'>Step {j}</span>"
            st.markdown(head + (f" **{fix_math(d['title'])}**" if d["title"] else ""), unsafe_allow_html=True)
            if d["why"]:
                st.markdown(("💡 " if d["work"] or d["title"] else "") + fix_math(d["why"]))
            for w in d["work"]:
                _work_line(w)
    if str(answer).strip():
        st.success(f"**✅ Final answer:** {fix_math(answer)}")
    if str(check).strip():
        st.caption(f"🔎 Check: {fix_math(check)}")


def render_worked(e: dict, show_question: bool = True) -> None:
    render_solution(e.get("problem", ""), e.get("steps", []), e.get("answer", ""), e.get("given", ""),
                    e.get("find", ""), e.get("concept", ""), e.get("check", ""), show_question)


# --------------------------------------------------------------------------- #
# ⌨️ Math keyboard: insert symbols / templates into a question box, with a live preview
# --------------------------------------------------------------------------- #
MATH_KEYS = {
    "Basic": [("x²", "^2"), ("xⁿ", "^()"), ("√", "√()"), ("∛", "∛()"), ("a/b", "()/()"), ("( )", "()"), ("|x|", "|x|"),
              ("π", "π"), ("e", "e"), ("∞", "∞"), ("±", "±"), ("×", "×"), ("÷", "÷"), ("·", "·"), ("=", " = "),
              ("≤", " ≤ "), ("≥", " ≥ "), ("≠", " ≠ "), ("≈", " ≈ "), ("%", "%")],
    "Calculus": [("d/dx", "d/dx ()"), ("dy/dx", "dy/dx"), ("d²/dx²", "d²/dx² ()"), ("∂/∂x", "∂/∂x ()"), ("f′(x)", "f'(x)"),
                 ("∫", "∫ () dx"), ("∫ₐᵇ", "∫[a→b] () dx"), ("∬", "∬ () dA"), ("lim", "lim(x→a) ()"), ("→", "→"),
                 ("Σ", "Σ(i=1 to n) ()"), ("Π", "Π(i=1 to n) ()"), ("sin", "sin()"), ("cos", "cos()"), ("tan", "tan()"),
                 ("ln", "ln()"), ("log", "log()"), ("eˣ", "e^()"), ("∇", "∇"), ("dx", " dx")],
    "Greek": [(g, g) for g in "αβγδΔθλμσΣρχφωεπτηΩ"],
    "Linear Algebra": [("2×2 matrix", "[[a, b], [c, d]]"), ("3×3 matrix", "[[ , , ], [ , , ], [ , , ]]"), ("Aᵀ", "ᵀ"),
                       ("A⁻¹", "⁻¹"), ("det", "det()"), ("rank", "rank()"), ("trace", "tr()"), ("‖v‖", "‖v‖"),
                       ("⟨u,v⟩", "⟨u, v⟩"), ("u·v", " · "), ("u×v", " × "), ("λ", "λ"), ("I", "I"),
                       ("eigen…", "eigenvalues of "), ("vector", "(x, y, z)")],
    "Probability & Stats": [("P( )", "P()"), ("P(A|B)", "P(A|B)"), ("E[X]", "E[X]"), ("Var(X)", "Var(X)"), ("x̄", "x̄"),
                            ("p̂", "p̂"), ("μ", "μ"), ("σ", "σ"), ("σ²", "σ²"), ("C(n,k)", "C(n, k)"), ("n!", "!"),
                            ("N(μ,σ²)", "N(μ, σ²)"), ("Bin(n,p)", "Bin(n, p)"), ("Poisson(λ)", "Poisson(λ)"),
                            ("χ²", "χ²"), ("α", "α"), ("H₀", "H₀"), ("H₁", "H₁"), ("≤", " ≤ "), ("~", " ~ ")],
    "Sets & Logic": [(c, f" {c} ") for c in "∈∉⊂⊆∪∩∅∀∃¬∧∨→↔≡⊕"] + [("mod", " mod "), ("gcd", "gcd(, )"), ("|A|", "|A|")],
    "Sub/superscripts": [(c, c) for c in ["²", "³", "⁴", "ⁿ", "⁻¹", "ᵀ", "₀", "₁", "₂", "₃", "ₙ", "ᵢ", "ⱼ"]],
}

_UNI2TEX = {"α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "Δ": r"\Delta ", "θ": r"\theta ",
            "λ": r"\lambda ", "μ": r"\mu ", "σ": r"\sigma ", "Σ": r"\Sigma ", "ρ": r"\rho ", "χ": r"\chi ", "φ": r"\varphi ",
            "ω": r"\omega ", "Ω": r"\Omega ", "ε": r"\varepsilon ", "π": r"\pi ", "τ": r"\tau ", "η": r"\eta ",
            "≤": r"\le ", "≥": r"\ge ", "≠": r"\ne ", "≈": r"\approx ", "±": r"\pm ", "×": r"\times ", "÷": r"\div ",
            "·": r"\cdot ", "∞": r"\infty ", "→": r"\to ", "∂": r"\partial ", "∇": r"\nabla ", "∈": r"\in ",
            "∉": r"\notin ", "⊂": r"\subset ", "⊆": r"\subseteq ", "∪": r"\cup ", "∩": r"\cap ", "∅": r"\emptyset ",
            "∀": r"\forall ", "∃": r"\exists ", "¬": r"\neg ", "∧": r"\land ", "∨": r"\lor ", "↔": r"\leftrightarrow ",
            "≡": r"\equiv ", "⊕": r"\oplus ", "‖": r"\| ", "⟨": r"\langle ", "⟩": r"\rangle ", "~": r"\sim ",
            "²": "^{2}", "³": "^{3}", "⁴": "^{4}", "¹": "^{1}", "⁻": "^{-}", "ⁿ": "^{n}", "ᵀ": "^{T}", "₀": "_{0}", "₁": "_{1}", "₂": "_{2}",
            "₃": "_{3}", "ₙ": "_{n}", "ᵢ": "_{i}", "ⱼ": "_{j}", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$"}
_TEX_FUNCS = ["arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sin", "cos", "tan", "sec", "csc", "cot",
              "ln", "log", "exp", "det", "lim", "max", "min", "gcd"]
_MATH_WORDS = {"dx", "dy", "dt", "dz", "da", "tr", "var", "bin", "mod"}


def typed_to_latex(text: str) -> str:
    """Turn a typed question (with keyboard symbols) into LaTeX for a preview."""
    t = str(text or "").replace("⁻¹", "^{-1}").replace("x\u0304", r"\bar{x}").replace("p\u0302", r"\hat{p}")
    t = t.replace("x̄", r"\bar{x}").replace("p̂", r"\hat{p}").replace("∛", "cbrt")
    # d(f)/dx and d(f)/(dx)  ->  derivative of f
    t = re.sub(r"(?<![A-Za-z])d\s*\(([^()]*)\)\s*/\s*\(?\s*d\s*([a-z])\s*\)?", r"\\frac{d}{d\2}\\left(\1\\right)", t)
    for a, b in ((r"d²/dx²", r"\frac{d^{2}}{dx^{2}}"), ("dy/dx", r"\frac{dy}{dx}"), ("d/dx", r"\frac{d}{dx}"),
                 ("d/dt", r"\frac{d}{dt}"), ("∂/∂x", r"\frac{\partial}{\partial x}"), ("∂/∂y", r"\frac{\partial}{\partial y}")):
        t = t.replace(a, b)
    t = re.sub(r"∫\s*\[([^\]→]*)→([^\]]*)\]", r"\\int_{\1}^{\2}", t)
    t = t.replace("∬", r"\iint ").replace("∫", r"\int ")
    t = re.sub(r"Σ\s*\(\s*([^()]*?)\s+to\s+([^()]*?)\s*\)", r"\\sum_{\1}^{\2}", t)
    t = re.sub(r"Π\s*\(\s*([^()]*?)\s+to\s+([^()]*?)\s*\)", r"\\prod_{\1}^{\2}", t)
    t = re.sub(r"lim\s*\(\s*([^()→]*)→\s*([^()]*?)\s*\)", r"\\lim_{\1\\to \2}", t)

    def matrix(m):
        rows = re.findall(r"\[([^\[\]]*)\]", m.group(0))
        return r"\begin{pmatrix}" + r"\\".join("\u0001".join(c.strip() or r"\ " for c in r.split(",")) for r in rows) + r"\end{pmatrix}"
    t = re.sub(r"\[\s*\[[^\[\]]*\](?:\s*,\s*\[[^\[\]]*\])+\s*\]", matrix, t)
    for _ in range(3):
        t = re.sub(r"√\s*\(([^()]*)\)", r"\\sqrt{\1}", t)
        t = re.sub(r"cbrt\s*\(([^()]*)\)", r"\\sqrt[3]{\1}", t)
        t = re.sub(r"\(([^()]*)\)\s*/\s*\(([^()]*)\)", r"\\frac{\1}{\2}", t)
        t = re.sub(r"\^\s*\(([^()]*)\)", r"^{\1}", t)
    t = t.replace("√", r"\sqrt{}").replace("cbrt", r"\sqrt[3]{}")
    t = "".join(_UNI2TEX.get(ch, ch) for ch in t).replace("\u0001", "&")
    # plain words -> \text{...} so they keep their spaces; known functions -> \sin etc.
    def word(m):
        w = m.group(0)
        if m.string[:m.start()].endswith(("\\begin{", "\\end{", "\\text{")):
            return w
        if w.lower() in _TEX_FUNCS:
            return "\\" + w.lower() + " "
        if w.lower() in _MATH_WORDS:
            return w
        return r"\text{" + w + " }"
    t = re.sub(r"(?<![\\A-Za-z])[A-Za-z]{2,}(?![A-Za-z])", word, t)
    t = re.sub(r"(\\text\{[^{}]*\})\s+", r"\1", t)
    return t.strip()


def _kb_insert(target: str, snippet: str) -> None:
    cur = st.session_state.get(target, "") or ""
    st.session_state.setdefault(f"{target}__undo", []).append(cur)
    st.session_state[target] = cur + snippet


def _kb_undo(target: str) -> None:
    stack = st.session_state.get(f"{target}__undo", [])
    if stack:
        st.session_state[target] = stack.pop()


def _kb_clear(target: str) -> None:
    st.session_state.setdefault(f"{target}__undo", []).append(st.session_state.get(target, "") or "")
    st.session_state[target] = ""


def math_keyboard(target: str, expanded: bool = False) -> None:
    """Symbol keyboard + live math preview for the text box with key `target`."""
    with st.expander("⌨️ Math keyboard: derivatives, integrals, Σ, powers, √, Greek, matrices…", expanded=expanded):
        cat = st.radio("Keys", list(MATH_KEYS), horizontal=True, key=f"kbcat_{target}", label_visibility="collapsed")
        keys = MATH_KEYS[cat]
        per_row = 10
        for r0 in range(0, len(keys), per_row):
            cols = st.columns(per_row)
            for j, (label, snippet) in enumerate(keys[r0:r0 + per_row]):
                cols[j].button(label, key=f"kb_{target}_{cat}_{r0 + j}", on_click=_kb_insert, args=(target, snippet),
                               help=f"Insert {snippet.strip() or label}")
        c1, c2, c3 = st.columns([1, 1, 4])
        c1.button("↩️ Undo", key=f"kbundo_{target}", on_click=_kb_undo, args=(target,))
        c2.button("🧹 Clear", key=f"kbclear_{target}", on_click=_kb_clear, args=(target,))
        c3.caption("Keys are added at the end of your text; fill in the empty ( ). Typing works too, e.g. "
                   "`d/dx (sin x)`, `∫[0→1] x² dx`, `Σ(i=1 to n) i²`, `P(X ≤ 3), X ~ Bin(10, 0.4)`.")
    text = st.session_state.get(target, "") or ""
    if text.strip():
        with st.container(border=True):
            st.caption("👁️ Preview of your question")
            for line in [l for l in text.splitlines() if l.strip()][:8]:
                words = re.findall(r"(?<![A-Za-z\\])[A-Za-z]{3,}(?![A-Za-z])", line)
                if "$" in line or len([w for w in words if w.lower() not in _TEX_FUNCS and w.lower() not in _MATH_WORDS]) > 3:
                    st.markdown(fix_math(line))  # mostly words: show as normal text so spaces are kept
                    continue
                try:
                    st.latex(typed_to_latex(line))
                except Exception:
                    st.markdown(line)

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
        stats_by_topic = st.session_state.setdefault("topic_stats", {})
        for q, c in zip(qs, correct):
            rec = stats_by_topic.setdefault(q["topic"], {"correct": 0, "total": 0})
            rec["total"] += 1
            rec["correct"] += int(bool(c))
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
# Topic scores (from quizzes / diagnostic tests) and quick navigation
# --------------------------------------------------------------------------- #
def _words(t: str) -> set:
    stop = {"and", "the", "of", "for", "with", "theorem", "rule", "distribution", "test", "testing"}
    return {w for w in re.findall(r"[a-z]{3,}", str(t).lower()) if w not in stop} or set(re.findall(r"[a-z]{3,}", str(t).lower()))


def topic_score(topic: str):
    """(correct, total) from every quiz answered on this topic (matched by name or key words)."""
    target = _words(topic)
    c = n = 0
    for name, rec in st.session_state.get("topic_stats", {}).items():
        w = _words(name)
        if str(name).strip().lower() == str(topic).strip().lower() or (target and w and len(target & w) / len(target) >= 0.5):
            c += rec["correct"]
            n += rec["total"]
    return c, n


def level_from_score(c: int, n: int) -> str:
    pct = 100 * c / n
    return "Strong" if pct >= 80 else "Okay" if pct >= 50 else "Weak"


def search_word(topic: str) -> str:
    ws = [w for w in re.findall(r"[A-Za-z]{4,}", topic) if w.lower() not in {"theorem", "rule", "testing", "techniques"}]
    return (ws[0] if ws else topic).lower()


def go_page(page_name: str, **state) -> None:
    """Button callback: open another page with some boxes already filled in."""
    for k, v in state.items():
        st.session_state[k] = v
    st.session_state.nav = page_name


DIAG_SYSTEM_EXTRA = ("\nThis is a DIAGNOSTIC test. Use EXACTLY these topic names in the topic field, and write exactly "
                     "{k} question(s) for EACH topic, mixing easy and medium difficulty: {topics}")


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


EXTRA_FORMULAS = {
    "Calculus": [
        F("Common limits", r"\lim_{x\to 0}\frac{\sin x}{x} = 1,\qquad \lim_{x\to\infty}\left(1+\frac{1}{x}\right)^{x} = e,\qquad \lim_{x\to 0}\frac{e^{x}-1}{x} = 1", "Standard limits used everywhere."),
        F("Limit definition of derivative", r"f'(x) = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}", "Derivative from first principles."),
        F("Inverse trig derivatives", r"(\sin^{-1}x)' = \frac{1}{\sqrt{1-x^{2}}},\qquad (\tan^{-1}x)' = \frac{1}{1+x^{2}}", "Memorise these two."),
        F("Exponential & log (any base)", r"(a^{x})' = a^{x}\ln a,\qquad (\log_a x)' = \frac{1}{x\ln a}", "Base other than e."),
        F("Implicit differentiation", r"\frac{dy}{dx} = -\frac{F_x}{F_y}\quad\text{for } F(x,y)=0", "Differentiate both sides, then solve for dy/dx."),
        F("Mean value theorem", r"f'(c) = \frac{f(b)-f(a)}{b-a}\quad\text{for some } c\in(a,b)", "f continuous on [a,b], differentiable on (a,b)."),
        F("Critical points & second derivative test", r"f'(c)=0:\quad f''(c)>0 \Rightarrow \text{min},\quad f''(c)<0 \Rightarrow \text{max}", "Finding maxima and minima."),
        F("Substitution rule", r"\int f(g(x))\,g'(x)\,dx = \int f(u)\,du,\quad u = g(x)", "Reverse chain rule.", r"$\int 2x\cos(x^2)dx = \sin(x^2)+C$"),
        F("Trig integrals", r"\int \sin x\,dx = -\cos x + C,\quad \int \cos x\,dx = \sin x + C,\quad \int \sec^{2}x\,dx = \tan x + C", "Basic trig antiderivatives."),
        F("Exponential integral", r"\int e^{ax}\,dx = \frac{1}{a}e^{ax} + C", "a ≠ 0."),
        F("Partial fractions (linear factors)", r"\frac{px+q}{(x-a)(x-b)} = \frac{A}{x-a} + \frac{B}{x-b}", "Split before integrating rational functions."),
        F("Area between curves", r"A = \int_{a}^{b}\big(f(x) - g(x)\big)\,dx,\quad f \ge g", "Top curve minus bottom curve."),
        F("Volume of revolution (disk)", r"V = \pi\int_{a}^{b} \big(f(x)\big)^{2}\,dx", "Rotate y = f(x) about the x-axis."),
        F("Arc length", r"L = \int_{a}^{b}\sqrt{1 + \big(f'(x)\big)^{2}}\,dx", "Length of a curve."),
        F("Improper integral", r"\int_{a}^{\infty} f(x)\,dx = \lim_{t\to\infty}\int_{a}^{t} f(x)\,dx", "Converges if the limit is finite."),
        F("Maclaurin series", r"e^{x} = \sum_{n=0}^{\infty}\frac{x^{n}}{n!},\quad \sin x = \sum_{n=0}^{\infty}\frac{(-1)^{n}x^{2n+1}}{(2n+1)!},\quad \cos x = \sum_{n=0}^{\infty}\frac{(-1)^{n}x^{2n}}{(2n)!}", "Taylor series at a = 0."),
        F("Geometric series (infinite)", r"\sum_{n=0}^{\infty} r^{n} = \frac{1}{1-r},\quad |r|<1", "Converges only when |r| < 1."),
        F("Ratio test", r"L = \lim_{n\to\infty}\left|\frac{a_{n+1}}{a_n}\right|:\quad L<1 \text{ converges},\ L>1 \text{ diverges}", "L = 1: test fails."),
        F("Partial derivatives & chain rule (2 variables)", r"\frac{dz}{dt} = \frac{\partial z}{\partial x}\frac{dx}{dt} + \frac{\partial z}{\partial y}\frac{dy}{dt}", "z = f(x, y) with x, y depending on t."),
        F("Directional derivative", r"D_{\mathbf{u}}f = \nabla f\cdot\mathbf{u},\quad \|\mathbf{u}\| = 1", "Rate of change in direction u."),
        F("Hessian / second derivative test (2D)", r"D = f_{xx}f_{yy} - f_{xy}^{2}:\ D>0,\ f_{xx}>0 \Rightarrow \min;\ D>0,\ f_{xx}<0 \Rightarrow \max;\ D<0 \Rightarrow \text{saddle}", "Classify critical points of f(x, y)."),
        F("Lagrange multipliers", r"\nabla f = \lambda\,\nabla g,\qquad g(x,y) = c", "Optimise f subject to a constraint g = c."),
        F("Jacobian", r"J = \begin{pmatrix}\frac{\partial f_1}{\partial x} & \frac{\partial f_1}{\partial y}\\ \frac{\partial f_2}{\partial x} & \frac{\partial f_2}{\partial y}\end{pmatrix}", "Matrix of first partial derivatives."),
        F("Double integral in polar coordinates", r"\iint_{R} f(x,y)\,dA = \int_{\alpha}^{\beta}\int_{r_1}^{r_2} f(r\cos\theta, r\sin\theta)\,r\,dr\,d\theta", "Don't forget the extra r."),
    ],
    "Linear Algebra": [
        F("Inner product (dot product)", r"\langle \mathbf{u},\mathbf{v}\rangle = \mathbf{u}^{T}\mathbf{v} = \sum_{i} u_i v_i", "Symmetric, linear, and ⟨v,v⟩ > 0 for v ≠ 0."),
        F("Norm from inner product", r"\|\mathbf{v}\| = \sqrt{\langle \mathbf{v},\mathbf{v}\rangle}", "Length of a vector."),
        F("Cauchy–Schwarz inequality", r"|\langle \mathbf{u},\mathbf{v}\rangle| \le \|\mathbf{u}\|\,\|\mathbf{v}\|", "Equality when u and v are parallel."),
        F("Triangle inequality", r"\|\mathbf{u}+\mathbf{v}\| \le \|\mathbf{u}\| + \|\mathbf{v}\|", "True for any norm."),
        F("Angle between vectors", r"\cos\theta = \frac{\langle \mathbf{u},\mathbf{v}\rangle}{\|\mathbf{u}\|\,\|\mathbf{v}\|}", "Orthogonal when ⟨u,v⟩ = 0."),
        F("Projection onto a vector", r"\operatorname{proj}_{\mathbf{v}}\mathbf{u} = \frac{\langle \mathbf{u},\mathbf{v}\rangle}{\langle \mathbf{v},\mathbf{v}\rangle}\,\mathbf{v}", "The 'shadow' of u on v."),
        F("Gram–Schmidt process", r"\mathbf{v}_1 = \mathbf{u}_1,\quad \mathbf{v}_k = \mathbf{u}_k - \sum_{j=1}^{k-1}\frac{\langle \mathbf{u}_k,\mathbf{v}_j\rangle}{\langle \mathbf{v}_j,\mathbf{v}_j\rangle}\mathbf{v}_j,\quad \mathbf{e}_k = \frac{\mathbf{v}_k}{\|\mathbf{v}_k\|}", "Turns any basis into an orthonormal basis."),
        F("Orthogonal matrix", r"Q^{T}Q = I \quad\Longleftrightarrow\quad Q^{-1} = Q^{T}", "Columns are orthonormal; preserves lengths."),
        F("QR decomposition", r"A = QR,\quad Q^{T}Q = I,\ R \text{ upper triangular},\ r_{ij} = \langle \mathbf{q}_i, \mathbf{a}_j\rangle", "Gram–Schmidt on the columns of A gives Q; R = QᵀA."),
        F("Least squares (normal equations)", r"A^{T}A\,\hat{\mathbf{x}} = A^{T}\mathbf{b}\qquad\text{or}\qquad R\,\hat{\mathbf{x}} = Q^{T}\mathbf{b}", "Best-fit solution of an overdetermined system Ax ≈ b."),
        F("Projection matrix", r"P = A\,(A^{T}A)^{-1}A^{T},\qquad P^{2} = P,\ P^{T} = P", "Projects onto the column space of A."),
        F("LU decomposition", r"A = LU:\quad L\mathbf{y} = \mathbf{b}\ \text{(forward)},\quad U\mathbf{x} = \mathbf{y}\ \text{(backward)}", "L lower, U upper triangular (Gaussian elimination)."),
        F("Determinant properties", r"\det(AB) = \det A\,\det B,\quad \det(A^{T}) = \det A,\quad \det(A^{-1}) = \frac{1}{\det A},\quad \det(kA) = k^{n}\det A", "A is n × n."),
        F("3×3 determinant (cofactor expansion)", r"\det A = a_{11}C_{11} + a_{12}C_{12} + a_{13}C_{13},\quad C_{ij} = (-1)^{i+j}M_{ij}", "Expand along any row or column."),
        F("Inverse via adjugate", r"A^{-1} = \frac{1}{\det A}\operatorname{adj}(A),\quad \operatorname{adj}(A) = C^{T}", "C = matrix of cofactors."),
        F("Characteristic polynomial (2×2)", r"\lambda^{2} - \operatorname{tr}(A)\,\lambda + \det A = 0", "Quick eigenvalues of a 2 × 2 matrix."),
        F("Diagonalization", r"A = PDP^{-1}\ \Rightarrow\ A^{k} = PD^{k}P^{-1}", "P = eigenvectors, D = eigenvalues (needs n independent eigenvectors)."),
        F("Spectral theorem (symmetric A)", r"A = A^{T}\ \Rightarrow\ A = Q\Lambda Q^{T}", "Real eigenvalues, orthogonal eigenvectors."),
        F("Positive definite", r"\mathbf{x}^{T}A\mathbf{x} > 0\ \ \forall\,\mathbf{x}\ne\mathbf{0}\ \Longleftrightarrow\ \text{all } \lambda_i > 0", "Symmetric A; used in optimisation."),
        F("Singular value decomposition (SVD)", r"A = U\Sigma V^{T},\quad U^{T}U = I,\ V^{T}V = I,\ \Sigma = \operatorname{diag}(\sigma_1 \ge \sigma_2 \ge \dots \ge 0)", "Works for ANY m × n matrix."),
        F("Singular values", r"\sigma_i = \sqrt{\lambda_i(A^{T}A)},\qquad A\mathbf{v}_i = \sigma_i\mathbf{u}_i", "V = eigenvectors of AᵀA, U = eigenvectors of AAᵀ."),
        F("Low-rank approximation (Eckart–Young)", r"A_k = \sum_{i=1}^{k}\sigma_i\,\mathbf{u}_i\mathbf{v}_i^{T}", "Best rank-k approximation (image compression, PCA)."),
        F("Rank, 2-norm & condition number", r"\operatorname{rank}(A) = \#\{\sigma_i > 0\},\quad \|A\|_2 = \sigma_1,\quad \kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}}", "Large κ means an ill-conditioned system."),
        F("Frobenius norm", r"\|A\|_F = \sqrt{\sum_{i,j} a_{ij}^{2}} = \sqrt{\sum_i \sigma_i^{2}}", "Matrix 'length'."),
        F("Power method", r"\mathbf{x}_{k+1} = \frac{A\mathbf{x}_k}{\|A\mathbf{x}_k\|},\qquad \lambda_1 \approx \frac{\mathbf{x}_k^{T}A\mathbf{x}_k}{\mathbf{x}_k^{T}\mathbf{x}_k}", "Finds the dominant eigenvalue (largest |λ|) and its eigenvector."),
        F("Rayleigh quotient", r"R(\mathbf{x}) = \frac{\mathbf{x}^{T}A\mathbf{x}}{\mathbf{x}^{T}\mathbf{x}}", "Eigenvalue estimate from an approximate eigenvector."),
        F("Inverse power method", r"(A - \mu I)\,\mathbf{y}_{k+1} = \mathbf{x}_k,\qquad \mathbf{x}_{k+1} = \frac{\mathbf{y}_{k+1}}{\|\mathbf{y}_{k+1}\|}", "Finds the eigenvalue closest to the shift μ."),
        F("Cayley–Hamilton theorem", r"p(\lambda) = \det(A - \lambda I)\ \Rightarrow\ p(A) = 0", "Every matrix satisfies its own characteristic equation."),
        F("Change of basis", r"[\mathbf{x}]_{B} = P_{B}^{-1}\,\mathbf{x},\qquad [T]_{B} = P_{B}^{-1}\,A\,P_{B}", "P_B has the basis vectors as columns."),
        F("Cross product (ℝ³)", r"\mathbf{u}\times\mathbf{v} = (u_2v_3 - u_3v_2,\ u_3v_1 - u_1v_3,\ u_1v_2 - u_2v_1),\quad \|\mathbf{u}\times\mathbf{v}\| = \|\mathbf{u}\|\|\mathbf{v}\|\sin\theta", "Perpendicular to both u and v."),
    ],
    "Discrete Math": [
        F("Permutations with repetition", r"\frac{n!}{n_1!\,n_2!\cdots n_k!}", "Arrangements of letters with repeats.", r"MISSISSIPPI: $\frac{11!}{1!\,4!\,4!\,2!}$"),
        F("Combinations with repetition", r"\binom{n+r-1}{r}", "Choose r items from n types, repeats allowed (stars and bars)."),
        F("Inclusion–exclusion (3 sets)", r"|A\cup B\cup C| = |A|+|B|+|C| - |A\cap B| - |A\cap C| - |B\cap C| + |A\cap B\cap C|", "Add singles, subtract pairs, add the triple."),
        F("Derangements", r"D_n = n!\sum_{k=0}^{n}\frac{(-1)^{k}}{k!} \approx \frac{n!}{e}", "Nobody gets their own item."),
        F("Pascal's identity", r"\binom{n}{k} = \binom{n-1}{k-1} + \binom{n-1}{k}", "Builds Pascal's triangle."),
        F("Linear recurrence (characteristic equation)", r"a_n = c_1a_{n-1} + c_2a_{n-2}\ \Rightarrow\ r^{2} - c_1r - c_2 = 0,\quad a_n = \alpha r_1^{n} + \beta r_2^{n}", "Repeated root r: a_n = (α + βn) rⁿ."),
        F("Master theorem", r"T(n) = aT(n/b) + \Theta(n^{d}):\ d>\log_b a \Rightarrow \Theta(n^{d});\ d=\log_b a \Rightarrow \Theta(n^{d}\log n);\ d<\log_b a \Rightarrow \Theta(n^{\log_b a})", "Divide-and-conquer running times."),
        F("Sums of powers", r"\sum_{i=1}^{n} i^{2} = \frac{n(n+1)(2n+1)}{6},\qquad \sum_{i=1}^{n} i^{3} = \left(\frac{n(n+1)}{2}\right)^{2}", "Proved by induction."),
        F("Division algorithm", r"a = bq + r,\quad 0 \le r < b", "Basis of mod and gcd."),
        F("Euclidean algorithm", r"\gcd(a,b) = \gcd(b,\ a \bmod b),\qquad \gcd(a,0) = a", "Fast gcd."),
        F("Bézout's identity", r"\gcd(a,b) = sa + tb \quad\text{for some integers } s,t", "Found with the extended Euclidean algorithm."),
        F("gcd and lcm", r"\gcd(a,b)\cdot\operatorname{lcm}(a,b) = ab", "For positive integers."),
        F("Modular arithmetic", r"a \equiv b \pmod m \iff m \mid (a-b);\quad (a+b)\bmod m,\ (ab)\bmod m \text{ can be reduced first}", "Clock arithmetic."),
        F("Fermat's little theorem", r"a^{p-1} \equiv 1 \pmod p\quad (p \text{ prime},\ p\nmid a)", "Used in RSA and fast powers."),
        F("Euler's totient", r"\varphi(n) = n\prod_{p\mid n}\left(1 - \frac{1}{p}\right),\qquad a^{\varphi(n)} \equiv 1 \pmod n", "gcd(a, n) = 1."),
        F("Quantifier negation", r"\neg\forall x\,P(x) \equiv \exists x\,\neg P(x),\qquad \neg\exists x\,P(x) \equiv \forall x\,\neg P(x)", "Swap the quantifier, negate inside."),
        F("Biconditional", r"p \leftrightarrow q \equiv (p\to q)\land(q\to p)", "If and only if."),
        F("Boolean algebra laws", r"x + x' = 1,\quad x\cdot x' = 0,\quad x + xy = x,\quad (x+y)' = x'y'", "Complement, absorption, De Morgan."),
        F("Number of functions & relations", r"|B|^{|A|} \text{ functions } A\to B,\qquad 2^{n^{2}} \text{ relations on an } n\text{-set}", "Counting functions and relations."),
        F("Complete graph edges", r"|E(K_n)| = \binom{n}{2} = \frac{n(n-1)}{2}", "Every pair joined."),
        F("Euler's formula (planar graphs)", r"V - E + F = 2,\qquad E \le 3V - 6\ (V\ge 3)", "Connected planar graph."),
        F("Euler paths and circuits", r"\text{circuit} \iff \text{all degrees even};\quad \text{path} \iff \text{exactly 2 odd degrees}", "Connected graph."),
        F("Big-O definition", r"f(n) = O(g(n)) \iff \exists\,c,n_0:\ |f(n)| \le c\,|g(n)|\ \ \forall n \ge n_0", "Upper bound on growth."),
        F("Catalan numbers", r"C_n = \frac{1}{n+1}\binom{2n}{n}", "Binary trees, balanced brackets."),
    ],
    "Probability": [
        F("Probability with counting", r"P(A) = \frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}", "Choosing without replacement (hypergeometric)."),
        F("Hypergeometric mean", r"E[X] = n\frac{K}{N}", "n draws, K successes in N items."),
        F("Negative binomial", r"P(X = k) = \binom{k-1}{r-1}p^{r}(1-p)^{k-r}", "k trials to get the r-th success."),
        F("Discrete uniform", r"P(X = x) = \frac{1}{n},\quad \mu = \frac{n+1}{2},\ \sigma^{2} = \frac{n^{2}-1}{12}", "Fair die: n = 6."),
        F("Variance of a sum", r"\operatorname{Var}(X+Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X,Y)", "Cov = 0 if X, Y independent."),
        F("Covariance & correlation (random variables)", r"\operatorname{Cov}(X,Y) = E[XY] - E[X]E[Y],\qquad \rho = \frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}", "ρ between −1 and 1."),
        F("Marginal & conditional (joint distributions)", r"p_X(x) = \sum_{y} p(x,y),\qquad p(y\mid x) = \frac{p(x,y)}{p_X(x)}", "From a joint probability table."),
        F("Continuous probability", r"P(a \le X \le b) = \int_{a}^{b} f(x)\,dx,\qquad \int_{-\infty}^{\infty} f(x)\,dx = 1", "Area under the density."),
        F("CDF", r"F(x) = P(X \le x),\qquad f(x) = F'(x)", "Cumulative distribution function."),
        F("Law of total expectation", r"E[X] = \sum_{i} E[X\mid A_i]\,P(A_i)", "Average over cases."),
        F("Markov & Chebyshev inequalities", r"P(X \ge a) \le \frac{E[X]}{a},\qquad P(|X-\mu| \ge k\sigma) \le \frac{1}{k^{2}}", "Bounds without knowing the distribution."),
        F("Poisson approximation to binomial", r"\text{Bin}(n,p) \approx \text{Poisson}(\lambda = np)", "n large, p small (np < 10)."),
        F("Normal approximation (continuity correction)", r"P(X \le k) \approx P\!\left(Z \le \frac{k + 0.5 - np}{\sqrt{np(1-p)}}\right)", "np ≥ 5 and n(1−p) ≥ 5."),
        F("Central limit theorem", r"\bar{X} \approx N\!\left(\mu, \frac{\sigma^{2}}{n}\right),\qquad Z = \frac{\bar{X}-\mu}{\sigma/\sqrt{n}}", "n ≥ 30 (any population shape)."),
        F("Sampling distribution of a proportion", r"\hat{p} \approx N\!\left(p, \frac{p(1-p)}{n}\right)", "np ≥ 10 and n(1−p) ≥ 10."),
        F("Moment generating function", r"M_X(t) = E[e^{tX}],\qquad E[X^{n}] = M_X^{(n)}(0)", "Moments from derivatives at 0."),
    ],
    "Statistics": [
        F("Mean of grouped data", r"\bar{x} = \frac{\sum f_i x_i}{\sum f_i}", "x_i = class midpoint."),
        F("Median of grouped data", r"\text{Median} = L + \frac{\frac{n}{2} - F}{f}\times h", "L = lower boundary of median class, F = cumulative f before it, f = its frequency, h = width."),
        F("Mode of grouped data", r"\text{Mode} = L + \frac{f_1 - f_0}{2f_1 - f_0 - f_2}\times h", "f₁ = modal class, f₀ before, f₂ after."),
        F("Quartiles of grouped data", r"Q_k = L + \frac{\frac{kn}{4} - F}{f}\times h", "k = 1 or 3."),
        F("Variance of grouped data", r"s^{2} = \frac{\sum f_i x_i^{2} - n\bar{x}^{2}}{n-1}", "Shortcut formula with midpoints."),
        F("Shortcut variance (raw data)", r"s^{2} = \frac{\sum x_i^{2} - \frac{(\sum x_i)^{2}}{n}}{n-1}", "Faster by calculator."),
        F("Percentile position", r"\text{position of } P_k = \frac{k}{100}(n+1)", "In sorted data."),
        F("Weighted, geometric & harmonic mean", r"\bar{x}_w = \frac{\sum w_i x_i}{\sum w_i},\quad G = \sqrt[n]{x_1x_2\cdots x_n},\quad H = \frac{n}{\sum 1/x_i}", "GPA uses a weighted mean."),
        F("Pearson's skewness", r"Sk = \frac{3(\bar{x} - \text{median})}{s}", ">0 right-skewed, <0 left-skewed."),
        F("Mean absolute deviation", r"MAD = \frac{1}{n}\sum |x_i - \bar{x}|", "Average distance from the mean."),
        F("Standard error of a proportion", r"SE(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}", "Spread of the sample proportion."),
        F("One-proportion z test", r"z = \frac{\hat{p} - p_0}{\sqrt{p_0(1-p_0)/n}}", "Test a claimed proportion."),
        F("Two-proportion z test", r"z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_1}+\frac{1}{n_2}\right)}},\quad \hat{p} = \frac{x_1+x_2}{n_1+n_2}", "Compare two proportions."),
        F("Paired t test", r"t = \frac{\bar{d}}{s_d/\sqrt{n}},\quad df = n-1", "d = before − after for each pair."),
        F("Pooled two-sample t test", r"t = \frac{\bar{x}_1-\bar{x}_2}{s_p\sqrt{\frac{1}{n_1}+\frac{1}{n_2}}},\quad s_p^{2} = \frac{(n_1-1)s_1^{2}+(n_2-1)s_2^{2}}{n_1+n_2-2}", "Equal variances assumed."),
        F("CI for a difference of means", r"(\bar{x}_1-\bar{x}_2) \pm t_{\alpha/2}\sqrt{\frac{s_1^{2}}{n_1}+\frac{s_2^{2}}{n_2}}", "Does the interval contain 0?"),
        F("F test for two variances", r"F = \frac{s_1^{2}}{s_2^{2}},\quad df = (n_1-1,\ n_2-1)", "Put the larger variance on top."),
        F("One-way ANOVA", r"F = \frac{MSB}{MSW} = \frac{SSB/(k-1)}{SSW/(N-k)}", "k groups, N observations."),
        F("Chi-square degrees of freedom", r"df = (r-1)(c-1)\ \text{(independence)},\qquad df = k-1\ \text{(goodness of fit)}", "Expected count E = (row total × column total) / n."),
        F("Spearman rank correlation", r"r_s = 1 - \frac{6\sum d_i^{2}}{n(n^{2}-1)}", "d = difference in ranks."),
        F("Regression standard error", r"s_e = \sqrt{\frac{\sum (y_i - \hat{y}_i)^{2}}{n-2}},\qquad SE(b_1) = \frac{s_e}{\sqrt{\sum (x_i-\bar{x})^{2}}}", "Test the slope with t = b₁ / SE(b₁)."),
        F("Adjusted R²", r"\bar{R}^{2} = 1 - (1-R^{2})\frac{n-1}{n-k-1}", "k = number of predictors."),
        F("Sample size for a proportion", r"n = \frac{z_{\alpha/2}^{2}\,p(1-p)}{E^{2}}\quad (p = 0.5 \text{ if unknown})", "E = margin of error."),
        F("Errors and power", r"\alpha = P(\text{reject } H_0 \mid H_0 \text{ true}),\quad \beta = P(\text{keep } H_0 \mid H_0 \text{ false}),\quad \text{power} = 1-\beta", "Type I and Type II errors."),
    ],
    "Numerical Methods": [
        F("Bisection method", r"c = \frac{a+b}{2};\ \ f(a)f(c) < 0 \Rightarrow b = c,\ \text{else } a = c", "Root in [a, b] when f(a)f(b) < 0. Halves the error each step."),
        F("Bisection error bound", r"|c_n - r| \le \frac{b-a}{2^{n}}", "Number of steps for tolerance ε: n ≥ log₂((b−a)/ε)."),
        F("Newton–Raphson method", r"x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}", "Fast (quadratic) convergence near the root."),
        F("Secant method", r"x_{n+1} = x_n - f(x_n)\frac{x_n - x_{n-1}}{f(x_n) - f(x_{n-1})}", "Newton without the derivative."),
        F("Regula falsi (false position)", r"c = \frac{a\,f(b) - b\,f(a)}{f(b) - f(a)}", "Like bisection but uses the secant line."),
        F("Fixed-point iteration", r"x_{n+1} = g(x_n),\quad \text{converges if } |g'(x)| < 1 \text{ near the root}", "Rewrite f(x) = 0 as x = g(x)."),
        F("Absolute & relative error", r"E_a = |x - \tilde{x}|,\qquad E_r = \frac{|x - \tilde{x}|}{|x|}", "x true value, x̃ approximation."),
        F("Lagrange interpolation", r"P(x) = \sum_{i=0}^{n} y_i\,L_i(x),\qquad L_i(x) = \prod_{j\ne i}\frac{x - x_j}{x_i - x_j}", "Polynomial through n + 1 points."),
        F("Newton divided differences", r"P(x) = f[x_0] + f[x_0,x_1](x-x_0) + f[x_0,x_1,x_2](x-x_0)(x-x_1) + \cdots", r"$f[x_0,x_1] = \frac{f(x_1)-f(x_0)}{x_1-x_0}$"),
        F("Forward difference derivative", r"f'(x) \approx \frac{f(x+h) - f(x)}{h},\qquad f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}\ \text{(central)}", "Central difference is more accurate."),
        F("Trapezoidal rule", r"\int_{a}^{b} f(x)\,dx \approx \frac{h}{2}\left[f_0 + 2(f_1 + \dots + f_{n-1}) + f_n\right],\quad h = \frac{b-a}{n}", "Joins points with straight lines."),
        F("Simpson's 1/3 rule", r"\int_{a}^{b} f(x)\,dx \approx \frac{h}{3}\left[f_0 + 4(f_1 + f_3 + \dots) + 2(f_2 + f_4 + \dots) + f_n\right]", "n must be EVEN."),
        F("Simpson's 3/8 rule", r"\int_{a}^{b} f(x)\,dx \approx \frac{3h}{8}\left[f_0 + 3f_1 + 3f_2 + 2f_3 + 3f_4 + 3f_5 + 2f_6 + \dots + f_n\right]", "n a multiple of 3."),
        F("Euler's method (ODE)", r"y_{n+1} = y_n + h\,f(x_n, y_n)", "Solves y' = f(x, y) step by step."),
        F("Modified Euler / Heun", r"y_{n+1} = y_n + \frac{h}{2}\left[f(x_n,y_n) + f\big(x_{n+1},\ y_n + hf(x_n,y_n)\big)\right]", "Predictor–corrector, more accurate."),
        F("Runge–Kutta 4 (RK4)", r"y_{n+1} = y_n + \frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)", r"$k_1=f(x_n,y_n),\ k_2=f(x_n+\frac h2,y_n+\frac h2k_1),\ k_3=f(x_n+\frac h2,y_n+\frac h2k_2),\ k_4=f(x_n+h,y_n+hk_3)$"),
        F("Jacobi iteration", r"x_i^{(k+1)} = \frac{1}{a_{ii}}\left(b_i - \sum_{j\ne i} a_{ij}x_j^{(k)}\right)", "Converges if A is diagonally dominant."),
        F("Gauss–Seidel iteration", r"x_i^{(k+1)} = \frac{1}{a_{ii}}\left(b_i - \sum_{j<i} a_{ij}x_j^{(k+1)} - \sum_{j>i} a_{ij}x_j^{(k)}\right)", "Uses new values immediately, usually faster than Jacobi."),
        F("Power method (dominant eigenvalue)", r"\mathbf{x}_{k+1} = \frac{A\mathbf{x}_k}{\|A\mathbf{x}_k\|_\infty},\qquad \lambda_1 \approx \|A\mathbf{x}_k\|_\infty", "Scale by the largest entry each step."),
    ],
}
for _subj, _items in EXTRA_FORMULAS.items():
    FORMULAS.setdefault(_subj, [])
    FORMULAS[_subj].extend(_items)

def match_subject(name: str) -> str:
    """Map an AI-given subject name onto one of the app's subjects (else 'Other')."""
    n = str(name or "").strip().lower()
    for s_ in SUBJECTS:
        if n == s_.lower() or (n and (n in s_.lower() or s_.lower() in n)):
            return s_
    keys = {"Linear Algebra": ("matrix", "vector", "eigen", "linear", "svd", "qr", "gram"),
            "Calculus": ("deriv", "integr", "limit", "calculus", "series"),
            "Discrete Math": ("discrete", "graph", "logic", "combinator", "set", "recurrence", "number theory"),
            "Probability": ("probab", "random variable", "distribution"),
            "Statistics": ("statist", "regression", "test", "sampling", "mean", "variance"),
            "Numerical Methods": ("numerical", "newton", "bisection", "simpson", "trapez", "iteration", "interpolation")}
    for s_, ks in keys.items():
        if any(k in n for k in ks):
            return s_
    return "Other"


def add_my_formulas(items: list, source: str) -> int:
    """Add formulas to 'my formulas' (skipping duplicates of built-in and existing ones). Returns how many were added."""
    norm = lambda l: re.sub(r"\s+|\\[,;:! ]|\\q?quad", "", clean_latex(l))
    have = {norm(f["latex"]) for fs in FORMULAS.values() for f in fs} | {norm(f["latex"]) for f in st.session_state.my_formulas}
    added = 0
    for f in items:
        if not f.get("latex") or norm(f["latex"]) in have:
            continue
        have.add(norm(f["latex"]))
        st.session_state.my_formulas.append({"name": str(f.get("name", "Formula")), "latex": clean_latex(f["latex"]),
                                             "meaning": str(f.get("meaning", "")),
                                             "subject": match_subject(f.get("subject", "")), "source": source})
        added += 1
    return added


FORMULA_SYSTEM = """[task:formulas] You are a university mathematics and statistics teacher for BS Computing students.
List the key exam formulas for the topic the student gives (definitions, main results, algorithm steps written
as formulas, and common special cases). Return JSON:
{"formulas": [{"name": "short name", "latex": "correct LaTeX WITHOUT $ signs", "meaning": "one line: what it is / when to use it",
  "subject": "one of: Calculus, Linear Algebra, Discrete Math, Probability, Statistics, Numerical Methods, Other"}]}
Give 5-12 formulas. Use standard textbook notation. Double-check every formula is mathematically correct."""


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
        ".mm-foot{position:fixed;bottom:0;left:0;right:0;text-align:center;font-size:10px;color:#555;border-top:1px solid #ccc;padding:3px 0;background:#fff}body{padding-bottom:30px}@media print{body{margin:8mm}}</style></head><body>"
        "<h1>MathMate AI — Exam Cheat Sheet</h1><p>Open in a browser and press Ctrl+P to print or save as PDF.</p>"
        + "".join(parts) + "<div class='mm-foot'>" + html.escape(BRAND_FOOTER) + "</div></body></html>"
    )


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
CONF_W = {"Weak": 3, "Okay": 2, "Strong": 1}
IMP_W = {"High": 3, "Medium": 2, "Low": 1}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# (learn sessions by confidence, practice sessions by confidence, revision gaps in days)
PLAN_LEVELS = [
    ({"Weak": 3, "Okay": 2, "Strong": 1}, {"Weak": 2, "Okay": 1, "Strong": 1}, (1, 3, 7)),
    ({"Weak": 3, "Okay": 2, "Strong": 1}, {"Weak": 2, "Okay": 1, "Strong": 0}, (1, 3)),
    ({"Weak": 2, "Okay": 1, "Strong": 1}, {"Weak": 1, "Okay": 1, "Strong": 0}, (1, 3)),
    ({"Weak": 2, "Okay": 1, "Strong": 1}, {"Weak": 1, "Okay": 0, "Strong": 0}, (2,)),
    ({"Weak": 1, "Okay": 1, "Strong": 0}, {"Weak": 1, "Okay": 0, "Strong": 0}, (1,)),
]
PLAN_LEVEL_NAMES = ["Full plan: deep learning, practice and 3 spaced revisions per topic",
                    "Balanced plan: learning, practice and 2 revisions per topic",
                    "Compact plan: fewer sessions per topic",
                    "Tight plan: focus on learning weak topics",
                    "Crash plan: the essentials only"]


def to_date(v):
    if v is None:
        return None
    try:
        if pd.isna(v):  # also catches NaT (which is a datetime subclass)
            return None
    except Exception:
        pass
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    try:
        return dt.date.fromisoformat(str(v)[:10])
    except Exception:
        return None


def clean_topics(topics: pd.DataFrame, default_exam: dt.date) -> list:
    rows = []
    for r in topics.to_dict("records"):
        topic = str(r.get("Topic") or "").strip()
        if not topic or topic.lower() in ("nan", "none"):
            continue
        rows.append({
            "Subject": str(r.get("Subject") or "General"),
            "Topic": topic,
            "Confidence": r.get("Confidence") if r.get("Confidence") in CONF_W else "Okay",
            "Importance": r.get("Importance") if r.get("Importance") in IMP_W else "Medium",
            "Exam": to_date(r.get("Exam date")) or default_exam,
        })
    return rows


def _learn_count(base: int, importance: str) -> int:
    if base == 0:
        return 0
    return max(1, base + (1 if importance == "High" else -1 if importance == "Low" else 0))


def build_plan(topics: pd.DataFrame, start: dt.date, default_exam: dt.date, hours: float,
               session_len: int = 50, days_off=(), start_time: dt.time = dt.time(16, 0),
               done_counts: dict | None = None):
    """Smart study plan.

    * Focused sessions with breaks (Pomodoro 25+5 or deep focus 50+10) at real clock times.
    * Each subject can have its own exam date; the day before each exam is for formulas + a mock test.
    * Priority = how weak you are x how important the topic is; urgent deadlines come first.
    * Topics are interleaved (no topic twice in a row, at most 2 sessions of a topic per day).
    * Learn -> Practice -> spaced Revision (1, 3, 7 days later: active recall).
    * If time is short, the plan automatically switches to a lighter level and says so.
    Returns (DataFrame, info dict).
    """
    rows = clean_topics(topics, default_exam)
    if not rows:
        raise ValueError("Add at least one topic.")
    for r in rows:
        if r["Exam"] <= start:
            raise ValueError(f"The exam date for {r['Subject']} ({r['Exam']}) must be after the start date.")
    done_counts = done_counts or {}
    brk = 5 if session_len <= 30 else 10
    per_day = max(1, int(round(hours * 60)) // (session_len + brk))
    last_exam = max(r["Exam"] for r in rows)
    days = [start + dt.timedelta(days=d) for d in range((last_exam - start).days)]
    off = set(days_off or [])

    def slots_on(day):
        return 0 if WEEKDAYS[day.weekday()] in off else per_day

    exams = sorted({r["Exam"] for r in rows})
    final_day = {}
    for ex in exams:
        cands = [d for d in days if d < ex and slots_on(d) > 0]
        final_day[ex] = cands[-1] if cands else None
    if not any(slots_on(d) for d in days):
        raise ValueError("There are no study days before the exam. Remove some days off or change the dates.")
    total_slots = sum(slots_on(d) for d in days)
    reserved = sum(min(2, slots_on(fd)) for fd in {v for v in final_day.values() if v})
    supply = max(0, total_slots - reserved)

    def counts(level, r):
        L, P, G = PLAN_LEVELS[level]
        n_l = max(0, _learn_count(L[r["Confidence"]], r["Importance"]) - done_counts.get((r["Topic"], "Learn"), 0))
        n_p = max(0, P[r["Confidence"]] - done_counts.get((r["Topic"], "Practice"), 0))
        return n_l, n_p, G

    # Per-topic plan level: start everyone on the full plan, then lighten the LEAST important /
    # strongest topics first until the plan fits the time available.
    prio_of = {r["Topic"]: CONF_W[r["Confidence"]] * IMP_W[r["Importance"]] for r in rows}
    lv = {r["Topic"]: 0 for r in rows}

    def need_of():
        return sum(a + b + len(g) for a, b, g in (counts(lv[r["Topic"]], r) for r in rows))

    while need_of() > supply:
        movable = [r for r in rows if lv[r["Topic"]] < len(PLAN_LEVELS) - 1]
        if not movable:
            break
        r = min(movable, key=lambda x: (prio_of[x["Topic"]] + 2 * lv[x["Topic"]], -lv[x["Topic"]]))
        lv[r["Topic"]] += 1
    # If time is left over, give the most important topics a richer plan again.
    for r in sorted(rows, key=lambda x: -prio_of[x["Topic"]]):
        while lv[r["Topic"]] > 0:
            lv[r["Topic"]] -= 1
            if need_of() > supply:
                lv[r["Topic"]] += 1
                break
    demand = need_of()
    level = max(lv.values())

    pending, seq, state = [], 0, {}
    for r in rows:
        n_l, n_p, gaps = counts(lv[r["Topic"]], r)
        prio = CONF_W[r["Confidence"]] * IMP_W[r["Importance"]]
        fd = final_day[r["Exam"]]
        deadline = (fd - dt.timedelta(days=1)) if fd and fd > start else (fd or r["Exam"] - dt.timedelta(days=1))
        state[r["Topic"]] = {"left": n_l + n_p, "gaps": gaps, "row": r, "rev_deadline": fd or deadline}
        for k in range(1, n_l + 1):
            pending.append({"r": r, "type": "Learn", "k": k, "n": n_l, "prio": prio, "release": start,
                            "deadline": deadline, "seq": (seq := seq + 1)})
        for k in range(1, n_p + 1):
            pending.append({"r": r, "type": "Practice", "k": k, "n": n_p, "prio": prio, "release": start,
                            "deadline": deadline, "seq": (seq := seq + 1)})

    def add_revisions(topic, day):
        st_ = state[topic]
        for gap in st_["gaps"]:
            rel = day + dt.timedelta(days=gap)
            pending.append({"r": st_["row"], "type": "Revise", "k": gap, "n": 0, "prio": CONF_W[st_["row"]["Confidence"]] + 1,
                            "release": rel, "deadline": st_["rev_deadline"], "seq": (seq_box.__setitem__(0, seq_box[0] + 1) or seq_box[0])})

    seq_box = [seq]
    for topic, st_ in state.items():
        if st_["left"] == 0:  # already learned & practised (replan): only revisions remain
            add_revisions(topic, start - dt.timedelta(days=1))

    def text(t):
        r, tp = t["r"], t["type"]
        if tp == "Learn":
            part = f" (part {t['k']} of {t['n']})" if t["n"] > 1 else ""
            return f"Learn: {r['Topic']}{part}: notes + voice-teacher explanation + 2 worked examples"
        if tp == "Practice":
            return f"Practice: {r['Topic']}: solve 5 problems on your own (Study Pack › More practice), then check"
        return f"Revise: {r['Topic']}: write the formulas from memory, then 3 quick questions (active recall)"

    order = {"Learn": 0, "Practice": 1, "Revise": 2}
    out = []

    def slot_time(day, i):
        t0 = dt.datetime.combine(day, start_time) + dt.timedelta(minutes=i * (session_len + brk))
        t1 = t0 + dt.timedelta(minutes=session_len)
        return f"{t0:%H:%M}–{t1:%H:%M}"

    for day in days:
        n = slots_on(day)
        if n == 0:
            continue
        i = 0
        for ex, fd in final_day.items():
            if fd == day:
                subs = ", ".join(sorted({r["Subject"] for r in rows if r["Exam"] == ex}))
                for task in (f"Final prep: formula revision with the Cheat Sheet ({subs})",
                             f"Final prep: timed mock test in Exam Mode ({subs}), then review mistakes"):
                    if i < n:
                        out.append({"Date": day.isoformat(), "Day": WEEKDAYS[day.weekday()], "Time": slot_time(day, i),
                                    "Subject": subs, "Topic": "", "Task": task, "Type": "Final prep",
                                    "Minutes": session_len, "Done": False})
                        i += 1
        today_count, last_topic, buffer_added = {}, None, False
        while i < n:
            cands = [t for t in pending if t["release"] <= day <= t["deadline"]
                     and (t["type"] != "Practice" or not any(p["type"] == "Learn" and p["r"]["Topic"] == t["r"]["Topic"]
                                                             for p in pending))]
            nice = [t for t in cands if t["r"]["Topic"] != last_topic and today_count.get(t["r"]["Topic"], 0) < 2]
            pool = nice or cands
            if not pool:
                if not buffer_added and day < max(exams) - dt.timedelta(days=1):
                    out.append({"Date": day.isoformat(), "Day": WEEKDAYS[day.weekday()], "Time": slot_time(day, i),
                                "Subject": "All", "Topic": "", "Task": "Buffer: catch up on anything unfinished, or rest",
                                "Type": "Buffer", "Minutes": session_len, "Done": False})
                    buffer_added = True
                break
            t = min(pool, key=lambda x: (min((x["deadline"] - day).days, 3), -x["prio"], order[x["type"]], x["seq"]))
            pending.remove(t)
            tp = t["r"]["Topic"]
            out.append({"Date": day.isoformat(), "Day": WEEKDAYS[day.weekday()], "Time": slot_time(day, i),
                        "Subject": t["r"]["Subject"], "Topic": tp, "Task": text(t), "Type": t["type"],
                        "Minutes": session_len, "Done": False})
            i += 1
            today_count[tp] = today_count.get(tp, 0) + 1
            last_topic = tp
            if t["type"] in ("Learn", "Practice"):
                state[tp]["left"] -= 1
                if state[tp]["left"] == 0:
                    add_revisions(tp, day)

    missed = sorted({t["r"]["Topic"] for t in pending if t["type"] in ("Learn", "Practice")})
    if level == 0:
        summary = PLAN_LEVEL_NAMES[0]
    elif len(set(lv.values())) > 1:
        summary = ("Smart mix: your weak and important topics get the most sessions; "
                   "easier topics get lighter plans so everything fits your time")
    else:
        summary = PLAN_LEVEL_NAMES[level]
    info = {
        "level": summary, "level_index": level, "topic_levels": {t: PLAN_LEVEL_NAMES[v].split(":")[0] for t, v in lv.items()},
        "per_day": per_day, "session_len": session_len, "break": brk,
        "available_h": round(supply * session_len / 60, 1), "needed_h": round(demand * session_len / 60, 1),
        "unscheduled": missed, "skipped_revisions": sum(1 for t in pending if t["type"] == "Revise"),
        "exams": {str(ex): (final_day[ex].isoformat() if final_day[ex] else None) for ex in exams},
    }
    df = pd.DataFrame(out, columns=["Date", "Day", "Time", "Subject", "Topic", "Task", "Type", "Minutes", "Done"])
    return df, info


def plan_ics(df: pd.DataFrame) -> str:
    """Calendar file (.ics) for Google Calendar / phone calendars."""
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//MathMate AI//Study plan//EN", "CALSCALE:GREGORIAN"]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for i, r in enumerate(df.to_dict("records")):
        try:
            d = dt.date.fromisoformat(str(r["Date"]))
            a, b = str(r["Time"]).split("–")
            t0 = dt.datetime.combine(d, dt.time.fromisoformat(a))
            t1 = dt.datetime.combine(d, dt.time.fromisoformat(b))
        except Exception:
            continue
        summary = str(r["Task"]).replace(",", "\\,").replace(";", "\\;")[:150]
        lines += ["BEGIN:VEVENT", f"UID:mathmate-{i}-{t0:%Y%m%d%H%M}@mathmate", f"DTSTAMP:{stamp}",
                  f"DTSTART:{t0:%Y%m%dT%H%M%S}", f"DTEND:{t1:%Y%m%dT%H%M%S}",
                  f"SUMMARY:{('✅ ' if r.get('Done') else '')}{summary}", f"DESCRIPTION:{r['Subject']} · {r['Type']}",
                  "BEGIN:VALARM", "TRIGGER:-PT10M", "ACTION:DISPLAY", "DESCRIPTION:Study session", "END:VALARM",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


# --------------------------------------------------------------------------- #
# Document reading for Study Pack
# --------------------------------------------------------------------------- #
def _pymupdf_pages(data: bytes) -> list | None:
    """Read a typed PDF with PyMuPDF: text in reading order, headings marked with '## ' (bigger or bold short lines).
    Returns None if PyMuPDF is not installed or cannot open the file (then pypdf is used)."""
    try:
        import pymupdf
    except Exception:
        try:
            import fitz as pymupdf  # older installs
        except Exception:
            return None
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return None
    pages = []
    for i, page in enumerate(doc):
        try:
            d = page.get_text("dict", sort=True)
            lines, sizes = [], []
            for b in d.get("blocks", []):
                for ln in b.get("lines", []):
                    spans = [sp for sp in ln.get("spans", []) if sp.get("text", "").strip()]
                    if not spans:
                        continue
                    text = "".join(sp["text"] for sp in ln["spans"]).strip()
                    size = max(sp["size"] for sp in spans)
                    bold = all((sp.get("flags", 0) & 16) or "bold" in sp.get("font", "").lower() for sp in spans)
                    lines.append((text, size, bold))
                    sizes += [sp["size"] for sp in spans for _ in sp["text"]]
                lines.append(("", 0, False))  # blank line between blocks
            body = float(np.median(sizes)) if sizes else 11.0
            out = []
            for text, size, bold in lines:
                if not text:
                    if out and out[-1] != "":
                        out.append("")
                    continue
                heading = len(text) <= 90 and (size >= body * 1.25 or (bold and size >= body * 1.05 and len(text) <= 70)) \
                    and not re.fullmatch(r"[\d\s.,]+", text)
                out.append(("## " + text) if heading else text)
            text_ = "\n".join(out).strip()
            pages.append((f"Page {i + 1}", text_))
        except Exception:
            try:
                pages.append((f"Page {i + 1}", page.get_text("text", sort=True) or ""))
            except Exception:
                pages.append((f"Page {i + 1}", ""))
    return pages


def page_text_quality(text: str) -> str:
    """'empty' (a scan / picture), 'garbled' (maths or symbols that did not come through as text) or 'ok'."""
    t = (text or "").strip()
    if len(t) < 40:
        return "empty"
    bad = len(re.findall(r"[\ue000-\uf8ff\ufffd]|\(cid:\d+\)", t))
    letters = len(re.findall(r"[A-Za-z]", t))
    if bad >= 5 and bad > 0.02 * len(t):
        return "garbled"
    if letters < 0.25 * len(t) and len(re.findall(r"[^\w\s.,;:()\[\]+\-*/=<>|%$'\"!?]", t)) > 0.15 * len(t):
        return "garbled"
    # formulas that are pictures leave broken lines behind: "always", ".", "= value,", "(", ") or below ("
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    frag = [ln for ln in lines if re.fullmatch(r"[.,;:()\[\]=+\-•]+", ln) or re.search(r"(=|\(|,)\s*$", ln) or re.match(r"^[)=,.]", ln)]
    if len(frag) >= 6 and len(frag) > 0.15 * len(lines):
        return "garbled"
    return "ok"


def pdf_tables_markdown(data: bytes, max_pages: int = 6) -> str:
    """Tables found by PyMuPDF in a typed PDF, as markdown (empty string if none or PyMuPDF missing)."""
    try:
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return ""
    out = []
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        try:
            for t in page.find_tables().tables:
                rows = [[re.sub(r"\s+", " ", str(c or "")).strip() for c in r] for r in (t.extract() or [])]
                rows = [r for r in rows if any(r)]
                if len(rows) >= 2:
                    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                    md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                    out.append(f"Table on page {i + 1}:\n" + "\n".join(md))
        except Exception:
            continue
    return "\n\n".join(out)


def extract_pages(name: str, data: bytes) -> list:
    low = name.lower()
    pages = []
    if low.endswith(".pdf"):
        fast = _pymupdf_pages(data)
        if fast is not None:
            return fast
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
 "concepts": [{"term": "...", "explanation": "2-3 simple sentences: what it is, and why or when it is used (math in $...$)",
               "example": "ONE short worked example in 1-3 lines, with real numbers (math in $...$)"}],
 "formulas": [{"name": "...", "latex": "LaTeX without $ signs", "meaning": "when/how to use it",
               "subject": "one of: Calculus, Linear Algebra, Discrete Math, Probability, Statistics, Numerical Methods, Other"}],
 "examples": [WORKED_JSON plus "source": "notes" or "made"],
 "exam_questions": ["likely exam question", "..."]}
Rules: base everything on the material; include every formula that appears, written in
correct LaTeX. EXAMPLES: if the material contains worked examples or exercises, solve 1-3 of them in FULL
detail and set "source": "notes". If it has NO examples or questions, CREATE 2-3 typical university exam examples
on its main topics and formulas (easy to harder) and set "source": "made". Always return at least 2 examples.
CONCEPTS: give 4-8 key concepts; explain each in plain words a first-year student understands, and give EVERY
concept its own small example with numbers (e.g. for "Null space": "For $A=\\begin{pmatrix}1&2\\\\2&4\\end{pmatrix}$,
$x=(-2,1)$ gives $Ax=0$, so $(-2,1)$ is in Nul$(A)$"). Keep examples short; full solutions go in "examples".
EXAM QUESTIONS: give 3-5; if the material has none, write the questions an examiner would most likely set on it.
Never invent facts outside the subject of the material.""".replace(
    "WORKED_JSON", WORKED_JSON) + WORKED_RULE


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
                pack["concepts"].append({"term": str(c["term"]), "explanation": str(c.get("explanation", "")),
                                         "example": str(c.get("example", "") or "")})
        for f in p.get("formulas", []):
            if isinstance(f, dict) and f.get("latex"):
                k = re.sub(r"\s+", "", clean_latex(f["latex"]))
                if k not in seen_f:
                    seen_f.add(k)
                    pack["formulas"].append({"name": str(f.get("name", "Formula")), "latex": clean_latex(f["latex"]),
                                             "meaning": str(f.get("meaning", "")),
                                             "subject": match_subject(str(f.get("subject", "")))})
        for e in p.get("examples", []):
            if isinstance(e, dict) and e.get("problem"):
                steps = e.get("steps", [])
                pack["examples"].append({"problem": str(e["problem"]),
                                         "steps": [s if isinstance(s, dict) else str(s)
                                                   for s in (steps if isinstance(steps, list) else [steps])],
                                         "answer": str(e.get("answer", "")),
                                         **{k: str(e.get(k) or "") for k in ("given", "find", "concept", "check")},
                                         "from": "made" if str(e.get("source", "")).lower().startswith("made") else "notes"})
        pack["exam_questions"] += [str(q) for q in p.get("exam_questions", []) if str(q).strip()]
    return pack


CARD_COLOURS = [  # (accent, soft background) — readable in light and dark mode
    ("#7C3AED", "rgba(124,58,237,0.10)"), ("#0891B2", "rgba(8,145,178,0.10)"), ("#DB2777", "rgba(219,39,119,0.10)"),
    ("#059669", "rgba(5,150,105,0.10)"), ("#D97706", "rgba(217,119,6,0.11)"), ("#2563EB", "rgba(37,99,235,0.10)"),
]
SUMMARY_ICONS = ["🎯", "💡", "🔑", "📌", "🧠", "⚡", "🌟", "✅"]


def _band(text: str, colour: str, icon: str = "") -> str:
    """A coloured heading band (plain text only, so it is HTML-escaped)."""
    import html as _html
    return (f'<div style="background:linear-gradient(90deg,{colour},{colour}cc);color:#fff;border-radius:12px;'
            f'padding:8px 14px;font-weight:700;font-size:1.02rem;margin:4px 0 6px 0;">{icon} {_html.escape(text)}</div>')


def render_summary_cards(points: list) -> None:
    """Summary as numbered colourful cards (maths still renders, because the text goes through st.markdown)."""
    if not points:
        st.info("No summary for this material.")
        return
    st.markdown('<div style="background:linear-gradient(110deg,#6D28D9,#2563EB 55%,#0891B2);color:#fff;'
                'border-radius:16px;padding:14px 18px;margin-bottom:10px;"><div style="font-size:1.25rem;'
                f'font-weight:800;">📝 Summary · {len(points)} key points</div><div style="opacity:.9;">'
                'The whole lecture at a glance. Read these first, then open Concepts.</div></div>',
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, p in enumerate(points):
        colour, soft = CARD_COLOURS[i % len(CARD_COLOURS)]
        with cols[i % 2]:
            with st.container(border=True):
                st.markdown(f'<div style="height:6px;border-radius:6px;background:{colour};margin:-4px 0 8px 0;"></div>'
                            f'<span style="display:inline-block;background:{colour};color:#fff;border-radius:999px;'
                            f'padding:2px 12px;font-weight:700;font-size:.85rem;">{SUMMARY_ICONS[i % len(SUMMARY_ICONS)]}'
                            f' Point {i + 1}</span>', unsafe_allow_html=True)
                st.markdown(fix_math(p))


def render_concept_cards(concepts: list) -> None:
    """Each concept: a coloured title band, a short explanation, and a highlighted example."""
    if not concepts:
        st.info("No key concepts found in this material.")
        return
    st.markdown('<div style="background:linear-gradient(110deg,#DB2777,#7C3AED 60%,#2563EB);color:#fff;'
                'border-radius:16px;padding:14px 18px;margin-bottom:10px;"><div style="font-size:1.25rem;'
                f'font-weight:800;">💡 Key concepts · {len(concepts)}</div><div style="opacity:.9;">'
                'Each idea explained simply, with a short example.</div></div>', unsafe_allow_html=True)
    for i, c in enumerate(concepts):
        colour, soft = CARD_COLOURS[i % len(CARD_COLOURS)]
        with st.container(border=True):
            term = str(c.get("term", ""))
            if "$" in term or "\\" in term:  # maths in the title: let Streamlit render it
                st.markdown(f"#### {i + 1}. {fix_math(term)}")
            else:
                st.markdown(_band(f"{i + 1}. {term}", colour, "💡"), unsafe_allow_html=True)
            if c.get("explanation"):
                st.markdown(f"**📖 What it means:** {fix_math(c['explanation'])}")
            if c.get("example"):
                st.success(f"**✏️ Example:** {fix_math(c['example'])}")
            else:
                st.caption("Tip: build the study pack again to get a short example for this concept.")


DECISION_SYSTEM = """[task:decision_guide] You are a friendly maths and statistics teacher helping first-year BS Computing
students decide WHEN to use a method and when NOT to. Base it on real-world trade-offs, not textbook fluff.
LANGUAGE: very simple English. Short sentences (under 20 words). Everyday words. If you must use a technical word,
explain it in brackets the first time, e.g. "outliers (values far away from the rest)". Talk to the student ("you").
If lecture NOTES are given, stay consistent with them and use their notation; add general knowledge where needed.
EXAMPLES ARE THE MOST IMPORTANT PART: every situation must have its own tiny example with real numbers or a real case
a student meets (marks, heights, prices, images, matrices, survey data...).
Return JSON exactly like this (math in $...$, each list 3-4 items):
{"topic": "the topic name, cleaned up",
 "assumption": "if the topic is ambiguous, one simple sentence saying which meaning you assumed; else empty string",
 "summary": "1-2 simple sentences: what it is and what problem it solves",
 "when_used": ["a field or everyday task where it is normally used, with a short real case"],
 "advantages": ["a benefit in simple words (accuracy, speed, simplicity, stability, easy to explain...)"],
 "disadvantages": ["a weakness in simple words (cost, assumptions, edge cases, needs lots of data...)"],
 "use_when": [{"condition": "a clear situation that makes it the right choice", "example": "1-2 lines: a tiny case with numbers showing it works"}],
 "avoid_when": [{"situation": "a situation where it is wrong, risky or overkill", "why": "what goes wrong, in one simple sentence",
                 "alternative": "the better method", "example": "1-2 lines: a tiny case with numbers showing the problem and the better choice"}],
 "good_example": {"title": "short title", "story": "a worked example of 3-5 short lines with numbers where the method WORKS well, ending with the answer"},
 "bad_example": {"title": "short title", "story": "a worked example of 3-5 short lines with numbers where using it is a MISTAKE: show what goes wrong and what to do instead"},
 "checklist": {"use_if": "one simple line", "avoid_if": "one simple line", "try_instead": "one simple line naming the alternatives"}}
Be specific: real method names and real conditions (e.g. "fewer than 30 values", "the matrix is very large").
Never invent statistics, studies or sources."""


def make_decision_guide(topic: str, notes_context: str = "") -> dict:
    user = f"TOPIC: {topic}"
    if notes_context.strip():
        user += f"\n\nNOTES (for context):\n{notes_context[:6000]}"
    g = llm_json(DECISION_SYSTEM, user, temperature=0.3, max_tokens=4500)
    return normalise_guide(g, topic)


def normalise_guide(g: dict, topic: str = "") -> dict:
    """Accept the new format and the older one (plain strings), so earlier guides still show."""
    txt = lambda v: str(v or "").strip()
    as_list = lambda v: [txt(x) for x in v if txt(x)] if isinstance(v, list) else ([txt(v)] if txt(v) else [])
    use = []
    for u in g.get("use_when") or []:
        if isinstance(u, dict) and txt(u.get("condition")):
            use.append({"condition": txt(u["condition"]), "example": txt(u.get("example"))})
        elif isinstance(u, str) and u.strip():
            use.append({"condition": u.strip(), "example": ""})
    avoid = []
    for a in g.get("avoid_when") or []:
        if isinstance(a, dict) and txt(a.get("situation")):
            avoid.append({"situation": txt(a["situation"]), "why": txt(a.get("why")),
                          "alternative": txt(a.get("alternative")), "example": txt(a.get("example"))})
        elif isinstance(a, str) and a.strip():
            avoid.append({"situation": a.strip(), "why": "", "alternative": "", "example": ""})
    def story(v, fallback_title):
        if isinstance(v, dict) and txt(v.get("story")):
            return {"title": txt(v.get("title")) or fallback_title, "story": txt(v["story"])}
        if isinstance(v, str) and v.strip():
            return {"title": fallback_title, "story": v.strip()}
        return None
    ck = g.get("checklist") if isinstance(g.get("checklist"), dict) else {}
    return {"topic": txt(g.get("topic")) or topic, "assumption": txt(g.get("assumption")),
            "summary": txt(g.get("summary")), "when_used": as_list(g.get("when_used")),
            "advantages": as_list(g.get("advantages")), "disadvantages": as_list(g.get("disadvantages")),
            "use_when": use, "avoid_when": avoid,
            "good_example": story(g.get("good_example") or g.get("example"), "When it works"),
            "bad_example": story(g.get("bad_example"), "When it goes wrong"),
            "checklist": {k: txt(ck.get(k)) for k in ("use_if", "avoid_if", "try_instead")}}


def decision_markdown(g: dict) -> str:
    g = normalise_guide(g)
    out = [f"# Decision guide: {g['topic']}", ""]
    if g["assumption"]:
        out += [f"*Assumption: {g['assumption']}*", ""]
    out += ["## 1. Quick summary", g["summary"], "", "## 2. When we use it"] + [f"- {x}" for x in g["when_used"]]
    out += ["", "## 3. Advantages"] + [f"- {x}" for x in g["advantages"]]
    out += ["", "## 4. Disadvantages & trade-offs"] + [f"- {x}" for x in g["disadvantages"]]
    out += ["", "## 5. Use it when"]
    for u in g["use_when"]:
        out.append(f"- {u['condition']}" + (f"\n    - *Example:* {u['example']}" if u["example"] else ""))
    out += ["", "## 6. Don't use it when (and better alternatives)"]
    for a in g["avoid_when"]:
        line = f"- {a['situation']}"
        if a["why"]:
            line += f" ({a['why']})"
        if a["alternative"]:
            line += f" → **{a['alternative']}**"
        out.append(line + (f"\n    - *Example:* {a['example']}" if a["example"] else ""))
    for key, head in (("good_example", "✅ Worked example: when it works"), ("bad_example", "❌ Worked example: when it goes wrong")):
        if g[key]:
            out += ["", f"## {head}: {g[key]['title']}", g[key]["story"]]
    ck = g["checklist"]
    out += ["", "## 7. Decision checklist", f"- **Use if:** {ck['use_if']}", f"- **Avoid if:** {ck['avoid_if']}",
            f"- **Try instead:** {ck['try_instead']}"]
    out += ["", "---", f"*{BRAND_FOOTER}*"]
    return "\n".join(out)


def _section_title(n: int, text: str, colour: str) -> None:
    st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin:14px 0 6px 0;">'
                f'<span style="background:{colour};color:#fff;border-radius:999px;width:30px;height:30px;display:inline-flex;'
                f'align-items:center;justify-content:center;font-weight:800;">{n}</span>'
                f'<span style="font-weight:800;font-size:1.12rem;color:{colour};">{text}</span></div>',
                unsafe_allow_html=True)


def _story_lines(text: str) -> str:
    lines = [l.strip() for l in re.split(r"\n+|(?<=[.!?])\s+(?=\d+\.|Step|So|Then|But)", text) if l.strip()]
    return "  \n".join(fix_math(l) for l in lines)


def render_decision_guide(g: dict) -> None:
    import html as _html
    g = normalise_guide(g)
    st.markdown('<div style="background:linear-gradient(110deg,#0F766E,#0891B2 45%,#7C3AED);color:#fff;border-radius:16px;'
                'padding:16px 20px;margin:6px 0 10px 0;"><div style="opacity:.9;font-weight:700;letter-spacing:.08em;'
                f'font-size:.8rem;">🧭 DECISION GUIDE</div><div style="font-size:1.4rem;font-weight:800;">'
                f'{_html.escape(g["topic"])}</div></div>', unsafe_allow_html=True)
    if g["assumption"]:
        st.caption(f"ℹ️ Assumption: {fix_math(g['assumption'])}")
    _section_title(1, "Quick summary", "#7C3AED")
    st.info(fix_math(g["summary"]) or "—")
    _section_title(2, "When we use it", "#0891B2")
    for x in g["when_used"]:
        st.markdown(f"🔹 {fix_math(x)}")
    c1, c2 = st.columns(2)
    with c1:
        _section_title(3, "Advantages", "#059669")
        st.success("\n".join(f"- ✅ {fix_math(x)}" for x in g["advantages"]) or "—")
    with c2:
        _section_title(4, "Disadvantages & trade-offs", "#DC2626")
        st.error("\n".join(f"- ⚠️ {fix_math(x)}" for x in g["disadvantages"]) or "—")

    _section_title(5, "Use it when…", "#059669")
    for u in g["use_when"]:
        with st.container(border=True):
            st.markdown(f"👍 **{fix_math(u['condition'])}**")
            if u["example"]:
                st.success(f"✏️ **Example:** {fix_math(u['example'])}")

    _section_title(6, "Don't use it when… (and what to use instead)", "#D97706")
    for a in g["avoid_when"]:
        with st.container(border=True):
            st.markdown(f"🚫 **{fix_math(a['situation'])}**")
            if a["why"]:
                st.markdown(f"❓ *Why not:* {fix_math(a['why'])}")
            if a["alternative"]:
                st.markdown(f"➡️ **Use instead:** {fix_math(a['alternative'])}")
            if a["example"]:
                st.warning(f"✏️ **Example:** {fix_math(a['example'])}")

    if g["good_example"] or g["bad_example"]:
        _section_title("★", "Worked examples", "#2563EB")
        e1, e2 = st.columns(2)
        if g["good_example"]:
            with e1:
                st.success(f"**✅ When it works: {fix_math(g['good_example']['title'])}**  \n"
                           + _story_lines(g["good_example"]["story"]))
        if g["bad_example"]:
            with e2:
                st.error(f"**❌ When it goes wrong: {fix_math(g['bad_example']['title'])}**  \n"
                         + _story_lines(g["bad_example"]["story"]))

    _section_title(7, "Decision checklist", "#2563EB")
    ck = g["checklist"]
    st.success(f"**✅ Use if:** {fix_math(ck['use_if'])}")
    st.error(f"**⛔ Avoid if:** {fix_math(ck['avoid_if'])}")
    st.info(f"**🔁 Try instead:** {fix_math(ck['try_instead'])}")


def render_decision_tab(pack: dict) -> None:
    st.markdown('<div style="background:linear-gradient(110deg,#0F766E,#0891B2 50%,#7C3AED);color:#fff;border-radius:16px;'
                'padding:14px 18px;margin-bottom:10px;"><div style="font-size:1.25rem;font-weight:800;">🧭 When to use it</div>'
                '<div style="opacity:.92;">Pick a topic and get a decision guide: when to use it, pros and cons, when NOT '
                'to use it, and what to use instead.</div></div>', unsafe_allow_html=True)
    terms = [c["term"] for c in pack.get("concepts", [])]
    c1, c2 = st.columns([1, 1])
    pick = c1.selectbox("A concept from your notes", ["— choose —"] + terms, key="dg_pick") if terms else "— choose —"
    typed = c2.text_input("…or type any topic", placeholder="e.g. SVD in linear algebra", key="dg_typed")
    topic = typed.strip() or (pick if pick != "— choose —" else "")
    guides = pack.setdefault("guides", {})
    if st.button("🧭 Make decision guide", type="primary", disabled=not topic, key="dg_go") and need_ai():
        ctx = "\n---\n".join(best_chunks(topic, st.session_state.get("study_chunks", [])))[:6000] \
            if st.session_state.get("study_chunks") else ""
        with st.spinner(f"Weighing up {topic}…"):
            try:
                guides[topic.lower()] = make_decision_guide(topic, ctx)
                st.session_state.dg_last = topic.lower()
            except Exception as e:
                st.error(ai_error(e))
    key = topic.lower() if topic.lower() in guides else st.session_state.get("dg_last", "")
    g = guides.get(key)
    if not g:
        st.caption("Tip: works for any topic, e.g. “t-test vs z-test”, “Newton's method”, “Gram-Schmidt”, “SVD”.")
        return
    render_decision_guide(g)
    voice_player([("Summary", speakable(g["summary"])),
                  ("Use if", speakable(g["checklist"]["use_if"])),
                  ("Avoid if", speakable(g["checklist"]["avoid_if"])),
                  ("Try instead", speakable(g["checklist"]["try_instead"]))], "dg_voice", "Listen to the checklist")
    st.download_button("⬇️ Download this guide (Markdown)", decision_markdown(g).encode("utf-8"),
                       f"decision_guide_{re.sub(r'[^A-Za-z0-9]+', '_', g['topic'])[:40]}.md", key="dg_dl")
    if len(guides) > 1:
        st.caption("Guides made this session: " + ", ".join(v["topic"] for v in guides.values()))


def pack_markdown(pack: dict) -> str:
    out = [f"# {pack.get('title') or 'Study Pack'}", "", "## Summary"] + [f"- {s}" for s in pack["summary"]]
    out += ["", "## Key concepts"]
    for c in pack["concepts"]:
        out.append(f"- **{c['term']}**: {c['explanation']}")
        if c.get("example"):
            out.append(f"    - *Example:* {c['example']}")
    out += ["", "## Formulas"] + [f"- **{f['name']}**: $${f['latex']}$$ — {f['meaning']}" for f in pack["formulas"]]
    out += ["", "## Solved examples"]
    for i, e in enumerate(pack["examples"], 1):
        out += [f"### Example {i}", e["problem"], ""] + [f"{j}. {step_text(s)}" for j, s in enumerate(e["steps"], 1)]
        out += [f"**Answer:** {e['answer']}", ""]
    if pack.get("more_examples"):
        out += ["## More practice (new problems)"]
        for i, q in enumerate(pack["more_examples"], 1):
            out += [f"### Practice {i} ({q['level']})", q["problem"], ""] + [f"{j}. {step_text(s)}" for j, s in enumerate(q["steps"], 1)]
            out += [f"**Answer:** {q['answer']}", ""]
    for g in (pack.get("guides") or {}).values():
        out += ["", decision_markdown(g).replace("# Decision guide", "## Decision guide", 1)]
    out += ["## Likely exam questions"] + [f"- {q}" for q in pack["exam_questions"]]
    out = [ln for ln in out if ln != f"*{BRAND_FOOTER}*"] + ["", "---", f"*{BRAND_FOOTER}*"]
    return "\n".join(out)


def best_chunks(question: str, chunks: list, k: int = 3) -> list:
    words = {w for w in re.findall(r"[a-zA-Z]{3,}", question.lower())}
    scored = sorted(chunks, key=lambda c: -sum(c.lower().count(w) for w in words))
    return scored[:k]


# --------------------------------------------------------------------------- #
# 🎨 Colourful theme for every page (works in light and dark mode)
# --------------------------------------------------------------------------- #
THEME_CSS = """<style>
/* page banner */
.mm-banner{border-radius:20px;padding:22px 28px;color:#fff;margin:0 0 18px;position:relative;overflow:hidden;
  box-shadow:0 10px 28px rgba(60,40,140,.22)}
.mm-banner:after{content:attr(data-deco);position:absolute;right:20px;top:6px;font-size:54px;opacity:.14;letter-spacing:6px}
.mm-banner h1{color:#fff!important;font-size:34px;font-weight:800;margin:0 0 6px;padding:0;line-height:1.2}
.mm-banner p{color:rgba(255,255,255,.93);font-size:16px;margin:0;max-width:1000px;line-height:1.5}
.mm-banner b{color:#fff}
/* buttons */
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{border-radius:12px!important;font-weight:600!important;
  transition:transform .08s ease,box-shadow .15s ease}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 6px 16px rgba(109,40,217,.18)}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primaryFormSubmit"],
button[data-testid="stBaseButton-primary"],button[data-testid="baseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],button[data-testid="baseButton-primaryFormSubmit"]{
  background:linear-gradient(90deg,#6d28d9,#2563eb)!important;color:#fff!important;border:0!important;
  box-shadow:0 4px 14px rgba(109,40,217,.28)!important}
.stButton>button[kind="secondary"],button[data-testid="stBaseButton-secondary"]{border:1.5px solid rgba(124,58,237,.35)!important}
/* expanders */
[data-testid="stExpander"] details{border-radius:14px!important;border:1px solid rgba(124,58,237,.28)!important;overflow:hidden}
[data-testid="stExpander"] summary{background:linear-gradient(90deg,rgba(124,58,237,.09),rgba(14,165,233,.06))}
/* radio choices as soft pills; the chosen one is highlighted */
[data-testid="stMain"] div[role="radiogroup"] label,section.main div[role="radiogroup"] label{
  background:rgba(124,58,237,.07);border:1px solid rgba(124,58,237,.18);border-radius:999px;padding:4px 12px 4px 8px;margin:2px 6px 2px 0}
[data-testid="stMain"] div[role="radiogroup"] label:has(input:checked),section.main div[role="radiogroup"] label:has(input:checked){
  background:linear-gradient(90deg,rgba(109,40,217,.18),rgba(37,99,235,.14));border-color:rgba(109,40,217,.55)}
/* sidebar */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(109,40,217,.12) 0%,rgba(14,165,233,.07) 55%,rgba(16,185,129,.05) 100%)}
section[data-testid="stSidebar"] div[role="radiogroup"] label{border-radius:10px;padding:3px 8px;margin:1px 0;width:100%}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){
  background:linear-gradient(90deg,#6d28d9,#2563eb)}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p{color:#fff!important;font-weight:700}
/* metrics, tabs, inputs, tables */
[data-testid="stMetric"]{background:linear-gradient(135deg,rgba(109,40,217,.10),rgba(14,165,233,.10));border-radius:14px;
  padding:10px 14px;border:1px solid rgba(124,58,237,.18)}
button[data-baseweb="tab"][aria-selected="true"]{color:#7c3aed!important}
div[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,#7c3aed,#0ea5e9)!important;height:3px!important}
textarea:focus,input:focus{border-color:#7c3aed!important}
[data-testid="stFileUploaderDropzone"],[data-testid="stFileUploadDropzone"]{border:2px dashed rgba(124,58,237,.4)!important;
  background:rgba(124,58,237,.04)!important;border-radius:14px!important}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
h2,h3{background:linear-gradient(90deg,#6d28d9,#0ea5e9);-webkit-background-clip:text;background-clip:text}
[data-testid="stMain"] h2,[data-testid="stMain"] h3{-webkit-text-fill-color:transparent}
.mm-banner h1,.mm-card h3{-webkit-text-fill-color:initial}
</style>"""

PAGE_STYLE = {  # gradient, background symbols
    "solver": ("linear-gradient(120deg,#2563eb 0%,#0ea5e9 55%,#06b6d4 100%)", "∫ d/dx ="),
    "study": ("linear-gradient(120deg,#4f46e5 0%,#7c3aed 60%,#a855f7 100%)", "📄 ∑ ✍"),
    "graph": ("linear-gradient(120deg,#db2777 0%,#9333ea 60%,#6366f1 100%)", "y=f(x)"),
    "cheat": ("linear-gradient(120deg,#059669 0%,#10b981 50%,#14b8a6 100%)", "Σ π √"),
    "prob": ("linear-gradient(120deg,#d97706 0%,#f59e0b 55%,#f97316 100%)", "P(X) μ σ"),
    "tables": ("linear-gradient(120deg,#ea580c 0%,#f97316 50%,#ef4444 100%)", "z t χ² F"),
    "stats": ("linear-gradient(120deg,#0d9488 0%,#0891b2 55%,#2563eb 100%)", "x̄ s r"),
    "exam": ("linear-gradient(120deg,#dc2626 0%,#e11d48 55%,#db2777 100%)", "✓ ✗ ⏱"),
    "planner": ("linear-gradient(120deg,#7c3aed 0%,#6366f1 55%,#0ea5e9 100%)", "📅 ⏰"),
    "assess": ("linear-gradient(120deg,#1e3a8a 0%,#4f46e5 50%,#0891b2 100%)", "Q1 Q2 ✓"),
}


def page_header(title: str, subtitle: str = "", style: str = "study") -> None:
    """Colourful banner at the top of a page (replaces st.title + st.caption)."""
    grad, deco = PAGE_STYLE.get(style, PAGE_STYLE["study"])
    sub = html.escape(str(subtitle or ""))
    sub = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", sub)
    st.markdown(f"<div class='mm-banner' style='background:{grad}' data-deco='{html.escape(deco)}'>"
                f"<h1>{html.escape(title)}</h1>" + (f"<p>{sub}</p>" if sub else "") + "</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# 📷 Give a question (or your working) by typing, photo, camera or PDF / scan
# --------------------------------------------------------------------------- #
QUESTION_OCR_PROMPT = ("You are an OCR engine for a university math or statistics QUESTION (typed, printed, scanned or "
                       "handwritten). Transcribe the question exactly and completely, in reading order: every number, "
                       "matrix, table and condition. Write math in LaTeX inside $...$. If there are several numbered "
                       "questions, keep their numbers. Do NOT solve or explain. Output only the transcription.")
WORKING_OCR_PROMPT = ("You are an OCR engine. This image is a STUDENT'S OWN handwritten or typed working for a math or "
                      "statistics problem. Transcribe it EXACTLY as written, one step per line, in order. Keep the "
                      "student's mistakes exactly as they are: do NOT correct, solve, complete or explain anything. "
                      "Write math in LaTeX inside $...$. Output only the lines.")


def read_images(images: list, prompt: str) -> str:
    cache = st.session_state.setdefault("ocr_cache", {})
    out = []
    bar = st.progress(0.0, text="Reading with AI…") if len(images) > 1 else None
    for i, img in enumerate(images):
        ck = f"{zlib.crc32(img)}_{zlib.crc32(prompt.encode())}"
        if ck not in cache:
            if bar:
                bar.progress(i / len(images), text=f"Reading image {i + 1} of {len(images)}…")
            cache[ck] = ocr_image(img, prompt)
        out.append(cache[ck])
    if bar:
        bar.empty()
    return "\n\n".join(t.strip() for t in out if t.strip())


def input_picker(target: str, what: str, key: str, prompt: str) -> None:
    """Lets the student give text for the box `target` by typing, photo, camera, or a PDF / scanned file.
    Call it BEFORE the text box is drawn: the text that is read is put into the box, ready to edit."""
    src = st.radio(f"How will you give your {what}?", ["⌨️ Type it", "📷 Photo / screenshot", "📸 Camera", "📄 PDF / scanned file"],
                   horizontal=True, key=f"src_{key}")
    if src.startswith("⌨️"):
        return
    images, ready_text = [], ""
    if src.startswith("📷"):
        files = st.file_uploader(f"Upload a photo or screenshot of your {what} (you can add several)",
                                 type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True, key=f"img_{key}")
        images = [f.getvalue() for f in files or []]
    elif src.startswith("📸"):
        shot = st.camera_input(f"Take a clear photo of your {what}", key=f"cam_{key}")
        images = [shot.getvalue()] if shot else []
    else:
        f = st.file_uploader(f"Upload a PDF (typed or scanned) or a .txt file with your {what}", type=["pdf", "txt"],
                             key=f"pdf_{key}")
        if f is not None:
            data = f.getvalue()
            if f.name.lower().endswith(".txt"):
                ready_text = data.decode("utf-8", errors="ignore")
            else:
                try:
                    pages = extract_pages(f.name, data)
                except Exception as e:
                    st.error(f"Couldn't open this PDF: {e}")
                    return
                labels = [p[0] for p in pages]
                pick = st.multiselect("Which page(s)?", labels, default=labels[:1], key=f"pg_{key}") if len(labels) > 1 else labels
                chosen = [i for i, lab in enumerate(labels) if lab in pick]
                typed = "\n\n".join(pages[i][1] for i in chosen if pages[i][1].strip())
                if typed.strip():
                    ready_text = typed
                elif chosen:
                    st.caption("🖨️ This looks like a scanned PDF (pictures of pages), so MathMate will read it with AI.")
                    try:
                        images = pdf_page_images(data, chosen[:4])
                    except Exception as e:
                        st.error(f"Couldn't read the pages: {e}")
                        return
    if images:
        st.image(images[:4], width=300, caption=[f"Image {i}" for i in range(1, min(len(images), 4) + 1)])
    if not images and not ready_text:
        return
    label = "📥 Put this text in the box" if ready_text else f"🔍 Read the {what} from the image"
    if st.button(label, type="primary", key=f"read_{key}"):
        try:
            if ready_text:
                text = ready_text
            elif need_ai():
                with st.spinner(f"Reading your {what}…"):
                    text = read_images(images, prompt)
            else:
                return
            st.session_state.setdefault(f"{target}__undo", []).append(st.session_state.get(target, "") or "")
            st.session_state[target] = text.strip()
            st.success("✅ Done! Check the text in the box below and fix anything that was misread. "
                       + ("If there are several questions, keep only the one you want." if what == "question" else ""))
        except Exception as e:
            st.error(ai_error(e))


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["🏠 Home", "📂 Study Pack", "🧮 Solver", "📈 Graphing Calculator", "📐 Cheat Sheet", "🎲 Probability Lab",
         "📋 Stat Tables", "📊 Stats Lab", "📝 Exam Mode", "📅 Exam Planner", "🗂️ Assessment Generator"]

st.markdown(THEME_CSS, unsafe_allow_html=True)

with st.sidebar:
    st.title("🧮 MathMate AI")
    st.caption("Math + Stats exam prep for BS Computing")
    page = st.radio("Go to", PAGES, label_visibility="collapsed", key="nav")
    days_left = (st.session_state.exam_date - dt.date.today()).days
    if st.session_state.get("exam_date_set") and days_left >= 0:
        st.metric("Days to exam", days_left)
    else:
        st.caption("📅 Set your exam date in **Exam Planner** to start the countdown.")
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
        tdf = st.session_state.topics_df.copy()
        tdf["Exam date"] = tdf["Exam date"].map(lambda v: to_date(v).isoformat() if to_date(v) else None)
        progress = {
            "version": 2,
            "exam_date": st.session_state.exam_date.isoformat(),
            "exam_date_set": bool(st.session_state.get("exam_date_set")),
            "start_date": st.session_state.start_date.isoformat(),
            "hours": st.session_state.hours,
            "session_len": st.session_state.get("session_len", 50),
            "days_off": st.session_state.get("days_off", []),
            "start_time": st.session_state.get("start_time", dt.time(16, 0)).strftime("%H:%M"),
            "plan_info": st.session_state.get("plan_info"),
            "topics": tdf.to_dict("records"),
            "plan": plan_now.to_dict("records") if isinstance(plan_now, pd.DataFrame) else None,
            "quiz_history": st.session_state.quiz_history,
            "weak_topics": st.session_state.weak_topics,
            "my_formulas": st.session_state.my_formulas,
            "topic_stats": st.session_state.get("topic_stats", {}),
        }
        st.download_button("Download progress", json.dumps(progress, indent=1, default=str), "mathmate_progress.json",
                           "application/json")
        up = st.file_uploader("Load progress file", type=["json"], key="progress_up")
        if up is not None and st.button("Load it"):
            try:
                d = json.loads(up.getvalue())
                st.session_state.exam_date = dt.date.fromisoformat(d["exam_date"])
                st.session_state.start_date = dt.date.fromisoformat(d.get("start_date", dt.date.today().isoformat()))
                st.session_state.hours = float(d.get("hours", 3))
                st.session_state.topics_df = normalize_topics(pd.DataFrame(d["topics"]))
                st.session_state.exam_date_set = bool(d.get("exam_date_set", True))
                st.session_state.session_len = int(d.get("session_len", 50))
                st.session_state.days_off = list(d.get("days_off", []))
                st.session_state.start_time = dt.time.fromisoformat(d.get("start_time", "16:00"))
                st.session_state.plan_info = d.get("plan_info")
                st.session_state.topics_ver += 1
                st.session_state.plan = pd.DataFrame(d["plan"]) if d.get("plan") else None
                st.session_state.plan_current = None
                st.session_state.plan_ver += 1
                st.session_state.quiz_history = list(d.get("quiz_history", []))
                st.session_state.weak_topics = list(d.get("weak_topics", []))
                st.session_state.my_formulas = list(d.get("my_formulas", []))
                st.session_state.topic_stats = dict(d.get("topic_stats", {}))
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
HOME_CSS = """
<style>
.mm-hero{background:linear-gradient(120deg,#4f46e5 0%,#7c3aed 45%,#0ea5e9 100%);border-radius:20px;padding:30px 34px;
  color:#fff;box-shadow:0 10px 30px rgba(79,70,229,.25);margin-bottom:18px;position:relative;overflow:hidden}
.mm-hero:after{content:"∑ ∫ π √ λ σ";position:absolute;right:22px;top:12px;font-size:58px;opacity:.13;letter-spacing:8px}
.mm-hero h1{color:#fff;font-size:40px;margin:0 0 6px;padding:0;font-weight:800}
.mm-hero p{color:#eef2ff;font-size:18px;margin:0 0 14px}
.mm-pill{display:inline-block;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.35);color:#fff;
  padding:5px 13px;border-radius:999px;font-size:14px;margin:4px 8px 0 0;font-weight:600}
.mm-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:6px 0 18px}
.mm-stat{border-radius:16px;padding:16px 18px;color:#fff;box-shadow:0 6px 18px rgba(0,0,0,.08)}
.mm-stat .lab{font-size:14px;opacity:.92;font-weight:600}.mm-stat .val{font-size:30px;font-weight:800;margin-top:2px}
.mm-stat .sub{font-size:12px;opacity:.9}
.mm-journey{display:flex;align-items:center;flex-wrap:wrap;gap:8px;background:#f8fafc;border:1px solid #e2e8f0;
  border-radius:16px;padding:14px 16px;margin:4px 0 18px}
.mm-step{display:flex;align-items:center;gap:8px;background:#fff;border:1px solid #e2e8f0;border-radius:12px;
  padding:8px 12px;font-weight:700;color:#1e293b;font-size:15px}
.mm-step .n{background:#4f46e5;color:#fff;border-radius:999px;width:24px;height:24px;display:inline-flex;
  align-items:center;justify-content:center;font-size:13px}
.mm-arrow{color:#94a3b8;font-size:20px;font-weight:700}
.mm-card{border-radius:18px;padding:18px 18px 12px;min-height:268px;background:#fff;border:1px solid #e5e7eb;
  box-shadow:0 6px 18px rgba(15,23,42,.06);border-top:6px solid var(--c);position:relative}
.mm-card .ic{width:46px;height:46px;border-radius:14px;display:flex;align-items:center;justify-content:center;
  font-size:24px;background:var(--bg);margin-bottom:8px}
.mm-card h3{margin:0 0 4px;font-size:19px;color:#0f172a;padding:0}
.mm-card .tag{position:absolute;top:16px;right:16px;font-size:12px;font-weight:700;color:var(--c);background:var(--bg);
  padding:3px 9px;border-radius:999px}
.mm-card p{color:#475569;font-size:14px;margin:0 0 8px;line-height:1.45}
.mm-chip{display:inline-block;font-size:12px;color:#334155;background:#f1f5f9;border-radius:8px;padding:3px 8px;margin:2px 4px 2px 0}
.mm-tip{background:linear-gradient(90deg,#fef3c7,#fde68a);border-radius:14px;padding:12px 16px;color:#78350f;
  font-weight:600;margin-top:10px}
@media (max-width:900px){.mm-stats{grid-template-columns:repeat(2,1fr)}.mm-hero h1{font-size:30px}}
</style>
"""

HOME_FEATURES = [
    ("📂", "Study Pack", "📂 Study Pack", "#4f46e5", "#eef2ff", "Step 1 · Learn",
     "Upload slides, PDFs (even scanned), photos or typed notes. Get a summary, formulas, solved examples and new practice problems in your teacher's style.",
     ["Summary", "Flashcards", "Quiz", "Ask your notes"]),
    ("🧮", "Solver", "🧮 Solver", "#0ea5e9", "#e0f2fe", "Step 2 · Understand",
     "Any math or stats question, solved step by step. Answers are checked by SymPy/SciPy, and the 🎓 voice teacher explains every step.",
     ["✅ Verified", "Check my working", "⌨️ Math keyboard"]),
    ("📈", "Graphing Calculator", "📈 Graphing Calculator", "#ec4899", "#fce7f3", "See it",
     "Draw number lines, 2D graphs (functions, parametric, polar, regions) and 3D surfaces. Roots, peaks, areas and saddle points are marked for you.",
     ["1D · 2D · 3D", "Roots & extrema", "🤖 Explain graph"]),
    ("📐", "Cheat Sheet", "📐 Cheat Sheet", "#10b981", "#d1fae5", "Step 3 · Revise",
     "210+ formulas by subject and subtopic. Tap any formula to see what every symbol means, with a worked example.",
     ["Subject tabs", "Symbols explained", "Printable"]),
    ("🎲", "Probability & Stats Labs", "🎲 Probability Lab", "#f59e0b", "#fef3c7", "Practise",
     "Exact probabilities with graphs, Z/t/χ²/F tables with highlighted look-up, charts with how-to guides, hypothesis tests.",
     ["No tables needed", "Ogive & histogram", "7 tests"]),
    ("📝", "Exam Mode", "📝 Exam Mode", "#ef4444", "#fee2e2", "Step 4 · Test",
     "Timed mock tests, or a 🩺 diagnostic test that measures your level on every topic.",
     ["Timer", "Score per topic", "Explanations"]),
    ("📅", "Exam Planner", "📅 Exam Planner", "#8b5cf6", "#ede9fe", "Step 5 · Plan",
     "A smart timetable from your test scores: weak topics first, breaks, spaced revision, calendar export.",
     ["Clock times", "Replan", "📆 Calendar"]),
    ("🗂️", "Assessment Generator", "🗂️ Assessment Generator", "#1e3a8a", "#e0e7ff", "For teachers",
     "Make assignments, quizzes and semester projects for BSCS, BSSE, Applied Psychology, English and BBA, mapped to CLOs, with a marking rubric, in the NUML format.",
     ["📄 Word", "📕 PDF", "Rubric", "CLOs"]),
]


def _stat(label: str, value: str, sub: str, grad: str) -> str:
    return (f"<div class='mm-stat' style='background:{grad}'><div class='lab'>{label}</div>"
            f"<div class='val'>{value}</div><div class='sub'>{sub}</div></div>")


def page_home():
    st.markdown(HOME_CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='mm-hero'><h1>🧮 MathMate AI</h1>"
        "<p>Your exam-prep partner for <b>Calculus, Linear Algebra, Discrete Math, Probability, Statistics</b> "
        "and <b>Numerical Methods</b></p>"
        "<span class='mm-pill'>✅ Answers verified</span><span class='mm-pill'>🎓 Voice teacher</span>"
        "<span class='mm-pill'>📄 Learns from your notes</span><span class='mm-pill'>🇵🇰 English / Roman Urdu</span>"
        "<span class='mm-pill'>💯 100% free</span></div>", unsafe_allow_html=True)

    dl = (st.session_state.exam_date - dt.date.today()).days
    days_txt = str(dl) if (dl >= 0 and st.session_state.get("exam_date_set")) else "Set date"
    plan = st.session_state.plan_current if st.session_state.plan_current is not None else st.session_state.plan
    if isinstance(plan, pd.DataFrame) and len(plan):
        done = plan.loc[plan["Done"].astype(bool), "Minutes"].sum()
        plan_txt, plan_sub = f"{int(100 * done / max(1, plan['Minutes'].sum()))}%", "of your study plan done"
    else:
        plan_txt, plan_sub = "No plan", "make one in 📅 Exam Planner"
    hist = st.session_state.quiz_history
    avg = f"{round(sum(h['percent'] for h in hist) / len(hist))}%" if hist else "—"
    st.markdown("<div class='mm-stats'>"
                + _stat("⏳ Days to exam", days_txt, "countdown to your paper", "linear-gradient(135deg,#6366f1,#8b5cf6)")
                + _stat("✅ Plan completed", plan_txt, plan_sub, "linear-gradient(135deg,#10b981,#059669)")
                + _stat("📝 Quizzes taken", str(len(hist)), "mock & diagnostic tests", "linear-gradient(135deg,#f59e0b,#ea580c)")
                + _stat("🎯 Average score", avg, "across all quizzes", "linear-gradient(135deg,#0ea5e9,#2563eb)")
                + "</div>", unsafe_allow_html=True)

    if hist:
        fig = go.Figure(go.Scatter(x=list(range(1, len(hist) + 1)), y=[h["percent"] for h in hist], mode="lines+markers",
                                   line=dict(color="#6366f1", width=3), marker=dict(size=9), fill="tozeroy",
                                   fillcolor="rgba(99,102,241,0.12)"))
        fig.update_layout(height=250, margin=dict(l=10, r=10, t=36, b=10), title="📈 Your quiz scores", template="plotly_white",
                          xaxis_title="Attempt", yaxis_title="Score %", yaxis_range=[0, 100])
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, **WIDE)
    if st.session_state.weak_topics:
        st.warning("**🆘 Weak topics found in your quizzes:** " + ", ".join(st.session_state.weak_topics))
    if isinstance(plan, pd.DataFrame) and len(plan):
        today = plan[plan["Date"] == dt.date.today().isoformat()]
        if len(today):
            st.subheader("📌 Today's tasks")
            for r in today.to_dict("records"):
                st.markdown(f"{'✅' if r['Done'] else '⬜'} **{r.get('Time') or str(r['Minutes']) + ' min'}** · "
                            f"{r['Subject']} · {r['Task']}")

    st.markdown("### 🗺️ Your exam journey")
    steps = ["📂 Upload notes", "🧮 Understand", "📐 Revise formulas", "📝 Test yourself", "📅 Plan & repeat"]
    st.markdown("<div class='mm-journey'>" + "<span class='mm-arrow'>➜</span>".join(
        f"<span class='mm-step'><span class='n'>{i}</span>{s_}</span>" for i, s_ in enumerate(steps, 1)) + "</div>",
        unsafe_allow_html=True)

    st.markdown("### ✨ How to use MathMate")
    for row in range(0, len(HOME_FEATURES), 3):
        cols = st.columns(3)
        chunk = HOME_FEATURES[row:row + 3]
        if len(chunk) == 1:
            cols = [cols[1]]
        for col, (icon, title, page_name, color, bg, tag, desc, chips) in zip(cols, chunk):
            with col:
                st.markdown(
                    f"<div class='mm-card' style='--c:{color};--bg:{bg}'><span class='tag'>{tag}</span>"
                    f"<div class='ic'>{icon}</div><h3>{title}</h3><p>{desc}</p>"
                    + "".join(f"<span class='mm-chip'>{c}</span>" for c in chips) + "</div>",
                    unsafe_allow_html=True)
                st.button(f"Open {title} →", key=f"home_open_{page_name}", on_click=go_page, args=(page_name,),
                          **({"width": "stretch"} if _new_width_api() else {"use_container_width": True}))
    st.markdown("<div class='mm-tip'>💾 Tip: free hosting forgets your data when the page refreshes. Use "
                "<b>Save / load progress</b> in the sidebar to keep your plan, scores and formulas.</div>",
                unsafe_allow_html=True)


def page_planner():
    page_header('📅 Exam Crunch Planner', "A smart, day-by-day plan with real clock times. Weak and important topics come first; every "
               "session is a focused block with a break; topics are mixed (interleaved); each topic is revised again "
               "after 1, 3 and 7 days (active recall); the day before each exam is for formulas and a mock test.", style='planner')

    c1, c2, c3 = st.columns(3)
    st.session_state.start_date = c1.date_input("Start studying on", st.session_state.start_date)
    new_exam = c2.date_input("Main exam date", st.session_state.exam_date,
                             help="Subjects with a different exam date can have their own date in the table below.")
    if new_exam != st.session_state.exam_date:
        st.session_state.exam_date_set = True
    st.session_state.exam_date = new_exam
    st.session_state.hours = c3.number_input("Study hours per day", 0.5, 14.0, float(st.session_state.hours), 0.5)
    c4, c5, c6 = st.columns(3)
    style = c4.radio("Session style", ["Pomodoro (25 min + 5 break)", "Deep focus (50 min + 10 break)"],
                     index=1 if st.session_state.get("session_len", 50) == 50 else 0, key="session_style")
    st.session_state.session_len = 25 if style.startswith("Pomodoro") else 50
    st.session_state.start_time = c5.time_input("Start time each day", st.session_state.get("start_time", dt.time(16, 0)))
    st.session_state.days_off = c6.multiselect("Days off (no study)", WEEKDAYS, default=st.session_state.get("days_off", []))

    st.markdown("**Your topics**: add rows with ➕ at the bottom. *Confidence*: how well you know it. "
                "*Importance*: how many marks it carries. *Exam date*: only if that subject's exam is on a different day.")
    topics = st.data_editor(
        st.session_state.topics_df, num_rows="dynamic", **WIDE,
        key=f"topics_editor_{st.session_state.topics_ver}",
        column_config={
            "Subject": st.column_config.SelectboxColumn("Subject", options=SUBJECTS + ["Other"], required=True),
            "Topic": st.column_config.TextColumn("Topic", required=True),
            "Confidence": st.column_config.SelectboxColumn("Confidence", options=["Weak", "Okay", "Strong"], required=True),
            "Importance": st.column_config.SelectboxColumn("Importance", options=["High", "Medium", "Low"], required=True),
            "Exam date": st.column_config.DateColumn("Exam date (optional)", format="YYYY-MM-DD"),
        },
    )
    b1, b2 = st.columns(2)
    known = {str(t).strip().lower() for t in topics["Topic"].astype(str)}
    weak_new = [t for t in st.session_state.weak_topics if t.strip().lower() not in known]
    if weak_new and b1.button(f"➕ Add {len(weak_new)} weak topic(s) from your quizzes"):
        extra = pd.DataFrame([["Other", t, "Weak", "High", None] for t in weak_new], columns=TOPIC_COLS)
        st.session_state.topics_df = normalize_topics(pd.concat([topics, extra], ignore_index=True))
        st.session_state.topics_ver += 1
        st.rerun()
    pack = st.session_state.get("study_pack")
    pack_terms = [c["term"] for c in (pack or {}).get("concepts", []) if c["term"].strip().lower() not in known][:10]
    if pack_terms and b2.button(f"➕ Add {len(pack_terms)} topic(s) from your study pack"):
        extra = pd.DataFrame([["Other", t, "Okay", "Medium", None] for t in pack_terms], columns=TOPIC_COLS)
        st.session_state.topics_df = normalize_topics(pd.concat([topics, extra], ignore_index=True))
        st.session_state.topics_ver += 1
        st.rerun()

    # ---- How is each topic's level decided? ----
    st.markdown("#### How should MathMate judge your level on each topic?")
    src = st.radio("Level source", ["📝 From my test results", "✋ I'll rate myself"], horizontal=True,
                   key="conf_source", label_visibility="collapsed")
    if src.startswith("📝"):
        rows = []
        for r in topics.to_dict("records"):
            t = str(r.get("Topic") or "").strip()
            if not t or t.lower() == "nan":
                continue
            c, n = topic_score(t)
            rows.append({"Topic": t, "Test score": f"{c}/{n} ({round(100 * c / n)}%)" if n else "not tested yet",
                         "Level from test": level_from_score(c, n) if n else "—", "Your table says": r.get("Confidence")})
        tested = [x for x in rows if x["Level from test"] != "—"]
        if not tested:
            st.info("No test results yet. Take a **🩺 Diagnostic test** first: it checks each of your topics and "
                    "then sets Weak / Okay / Strong for you.")
            st.button("🩺 Take the diagnostic test", type="primary", on_click=go_page,
                      args=("📝 Exam Mode",), kwargs={"exam_kind": "🩺 Diagnostic test on my planner topics"})
        else:
            st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE)
            st.caption("Rule: 80% or more → Strong · 50–79% → Okay · below 50% → Weak. "
                       "Topics not tested yet keep the level you chose.")
            changes = sum(1 for x in tested if x["Level from test"] != x["Your table says"])
            if changes and st.button(f"✅ Use my test results ({changes} topic level(s) will change)", type="primary"):
                upd = topics.copy()
                for i, r in upd.iterrows():
                    c, n = topic_score(str(r["Topic"]))
                    if n:
                        upd.at[i, "Confidence"] = level_from_score(c, n)
                st.session_state.topics_df = normalize_topics(upd)
                st.session_state.topics_ver += 1
                st.rerun()
            elif not changes:
                st.success("✅ Your topic levels already match your test results.")
            st.button("🩺 Test me again", on_click=go_page, args=("📝 Exam Mode",),
                      kwargs={"exam_kind": "🩺 Diagnostic test on my planner topics"})
    else:
        st.caption("Set **Confidence** yourself in the table above: Weak (below medium), Okay (medium) or Strong (good).")

    # ---- Weak topics: jump straight to help ----
    weak_rows = [r for r in topics.to_dict("records")
                 if str(r.get("Topic") or "").strip() and r.get("Confidence") == "Weak"]
    if weak_rows:
        st.markdown("#### 🆘 Topics below medium: study them now")
        for k, r in enumerate(weak_rows):
            t, subj = str(r["Topic"]), str(r.get("Subject") or "")
            c, n = topic_score(t)
            cols = st.columns([3, 1.2, 1.2, 1.3, 1.2])
            cols[0].markdown(f"**{t}** · {subj}" + (f"  \n<small>test: {c}/{n}</small>" if n else ""), unsafe_allow_html=True)
            cols[1].button("📐 Formulas", key=f"wk_f_{k}", on_click=go_page, args=("📐 Cheat Sheet",),
                           kwargs={"cheat_q": search_word(t)})
            cols[2].button("📝 Quiz", key=f"wk_q_{k}", on_click=go_page, args=("📝 Exam Mode",),
                           kwargs={"exam_kind": "📝 Mock test", "exam_topics": t,
                                   **({"exam_subject": subj} if subj in SUBJECTS else {})})
            cols[3].button("✍️ Examples", key=f"wk_e_{k}", on_click=go_page, args=("📂 Study Pack",),
                           kwargs={"pack_source": "✍️ Type or paste text",
                                   "pack_text": f"{t} ({subj}): explain the topic with worked examples"})
            cols[4].button("🧮 Solve", key=f"wk_s_{k}", on_click=go_page, args=("🧮 Solver",),
                           kwargs={"solver_problem": f"Give me a typical exam question on {t} ({subj}) and solve it step by step"})

    def make(done_counts=None, keep=None, start=None):
        df, info = build_plan(topics, start or st.session_state.start_date, st.session_state.exam_date,
                              st.session_state.hours, st.session_state.session_len, st.session_state.days_off,
                              st.session_state.start_time, done_counts)
        if keep is not None and len(keep):
            df = pd.concat([keep, df], ignore_index=True)
        st.session_state.topics_df = topics.reset_index(drop=True)
        st.session_state.plan, st.session_state.plan_info = df, info
        st.session_state.plan_current = None
        st.session_state.plan_ver += 1
        st.session_state.topics_ver += 1
        st.session_state.exam_date_set = True

    if st.button("🗓️ Make my study plan", type="primary"):
        try:
            make()
            st.rerun()
        except ValueError as e:
            st.error(str(e))

    plan = st.session_state.plan
    if not (isinstance(plan, pd.DataFrame) and len(plan)):
        return
    for col, default in (("Time", ""), ("Topic", ""), ("Day", "")):
        if col not in plan.columns:
            plan[col] = default
    info = st.session_state.get("plan_info") or {}
    if info:
        st.info(f"**{info.get('level', '')}.** You have about **{info.get('available_h')} h** of study time "
                f"({info.get('per_day')} × {info.get('session_len')}-min sessions a day, with {info.get('break')}-min breaks); "
                f"the plan uses **{info.get('needed_h')} h**.")
        if info.get("unscheduled"):
            st.warning("⚠️ Not enough time to fully cover: **" + ", ".join(info["unscheduled"]) + "**. Add study hours, "
                       "remove a day off, start earlier, or mark some topics *Strong* / *Low* importance.")

    today = dt.date.today().isoformat()
    current = st.session_state.plan_current if st.session_state.plan_current is not None else plan
    todays = current[current["Date"] == today]
    st.subheader("📌 Today")
    if len(todays):
        for r in todays.to_dict("records"):
            st.markdown(f"{'✅' if r['Done'] else '⬜'} **{r.get('Time', '')}** · {r['Subject']} · {r['Task']}")
    else:
        nxt = current[current["Date"] > today]
        st.caption("No sessions today." + (f" Next session: {nxt.iloc[0]['Date']} at {nxt.iloc[0]['Time']}." if len(nxt) else ""))

    st.subheader("Your plan")
    st.caption("Tick ✔ Done as you finish each session. Missed some? Press ♻️ Replan and the rest moves to the coming days.")
    edited = st.data_editor(
        plan, hide_index=True, key=f"plan_editor_{st.session_state.plan_ver}", **WIDE,
        column_order=["Done", "Date", "Day", "Time", "Subject", "Type", "Task"],
        disabled=["Date", "Day", "Time", "Subject", "Topic", "Task", "Type", "Minutes"],
        column_config={"Done": st.column_config.CheckboxColumn("Done", width="small"),
                       "Task": st.column_config.TextColumn("Task", width="large")},
    )
    st.session_state.plan_current = edited
    done = edited.loc[edited["Done"].astype(bool), "Minutes"].sum()
    total = edited["Minutes"].sum()
    st.progress(min(1.0, done / max(1, total)))
    due = edited[edited["Date"] < today]
    due_done = int(due["Done"].astype(bool).sum())
    if len(due):
        behind = len(due) - due_done
        if behind == 0:
            st.success(f"🎯 On track! {int(done)} of {int(total)} minutes done ({int(100 * done / max(1, total))}%).")
        else:
            st.warning(f"⏳ You are {behind} session(s) behind. Press ♻️ Replan to spread them over the coming days.")
    else:
        st.caption(f"{int(done)} of {int(total)} minutes done ({int(100 * done / max(1, total))}%).")

    per_day = edited.groupby(["Date", "Type"])["Minutes"].sum().unstack(fill_value=0)
    fig = go.Figure()
    colors = {"Learn": "#2b6cb0", "Practice": "#38a169", "Revise": "#d69e2e", "Final prep": "#c53030", "Buffer": "#a0aec0"}
    for tp in [c for c in colors if c in per_day.columns]:
        fig.add_bar(x=per_day.index, y=per_day[tp], name=tp, marker_color=colors[tp])
    fig.update_layout(barmode="stack", height=260, margin=dict(l=10, r=10, t=30, b=10), title="Minutes per day",
                      legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, **WIDE)

    c1, c2, c3 = st.columns(3)
    if c1.button("♻️ Replan from today (keeps what you've done)"):
        try:
            past_done = edited[edited["Done"].astype(bool)]
            counts_done = {}
            for r in past_done.to_dict("records"):
                if r.get("Topic") and r["Type"] in ("Learn", "Practice"):
                    counts_done[(r["Topic"], r["Type"])] = counts_done.get((r["Topic"], r["Type"]), 0) + 1
            keep = past_done.copy()
            start = max(dt.date.today(), st.session_state.start_date)
            st.session_state.start_date = start
            make(counts_done, keep, start)
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    c2.download_button("📆 Add to my calendar (.ics)", plan_ics(edited).encode("utf-8"), "study_plan.ics", "text/calendar",
                       help="Open this file to add every session to Google Calendar or your phone calendar, with reminders.")
    c3.download_button("⬇️ Download plan (CSV / Excel)", edited.to_csv(index=False).encode("utf-8"), "study_plan.csv", "text/csv")


SIMILAR_SYSTEM = """[task:similar] You are an experienced exam paper setter for BS Computing courses in
Calculus, Linear Algebra, Discrete Math, Probability and Statistics. You are given worked examples and
notes from the student's own lecture. Write NEW practice problems on the SAME topic(s), in the SAME
style, notation and format as the lecture's examples, but LEVEL.
Each problem must be genuinely new: different numbers and context, and where asked, one extra step or
idea (e.g. combine two rules, add a condition, ask for an interpretation, or work backwards).
Return JSON:
{"problems": [{"topic": "...", "problem": "full question (math in $...$)",
  "what_is_new": "one line: how it differs from / goes beyond the lecture example",
  "given": "...", "find": "...", "concept": "...",
  "steps": [{"title": "...", "why": "...", "work": ["LaTeX line", "LaTeX line"]}],
  "answer": "final answer (math in $...$)", "check": "...",
  "verify": VERIFY}]}
Rules: solve every problem in FULL detail; keep it solvable by hand in an exam; do not copy the lecture's
numbers; double-check each answer before returning.""" + WORKED_RULE

LEVELS = {
    "Same level as the notes": "at the SAME difficulty as the lecture examples",
    "A little more technical": "a LITTLE MORE TECHNICAL than the lecture examples (one extra step or concept each)",
    "Exam-level challenging": "at a CHALLENGING final-exam level (multi-step, combining ideas)",
}


EXAMPLES_SYSTEM = """[task:make_examples] You are an experienced university examiner for BS Computing courses
(Calculus, Linear Algebra, Discrete Math, Probability, Statistics, Numerical Methods). The student's lecture notes
may have NO worked examples or questions. Using ONLY the topics, definitions and formulas in the notes, write
typical exam-style worked examples, from easier to harder, covering different main topics, and the questions an
examiner would most likely set. Return JSON:
{"examples": [WORKED_JSON], "exam_questions": ["likely exam question", "..."]}
Double-check every answer.""".replace("WORKED_JSON", WORKED_JSON) + WORKED_RULE


def make_examples(pack: dict, chunks: list, n: int = 3) -> dict:
    """Create worked examples (and likely exam questions) when the notes have none."""
    have = "\n".join(f"- {e['problem']}" for e in pack.get("examples", [])) or "(none)"
    user = (f"Write exactly {n} NEW worked examples (different from these existing ones: {have}) and 5 likely exam questions."
            f"\n\nTITLE: {pack.get('title', '')}\n\nSUMMARY:\n" + "\n".join(pack.get("summary", []))
            + "\n\nCONCEPTS:\n" + "\n".join(f"{c['term']}: {c['explanation']}" for c in pack.get("concepts", []))
            + "\n\nFORMULAS:\n" + "\n".join(f"{f['name']}: {f['latex']}" for f in pack.get("formulas", [])[:20])
            + "\n\nNOTES EXCERPT:\n" + "\n---\n".join(chunks[:2])[:6000])
    raw = llm_json(EXAMPLES_SYSTEM, user, 0.4, max_tokens=7000)
    made = merge_pack([{"examples": [{**e, "source": "made"} for e in raw.get("examples", []) if isinstance(e, dict)],
                        "exam_questions": raw.get("exam_questions", [])}])
    return {"examples": made["examples"][:n], "exam_questions": made["exam_questions"]}


def _add_examples(n: int) -> None:
    """Button callback: add AI-made worked examples to the current study pack."""
    pack = st.session_state.get("study_pack")
    if not pack or not need_ai():
        return
    try:
        new = make_examples(pack, st.session_state.get("study_chunks", []), n)
        pack["examples"] += new["examples"]
        if not pack.get("exam_questions"):
            pack["exam_questions"] = new["exam_questions"]
        st.session_state.pack_msg = f"✅ Added {len(new['examples'])} new worked example(s)."
    except Exception as e:
        st.session_state.pack_msg = "⚠️ " + ai_error(e)


def generate_similar(pack: dict, chunks: list, n: int, level: str, topic: str) -> list:
    ex = pack.get("examples", [])
    if topic != "All topics":
        chosen = [e for e in ex if topic.lower() in (e["problem"] + " ".join(map(step_text, e["steps"]))).lower()] or ex
    else:
        chosen = ex
    ref = "\n\n".join(
        f"EXAMPLE {i}:\n{e['problem']}\nSolution:\n" + "\n".join(map(step_text, e["steps"])) + f"\nAnswer: {e['answer']}"
        for i, e in enumerate(chosen[:4], 1)
    ) or ("(the notes have NO worked examples: write typical university exam problems on the topics and formulas "
          "in the notes, in standard textbook notation)")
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
            "steps": [x if isinstance(x, dict) else str(x) for x in (steps if isinstance(steps, list) else [steps])],
            "answer": str(q.get("answer", "")), "verify": q.get("verify"), "level": level,
            **{k: str(q.get(k) or "") for k in ("given", "find", "concept", "check")},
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
    steps = [step_text(s) for s in steps]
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
            st.markdown(SOL_CSS + "<span class='mm-tag' style='background:linear-gradient(90deg,#4f46e5,#7c3aed)'>"
                        f"📝 PROBLEM {i}</span>", unsafe_allow_html=True)
            st.caption(f"{q['topic']} · {q['level']}")
            st.info(fix_math(q["problem"]))
            if q.get("what_is_new"):
                st.caption(f"🔺 What's new: {q['what_is_new']}")
            if st.toggle("Show full solution", key=f"sol_{i}_{zlib.crc32(q['problem'].encode())}"):
                render_worked(q, show_question=False)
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
            if len(pack["examples"]) < 2 or not pack["exam_questions"]:
                bar.progress(max_parts / (max_parts + 1), text="Your notes have no examples, so writing some…")
                try:
                    new = make_examples(pack, chunks, 3 - min(len(pack["examples"]), 2))
                    pack["examples"] += new["examples"]
                    pack["exam_questions"] = pack["exam_questions"] or new["exam_questions"]
                except Exception as me:
                    st.warning(f"Couldn't write extra examples: {ai_error(me)}")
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
            pack["formulas_added"] = add_my_formulas(pack["formulas"], source_name)
            bar.progress(1.0, text="Done!")
        except Exception as e:
            bar.empty()
            st.error(ai_error(e))


def page_study_pack():
    page_header('📂 Study Pack from your notes', "Give MathMate your lecture slides, a PDF (typed or scanned), photos of your notes, or just type / "
               "paste text. It builds a summary, key concepts, formulas, solved examples, new practice problems, "
               "a quiz, flashcards and likely exam questions.", style='study')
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
                quality = [page_text_quality(t) for _, t in pages]
                empty = [i for i, q_ in enumerate(quality) if q_ != "ok"]
                n_garbled = sum(1 for q_ in quality if q_ == "garbled")
                fid = f"{up.name}_{zlib.crc32(data)}"
                if empty:
                    scanned = all(q_ == "empty" for q_ in quality)
                    if scanned:
                        st.warning(f"🖨️ This PDF looks **scanned** (pictures of pages, {len(pages)} page(s)). "
                                   "MathMate can read it with AI, including handwriting and formulas.")
                    else:
                        st.info(f"{len(empty)} page(s) need AI reading: " +
                                ", ".join(x for x in (f"{len(empty) - n_garbled} with no typed text (pictures or scans)" if len(empty) > n_garbled else "",
                                                      f"{n_garbled} where the maths symbols did not come through cleanly" if n_garbled else "") if x) +
                                ". The other pages are read directly (fast, no AI needed).")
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
        txt = st.text_area("Type or paste your notes, questions or a past paper", height=260, key="pack_text",
                           placeholder="Paste lecture notes or a question set, or just type a topic or one question, "
                                       "e.g. 'find derivative of sin(x)' or 'Bayes theorem'…\n"
                                       "Math can be typed normally, e.g. mean = sum(x)/n, or in LaTeX like $\\bar{x}$.")
        t = txt.strip()
        math_keyboard("pack_text")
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
    st.caption(f"From: {pack.get('source', 'your file')} · {pack.get('formulas_added', 0)} new formula(s) were added to the "
               "📐 Cheat Sheet under their subject (marked 📌).")
    sections = ["📝 Summary", "💡 Concepts", "🧭 When to use it", "📐 Formulas", "✍️ Solved examples", "🆕 More practice",
                "❓ Quiz", "🃏 Flashcards", "🎯 Likely exam questions", "💬 Ask your notes", "📘 Complete guide"]
    # A remembered selector (instead of st.tabs) so the page stays on the chosen section after any click.
    sec = st.radio("Section", sections, horizontal=True, key="pack_section", label_visibility="collapsed")
    st.divider()
    if sec == sections[0]:
        render_summary_cards(pack["summary"])
        voice_player([(f"Point {i}", speakable(x)) for i, x in enumerate(pack["summary"], 1)],
                     "summary_voice", "Listen to the summary")
    if sec == sections[2]:
        render_decision_tab(pack)
    if sec == sections[1]:
        render_concept_cards(pack["concepts"])
        voice_player([(c["term"], speakable(c["explanation"]
                                            + (" For example, " + c["example"] if c.get("example") else "")))
                      for c in pack["concepts"]], "concepts_voice", "Listen to the concepts")
    if sec == sections[3]:
        if not pack["formulas"]:
            st.info("No formulas found in this material.")
        for f in pack["formulas"]:
            st.markdown(f"**{f['name']}** — {f['meaning']}")
            show_latex(f["latex"])
    if sec == sections[4]:
        if st.session_state.get("pack_msg"):
            st.info(st.session_state.pop("pack_msg"))
        if not pack["examples"]:
            st.warning("Your notes don't contain any worked examples. MathMate can write typical exam examples "
                       "on these topics for you, fully solved step by step.")
        elif any(e.get("from") == "made" for e in pack["examples"]):
            st.caption("📄 = solved from your notes · 🤖 = written by MathMate on your topics (your notes had no example for it)")
        for i, e in enumerate(pack["examples"], 1):
            tag = "🤖" if e.get("from") == "made" else "📄"
            with st.expander(f"{tag} Example {i}: {plain_label(e['problem'])}", expanded=i == 1):
                if e.get("from") == "made":
                    st.caption("🤖 Written by MathMate on a topic from your notes (not copied from your notes).")
                render_worked(e)
                voice_teacher_block(e["problem"], e["steps"], e["answer"], "ex")
        c1, c2 = st.columns([1, 2])
        n_new = c2.select_slider("How many", [1, 2, 3, 4], 2, key="n_new_examples", label_visibility="collapsed")
        if c1.button("✨ Write worked examples for me" if not pack["examples"] else "➕ Write more worked examples",
                     type="primary" if not pack["examples"] else "secondary", key="add_examples"):
            with st.spinner("Writing fully solved examples on your topics…"):
                _add_examples(n_new)
            st.rerun()
    if sec == sections[5]:
        more_practice_tab(pack)
    if sec == sections[6]:
        if pack.get("quiz"):
            render_quiz(pack["quiz"], "pack_quiz", f"Study pack: {pack.get('title', '')}")
        else:
            st.info("No quiz for this pack.")
    if sec == sections[7]:
        cards = [(c["term"], c["explanation"] + (f"\n\n✏️ Example: {c['example']}" if c.get("example") else ""), False)
                 for c in pack["concepts"]] + \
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
    if sec == sections[8]:
        if st.session_state.get("pack_msg"):
            st.info(st.session_state.pop("pack_msg"))
        if not pack["exam_questions"]:
            st.warning("Your notes don't contain exam questions. MathMate can write the questions an examiner would most likely set.")
            if st.button("✨ Write likely exam questions", type="primary", key="add_questions"):
                with st.spinner("Writing likely exam questions…"):
                    _add_examples(2)
                st.rerun()
        for q in pack["exam_questions"]:
            st.markdown(f"- {q}")
    if sec == sections[10]:
        render_complete_guide(pack)
    if sec == sections[9]:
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
 "given": "data in the question (math in $...$)", "find": "what is asked", "concept": "definition / theorem / formula used (math in $...$)",
 "steps": [{"title": "short action for this step", "explanation": "why we do this step and which rule (math inside $...$)",
            "work": ["EVERY line of working for this step, each as pure LaTeX without $ (each row operation with the matrix after it, each substitution, each simplification)"],
            "math": "the key LaTeX result of this step, no $",
            "teach": "VOICE TEACHER: 2-4 spoken sentences that EXPLAIN this step like a teacher in class: why we do it, the rule or idea behind it, how it follows from the previous step, and what to watch out for. Plain spoken words only, no symbols or LaTeX (say 'x squared', 'n choose k')."}],
 "intro_teach": "VOICE TEACHER: 2-3 spoken sentences before the steps: what kind of problem this is, how we recognise it, and the plan / formula we will use and why",
 "outro_teach": "VOICE TEACHER: 2-3 spoken sentences after the answer: what the answer means in words, a quick sense-check, and the one key takeaway for the exam",
 "final_answer": "short text with $math$", "final_latex": "LaTeX, no $",
 "check": "one line that checks the answer",
 "tip": "one exam tip or common mistake",
 "verify": VERIFY}
Write the solution like a full-marks exam answer: 4-10 steps, nothing skipped, every intermediate line shown.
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
    page_header('🧮 Step-by-step Solver', "Math **and** statistics problems. Final answers are re-computed with SymPy/SciPy, "
               "so you know when to trust the AI.", style='solver')
    mode = st.radio("What do you want?", ["Solve a problem", "Check my solution"], horizontal=True, key="solver_mode",
                    format_func=lambda m: {"Solve a problem": "🧠 Solve a problem for me",
                                           "Check my solution": "✅ Check my own solution"}[m])
    subject = st.selectbox("Subject", ["Auto-detect"] + SUBJECTS)
    examples = {
        "Calculus": "d/dx (x² sin x)",
        "Linear Algebra": "Find the eigenvalues of [[2, 1], [1, 2]]",
        "Discrete Math": "How many ways can a committee of 3 be chosen from 10 students?",
        "Probability": "A fair coin is tossed 10 times. Find P(exactly 4 heads).",
        "Statistics": "Find the sample mean and standard deviation of 12, 15, 11, 18, 14",
    }
    with st.container(border=True):
        st.markdown(SOL_CSS + "<span class='mm-tag' style='background:linear-gradient(90deg,#4f46e5,#7c3aed)'>"
                    "📝 1 · YOUR QUESTION</span>", unsafe_allow_html=True)
        input_picker("solver_problem", "question", "solver_q", QUESTION_OCR_PROMPT)
        problem = st.text_area("Problem", placeholder=examples.get(subject, "e.g. " + examples["Probability"]),
                               height=110, key="solver_problem")
        math_keyboard("solver_problem", expanded=False)
    working = ""
    if mode == "Check my solution":
        with st.container(border=True):
            st.markdown("<span class='mm-tag' style='background:linear-gradient(90deg,#f59e0b,#ef4444)'>"
                        "✍️ 2 · YOUR WORKING</span>", unsafe_allow_html=True)
            st.caption("Type your steps, or take a photo of your handwritten working: MathMate copies it exactly, "
                       "mistakes included, and then checks it.")
            input_picker("solver_working", "working", "solver_w", WORKING_OCR_PROMPT)
            working = st.text_area("Your working (one step per line)", height=170, key="solver_working",
                                   placeholder="d/dx (x² sin x)\n= 2x sin x + x² sin x\n...")
            math_keyboard("solver_working")
    if st.button("Solve" if mode == "Solve a problem" else "Check my working", type="primary"):
        if not problem.strip():
            st.warning("Type your question, or read it from a photo or PDF first.")
        elif mode == "Check my solution" and not working.strip():
            st.warning("Type your working, or read it from a photo first.")
        elif need_ai():
            sys_prompt = (SOLVER_SYSTEM if mode == "Solve a problem" else CHECK_SYSTEM).replace("VERIFY", VERIFY_DOC)
            user = f"Subject: {subject}\nProblem: {problem}"
            if working:
                user += "\n\nStudent's working:\n" + "\n".join(f"{i}. {l}" for i, l in enumerate(working.splitlines(), 1) if l.strip())
            with st.spinner("Thinking…"):
                try:
                    st.session_state.solver_out = {"mode": mode, "data": llm_json(sys_prompt, user, 0.1), "problem": problem,
                                                   "working": working}
                except Exception as e:
                    st.error(ai_error(e))
    out = st.session_state.solver_out
    if not out or out["mode"] != mode:
        return
    d = out["data"]
    if mode == "Solve a problem":
        st.caption(f"{d.get('subject', '')} · {d.get('topic', '')}")
        render_solution(out.get("problem") or st.session_state.get("solver_problem", ""), d.get("steps", []), d.get("final_answer", ""),
                        d.get("given", ""), d.get("find", ""), d.get("concept", ""), d.get("check", ""))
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
        look = (("linear-gradient(120deg,#059669,#10b981)", "🎉 Correct! Your working is right.") if verdict == "correct" else
                ("linear-gradient(120deg,#d97706,#f59e0b)", "🟠 Partly correct: one step needs fixing") if "partial" in verdict else
                ("linear-gradient(120deg,#dc2626,#f43f5e)", "❌ Not correct yet: let's find the mistake"))
        st.markdown(f"<div class='mm-banner' style='background:{look[0]};padding:16px 24px' data-deco='✓ ✗'>"
                    f"<h1 style='font-size:26px;margin:0'>{look[1]}</h1></div>", unsafe_allow_html=True)
        st.markdown(f"**Question:** {fix_math(out.get('problem', ''))}")
        lines = [l for l in str(out.get("working", "")).splitlines() if l.strip()]
        try:
            bad = int(d.get("first_wrong_step") or 0)
        except (TypeError, ValueError):
            bad = 0
        if lines:
            st.markdown(SOL_CSS + "<span class='mm-tag' style='background:linear-gradient(90deg,#4f46e5,#7c3aed)'>"
                        "🧾 YOUR WORKING, LINE BY LINE</span>", unsafe_allow_html=True)
            for i, l in enumerate(lines, 1):
                if bad and i == bad:
                    st.error(f"❌ **Line {i}:** {l}")
                elif bad and i > bad:
                    st.caption(f"Line {i}: {l}  ·  (this follows from the wrong line)")
                else:
                    st.success(f"✅ **Line {i}:** {l}")
        if verdict != "correct":
            if d.get("what_went_wrong"):
                st.warning(f"**🔍 What went wrong:** {fix_math(d.get('what_went_wrong', ''))}")
            if d.get("correct_step"):
                st.info(f"**✏️ It should be:** {fix_math(d.get('correct_step', ''))}")
        if d.get("correct_final_answer"):
            st.success(f"**✅ Correct final answer:** {fix_math(d.get('correct_final_answer', ''))}")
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


def _split_top(latex: str, pattern: str) -> list:
    parts, depth, i, cur = [], 0, 0, ""
    while i < len(latex):
        ch = latex[i]
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if depth == 0 and "\\begin" not in cur.split("\\end")[-1]:
            m = re.match(pattern, latex[i:])
            if m:
                if cur.strip():
                    parts.append(cur.strip().rstrip(","))
                cur = ""
                i += m.end()
                continue
        cur += ch
        i += 1
    if cur.strip():
        parts.append(cur.strip())
    return parts or [latex]


def split_formula(latex: str, limit: int = 55) -> list:
    """Split a long formula at top-level ',\\quad' (then ',\\ ') separators so it fits in a card."""
    latex = clean_latex(latex)
    if len(latex) <= limit:
        return [latex]
    out = []
    for part in _split_top(latex, r",?\s*\\q?quad\s*"):
        out += _split_top(part, r",\\ \s*") if len(part) > limit else [part]
    return out


SUBTOPICS = {
    "Calculus": {
        "Limits": ["Common limits", "L'Hôpital's rule", "Limit definition of derivative"],
        "Derivatives": ["Power rule", "Product rule", "Quotient rule", "Chain rule", "Exp & log derivatives", "Trig derivatives",
                        "Inverse trig derivatives", "Exponential & log (any base)", "Implicit differentiation"],
        "Applications of derivatives": ["Mean value theorem", "Critical points & second derivative test"],
        "Integrals": ["Power rule (integral)", "Integral of 1/x", "Trig integrals", "Exponential integral", "Substitution rule",
                      "Integration by parts", "Partial fractions (linear factors)", "Fundamental theorem", "Improper integral"],
        "Applications of integrals": ["Area between curves", "Volume of revolution (disk)", "Arc length"],
        "Series": ["Taylor series", "Maclaurin series", "Geometric series (infinite)", "Ratio test"],
        "Multivariable calculus": ["Gradient", "Partial derivatives & chain rule (2 variables)", "Directional derivative",
                                   "Hessian / second derivative test (2D)", "Lagrange multipliers", "Jacobian",
                                   "Double integral in polar coordinates"],
    },
    "Linear Algebra": {
        "Matrix basics": ["Matrix product", "Transpose / inverse of product", "2×2 inverse", "Inverse via adjugate", "Cramer's rule",
                          "Rank–nullity", "Change of basis"],
        "Determinants": ["2×2 determinant", "3×3 determinant (cofactor expansion)", "Determinant properties"],
        "Vectors": ["Dot product", "Vector norm", "Cross product (ℝ³)", "Angle between vectors"],
        "Inner products & orthogonality": ["Inner product (dot product)", "Norm from inner product", "Cauchy–Schwarz inequality",
                                           "Triangle inequality", "Projection onto a vector", "Gram–Schmidt process",
                                           "Orthogonal matrix", "Projection matrix", "Least squares (normal equations)"],
        "Eigenvalues & eigenvectors": ["Eigenvalues", "Characteristic polynomial (2×2)", "Trace & determinant", "Diagonalization",
                                       "Spectral theorem (symmetric A)", "Positive definite", "Cayley–Hamilton theorem"],
        "Matrix decompositions (LU, QR, SVD)": ["LU decomposition", "QR decomposition", "Singular value decomposition (SVD)",
                                               "Singular values", "Low-rank approximation (Eckart–Young)",
                                               "Rank, 2-norm & condition number", "Frobenius norm"],
        "Numerical eigenvalue methods": ["Power method", "Rayleigh quotient", "Inverse power method"],
    },
    "Discrete Math": {
        "Counting": ["Permutations", "Combinations", "Permutations with repetition", "Combinations with repetition",
                     "Binomial theorem", "Pascal's identity", "Pigeonhole principle", "Derangements", "Catalan numbers"],
        "Sets & inclusion–exclusion": ["Inclusion–exclusion", "Inclusion–exclusion (3 sets)", "Power set",
                                       "Number of functions & relations"],
        "Logic": ["De Morgan's laws", "Implication", "Biconditional", "Quantifier negation", "Boolean algebra laws"],
        "Sequences, sums & recurrences": ["Sum of first n integers", "Sums of powers", "Geometric series",
                                          "Linear recurrence (characteristic equation)", "Master theorem", "Big-O definition"],
        "Number theory": ["Division algorithm", "Euclidean algorithm", "Bézout's identity", "gcd and lcm", "Modular arithmetic",
                          "Fermat's little theorem", "Euler's totient"],
        "Graphs & trees": ["Handshaking lemma", "Tree edges", "Complete graph edges", "Euler's formula (planar graphs)",
                           "Euler paths and circuits"],
    },
    "Probability": {
        "Basic probability rules": ["Classical probability", "Complement", "Addition rule", "Conditional probability",
                                    "Independence", "Total probability", "Bayes' theorem", "Probability with counting"],
        "Random variables": ["Expected value", "Variance", "Linear transformation", "Variance of a sum",
                             "Covariance & correlation (random variables)", "Marginal & conditional (joint distributions)",
                             "Law of total expectation", "Moment generating function", "Markov & Chebyshev inequalities"],
        "Discrete distributions": ["Binomial", "Poisson", "Geometric", "Negative binomial", "Hypergeometric mean",
                                   "Discrete uniform", "Poisson approximation to binomial"],
        "Continuous distributions": ["Continuous probability", "CDF", "Uniform (continuous)", "Exponential", "Normal",
                                     "Z-score", "Empirical rule", "Normal approximation (continuity correction)"],
        "Sampling distributions": ["Central limit theorem", "Sampling distribution of a proportion"],
    },
    "Statistics": {
        "Measures of centre": ["Mean", "Weighted, geometric & harmonic mean", "Mean of grouped data", "Median of grouped data",
                               "Mode of grouped data"],
        "Measures of spread & position": ["Sample variance", "Population variance", "Standard deviation",
                                          "Shortcut variance (raw data)", "Variance of grouped data", "Mean absolute deviation",
                                          "Coefficient of variation", "IQR & outliers", "Quartiles of grouped data",
                                          "Percentile position", "Pearson's skewness"],
        "Confidence intervals & sample size": ["Standard error", "Standard error of a proportion", "CI for mean (σ known)",
                                               "CI for mean (σ unknown)", "CI for proportion", "CI for a difference of means",
                                               "Sample size (mean)", "Sample size for a proportion"],
        "Hypothesis tests": ["Decision rule", "Errors and power", "One-sample z test", "One-sample t test", "One-proportion z test",
                             "Two-proportion z test", "Two-sample t (Welch)", "Pooled two-sample t test", "Paired t test",
                             "F test for two variances", "One-way ANOVA", "Chi-square", "Chi-square degrees of freedom"],
        "Correlation & regression": ["Covariance", "Pearson correlation", "Spearman rank correlation",
                                     "Regression slope & intercept", "Coefficient of determination", "Adjusted R²",
                                     "Regression standard error"],
    },
    "Numerical Methods": {
        "Errors": ["Absolute & relative error"],
        "Roots of equations": ["Bisection method", "Bisection error bound", "Newton–Raphson method", "Secant method",
                               "Regula falsi (false position)", "Fixed-point iteration"],
        "Interpolation & differentiation": ["Lagrange interpolation", "Newton divided differences", "Forward difference derivative"],
        "Numerical integration": ["Trapezoidal rule", "Simpson's 1/3 rule", "Simpson's 3/8 rule"],
        "ODEs (differential equations)": ["Euler's method (ODE)", "Modified Euler / Heun", "Runge–Kutta 4 (RK4)"],
        "Linear systems & eigenvalues": ["Jacobi iteration", "Gauss–Seidel iteration", "Power method (dominant eigenvalue)"],
    },
}

# (kind, pattern, symbol shown, meaning). kind "c" = look in the LaTeX, "v" = single letter/variable in the bare formula.
_G_COMMON = [
    ("c", r"\\sum", r"\sum", "sum: add up all the terms"),
    ("c", r"\\prod", r"\prod", "product: multiply all the terms"),
    ("c", r"\\int", r"\int", "integral: area under the curve / accumulation"),
    ("c", r"\\lim", r"\lim", "limit: the value approached"),
    ("c", r"\\infty", r"\infty", "infinity"),
    ("c", r"\\binom", r"\binom{n}{k}", "'n choose k': number of ways to choose k items from n (order does not matter)"),
    ("c", r"\w!|\)!", r"n!", "factorial: n × (n−1) × … × 2 × 1"),
    ("c", r"\\approx", r"\approx", "approximately equal to"),
    ("c", r"\\pi", r"\pi", "pi ≈ 3.14159"),
    ("c", r"(?<![A-Za-z\\])e\^", r"e", "Euler's number ≈ 2.71828"),
    ("c", r"\\ln", r"\ln", "natural logarithm (log base e)"),
    ("c", r"\\sin|\\cos|\\tan|\\sec", r"\sin,\ \cos,\ \tan", "trigonometric functions (angles in radians)"),
    ("c", r"\^\{-1\}x", r"\sin^{-1}x", "inverse function: the angle whose sine (tan) is x"),
]
_GLOSSARY = {
    "Calculus": [
        ("c", r"f''", r"f''(x)", "second derivative: rate of change of the slope (curvature)"),
        ("c", r"f'(?!')", r"f'(x)", "derivative of f: slope / instantaneous rate of change"),
        ("c", r"\\frac\{d\}\{dx\}|\\frac\{dy\}\{dx\}|\\frac\{dz\}\{dt\}", r"\frac{d}{dx}", "derivative with respect to x"),
        ("c", r"\\partial", r"\partial", "partial derivative: change in one variable, others held fixed"),
        ("c", r"\\nabla", r"\nabla f", "gradient: vector of all partial derivatives (direction of steepest increase)"),
        ("v", r"(?<![A-Za-z])dx(?![A-Za-z])", r"dx", "a tiny change in x; shows x is the variable of integration"),
        ("v", r"(?<![A-Za-z])C(?![A-Za-z])", r"C", "constant of integration"),
        ("v", r"(?<![A-Za-z])F(?![A-Za-z])", r"F(x)", "an antiderivative of f (F' = f)"),
        ("v", r"(?<![A-Za-z])u(?![A-Za-z])", r"u, v", "two functions (or the substitution u = g(x))"),
        ("v", r"(?<![A-Za-z])g(?![A-Za-z])", r"g(x)", "a second / inner function"),
        ("v", r"(?<![A-Za-z])a(?![A-Za-z])", r"a, b", "lower and upper limits (or the point the series is centred on)"),
        ("v", r"(?<![A-Za-z])h(?![A-Za-z])", r"h", "a small step / change in x"),
        ("v", r"(?<![A-Za-z])n(?![A-Za-z])", r"n", "power / index of the term"),
        ("v", r"(?<![A-Za-z])r(?![A-Za-z])", r"r", "common ratio (series) or radius (polar)"),
        ("v", r"(?<![A-Za-z])c(?![A-Za-z])", r"c", "a special point (critical point, or the point in the theorem)"),
        ("c", r"\\theta", r"\theta", "angle (polar coordinates)"),
        ("c", r"\\lambda", r"\lambda", "Lagrange multiplier"),
        ("v", r"(?<![A-Za-z])D(?![A-Za-z])", r"D", "discriminant of the second-derivative test"),
        ("v", r"(?<![A-Za-z])L(?![A-Za-z])", r"L", "the limit value (ratio test) or arc length"),
        ("v", r"(?<![A-Za-z])V(?![A-Za-z])", r"V", "volume"),
        ("v", r"(?<![A-Za-z])A(?![A-Za-z])", r"A", "area"),
    ],
    "Linear Algebra": [
        ("c", r"\\mathbf\{[uvxyb]\}|\\mathbf\{[uvxyb]\}_", r"\mathbf{u},\mathbf{v},\mathbf{x}", "vectors (lists of numbers); bold = vector"),
        ("c", r"\\mathbf\{e\}", r"\mathbf{e}_k", "unit (normalised) vector of length 1"),
        ("c", r"\\mathbf\{q\}", r"\mathbf{q}_i", "the i-th orthonormal column of Q"),
        ("c", r"\\mathbf\{a\}", r"\mathbf{a}_j", "the j-th column of A"),
        ("c", r"\\langle", r"\langle\mathbf{u},\mathbf{v}\rangle", "inner (dot) product: multiply matching entries and add"),
        ("c", r"\\\|", r"\|\mathbf{v}\|", "norm: length (size) of the vector"),
        ("c", r"\^\{?T\}?", r"A^{T}", "transpose: rows become columns"),
        ("c", r"\^\{-1\}", r"A^{-1}", "inverse matrix: A A⁻¹ = I"),
        ("c", r"\\det", r"\det A", "determinant: a number; 0 means A has no inverse"),
        ("c", r"\\operatorname\{tr\}", r"\operatorname{tr}(A)", "trace: sum of the diagonal entries"),
        ("c", r"\\lambda", r"\lambda", "eigenvalue: Av = λv"),
        ("c", r"\\sigma", r"\sigma_i", "singular value: σ₁ ≥ σ₂ ≥ … ≥ 0 (square roots of eigenvalues of AᵀA)"),
        ("c", r"\\Sigma", r"\Sigma", "diagonal matrix of singular values"),
        ("c", r"\\Lambda", r"\Lambda", "diagonal matrix of eigenvalues"),
        ("c", r"\\kappa", r"\kappa(A)", "condition number: how sensitive Ax = b is to errors"),
        ("c", r"\\theta", r"\theta", "angle between the vectors"),
        ("c", r"\\mu", r"\mu", "shift: the guess of the eigenvalue you want"),
        ("c", r"\\operatorname\{proj\}", r"\operatorname{proj}_{\mathbf{v}}\mathbf{u}", "projection of u onto v (its 'shadow')"),
        ("c", r"\\hat\{\\mathbf\{x\}\}", r"\hat{\mathbf{x}}", "least-squares (best-fit) solution"),
        ("v", r"(?<![A-Za-z])A(?![A-Za-z])", r"A", "the matrix (m × n)"),
        ("v", r"(?<![A-Za-z])I(?![A-Za-z])", r"I", "identity matrix (1s on the diagonal)"),
        ("v", r"(?<![A-Za-z])Q(?![A-Za-z])", r"Q", "orthogonal matrix: orthonormal columns, QᵀQ = I"),
        ("v", r"(?<![A-Za-z])R(?![A-Za-z])", r"R", "upper triangular matrix (zeros below the diagonal)"),
        ("v", r"(?<![A-Za-z])L(?![A-Za-z])", r"L", "lower triangular matrix (zeros above the diagonal)"),
        ("v", r"(?<![A-Za-z])U(?![A-Za-z])", r"U", "left singular vectors (SVD) or upper triangular matrix (LU)"),
        ("v", r"(?<![A-Za-z])V(?![A-Za-z])", r"V", "right singular vectors (eigenvectors of AᵀA)"),
        ("v", r"(?<![A-Za-z])P(?![A-Za-z])", r"P", "matrix of eigenvectors / change-of-basis / projection matrix"),
        ("v", r"(?<![A-Za-z])D(?![A-Za-z])", r"D", "diagonal matrix (eigenvalues on the diagonal)"),
        ("v", r"(?<![A-Za-z])C(?![A-Za-z])", r"C_{ij}", "cofactor: (−1)^{i+j} × minor"),
        ("v", r"(?<![A-Za-z])M(?![A-Za-z])", r"M_{ij}", "minor: determinant after deleting row i and column j"),
        ("v", r"(?<![A-Za-z])k(?![A-Za-z])", r"k", "step / iteration number (or the k-th item)"),
        ("v", r"(?<![A-Za-z])n(?![A-Za-z])", r"n", "size: number of columns / unknowns"),
    ],
    "Discrete Math": [
        ("v", r"(?<![A-Za-z])n(?![A-Za-z])", r"n", "total number of items / size"),
        ("v", r"(?<![A-Za-z])r(?![A-Za-z])", r"r", "number of items chosen (or common ratio / root)"),
        ("v", r"(?<![A-Za-z])k(?![A-Za-z])", r"k", "a count / index / number of boxes"),
        ("c", r"\|A", r"|A|", "number of elements in set A"),
        ("c", r"\\cup", r"\cup", "union: in A or B (or both)"),
        ("c", r"\\cap", r"\cap", "intersection: in both A and B"),
        ("c", r"\\neg", r"\neg p", "NOT p"),
        ("c", r"\\land", r"\land", "AND"),
        ("c", r"\\lor", r"\lor", "OR"),
        ("c", r"\\to", r"p \to q", "implication: if p then q"),
        ("c", r"\\leftrightarrow", r"\leftrightarrow", "if and only if (both directions)"),
        ("c", r"\\equiv", r"\equiv", "logically equivalent / congruent (same remainder)"),
        ("c", r"\\forall", r"\forall", "for all"),
        ("c", r"\\exists", r"\exists", "there exists"),
        ("c", r"\\pmod|\\bmod", r"\bmod m", "remainder after dividing by m"),
        ("c", r"\\gcd", r"\gcd(a,b)", "greatest common divisor"),
        ("c", r"lcm", r"\operatorname{lcm}", "least common multiple"),
        ("c", r"\\varphi", r"\varphi(n)", "Euler's totient: how many numbers ≤ n are coprime to n"),
        ("c", r"\\mid", r"a \mid b", "a divides b exactly"),
        ("c", r"\\deg", r"\deg(v)", "degree: number of edges at vertex v"),
        ("c", r"\\mathcal\{P\}", r"\mathcal{P}(A)", "power set: set of all subsets of A"),
        ("c", r"\\lceil", r"\lceil x \rceil", "ceiling: round up to the next whole number"),
        ("c", r"\\Theta", r"\Theta", "tight growth rate (both upper and lower bound)"),
        ("v", r"(?<![A-Za-z])V(?![A-Za-z])", r"V", "number of vertices"),
        ("v", r"(?<![A-Za-z])E(?![A-Za-z])", r"E", "number of edges"),
        ("v", r"(?<![A-Za-z])F(?![A-Za-z])", r"F", "number of faces (regions) of a planar graph"),
        ("v", r"(?<![A-Za-z])T(?![A-Za-z])", r"T(n)", "running time for input size n"),
        ("v", r"(?<![A-Za-z])O(?![A-Za-z])", r"O(g)", "big-O: upper bound on growth"),
        ("v", r"(?<![A-Za-z])p(?![A-Za-z])", r"p", "a prime number (or a logical statement)"),
        ("v", r"(?<![A-Za-z])q(?![A-Za-z])", r"q", "quotient (or a second statement)"),
        ("v", r"(?<![A-Za-z])m(?![A-Za-z])", r"m", "the modulus (number you divide by)"),
        ("c", r"x'", r"x'", "complement of x (NOT x)"),
        ("c", r"x \+ ", r"x + y", "OR in Boolean algebra"),
        ("c", r"x\\cdot", r"x \cdot y", "AND in Boolean algebra"),
    ],
    "Probability": [
        ("c", r"P\(", r"P(A)", "probability of event A (between 0 and 1)"),
        ("c", r"\\mid", r"P(A\mid B)", "probability of A GIVEN that B happened"),
        ("c", r"\^\{c\}", r"A^{c}", "complement: A does NOT happen"),
        ("c", r"\\cap", r"A\cap B", "A AND B both happen"),
        ("c", r"\\cup", r"A\cup B", "A OR B (or both) happens"),
        ("c", r"E\[", r"E[X]", "expected value: the long-run average"),
        ("c", r"Var", r"\operatorname{Var}(X)", "variance: average squared distance from the mean"),
        ("c", r"Cov", r"\operatorname{Cov}(X,Y)", "covariance: how X and Y move together"),
        ("c", r"\\mu", r"\mu", "mean of the distribution"),
        ("c", r"\\sigma", r"\sigma", "standard deviation (σ² = variance)"),
        ("c", r"\\lambda", r"\lambda", "rate: average number of events per interval"),
        ("c", r"\\rho", r"\rho", "correlation coefficient (−1 to 1)"),
        ("c", r"\\bar\{X\}", r"\bar{X}", "sample mean (a random variable)"),
        ("c", r"\\hat\{p\}", r"\hat{p}", "sample proportion"),
        ("v", r"(?<![A-Za-z])X(?![A-Za-z])", r"X", "random variable (a number decided by chance)"),
        ("v", r"(?<![A-Za-z])n(?![A-Za-z])", r"n", "number of trials / sample size"),
        ("v", r"(?<![A-Za-z])p(?![A-Za-z])", r"p", "probability of success in one trial"),
        ("v", r"(?<![A-Za-z])k(?![A-Za-z])", r"k", "number of successes (the value we ask about)"),
        ("v", r"(?<![A-Za-z])Z(?![A-Za-z])", r"Z", "standard normal variable (mean 0, SD 1)"),
        ("v", r"(?<![A-Za-z])z(?![A-Za-z])", r"z", "z-score: how many SDs from the mean"),
        ("v", r"(?<![A-Za-z])f(?![A-Za-z])", r"f(x)", "probability density function (height of the curve)"),
        ("v", r"(?<![A-Za-z])F(?![A-Za-z])", r"F(x)", "cumulative distribution function: P(X ≤ x)"),
        ("v", r"(?<![A-Za-z])N(?![A-Za-z])", r"N", "population size (or normal distribution N(μ, σ²))"),
        ("v", r"(?<![A-Za-z])K(?![A-Za-z])", r"K", "number of successes in the population"),
        ("v", r"(?<![A-Za-z])a(?![A-Za-z])", r"a, b", "interval end points (or constants in aX + b)"),
        ("v", r"(?<![A-Za-z])M(?![A-Za-z])", r"M_X(t)", "moment generating function"),
    ],
    "Statistics": [
        ("c", r"\\bar\{x\}", r"\bar{x}", "sample mean (average of the data)"),
        ("c", r"\\bar\{d\}", r"\bar{d}", "mean of the paired differences"),
        ("c", r"\\bar\{y\}", r"\bar{y}", "mean of y"),
        ("c", r"\\hat\{y\}", r"\hat{y}", "predicted value from the regression line"),
        ("c", r"\\hat\{p\}", r"\hat{p}", "sample proportion = successes ÷ n"),
        ("c", r"\\mu_0|\\mu_\{0\}", r"\mu_0", "the mean claimed in H₀"),
        ("c", r"\\mu(?!_0)", r"\mu", "population mean"),
        ("c", r"\\sigma", r"\sigma", "population standard deviation (σ² = variance)"),
        ("c", r"\\alpha", r"\alpha", "significance level (e.g. 0.05): chance of a Type I error"),
        ("c", r"\\beta", r"\beta", "chance of a Type II error"),
        ("c", r"z_\{\\alpha/2\}", r"z_{\alpha/2}", "critical z value (1.96 for 95%)"),
        ("c", r"t_\{\\alpha/2", r"t_{\alpha/2}", "critical t value from the t table (use df)"),
        ("c", r"\\chi", r"\chi^2", "chi-square statistic"),
        ("c", r"df", r"df", "degrees of freedom"),
        ("c", r"H_0", r"H_0", "null hypothesis (no effect / no difference)"),
        ("c", r"SE", r"SE", "standard error: spread of the estimate"),
        ("c", r"SS", r"SS", "sum of squares"),
        ("c", r"MSB|MSW", r"MSB,\ MSW", "mean square between / within groups"),
        ("c", r"Q_1|Q_3|Q_k", r"Q_1, Q_3", "first and third quartiles (25% and 75% points)"),
        ("c", r"IQR", r"IQR", "interquartile range = Q₃ − Q₁"),
        ("c", r"s_p", r"s_p", "pooled standard deviation"),
        ("c", r"s_d", r"s_d", "standard deviation of the differences"),
        ("c", r"x_i|x_\{i\}", r"x_i", "the i-th data value (or class midpoint)"),
        ("c", r"f_i|f_0|f_1|f_2", r"f_i", "frequency of class i"),
        ("c", r"w_i", r"w_i", "weight of value i"),
        ("c", r"b_1|b_0", r"b_0,\ b_1", "intercept and slope of the regression line"),
        ("c", r"R\^", r"R^2", "coefficient of determination: share of variation explained"),
        ("v", r"(?<![A-Za-z])s(?![A-Za-z])", r"s", "sample standard deviation (s² = sample variance)"),
        ("v", r"(?<![A-Za-z])n(?![A-Za-z])", r"n", "sample size (number of observations)"),
        ("v", r"(?<![A-Za-z])N(?![A-Za-z])", r"N", "population size / total observations"),
        ("v", r"(?<![A-Za-z])r(?![A-Za-z])", r"r", "Pearson correlation (−1 to 1), or number of rows"),
        ("v", r"(?<![A-Za-z])E(?![A-Za-z])", r"E", "expected count (chi-square) or margin of error"),
        ("v", r"(?<![A-Za-z])O(?![A-Za-z])", r"O", "observed count"),
        ("v", r"(?<![A-Za-z])L(?![A-Za-z])", r"L", "lower class boundary of the class"),
        ("v", r"(?<![A-Za-z])h(?![A-Za-z])", r"h", "class width"),
        ("v", r"(?<![A-Za-z])F(?![A-Za-z])", r"F", "cumulative frequency before the class (or the F statistic)"),
        ("v", r"(?<![A-Za-z])k(?![A-Za-z])", r"k", "number of groups / predictors"),
        ("v", r"(?<![A-Za-z])p(?![A-Za-z])", r"p", "proportion (or p-value)"),
        ("v", r"(?<![A-Za-z])d(?![A-Za-z])", r"d", "difference (pair difference or rank difference)"),
        ("v", r"(?<![A-Za-z])z(?![A-Za-z_])", r"z", "z test statistic"),
        ("v", r"(?<![A-Za-z])t(?![A-Za-z_])", r"t", "t test statistic"),
        ("v", r"(?<![A-Za-z])f(?![A-Za-z_])", r"f", "frequency of that class"),
    ],
    "Numerical Methods": [
        ("c", r"x_n|x_\{n", r"x_n", "the current approximation (step n)"),
        ("c", r"x_\{n\+1\}", r"x_{n+1}", "the next, better approximation"),
        ("c", r"y_n|y_\{n", r"y_n", "approximate solution value at step n"),
        ("c", r"k_1|k_2", r"k_1 \dots k_4", "slopes measured at different points in the step (RK4)"),
        ("c", r"L_i", r"L_i(x)", "Lagrange basis polynomial (1 at x_i, 0 at the other points)"),
        ("c", r"a_\{ii\}", r"a_{ii}", "diagonal entry of the matrix"),
        ("c", r"\^\{\(k", r"x^{(k)}", "value after k iterations"),
        ("c", r"f\[", r"f[x_0, x_1]", "divided difference (slope between points)"),
        ("c", r"E_a|E_r", r"E_a,\ E_r", "absolute and relative error"),
        ("c", r"\\tilde", r"\tilde{x}", "the approximate value"),
        ("v", r"(?<![A-Za-z])h(?![A-Za-z])", r"h", "step size (width of each strip)"),
        ("v", r"(?<![A-Za-z])a(?![A-Za-z])", r"a, b", "ends of the interval"),
        ("v", r"(?<![A-Za-z])c(?![A-Za-z])", r"c", "the new point (midpoint / secant point)"),
        ("v", r"(?<![A-Za-z])g(?![A-Za-z])", r"g(x)", "iteration function (x = g(x) form)"),
        ("v", r"(?<![A-Za-z])r(?![A-Za-z])", r"r", "the exact root"),
        ("v", r"(?<![A-Za-z])n(?![A-Za-z])", r"n", "number of steps / sub-intervals"),
        ("v", r"(?<![A-Za-z])f(?![A-Za-z])", r"f(x)", "the function whose root / integral we want"),
        ("c", r"f_0|f_1|f_n", r"f_0, f_1, \dots", "function values at the grid points"),
        ("c", r"\\lambda", r"\lambda_1", "dominant (largest) eigenvalue"),
    ],
}


def formula_symbols(latex: str, subject: str, limit: int = 12) -> list:
    """Find the symbols used in a formula and explain each one (for the details pop-up)."""
    lat = clean_latex(latex)
    bare = re.sub(r"\\(text|operatorname|mathrm)\{[^{}]*\}", " ", lat)
    bare = re.sub(r"\\[A-Za-z]+", " ", bare)
    out, seen = [], set()
    for kind, pat, sym, meaning in _GLOSSARY.get(subject, []) + _G_COMMON:
        try:
            hit = re.search(pat, lat if kind == "c" else bare)
        except re.error:
            hit = None
        if hit and sym not in seen:
            seen.add(sym)
            out.append((sym, meaning))
        if len(out) >= limit:
            break
    return out


SUBTOPIC_OF = {(subj, name): topic for subj, topics in SUBTOPICS.items() for topic, names in topics.items() for name in names}
SUBJECT_ICON = {"Calculus": "∫", "Linear Algebra": "🔢", "Discrete Math": "🔗", "Probability": "🎲",
                "Statistics": "📊", "Numerical Methods": "🖩", "Other": "📌"}

FORMULA_EXPLAIN_SYSTEM = """[task:explain_formula] You are a patient, expert teacher of university mathematics and
statistics for BS Computing students. Explain ONE formula so a student fully understands it. Return JSON:
{"idea": "2-3 sentences: what the formula says, in plain words",
 "variables": [{"symbol": "LaTeX of ONE symbol, without $", "meaning": "what it stands for (units / allowed values if useful)"}],
 "when_to_use": "1-2 sentences: the kind of exam question where you use it",
 "example": {"problem": "a short numerical exam-style problem (math in $...$)", "given": "...", "find": "...",
             "steps": [{"title": "...", "why": "...", "work": ["each line of working as LaTeX without $"]}], "answer": "final answer", "check": "..."},
 "mistakes": ["a common mistake students make", "another one"],
 "say": "6-9 spoken sentences explaining the formula like a teacher in class: plain words, no symbols or LaTeX"}
List EVERY symbol that appears in the formula in "variables". Double-check the worked example."""


def filter_formulas(items: list, q: str, universe: list | None = None) -> list:
    """Search formulas. Rules: whole phrase; else (1-2 words) every word; else match formula NAMES, where a two-word
    name such as 'power method' stops 'power' being searched alone. 'universe' = all formulas being searched together."""
    q = (q or "").strip().lower().replace("-", " ")
    if not q:
        return items
    uni = universe if universe is not None else items
    hay = lambda f: (f["name"] + " " + f.get("meaning", "") + " " + f["latex"]).lower().replace("-", " ").replace("–", " ")
    name_of = lambda f: f["name"].lower().replace("-", " ").replace("–", " ")
    words = [w for w in re.findall(r"[a-z0-9]{2,}", q) if w not in {"and", "the", "of", "for"}]
    if any(q in hay(f) for f in uni):
        return [f for f in items if q in hay(f)]
    if 0 < len(words) <= 2 and any(all(w in hay(f) for w in words) for f in uni):
        return [f for f in items if all(w in hay(f) for w in words)]
    if words:
        names = [name_of(f) for f in uni]
        pairs = [f"{a} {b}" for a, b in zip(words, words[1:]) if any(f"{a} {b}" in n for n in names)]
        used = {w for pr in pairs for w in pr.split()}

        def score(f):
            n = name_of(f)
            return 2 * sum(pr in n for pr in pairs) + sum(1 for w in words if w not in used and re.search(rf"\b{re.escape(w)}", n))
        if any(score(f) for f in uni):
            return sorted([f for f in items if score(f)], key=lambda f: -score(f))
        return [f for f in items if any(w in hay(f) for w in words)]
    return []


def mine_for(subject: str) -> list:
    return [f for f in st.session_state.my_formulas
            if (f.get("subject") if f.get("subject") in SUBJECTS else "Other") == subject]


def _formula_details_body(f: dict, subject: str) -> None:
    topic = SUBTOPIC_OF.get((subject, f["name"]), "Your formulas" if f.get("source") else "")
    st.caption(f"{SUBJECT_ICON.get(subject, '')} {subject}" + (f" › {topic}" if topic else ""))
    for part in split_formula(f["latex"], 70):
        show_latex(part)
    if f.get("meaning"):
        st.markdown(f"**What it means:** {f['meaning']}")
    syms = formula_symbols(f["latex"], subject)
    if syms:
        st.markdown("**Symbols & variables**")
        for sym, meaning in syms:
            st.markdown(f"- ${sym}$ : {meaning}")
    if f.get("example"):
        st.markdown(f"**Example:** {f['example']}")
    if f.get("source"):
        st.caption(f"From: {f['source']}")
    ck = f"fx_{zlib.crc32((subject + f['latex']).encode())}"
    cache = st.session_state.setdefault("formula_explain", {})
    if ck not in cache:
        if st.button("🎓 Explain it fully: every variable, a worked example, common mistakes (AI)", key=f"btn_{ck}"):
            if need_ai():
                with st.spinner("Your teacher is preparing the explanation…"):
                    try:
                        cache[ck] = llm_json(FORMULA_EXPLAIN_SYSTEM, f"Subject: {subject}\nFormula name: {f['name']}\n"
                                             f"Formula (LaTeX): {f['latex']}\nShort meaning: {f.get('meaning', '')}", 0.2)
                    except Exception as e:
                        st.error(ai_error(e))
    d = cache.get(ck)
    if d:
        st.divider()
        st.markdown("### 🎓 Full explanation")
        if d.get("idea"):
            st.markdown(d["idea"])
        vars_ = [v for v in d.get("variables", []) if isinstance(v, dict) and v.get("symbol")]
        if vars_:
            st.markdown("**Every variable explained**")
            for v in vars_:
                st.markdown(f"- ${clean_latex(v['symbol'])}$ : {v.get('meaning', '')}")
        if d.get("when_to_use"):
            st.markdown(f"**When to use it:** {d['when_to_use']}")
        ex = d.get("example") or {}
        if isinstance(ex, dict) and ex.get("problem"):
            st.markdown("**Worked example**")
            render_worked({**ex, "steps": ex.get("steps") if isinstance(ex.get("steps"), list) else []})
        if d.get("mistakes"):
            st.markdown("**⚠️ Common mistakes**")
            for m in d["mistakes"]:
                st.markdown(f"- {m}")
        if d.get("say"):
            voice_player([("Explanation", speakable(d["say"]))], f"fxv_{ck}", "Voice teacher: explains this formula")
    c1, c2 = st.columns(2)
    c1.button("🧮 Solve a question with this formula", key=f"slv_{ck}", on_click=go_page, args=("🧮 Solver",),
              kwargs={"solver_problem": f"Give me a typical exam question that uses the formula '{f['name']}' "
                                        f"({clean_latex(f['latex'])}) and solve it step by step."})
    c2.button("📝 Quiz me on this", key=f"qz_{ck}", on_click=go_page, args=("📝 Exam Mode",),
              kwargs={"exam_kind": "📝 Mock test", "exam_topics": f"{f['name']} ({subject})",
                      **({"exam_subject": subject} if subject in SUBJECTS else {})})


_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)
if _dialog is not None:
    @_dialog("Formula details", width="large")
    def formula_dialog(f: dict, subject: str) -> None:
        _formula_details_body(f, subject)
else:  # very old Streamlit: show the details inline instead of a pop-up
    def formula_dialog(f: dict, subject: str) -> None:
        with st.container(border=True):
            _formula_details_body(f, subject)


def formula_cards(items: list, subject: str, key: str) -> None:
    """Formula cards in two columns; 'Details' opens the explanation pop-up."""
    cols = st.columns(2)
    for i, f in enumerate(items):
        with cols[i % 2].container(border=True):
            src = str(f.get("source", ""))
            badge = ("✨ " if src.startswith("AI") else "📌 ") if src else ""
            st.markdown(f"**{badge}{f['name']}**")
            for part in split_formula(f["latex"]):
                show_latex(part)
            cap = f.get("meaning", "")
            if src:
                cap += f"  ·  from {src}"
            st.caption(cap)
            if st.button("🔍 Details: symbols & explanation", key=f"det_{key}_{i}_{zlib.crc32(f['latex'].encode())}"):
                formula_dialog(f, f.get("subject") if f.get("source") and f.get("subject") in SUBJECTS else subject)


def page_cheatsheet():
    n_built = sum(len(v) for v in FORMULAS.values())
    page_header('📐 Formula & Cheat Sheet', f"**{n_built} formulas built in** + **{len(st.session_state.my_formulas)} of your own** (📌 from your notes, "
               "✨ from AI). Pick a subject tab, then a subtopic, or search. Press **🔍 Details** on any formula to see "
               "what every symbol means.", style='cheat')
    tab_names = ["🔎 Search all"] + [f"{SUBJECT_ICON[s_]} {s_}" for s_ in SUBJECTS] + ["📌 My formulas"]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        q = st.text_input("🔎 Search every subject", placeholder="e.g. Gram-Schmidt, SVD, grouped median, Bayes, Simpson",
                          key="cheat_q")
        if q.strip():
            any_hit = False
            universe = list(st.session_state.my_formulas) + [f for fs in FORMULAS.values() for f in fs]
            for s_ in SUBJECTS + ["Other"]:
                hits = filter_formulas(mine_for(s_) + FORMULAS.get(s_, []), q, universe)
                if hits:
                    any_hit = True
                    st.markdown(f"#### {SUBJECT_ICON.get(s_, '')} {s_}: {len(hits)} formula{'s' if len(hits) != 1 else ''}")
                    formula_cards(hits, s_, f"all_{s_}")
            if not any_hit:
                st.info("No formulas match. Try another word, or use **✨ Get formulas for any topic** below.")
        else:
            st.info("Type a topic above, or open a **subject tab** to browse its subtopics.")

    for t_i, s_ in enumerate(SUBJECTS, start=1):
        with tabs[t_i]:
            topics = list(SUBTOPICS.get(s_, {}).keys())
            mine = mine_for(s_)
            options = (["📌 From my notes / AI"] if mine else []) + topics + ["All subtopics"]
            c1, c2 = st.columns([3, 2])
            topic = c1.radio("Subtopic", options, horizontal=True, key=f"sub_{s_}")
            q_s = c2.text_input(f"Search {s_}", key=f"q_{s_}", placeholder="search this subject…")
            by_name = {f["name"]: f for f in FORMULAS.get(s_, [])}
            if q_s.strip():
                items = filter_formulas(mine + FORMULAS.get(s_, []), q_s)
                st.caption(f"{len(items)} result(s) for “{q_s}” in {s_}")
            elif topic == "All subtopics":
                items = mine + FORMULAS.get(s_, [])
            elif topic.startswith("📌"):
                items = mine
            else:
                items = [by_name[n] for n in SUBTOPICS[s_][topic] if n in by_name]
            if items:
                formula_cards(items, s_, f"{s_}_{topic}")
            else:
                st.info("No formulas here yet.")

    with tabs[-1]:
        mine_all = st.session_state.my_formulas
        if not mine_all:
            st.info("No formulas of your own yet. Upload notes in **📂 Study Pack** (their formulas are added here "
                    "automatically), use **✨ Get formulas for any topic** below, or add one yourself.")
        for s_ in SUBJECTS + ["Other"]:
            items = mine_for(s_)
            if items:
                st.markdown(f"#### {SUBJECT_ICON.get(s_, '')} {s_}")
                formula_cards(items, s_, f"mine_{s_}")
        if mine_all and st.button("🗑️ Remove all my formulas", key="clear_my_formulas"):
            st.session_state.my_formulas = []
            st.rerun()

    st.divider()
    with st.expander("✨ Get formulas for any topic (AI), e.g. *SVD*, *QR decomposition*, *Markov chains*",
                     expanded=bool(st.session_state.get("ai_formula_msg"))):
        c3, c4 = st.columns([3, 1])
        topic_ai = c3.text_input("Topic", key="ai_formula_topic", placeholder="e.g. Singular value decomposition")
        if c4.button("✨ Get formulas", key="ai_formula_go") and topic_ai.strip() and need_ai():
            with st.spinner("Collecting the key formulas…"):
                try:
                    raw = llm_json(FORMULA_SYSTEM, f"Topic: {topic_ai.strip()}", 0.2)
                    got = [f for f in raw.get("formulas", []) if isinstance(f, dict)]
                    n_add = add_my_formulas(got, f"AI: {topic_ai.strip()}")
                    st.session_state.ai_formula_msg = (f"Added {n_add} new formula(s) for “{topic_ai.strip()}”. Find them in "
                                                       "the subject tab under **📌 From my notes / AI** and in **📌 My formulas**. "
                                                       "Check them against your notes.")
                    added_ok = True
                except Exception as e:
                    added_ok = False
                    st.error(ai_error(e))
            if added_ok:
                st.rerun()
        if st.session_state.get("ai_formula_msg"):
            st.success(st.session_state.pop("ai_formula_msg"))
    with st.expander("➕ Add my own formula"):
        with st.form("add_formula"):
            n = st.text_input("Name")
            l = st.text_input("Formula in LaTeX", placeholder=r"\bar{x} = \frac{1}{n}\sum x_i")
            subj = st.selectbox("Subject", SUBJECTS + ["Other"])
            m = st.text_input("When to use it")
            if st.form_submit_button("Add") and n and l:
                add_my_formulas([{"name": n, "latex": l, "meaning": m, "subject": subj}], "added by me")
                st.rerun()
    with st.expander("🖨️ Print a cheat sheet"):
        subs = st.multiselect("Subjects to print", SUBJECTS + ["Other"], default=SUBJECTS, key="print_subjects")
        q_p = st.text_input("Only formulas matching (optional)", key="print_q")
        uni_p = list(st.session_state.my_formulas) + [f for fs in FORMULAS.values() for f in fs]
        groups = {s_: filter_formulas(mine_for(s_) + FORMULAS.get(s_, []), q_p, uni_p) for s_ in subs}
        total = sum(len(v) for v in groups.values())
        st.download_button(f"🖨️ Download printable cheat sheet ({total} formulas; open it, then Ctrl+P)",
                           cheat_sheet_html(groups).encode("utf-8"), "cheat_sheet.html", "text/html")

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
    page_header('🎲 Probability & Distributions Lab', "Exact probabilities and critical values with a picture: no more z/t tables.", style='prob')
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
            ".mm-foot{position:fixed;bottom:0;left:0;right:0;text-align:center;font-size:10px;color:#555;border-top:1px solid #ccc;padding:3px 0;background:#fff}body{padding-bottom:30px}@media print{body{margin:6mm}}</style></head><body><h1>" + html.escape(title) + "</h1><p>"
            + html.escape(note) + " Generated exactly with SciPy by MathMate AI. Press Ctrl+P to print.</p>"
            + body + "<div class='mm-foot'>" + html.escape(BRAND_FOOTER) + "</div></body></html>")


def page_tables():
    page_header('📋 Statistical Tables', "The same tables as at the back of your textbook, computed exactly with SciPy. "
               "Type your value in the look-up box and the right cell is highlighted, so you learn to read the table.", style='tables')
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


# --------------------------------------------------------------------------- #
# 📈 Charts with "how to make it" guides (Stats Lab)
# --------------------------------------------------------------------------- #
PALETTE = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#14b8a6", "#f97316", "#64748b", "#ec4899", "#84cc16"]


def _fmt(v: float) -> str:
    return f"{v:g}" if abs(v - round(v)) > 1e-9 else str(int(round(v)))


def freq_table(x, k: int) -> tuple:
    """Grouped frequency table. Returns (DataFrame, info dict with boundaries, width, start)."""
    x = pd.Series(x).dropna().astype(float)
    n = len(x)
    lo, hi = float(x.min()), float(x.max())
    integer = bool(np.allclose(x, np.round(x)))
    raw = (hi - lo) / k if hi > lo else 1.0
    mag = 10 ** np.floor(np.log10(raw))
    width = next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag + 1e-12)
    if integer:
        width = max(1.0, float(np.ceil(width)))
    start = float(np.floor(lo / width) * width)
    lowers = [start + i * width for i in range(k + 3) if start + i * width <= hi]
    rows, cum = [], 0
    for i, a in enumerate(lowers):
        b = a + width
        if integer:
            f = int(((x >= a) & (x <= b - 1)).sum())
            lb, ub, label = a - 0.5, b - 0.5, f"{_fmt(a)} – {_fmt(b - 1)}"
        else:
            last = i == len(lowers) - 1
            f = int(((x >= a) & ((x <= b) if last else (x < b))).sum())
            lb, ub, label = a, b, f"{_fmt(a)} – under {_fmt(b)}"
        cum += f
        rows.append({"Class": label, "Lower boundary": lb, "Upper boundary": ub, "Midpoint (x)": (lb + ub) / 2,
                     "Frequency (f)": f, "Relative f": f / n, "Percent": 100 * f / n, "Cumulative f (less than)": cum})
    tbl = pd.DataFrame(rows)
    tbl["Cumulative f (more than)"] = n - tbl["Cumulative f (less than)"] + tbl["Frequency (f)"]
    return tbl, {"n": n, "width": width, "integer": integer, "min": lo, "max": hi}


def _style(fig, title: str, xt: str, yt: str, height: int = 430):
    fig.update_layout(template="plotly_white", height=height, title=dict(text=title, x=0.01, font=dict(size=17)),
                      xaxis_title=xt, yaxis_title=yt, margin=dict(l=10, r=10, t=55, b=10), font=dict(size=13),
                      legend=dict(orientation="h", y=-0.2), bargap=0)
    fig.update_xaxes(showline=True, linecolor="#334155", ticks="outside", gridcolor="#eef2f7")
    fig.update_yaxes(showline=True, linecolor="#334155", ticks="outside", gridcolor="#eef2f7", rangemode="tozero")
    return fig


def axis_box(x_text: str, y_text: str) -> None:
    st.info(f"**↔️ x-axis (horizontal):** {x_text}  \n**↕️ y-axis (vertical):** {y_text}")


def how_to(steps: list, tips: str = "") -> None:
    with st.expander("📘 How to make this chart yourself (step by step)", expanded=True):
        for i, s_ in enumerate(steps, 1):
            st.markdown(f"**Step {i}.** {s_}")
        if tips:
            st.caption("💡 " + tips)


# ---- ✍️ Build your own table → any chart --------------------------------------------------------------------------------
CC_DEFAULT = pd.DataFrame({"Label": ["Maths", "Physics", "Computing", "English", "Statistics"],
                           "Series 1": [78.0, 65.0, 88.0, 72.0, 81.0], "Series 2": [70.0, 60.0, 92.0, 75.0, 79.0]})
CC_TYPES = ["🥧 Pie chart", "🍩 Donut chart", "📶 Bar chart", "➡️ Horizontal bar chart", "👥 Grouped (multiple) bar chart",
            "🧱 Stacked bar chart", "📈 Line chart", "🏔️ Area chart", "🔵 Scatter plot", "📊 Histogram", "📉 Frequency polygon",
            "📦 Box plot"]
CC_HOW = {
    "Pie chart": "Find the total. Each slice angle = (value ÷ total) × 360°. Draw a circle, measure each angle with a protractor "
                 "from the top, and label every slice with its name and percentage.",
    "Donut chart": "Same as a pie chart (angle = value ÷ total × 360°) with the centre cut out; the centre can show the total.",
    "Bar chart": "Labels on the x-axis with equal gaps between bars; values on the y-axis starting at 0. All bars the same width.",
    "Horizontal bar chart": "Like a bar chart turned sideways: labels on the y-axis, values on the x-axis (good for long names).",
    "Grouped (multiple) bar chart": "For each label draw one bar per series side by side, each series in its own colour, with a key (legend).",
    "Stacked bar chart": "One bar per label; the series are stacked on top of each other, so the full height = the total for that label.",
    "Line chart": "Plot each value above its label and join the points with straight lines. Best when the labels are in time order.",
    "Area chart": "A line chart with the area under the line shaded; it shows how a total builds up over time.",
    "Scatter plot": "Each row is one point (x, y). Look for a pattern: upward = positive relationship, downward = negative.",
    "Histogram": "Bars touch each other (no gaps) because the classes are continuous. x-axis = class boundaries, y-axis = frequency.",
    "Frequency polygon": "Plot each frequency above the class midpoint and join the points; close it on the x-axis at both ends.",
    "Box plot": "Draw a box from Q1 to Q3 with a line at the median, and whiskers out to the smallest and largest values (outliers as dots).",
}


def _cc_resize(df: pd.DataFrame, rows: int, cols: int) -> pd.DataFrame:
    """Keep the data already typed; add empty rows/columns or drop extra ones. cols = number of value columns."""
    df = df.copy()
    vals = [c for c in df.columns if c != df.columns[0]]
    label = df.columns[0]
    while len(vals) < cols:
        name = f"Series {len(vals) + 1}"
        while name in df.columns:
            name += "'"
        df[name] = np.nan
        vals.append(name)
    df = df[[label] + vals[:cols]]
    if len(df) < rows:
        extra = pd.DataFrame({c: ([f"Item {i + 1}" for i in range(len(df), rows)] if c == label else [np.nan] * (rows - len(df)))
                              for c in df.columns})
        df = pd.concat([df, extra], ignore_index=True)
    return df.iloc[:rows].reset_index(drop=True)


def _nice_step(top: float) -> float:
    """A friendly scale step (1, 2, 2.5, 5 × 10^k) giving about 5–10 marks up to `top`."""
    if not np.isfinite(top) or top <= 0:
        return 1.0
    raw = top / 6
    p = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * p >= raw:
            return float(m * p)
    return float(10 * p)


def _scale_text(top: float, what: str = "y-axis") -> str:
    s = _nice_step(top)
    end = np.ceil(top / s) * s
    marks = ", ".join(_f(v) for v in np.arange(0, end + s / 2, s)[:12])
    return (f"Choose a scale for the **{what}**: the largest value is **{_f(top)}**, so go from 0 to **{_f(end)}** "
            f"in steps of **{_f(s)}** (marks at {marks}). Use the same spacing between all marks.")


def _list(pairs, n=12):
    out = "; ".join(pairs[:n])
    return out + ("; …" if len(pairs) > n else "")


def cc_steps(name: str, c: dict) -> list:
    """Step-by-step drawing procedure for each chart, using the student's own numbers."""
    lab, ys = c.get("lab", []), c.get("ys", [])
    finish = "Write a **title** at the top, **label both axes** (with units if any), and add a **key (legend)** if you used colours."
    if name in ("Pie chart", "Donut chart"):
        y, tot = c["y"], c["total"]
        angles = [v / tot * 360 for v in y]
        st_ = [f"**Add up** all the values to get the total: {' + '.join(_f(v) for v in y[:12])}{' + …' if len(y) > 12 else ''} = **{_f(tot)}**.",
               "**Find each slice's angle** with angle = (value ÷ total) × 360°: " +
               _list([f"{l_}: {_f(v)} ÷ {_f(tot)} × 360 = **{_f(a, 1)}°**" for l_, v, a in zip(lab, y, angles)]) + ".",
               f"**Check** that the angles add up to 360° (here {_f(sum(angles), 1)}°; a small difference is only rounding).",
               "**Find each percentage** too (value ÷ total × 100) to write on the slices: " +
               _list([f"{l_} = {_f(v / tot * 100, 1)}%" for l_, v in zip(lab, y)]) + ".",
               "Draw a **circle** with a compass and draw one **radius** straight up from the centre to the top (12 o'clock).",
               f"Put the **protractor** on that radius and measure the first angle (**{_f(angles[0], 1)}°** for {lab[0]}) clockwise; "
               "draw the second radius.",
               "From the new line, measure the next angle, and so on until all slices are drawn. The last slice should close exactly "
               "on the first line.",
               "**Colour** each slice differently and write its **name and percentage** inside (or beside it with a line)."]
        if name == "Donut chart":
            st_.append(f"Draw a smaller circle (about half the radius) in the middle and write the total (**{_f(tot)}**) inside it.")
        return st_ + ["Write a **title** above the chart and add a **key** if the labels do not fit on the slices."]
    if name in ("Bar chart", "Horizontal bar chart"):
        y, h = c["y"], name.startswith("Horizontal")
        cat_ax, val_ax = ("y-axis (vertical)", "x-axis (horizontal)") if h else ("x-axis (horizontal)", "y-axis (vertical)")
        return [f"Draw two axes at right angles. The **{cat_ax}** is for the categories ({c['label']}); the **{val_ax}** is for "
                f"**{ys[0]}**.",
                f"Mark the **{len(lab)} categories** along the {cat_ax.split(' ')[0]} with **equal widths and equal gaps**: "
                f"{', '.join(lab[:12])}{', …' if len(lab) > 12 else ''}.",
                _scale_text(float(np.nanmax(y)), val_ax.split(" ")[0]) + " The scale must start at **0**.",
                f"Draw each bar {'across to' if h else 'up to'} its value: " +
                _list([f"{l_} → **{_f(v)}**" for l_, v in zip(lab, y)]) + ".",
                "All bars must have the **same width**; only their " + ("length" if h else "height") + " shows the value.",
                "Write the value at the end of each bar (optional, but it helps the reader).",
                finish]
    if name in ("Grouped (multiple) bar chart", "Stacked bar chart"):
        vals = c["vals"]
        if name.startswith("Grouped"):
            top = float(np.nanmax([np.nanmax(vals[s]) for s in ys]))
            return [f"Draw the axes: categories ({c['label']}) on the **x-axis**, values on the **y-axis**.",
                    f"Choose one **colour for each series**: {', '.join(ys)}. Draw a small **key** showing them.",
                    _scale_text(top) + " Start at 0.",
                    f"For each category draw **{len(ys)} bars side by side** (touching each other), one per series, then leave a gap "
                    "before the next category.",
                    f"Example for **{lab[0]}**: " + ", ".join(f"{s} bar up to **{_f(vals[s][0])}**" for s in ys) + ".",
                    "Repeat for every category: " + _list([f"{l_}: " + "/".join(_f(vals[s][i]) for s in ys) for i, l_ in enumerate(lab)], 8) + ".",
                    finish]
        totals = [float(np.nansum([vals[s][i] for s in ys])) for i in range(len(lab))]
        cum = []
        run_ = 0.0
        for s in ys:
            cum.append(f"{s} from {_f(run_)} to {_f(run_ + (vals[s][0] if np.isfinite(vals[s][0]) else 0))}")
            run_ += vals[s][0] if np.isfinite(vals[s][0]) else 0
        return [f"Draw the axes: categories ({c['label']}) on the **x-axis**, values on the **y-axis**.",
                "**Add up** the series for each category to get the full bar height: " +
                _list([f"{l_} = {' + '.join(_f(vals[s][i]) for s in ys)} = **{_f(t)}**" for i, (l_, t) in enumerate(zip(lab, totals))], 8) + ".",
                _scale_text(max(totals)) + " Start at 0.",
                f"Choose a **colour for each series** ({', '.join(ys)}) and draw a key.",
                f"Build each bar from the bottom up. For **{lab[0]}**: " + "; ".join(cum) + ".",
                "Do the same for every category: each new piece starts where the previous one ended.",
                finish]
    if name in ("Line chart", "Area chart"):
        vals = c["vals"]
        top = float(np.nanmax([np.nanmax(vals[s]) for s in ys])) if name == "Line chart" else \
            float(np.nanmax(np.nansum(np.vstack([vals[s] for s in ys]), axis=0)))
        st_ = [f"Draw the axes: **{c['label']}** on the x-axis (in order, equally spaced), values on the y-axis.",
               _scale_text(top) + (" (for a stacked area chart the top is the largest total)." if name == "Area chart" and len(ys) > 1 else ""),
               f"For **{ys[0]}**, put a dot above each label at its value: " +
               _list([f"({l_}, **{_f(v)}**)" for l_, v in zip(lab, vals[ys[0]])], 10) + ".",
               "Join the dots **in order** with straight lines using a ruler."]
        if len(ys) > 1:
            st_.append(f"Repeat for the other series ({', '.join(ys[1:])}) in different colours" +
                       (", adding each one **on top of** the previous total" if name == "Area chart" else "") + ", and draw a key.")
        if name == "Area chart":
            st_.append("**Shade** the area between each line and the one below it (the first one down to the x-axis).")
        return st_ + ["Look at the **trend**: is it going up, down, or staying level?", finish]
    if name == "Scatter plot":
        x, y = np.asarray(c["x"], float), np.asarray(c["y"], float)
        n = len(x)
        sx, sy, sxy, sx2 = x.sum(), y.sum(), (x * y).sum(), (x ** 2).sum()
        st_ = [f"Draw the axes: **{c['xcol']}** on the x-axis and **{c['ycol']}** on the y-axis. The scales do **not** have to start at 0.",
               f"Choose scales that cover x from {_f(x.min())} to {_f(x.max())} and y from {_f(y.min())} to {_f(y.max())}.",
               "Plot **each row as one point** (x, y): " + _list([f"({_f(a)}, {_f(b)})" for a, b in zip(x, y)], 10) + ". Do not join the points.",
               "Look at the pattern: points going **up to the right** = positive relationship; **down to the right** = negative; "
               "no pattern = no relationship."]
        if c.get("a") is not None:
            b_, a_ = c["b"], c["a"]
            st_ += [f"For the **line of best fit** ŷ = a + bx, find the sums: n = {n}, Σx = {_f(sx)}, Σy = {_f(sy)}, Σxy = {_f(sxy)}, Σx² = {_f(sx2)}.",
                    f"Slope **b** = (nΣxy − ΣxΣy) ÷ (nΣx² − (Σx)²) = ({n}×{_f(sxy)} − {_f(sx)}×{_f(sy)}) ÷ ({n}×{_f(sx2)} − {_f(sx)}²) = **{_f(b_, 4)}**.",
                    f"Intercept **a** = ȳ − b·x̄ = {_f(sy / n, 4)} − {_f(b_, 4)}×{_f(sx / n, 4)} = **{_f(a_, 4)}**.",
                    f"Work out two points on the line, e.g. x = {_f(x.min())} → ŷ = {_f(a_ + b_ * x.min(), 3)} and x = {_f(x.max())} → "
                    f"ŷ = {_f(a_ + b_ * x.max(), 3)}; plot them and join them with a ruler. The line passes through (x̄, ȳ) = "
                    f"({_f(sx / n, 3)}, {_f(sy / n, 3)}).",
                    f"The correlation **r = {_f(c['r'], 3)}** measures how close the points are to the line (−1 to +1)."]
        return st_ + [finish]
    if name in ("Histogram", "Frequency polygon"):
        edges, counts = c["edges"], c["counts"]
        mids = (edges[:-1] + edges[1:]) / 2
        st_ = []
        if c.get("raw") is not None:
            v = c["raw"]
            st_ += [f"Find the **range**: largest − smallest = {_f(np.max(v))} − {_f(np.min(v))} = {_f(np.max(v) - np.min(v))}.",
                    f"Choose the **number of classes** k = {c['k']} (Sturges: 1 + 3.322 log n). Class width h = range ÷ k ≈ "
                    f"**{_f(edges[1] - edges[0], 3)}**.",
                    "Write the classes and **tally** each value into its class to get the frequencies (see the frequency table below)."]
        else:
            if c.get("gap"):
                st_.append(f"Your classes have gaps (e.g. {lab[0]}, {lab[1]}), so find the **class boundaries**: subtract "
                           f"{_f(c['gap'] / 2)} from each lower limit and add {_f(c['gap'] / 2)} to each upper limit "
                           f"(first class becomes {_f(edges[0])} – {_f(edges[1])}).")
            st_.append("Use the classes and frequencies from your table: " +
                       _list([f"{_f(a, 2)}–{_f(b, 2)}: f = {_f(f_)}" for a, b, f_ in zip(edges[:-1], edges[1:], counts)], 10) + ".")
        if name == "Histogram":
            st_ += [f"Draw the axes: **class boundaries** on the x-axis (marks at {', '.join(_f(e, 2) for e in edges[:12])}), "
                    "**frequency** on the y-axis.",
                    _scale_text(float(np.max(counts))) + " Start at 0.",
                    "Draw one bar for each class, **from its lower boundary to its upper boundary**, up to its frequency. "
                    "The bars **touch** (no gaps), because the data are continuous.",
                    "If the classes have **different widths**, make the height = frequency ÷ class width (frequency density).",
                    finish]
        else:
            w = edges[1] - edges[0]
            st_ += ["Find each class **midpoint** = (lower + upper) ÷ 2: " + _list([f"{_f(m, 2)}" for m in mids], 12) + ".",
                    "Draw the axes: midpoints on the x-axis, frequency on the y-axis. " + _scale_text(float(np.max(counts))),
                    "Plot a point at (midpoint, frequency) for every class: " +
                    _list([f"({_f(m, 2)}, {_f(f_)})" for m, f_ in zip(mids, counts)], 10) + ".",
                    f"Add an empty class at each end and plot ({_f(mids[0] - w, 2)}, 0) and ({_f(mids[-1] + w, 2)}, 0), so the "
                    "polygon starts and ends on the x-axis.",
                    "Join all the points in order with straight lines.", finish]
        return st_
    if name == "Box plot":
        st_ = []
        for s in ys:
            k = c["box"][s]
            n = int(k["n"])
            st_.append(f"**{s}**: put the {n} values **in order**, then find the five numbers using positions (n + 1)/4, (n + 1)/2 and "
                       f"3(n + 1)/4 = {_f((n + 1) / 4, 2)}, {_f((n + 1) / 2, 2)}, {_f(3 * (n + 1) / 4, 2)}: "
                       f"min = **{_f(k['min'])}**, Q₁ = **{_f(k['q'][1])}**, median = **{_f(k['q'][2])}**, Q₃ = **{_f(k['q'][3])}**, "
                       f"max = **{_f(k['max'])}**.")
            st_.append(f"IQR = Q₃ − Q₁ = {_f(k['iqr'])}. Outlier **fences**: Q₁ − 1.5·IQR = {_f(k['fences'][0])} and Q₃ + 1.5·IQR = "
                       f"{_f(k['fences'][1])}; any value outside them is an **outlier** (drawn as a dot).")
        return st_ + ["Draw a **number line** (the value axis) covering the smallest to the largest value, with an even scale.",
                      "Draw a **box** from Q₁ to Q₃ and a line across it at the **median**.",
                      "Draw **whiskers** from the box out to the smallest and largest values that are not outliers; mark outliers as dots.",
                      "If you draw several boxes, use the **same scale** for all so they can be compared.", finish]
    return [CC_HOW.get(name, "")]


def custom_chart_builder() -> None:
    st.markdown("Make a table of your own (any number of rows and columns), type your data, then pick a chart.")
    ss = st.session_state
    if "cc_base" not in ss:
        ss.cc_base = CC_DEFAULT.copy()
    pend = ss.pop("cc_pending", None)
    if pend:
        ss.cc_rows, ss.cc_cols = pend
    base = ss.cc_base
    ss.setdefault("cc_rows", int(len(base)))
    ss.setdefault("cc_cols", int(len(base.columns) - 1))
    c1, c2, c3 = st.columns([1, 1, 2])
    rows = c1.number_input("Rows", 1, 200, key="cc_rows")
    cols = c2.number_input("Value columns", 1, 20, key="cc_cols",
                           help="Columns of numbers. The first column (Label) is always there for names / categories.")
    if rows != len(base) or cols != len(base.columns) - 1:
        base = _cc_resize(ss.get("cc_last", base), int(rows), int(cols))
        ss.cc_base = base
        ss.pop("cc_editor", None)
        ss.pop("cc_last", None)

    def _apply(df_):
        ss.cc_base = df_
        ss.cc_pending = (len(df_), len(df_.columns) - 1)
        ss.pop("cc_editor", None)
        ss.pop("cc_last", None)
        st.rerun()

    b1, b2, b3, b4 = c3.columns(4)
    cur = ss.get("cc_last", base)
    if b1.button("➕ Row", key="cc_add_row", **WIDE):
        _apply(_cc_resize(cur, len(cur) + 1, len(cur.columns) - 1))
    if b2.button("➕ Column", key="cc_add_col", **WIDE):
        _apply(_cc_resize(cur, len(cur), len(cur.columns)))
    if b3.button("🧹 Clear", key="cc_clear", **WIDE):
        _apply(pd.DataFrame({cur.columns[0]: [f"Item {i + 1}" for i in range(len(cur))],
                             **{c: [np.nan] * len(cur) for c in cur.columns[1:]}}))
    if b4.button("↩️ Example", key="cc_reset", **WIDE):
        _apply(CC_DEFAULT.copy())
    base = st.session_state.get("cc_base", base)
    with st.expander("✏️ Rename the columns"):
        names, cc = [], st.columns(min(len(base.columns), 4))
        for i, c in enumerate(base.columns):
            names.append(cc[i % len(cc)].text_input(f"Column {i + 1}", c, key=f"cc_name_{i}_{c}") or c)
        if len(set(names)) == len(names) and names != list(base.columns):
            ren = dict(zip(base.columns, names))
            st.session_state.cc_base = base.rename(columns=ren)
            if "cc_last" in st.session_state:
                st.session_state.cc_last = st.session_state.cc_last.rename(columns=ren)
            st.session_state.pop("cc_editor", None)
            st.rerun()
        elif len(set(names)) != len(names):
            st.warning("Two columns have the same name.")
    cfg = {base.columns[0]: st.column_config.TextColumn(base.columns[0])}
    cfg.update({c: st.column_config.NumberColumn(c) for c in base.columns[1:]})
    data = st.data_editor(base, num_rows="dynamic", key="cc_editor", column_config=cfg, **WIDE)
    st.session_state.cc_last = data
    data = data.copy()
    for c in data.columns[1:]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data[data.columns[0]] = data[data.columns[0]].fillna("").astype(str)
    data = data[data[data.columns[1:]].notna().any(axis=1)].reset_index(drop=True)
    if data.empty:
        st.info("Type some numbers into the table to draw a chart.")
        return
    st.download_button("⬇️ Download this table (CSV)", data.to_csv(index=False).encode(), "my_table.csv", "text/csv", key="cc_csv")
    st.divider()
    kind = st.selectbox("Chart type", CC_TYPES, key="cc_kind")
    name = kind.split(" ", 1)[1]
    label, values = data.columns[0], list(data.columns[1:])
    multi = name in ("Grouped (multiple) bar chart", "Stacked bar chart", "Line chart", "Area chart", "Box plot")
    o1, o2 = st.columns([2, 1])
    if multi:
        ys = o1.multiselect("Value column(s)", values, default=values, key="cc_ys")
    elif name == "Scatter plot":
        xcol = o1.selectbox("x (horizontal)", values, key="cc_x")
        ycol = o2.selectbox("y (vertical)", [v for v in values if v != xcol] or values, key="cc_y")
        ys = [ycol]
    else:
        ys = [o1.selectbox("Value column", values, key="cc_y1")]
    if not ys:
        st.info("Pick at least one value column.")
        return
    hist_mode = None
    if name in ("Histogram", "Frequency polygon"):
        hist_mode = o2.radio("My table has…", ["Classes + frequencies", "Raw values"], key="cc_hmode",
                             help="Classes + frequencies: the Label column holds classes like 10-20 and the value column the frequency f. "
                                  "Raw values: the value column holds the observations themselves.")
    title = st.text_input("Chart title", f"{name} of {', '.join(ys)}" + ("" if name == "Scatter plot" else f" by {label}"), key=f"cc_title_{name}")
    show_vals = st.toggle("Show the numbers on the chart", True, key="cc_vals")
    palette = ["#6366F1", "#06B6D4", "#10B981", "#F59E0B", "#EF4444", "#EC4899", "#8B5CF6", "#14B8A6", "#F97316", "#84CC16"]
    lab = data[label].tolist()
    fig = go.Figure()
    note = ""
    ctx = {"lab": lab, "ys": ys, "label": label, "vals": {c_: data[c_].to_numpy(float) for c_ in values}}
    if name in ("Pie chart", "Donut chart"):
        y = data[ys[0]].fillna(0)
        if (y < 0).any() or y.sum() <= 0:
            st.warning("A pie chart needs positive values.")
            return
        fig.add_trace(go.Pie(labels=lab, values=y, hole=0.45 if name == "Donut chart" else 0, sort=False,
                             textinfo="label+percent" if show_vals else "none", marker=dict(colors=palette * 10)))
        if name == "Donut chart":
            fig.add_annotation(text=f"Total<br><b>{_f(y.sum())}</b>", showarrow=False, font=dict(size=16))
        ctx.update({"y": y.to_numpy(float), "total": float(y.sum())})
        tab = pd.DataFrame({label: lab, ys[0]: y, "Percent": (y / y.sum() * 100).round(2),
                            "Angle (°)": (y / y.sum() * 360).round(1)})
        with st.expander("📐 Working: percentage and angle of every slice", expanded=True):
            st.dataframe(tab, hide_index=True, **WIDE)
            st.caption(f"Total = {_f(y.sum())}. Angle = value ÷ {_f(y.sum())} × 360°. Check: the angles add up to "
                       f"{_f(tab['Angle (°)'].sum(), 1)}°.")
    elif name in ("Bar chart", "Horizontal bar chart"):
        y = data[ys[0]]
        ctx["y"] = y.to_numpy(float)
        h = name.startswith("Horizontal")
        fig.add_trace(go.Bar(x=y if h else lab, y=lab if h else y, orientation="h" if h else "v",
                             marker=dict(color=palette[:len(lab)] * 10, line=dict(color="#1E293B", width=1)),
                             text=[_f(v) for v in y] if show_vals else None, textposition="outside"))
        fig.update_layout(xaxis_title=ys[0] if h else label, yaxis_title=label if h else ys[0])
    elif name in ("Grouped (multiple) bar chart", "Stacked bar chart"):
        for i, c in enumerate(ys):
            fig.add_trace(go.Bar(x=lab, y=data[c], name=c, marker_color=palette[i % len(palette)],
                                 text=[_f(v) for v in data[c]] if show_vals else None,
                                 textposition="inside" if name.startswith("Stacked") else "outside"))
        fig.update_layout(barmode="stack" if name.startswith("Stacked") else "group", xaxis_title=label, yaxis_title="Value")
    elif name in ("Line chart", "Area chart"):
        for i, c in enumerate(ys):
            fig.add_trace(go.Scatter(x=lab, y=data[c], name=c, mode="lines+markers+text" if show_vals else "lines+markers",
                                     text=[_f(v) for v in data[c]] if show_vals else None, textposition="top center",
                                     line=dict(color=palette[i % len(palette)], width=3),
                                     stackgroup="one" if name == "Area chart" else None))
        fig.update_layout(xaxis_title=label, yaxis_title="Value")
    elif name == "Scatter plot":
        d = data[[xcol, ycol]].dropna()
        ctx.update({"x": d[xcol].to_numpy(float), "y": d[ycol].to_numpy(float), "xcol": xcol, "ycol": ycol, "a": None})
        if len(d) < 2:
            st.warning("A scatter plot needs at least two rows with both x and y.")
            return
        fig.add_trace(go.Scatter(x=d[xcol], y=d[ycol], mode="markers+text" if show_vals else "markers",
                                 text=data.loc[d.index, label] if show_vals else None, textposition="top center",
                                 marker=dict(size=12, color="#6366F1", line=dict(color="#1E293B", width=1)), name="data"))
        if d[xcol].nunique() > 1:
            b, a = np.polyfit(d[xcol], d[ycol], 1)
            r = float(np.corrcoef(d[xcol], d[ycol])[0, 1])
            ctx.update({"a": float(a), "b": float(b), "r": r})
            xs = np.linspace(d[xcol].min(), d[xcol].max(), 50)
            fig.add_trace(go.Scatter(x=xs, y=a + b * xs, mode="lines", line=dict(color="#EF4444", width=2, dash="dash"),
                                     name=f"ŷ = {_f(a, 3)} + {_f(b, 3)}x"))
            note = f"Correlation r = {_f(r, 3)} ({'strong' if abs(r) >= 0.7 else 'moderate' if abs(r) >= 0.4 else 'weak'} " \
                   f"{'positive' if r > 0 else 'negative'}). Line of best fit: ŷ = {_f(a, 3)} + {_f(b, 3)}x."
        fig.update_layout(xaxis_title=xcol, yaxis_title=ycol)
    elif name in ("Histogram", "Frequency polygon"):
        if hist_mode == "Raw values":
            v = data[ys[0]].dropna()
            if len(v) < 2:
                st.warning("Type at least two values.")
                return
            k = st.slider("Number of classes", 2, 20, int(np.ceil(1 + 3.322 * np.log10(len(v)))), key="cc_bins")
            counts, edges = np.histogram(v, bins=k)
            ctx.update({"raw": v.to_numpy(float), "k": k})
        else:
            parsed = [_nums(re.sub(r"(\d)\s*(?:-|–|to)\s*(\d)", r"\1 \2", str(l_))) for l_ in lab]
            if not all(len(p_) >= 2 for p_ in parsed):
                st.warning("For classes + frequencies, write each label as a class, like 10-20 (or choose 'Raw values').")
                return
            lo = np.array([p_[0] for p_ in parsed])
            up = np.array([p_[1] for p_ in parsed])
            gap = max([lo[i + 1] - up[i] for i in range(len(lo) - 1)] + [0])
            edges = np.r_[lo - gap / 2, up[-1] + gap / 2]
            counts = data[ys[0]].fillna(0).to_numpy()
            ctx["gap"] = gap
            if np.any(np.diff(edges) <= 0):
                st.warning("Put the classes in increasing order.")
                return
        mids = (edges[:-1] + edges[1:]) / 2
        w = np.diff(edges)
        ctx.update({"edges": edges, "counts": counts})
        if name == "Histogram":
            fig.add_trace(go.Bar(x=mids, y=counts, width=w, marker=dict(color="#818CF8", line=dict(color="#312E81", width=1.5)),
                                 text=[_f(c) for c in counts] if show_vals else None, textposition="outside", name="frequency"))
            fig.update_xaxes(tickvals=list(edges), ticktext=[_f(e, 2) for e in edges])
        else:
            fig.add_trace(go.Scatter(x=np.r_[mids[0] - w[0], mids, mids[-1] + w[-1]], y=np.r_[0, counts, 0],
                                     mode="lines+markers+text" if show_vals else "lines+markers",
                                     text=[""] + [_f(c) for c in counts] + [""] if show_vals else None, textposition="top center",
                                     line=dict(color="#DC2626", width=3), name="frequency polygon"))
        fig.update_layout(xaxis_title="Class boundaries" if name == "Histogram" else "Class midpoints", yaxis_title="Frequency", bargap=0)
        with st.expander("📋 Frequency table used", expanded=False):
            st.dataframe(pd.DataFrame({"Class": [f"{_f(a, 2)} – {_f(b, 2)}" for a, b in zip(edges[:-1], edges[1:])],
                                       "Midpoint": mids, "Frequency f": counts}), hide_index=True, **WIDE)
    elif name == "Box plot":
        for i, c in enumerate(ys):
            fig.add_trace(go.Box(y=data[c].dropna(), name=c, marker_color=palette[i % len(palette)], boxmean=True, boxpoints="all"))
        fig.update_layout(yaxis_title="Value")
        ctx["box"] = {c: ungrouped_stats(data[c].dropna().tolist())["key"] for c in ys if data[c].notna().sum() >= 2}
        ys = [c for c in ys if c in ctx["box"]]
        ctx["ys"] = ys
        if not ys:
            st.warning("A box plot needs at least two numbers in a column.")
            return
        note = " · ".join(f"{c}: min {_f(k_['min'])}, Q1 {_f(k_['q'][1])}, median {_f(k_['q'][2])}, Q3 {_f(k_['q'][3])}, "
                          f"max {_f(k_['max'])}" for c, k_ in ctx["box"].items())
    fig.update_layout(title=title, template="plotly_white", height=470, margin=dict(l=40, r=20, t=70, b=40),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, **WIDE)
    if note:
        st.info(note)
    st.caption("📷 To save the chart as a picture: hover over it and click the camera icon (top right of the chart).")
    try:
        steps = cc_steps(name, ctx)
    except Exception:
        steps = [CC_HOW[name]]
    with st.expander(f"📘 How to draw this {name.lower()} by hand: step by step (with your numbers)", expanded=True):
        st.caption(CC_HOW[name])
        for i, s_ in enumerate(steps, 1):
            st.markdown(f"**Step {i}.** {s_}")


def charts_section(df: pd.DataFrame, num: list, cat: list) -> None:
    src = st.radio("Data for the chart", ["📂 Use the data above", "✍️ Make my own table (choose rows & columns)"],
                   horizontal=True, key="chart_src")
    if src.startswith("✍️"):
        custom_chart_builder()
        return
    kinds = ["📊 Histogram", "📉 Frequency polygon", "📈 Ogive (cumulative frequency)", "📶 Bar chart",
             "🥧 Pie chart", "📦 Box plot", "🔵 Scatter + regression line"]
    kind = st.radio("Chart", kinds, horizontal=True, key="chart_kind")
    grouped = kind.split(" ", 1)[1].split(" (")[0] in ("Histogram", "Frequency polygon", "Ogive")
    if grouped:
        c1, c2 = st.columns([2, 1])
        col = c1.selectbox("Data column (numbers)", num, index=len(num) - 1, key="grp_col")
        x = df[col].dropna()
        sturges = int(np.ceil(1 + 3.322 * np.log10(max(2, len(x)))))
        k = c2.slider("Number of classes", 3, 15, min(15, max(3, sturges)), key="grp_k",
                      help=f"Sturges' rule suggests k = 1 + 3.322·log₁₀(n) ≈ {sturges} for n = {len(x)}.")
        tbl, inf = freq_table(x, k)
        with st.expander("📋 Frequency distribution table (used for this chart)", expanded=True):
            show = tbl.copy()
            for c_ in ["Lower boundary", "Upper boundary", "Midpoint (x)"]:
                show[c_] = show[c_].map(_fmt)
            show["Relative f"] = show["Relative f"].map(lambda v: f"{v:.3f}")
            show["Percent"] = show["Percent"].map(lambda v: f"{v:.1f}%")
            st.dataframe(show, hide_index=True, **WIDE)
            st.caption(f"n = {inf['n']} · range = {_fmt(inf['max'])} − {_fmt(inf['min'])} = {_fmt(inf['max'] - inf['min'])} · "
                       f"k = {k} classes (Sturges ≈ {sturges}) · class width h = range ÷ k, rounded up = **{_fmt(inf['width'])}**"
                       + (" · whole-number data, so boundaries are limits ± 0.5" if inf["integer"] else ""))
        common_steps = [
            f"Find the **range**: largest − smallest = {_fmt(inf['max'])} − {_fmt(inf['min'])} = {_fmt(inf['max'] - inf['min'])}.",
            f"Choose the **number of classes** k (Sturges: k = 1 + 3.322·log₁₀ n ≈ {sturges}) and the **class width** "
            f"h = range ÷ k, rounded up to a nice number (here {_fmt(inf['width'])}).",
            "Write the classes, then **tally** each value into its class to get the **frequency f** (see the table above).",
        ]
        mean, med = float(x.mean()), float(x.median())
        if kind.startswith("📊"):
            axis_box(f"**{col}**, divided into classes: mark the **class boundaries** ({_fmt(tbl['Lower boundary'].iloc[0])}, "
                     f"{_fmt(tbl['Upper boundary'].iloc[0])}, …) at equal spacing.",
                     "**Frequency (f)**, how many values fall in each class. Start the scale at 0.")
            show_curve = st.toggle("Show the normal curve", key="hist_curve")
            fig = go.Figure()
            fig.add_bar(x=tbl["Midpoint (x)"], y=tbl["Frequency (f)"], width=[inf["width"]] * len(tbl),
                        marker=dict(color=tbl["Frequency (f)"], colorscale=[[0, "#93c5fd"], [1, "#1d4ed8"]],
                                    line=dict(color="#1e293b", width=1.5)),
                        text=tbl["Frequency (f)"], textposition="outside", name="Frequency",
                        customdata=tbl["Class"], hovertemplate="Class %{customdata}<br>f = %{y}<extra></extra>")
            if show_curve and x.std() > 0:
                xs = np.linspace(tbl["Lower boundary"].iloc[0], tbl["Upper boundary"].iloc[-1], 200)
                fig.add_scatter(x=xs, y=stats.norm.pdf(xs, mean, x.std()) * len(x) * inf["width"], mode="lines",
                                line=dict(color="#ef4444", width=3), name="Normal curve")
            close = abs(mean - med) < 0.04 * max(1e-9, inf["max"] - inf["min"])
            fig.add_vline(x=mean, line=dict(color="#dc2626", dash="dash", width=2),
                          annotation_text=(f"mean {mean:.1f} · median {med:.1f}" if close else f"mean {mean:.1f}"),
                          annotation_position="top right", annotation_font_color="#b91c1c")
            fig.add_vline(x=med, line=dict(color="#16a34a", dash="dot", width=2),
                          annotation_text="" if close else f"median {med:.1f}", annotation_position="top left",
                          annotation_font_color="#15803d")
            bounds = list(tbl["Lower boundary"]) + [tbl["Upper boundary"].iloc[-1]]
            fig.update_xaxes(tickvals=bounds, ticktext=[_fmt(b) for b in bounds])
            _style(fig, f"Histogram of {col}", f"{col} (class boundaries)", "Frequency (f)")
            fig.update_yaxes(range=[0, tbl["Frequency (f)"].max() * 1.18])
            st.plotly_chart(fig, **WIDE)
            how_to(common_steps + [
                "Draw the axes: **x-axis = class boundaries** of the variable, **y-axis = frequency**, starting at 0. "
                "Use equal spacing.",
                "For each class draw a **bar from its lower to its upper boundary**, as high as its frequency. "
                "Bars **touch each other** (no gaps), because the data is continuous.",
                "Add a **title** and **label both axes** with units, e.g. 'Marks' and 'Number of students'.",
                "Read the shape: a tall middle means symmetric; a long tail to the right means right-skewed.",
            ], "Histogram ≠ bar chart: a histogram is for numbers grouped into classes (bars touch); a bar chart "
               "is for categories (bars have gaps).")
        elif kind.startswith("📉"):
            axis_box(f"**Midpoints** of the classes of **{col}** (x = (lower + upper) ÷ 2).",
                     "**Frequency (f)** of each class.")
            over = st.toggle("Draw it over the histogram", value=True, key="poly_over")
            w = inf["width"]
            px_ = [tbl["Midpoint (x)"].iloc[0] - w] + list(tbl["Midpoint (x)"]) + [tbl["Midpoint (x)"].iloc[-1] + w]
            py_ = [0] + list(tbl["Frequency (f)"]) + [0]
            fig = go.Figure()
            if over:
                fig.add_bar(x=tbl["Midpoint (x)"], y=tbl["Frequency (f)"], width=[w] * len(tbl), name="Histogram",
                            marker=dict(color="rgba(59,130,246,0.25)", line=dict(color="#94a3b8", width=1)))
            fig.add_scatter(x=px_, y=py_, mode="lines+markers+text", name="Frequency polygon",
                            line=dict(color="#7c3aed", width=3), marker=dict(size=9, color="#7c3aed"),
                            text=[""] + [str(v) for v in tbl["Frequency (f)"]] + [""], textposition="top center")
            _style(fig, f"Frequency polygon of {col}", f"{col} (class midpoints)", "Frequency (f)")
            st.plotly_chart(fig, **WIDE)
            how_to(common_steps + [
                "Work out each class **midpoint** = (lower limit + upper limit) ÷ 2 (column 'Midpoint' in the table).",
                "Draw the axes: **x-axis = midpoints**, **y-axis = frequency**.",
                "Plot a point at (**midpoint, frequency**) for every class.",
                "Add one extra point with frequency **0** half a class **before** the first class and **after** the last "
                "class, so the polygon touches the x-axis at both ends.",
                "Join all the points with **straight lines**. Label the axes and add a title.",
            ], "Polygons are great for comparing two groups on the same axes (e.g. section A vs section B).")
        else:
            axis_box(f"**Class boundaries** of **{col}**: the *upper* boundaries for a less-than ogive, "
                     "the *lower* boundaries for a more-than ogive.",
                     f"**Cumulative frequency**, the running total (from 0 up to n = {inf['n']}).")
            which = st.radio("Type", ["Less-than ogive", "More-than ogive", "Both (they cross at the median)"],
                             horizontal=True, key="ogive_type")
            fig = go.Figure()
            n = inf["n"]
            lx = [tbl["Lower boundary"].iloc[0]] + list(tbl["Upper boundary"])
            ly = [0] + list(tbl["Cumulative f (less than)"])
            mx = list(tbl["Lower boundary"]) + [tbl["Upper boundary"].iloc[-1]]
            my = list(tbl["Cumulative f (more than)"]) + [0]
            if which != "More-than ogive":
                fig.add_scatter(x=lx, y=ly, mode="lines+markers", name="Less-than ogive",
                                line=dict(color="#2563eb", width=3, shape="spline", smoothing=0.6), marker=dict(size=8))
            if which != "Less-than ogive":
                fig.add_scatter(x=mx, y=my, mode="lines+markers", name="More-than ogive",
                                line=dict(color="#ea580c", width=3, shape="spline", smoothing=0.6), marker=dict(size=8))
            med_x = float(np.interp(n / 2, ly, lx))
            fig.add_hline(y=n / 2, line=dict(color="#16a34a", dash="dot"), annotation_text=f"n/2 = {n / 2:g}",
                          annotation_position="bottom right")
            fig.add_vline(x=med_x, line=dict(color="#16a34a", dash="dot"),
                          annotation_text=f"median ≈ {med_x:.2f}", annotation_position="top left")
            if which == "Less-than ogive":
                for q_, lab in ((0.25, "Q1"), (0.75, "Q3")):
                    qx = float(np.interp(q_ * n, ly, lx))
                    fig.add_scatter(x=[qx], y=[q_ * n], mode="markers+text", text=[f"{lab} ≈ {qx:.1f}"],
                                    textposition="middle right", marker=dict(size=10, color="#16a34a", symbol="diamond"),
                                    showlegend=False)
            _style(fig, f"Ogive of {col}", f"{col} (class boundaries)", "Cumulative frequency")
            st.plotly_chart(fig, **WIDE)
            st.caption(f"Reading the graph: go across from n/2 = {n / 2:g} to the curve, then straight down: the median ≈ "
                       f"**{med_x:.2f}** (exact median of the data = {med:.2f}).")
            how_to(common_steps + [
                "Make the **cumulative frequency** column: keep adding the frequencies (running total). "
                "The last value equals n.",
                "**Less-than ogive:** x-axis = **upper class boundaries**, y-axis = **cumulative frequency**. Start with the "
                "point (first lower boundary, 0), then plot (upper boundary, cumulative f) for every class.",
                "**More-than ogive:** plot (lower boundary, 'more than' cumulative f), going **down** to 0 at the last "
                "upper boundary.",
                "Join the points with a **smooth curve** (or straight lines). Label the axes and add a title.",
                "To find the **median**: draw a line across from **n/2** to the curve and then down to the x-axis. "
                "For **Q1** use n/4 and for **Q3** use 3n/4. The less-than and more-than ogives **cross at the median**.",
            ], "Always plot cumulative frequency at the class BOUNDARY, not the midpoint.")
        with st.expander("🐍 Python code for this chart"):
            st.code(f"""import numpy as np, pandas as pd, matplotlib.pyplot as plt
x = df['{col}'].dropna()
k = {k}                                    # number of classes
edges = np.arange({_fmt(tbl['Lower boundary'].iloc[0])}, {_fmt(tbl['Upper boundary'].iloc[-1])} + 1e-9, {_fmt(inf['width'])})
f, edges = np.histogram(x, bins=edges)     # frequencies
plt.hist(x, bins=edges, edgecolor='black')            # histogram
mid = (edges[:-1] + edges[1:]) / 2
plt.plot(mid, f, marker='o')                           # frequency polygon
plt.figure(); plt.plot(edges, np.r_[0, f.cumsum()], marker='o')   # less-than ogive
plt.xlabel('{col}'); plt.ylabel('Frequency'); plt.show()""", language="python")
        return

    if kind.startswith("📶") or kind.startswith("🥧"):
        if not cat:
            st.info("This chart needs a column with categories (e.g. section A/B, gender, passed yes/no).")
            return
        c1, c2, c3 = st.columns(3)
        cx = c1.selectbox("Categories (x-axis)", cat, key="bar_cat")
        measure = c2.selectbox("Bar height (y-axis)", ["Count of rows", "Mean of a column", "Sum of a column"], key="bar_measure") \
            if kind.startswith("📶") else "Count of rows"
        ny = c3.selectbox("Numeric column", num, index=len(num) - 1, key="bar_num") if measure != "Count of rows" else None
        if measure == "Count of rows":
            data = df[cx].astype(str).value_counts().sort_index()
            ylab = "Frequency (count)"
        elif measure.startswith("Mean"):
            data = df.groupby(df[cx].astype(str))[ny].mean().round(2)
            ylab = f"Mean {ny}"
        else:
            data = df.groupby(df[cx].astype(str))[ny].sum().round(2)
            ylab = f"Total {ny}"
        if kind.startswith("📶"):
            sort = st.toggle("Sort from highest to lowest", key="bar_sort")
            if sort:
                data = data.sort_values(ascending=False)
            axis_box(f"**{cx}**: one bar per category, all bars the **same width**, with **gaps** between them.",
                     f"**{ylab}**, the height of each bar. Start the scale at 0.")
            fig = go.Figure(go.Bar(x=list(data.index), y=list(data.values),
                                   marker=dict(color=PALETTE[:len(data)] * (len(data) // len(PALETTE) + 1),
                                               line=dict(color="#1e293b", width=1)),
                                   text=[_fmt(v) for v in data.values], textposition="outside"))
            _style(fig, f"Bar chart: {ylab} by {cx}", cx, ylab)
            fig.update_layout(bargap=0.35)
            fig.update_yaxes(range=[0, float(max(data.values)) * 1.18 if len(data) else 1])
            st.plotly_chart(fig, **WIDE)
            st.dataframe(pd.DataFrame({cx: data.index, ylab: data.values}), hide_index=True)
            how_to([
                f"Count (or average) the data for each category of **{cx}**. This gives the small table under the chart.",
                f"Draw the axes: **x-axis = categories** ({cx}), **y-axis = {ylab.lower()}**, starting at 0 with equal steps.",
                "Draw one **bar per category**: all bars the same width, with **equal gaps** between them.",
                "Make each bar as tall as its value, and write the value on top.",
                "Add a **title** and **label both axes**. Use a legend or colours only if they add meaning.",
            ], "Bar chart = categories with gaps between bars. Histogram = number classes with bars touching.")
        else:
            axis_box("A pie chart has **no axes**: the whole circle = all the data (100% or 360°).",
                     f"Each **slice** = one category of **{cx}**, with angle = (f ÷ n) × 360°.")
            n = int(data.sum())
            fig = go.Figure(go.Pie(labels=list(data.index), values=list(data.values), hole=0.35,
                                   marker=dict(colors=PALETTE, line=dict(color="white", width=2)),
                                   textinfo="label+percent", pull=[0.03] * len(data)))
            fig.update_layout(template="plotly_white", height=420, title=dict(text=f"Pie chart of {cx}", x=0.01),
                              margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(fig, **WIDE)
            st.dataframe(pd.DataFrame({cx: data.index, "Frequency f": data.values,
                                       "Percent": [f"{100 * v / n:.1f}%" for v in data.values],
                                       "Angle (°)": [f"{360 * v / n:.1f}" for v in data.values]}), hide_index=True)
            how_to([f"Count each category of **{cx}** to get its frequency f (total n = {n}).",
                    "Work out each **angle** = (f ÷ n) × 360° (see the table). The angles add up to 360°.",
                    "Draw a circle and a starting radius, then use a **protractor** to draw each slice's angle in turn.",
                    "Label every slice with the category and its percentage, and add a title."],
                   "Use a pie chart only when the parts make up one whole and there are just a few categories (≤ 6).")
        return

    if kind.startswith("📦"):
        col = st.selectbox("Column (numbers)", num, index=len(num) - 1, key="box_col")
        grp = st.selectbox("Compare groups (optional)", ["(none)"] + cat, key="box_grp")
        axis_box("**Groups** being compared (or just the one variable).",
                 f"**{col}**: the box runs from Q1 to Q3, the line inside is the median, whiskers reach the smallest and "
                 "largest values that are not outliers.")
        fig = go.Figure()
        groups_ = [("All", df[col].dropna())] if grp == "(none)" else [(str(g), sub[col].dropna()) for g, sub in df.groupby(grp)]
        for i, (g, v) in enumerate(groups_):
            fig.add_box(y=v, name=g, boxpoints="outliers", marker_color=PALETTE[i % len(PALETTE)], boxmean=True)
        _style(fig, f"Box plot of {col}" + ("" if grp == "(none)" else f" by {grp}"), grp if grp != "(none)" else "", col)
        st.plotly_chart(fig, **WIDE)
        v = df[col].dropna()
        q1, q2, q3 = v.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        st.caption(f"Five-number summary: min {v.min():g} · Q1 {q1:g} · median {q2:g} · Q3 {q3:g} · max {v.max():g} · "
                   f"IQR = {iqr:g} · outlier fences: {q1 - 1.5 * iqr:g} and {q3 + 1.5 * iqr:g}")
        how_to(["Sort the data and find the **five-number summary**: minimum, Q1, median, Q3, maximum.",
                "Draw a number line (the axis) covering all the values.",
                "Draw a **box from Q1 to Q3** and a line inside it at the **median**.",
                "Compute **IQR = Q3 − Q1** and the fences Q1 − 1.5·IQR and Q3 + 1.5·IQR. Points outside are **outliers** (dots).",
                "Draw the **whiskers** from the box to the smallest and largest values inside the fences.",
                "Compare groups by drawing their boxes side by side on the same axis."])
        return

    cx = st.selectbox("x-axis: explanatory variable (cause)", num, key="sx")
    cy = st.selectbox("y-axis: response variable (effect)", num, index=len(num) - 1, key="sy")
    axis_box(f"**{cx}**, the variable you think *explains* or *predicts* (independent variable).",
             f"**{cy}**, the variable that *responds* (dependent variable).")
    d2 = df[[cx, cy]].dropna()
    fig = go.Figure(go.Scatter(x=d2[cx], y=d2[cy], mode="markers", name="data",
                               marker=dict(size=10, color="#3b82f6", opacity=0.75, line=dict(color="white", width=1))))
    if len(d2) > 2 and d2[cx].nunique() > 1:
        lr = stats.linregress(d2[cx], d2[cy])
        xs = np.linspace(d2[cx].min(), d2[cx].max(), 50)
        fig.add_scatter(x=xs, y=lr.intercept + lr.slope * xs, mode="lines", name="regression line",
                        line=dict(color="#ef4444", width=3))
        st.caption(f"ŷ = {lr.intercept:.3f} + {lr.slope:.3f}·x   ·   r = {lr.rvalue:.3f}   ·   R² = {lr.rvalue ** 2:.3f}")
    _style(fig, f"{cy} vs {cx}", cx, cy)
    fig.update_yaxes(rangemode="normal")
    st.plotly_chart(fig, **WIDE)
    how_to([f"Decide which variable goes where: the **cause / predictor** ({cx}) on the **x-axis**, the "
            f"**effect / response** ({cy}) on the **y-axis**.",
            "Choose scales that cover the smallest to largest values of each variable (they need not start at 0).",
            "Plot one **dot per row** at (x, y). Do not join the dots.",
            "Describe the pattern: direction (up/down), form (straight/curved), strength, and any outliers.",
            "For the **regression line** ŷ = b₀ + b₁x: find b₁ and b₀ (see the 📐 Cheat Sheet), plot two points on the line, "
            "and join them with a ruler."])


def decision(p: float, alpha: float) -> str:
    return (f"p = {p:.4g} < α = {alpha} → **reject H₀** (statistically significant)." if p < alpha
            else f"p = {p:.4g} ≥ α = {alpha} → **fail to reject H₀** (not statistically significant).")


# --------------------------------------------------------------------------- #
# 📊 Stats Lab: data input (CSV, typed raw data, frequency table, grouped classes, photo/PDF of a table)
#    and full descriptive statistics with worked steps and graphs, for ungrouped and grouped data
# --------------------------------------------------------------------------- #
def _f(v, d: int = 4) -> str:
    """Tidy number for display (no trailing zeros)."""
    try:
        v = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(v):
        return "—"
    if abs(v - round(v)) < 1e-9 and abs(v) < 1e12:
        return str(int(round(v)))
    s = f"{v:.{d}f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def _nums(text: str) -> list:
    return [float(t) for t in re.findall(r"-?\d+(?:\.\d+)?", str(text or "").replace("−", "-"))]


def parse_raw_values(text: str) -> list:
    """'12, 15 18; 20\n22' -> [12, 15, 18, 20, 22]"""
    return _nums(text)


def parse_freq_text(text: str) -> pd.DataFrame:
    """Lines like '3 5' or '3: 5' or '3, 5' -> value x and frequency f."""
    rows = []
    for ln in str(text or "").splitlines():
        v = _nums(ln)
        if len(v) >= 2:
            rows.append({"x": v[0], "f": v[1]})
    return pd.DataFrame(rows, columns=["x", "f"])


def parse_grouped_text(text: str) -> pd.DataFrame:
    """Lines like '10-20 5', '10 – 20 : 5', '10 to 20, 5' -> Lower, Upper, f (a minus between numbers = a range)."""
    rows = []
    for ln in str(text or "").splitlines():
        ln = re.sub(r"(\d)\s*(?:-|–|—|to|upto|up to)\s*(\d)", r"\1 \2", ln.replace("−", "-"))
        v = _nums(ln)
        if len(v) >= 3:
            rows.append({"Lower": v[0], "Upper": v[1], "f": v[2]})
    return pd.DataFrame(rows, columns=["Lower", "Upper", "f"])


SAMPLE_RAW = "45, 52, 38, 61, 55, 47, 52, 66, 49, 58, 52, 41, 70, 53, 60, 44, 52, 57, 63, 50"
SAMPLE_FREQ = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5], "f": [4, 9, 12, 8, 5, 2]})
SAMPLE_GROUPED = pd.DataFrame({"Lower": [10, 20, 30, 40, 50, 60], "Upper": [20, 30, 40, 50, 60, 70],
                               "f": [5, 8, 15, 20, 10, 2]})

TABLE_EXTRACT_SYSTEM = """[task:table_extract] You turn the text of a statistics table (read from a photo, scan or PDF)
into clean JSON. Decide which kind it is:
- "grouped": class intervals with frequencies (e.g. 10-20 | 5). Give "classes": [{"lower": number, "upper": number, "f": number}].
- "freq": single values with frequencies (e.g. x = 2, f = 7). Give "values": [{"x": number, "f": number}].
- "raw": just a list of observations. Give "raw": [numbers].
- "dataset": a table with several named columns (e.g. student, hours, marks). Give "columns": [names] and "rows": [[cells]].
Copy the numbers EXACTLY; do not calculate, round or invent anything. Ignore totals rows (like "Total" or "Σf").
Return JSON: {"kind": "...", "title": "short title of the table", "classes": [], "values": [], "raw": [], "columns": [], "rows": []}"""

TABLE_OCR_PROMPT = ("Transcribe the statistics table(s) in this image EXACTLY as a markdown table, with the header row. "
                    "Write class intervals like 10-20. Include every row and every number; do not calculate anything. "
                    "If there is no table, transcribe the numbers in reading order.")


def extract_table_from_files(files: list) -> dict:
    """Photos / scans / PDFs -> structured table (dict as TABLE_EXTRACT_SYSTEM)."""
    texts = []
    for f in files:
        data, name = f.getvalue(), f.name.lower()
        if name.endswith(".pdf"):
            pages = extract_pages(f.name, data)
            typed = "\n".join(t for _, t in pages).strip()
            tables = pdf_tables_markdown(data)
            if tables:  # PyMuPDF found real table cells: most reliable
                texts.append(tables)
            elif len(re.findall(r"\d", typed)) >= 6 and all(page_text_quality(t) != "garbled" for _, t in pages):
                texts.append(typed)
            else:  # scanned PDF: read the first pages as pictures
                for img in pdf_page_images(data, list(range(min(len(pages) or 1, 4)))):
                    texts.append(ocr_image(img, TABLE_OCR_PROMPT))
        else:
            texts.append(ocr_image(data, TABLE_OCR_PROMPT))
    text = "\n\n".join(texts)[:12000]
    if not text.strip():
        raise RuntimeError("No text could be read from the file(s).")
    out = llm_json(TABLE_EXTRACT_SYSTEM, f"TABLE TEXT:\n{text}", temperature=0.0, max_tokens=4000, plain=True)
    out["source_text"] = text
    return out


def scan_to_frames(t: dict) -> dict:
    """The AI's JSON -> editable DataFrames for each kind."""
    cl = [{"Lower": _nums(c.get("lower"))[0], "Upper": _nums(c.get("upper"))[0], "f": _nums(c.get("f"))[0]}
          for c in t.get("classes") or [] if isinstance(c, dict) and _nums(c.get("lower")) and _nums(c.get("upper")) and _nums(c.get("f"))]
    fv = [{"x": _nums(v.get("x"))[0], "f": _nums(v.get("f"))[0]}
          for v in t.get("values") or [] if isinstance(v, dict) and _nums(v.get("x")) and _nums(v.get("f"))]
    raw = [x for v in t.get("raw") or [] for x in _nums(v)[:1]]
    ds = None
    cols, rows = t.get("columns") or [], t.get("rows") or []
    if cols and rows:
        rows = [list(r)[:len(cols)] + [None] * (len(cols) - len(r)) for r in rows if isinstance(r, list)]
        ds = pd.DataFrame(rows, columns=[str(c) for c in cols])
        for c in ds.columns:
            conv = pd.to_numeric(ds[c], errors="coerce")
            if conv.notna().mean() >= 0.8:
                ds[c] = conv
    return {"grouped": pd.DataFrame(cl, columns=["Lower", "Upper", "f"]), "freq": pd.DataFrame(fv, columns=["x", "f"]),
            "raw": ", ".join(_f(x) for x in raw), "dataset": ds}


def stats_input() -> dict:
    """Data source picker. Returns {"kind": raw|freq|grouped|df, ...} or None."""
    sources = ["🧪 Sample dataset", "📄 CSV file", "✍️ Type raw (ungrouped) data", "🔢 Frequency table (ungrouped)",
               "📦 Grouped data (class intervals)", "📷 Photo, scan or PDF of a table"]
    src = st.radio("Where is your data?", sources, horizontal=True, key="stats_source")
    if src == sources[0]:
        st.info("Using a sample dataset (study hours vs marks). Choose another option above to use your own data.")
        return {"kind": "df", "df": sample_data(), "label": "Sample dataset"}
    if src == sources[1]:
        up = st.file_uploader("CSV file", type=["csv"])
        if up is None:
            st.info("Upload a CSV file (first row = column names).")
            return None
        try:
            return {"kind": "df", "df": pd.read_csv(up), "label": up.name}
        except Exception as e:
            st.error(f"Couldn't read the CSV: {e}")
            return None
    if src == sources[2]:
        st.caption("Type or paste the observations, separated by commas, spaces or new lines.")
        txt = st.text_area("Raw data", SAMPLE_RAW, height=110, key="raw_text")
        vals = parse_raw_values(txt)
        if len(vals) < 2:
            st.warning("Enter at least two numbers.")
            return None
        st.caption(f"Read **{len(vals)}** values.")
        return {"kind": "raw", "values": vals, "label": "Raw data"}
    if src == sources[3]:
        st.caption("Each row: a value **x** and how many times it occurs (**f**). Edit the cells, add or delete rows.")
        with st.expander("📋 Paste instead (one row per line, e.g. `3  7`)"):
            p = st.text_area("Paste x and f", "", height=100, key="freq_paste")
            if st.button("Use pasted table", key="freq_paste_btn") and p.strip():
                st.session_state.freq_base = parse_freq_text(p)
                st.session_state.pop("freq_editor", None)
        base = st.session_state.get("freq_base", SAMPLE_FREQ)
        t = st.data_editor(base, num_rows="dynamic", key="freq_editor", **WIDE,
                           column_config={"x": st.column_config.NumberColumn("Value x"),
                                          "f": st.column_config.NumberColumn("Frequency f", min_value=0)})
        t = t.dropna()
        if len(t) < 2 or t["f"].sum() <= 0:
            st.warning("Enter at least two rows with frequencies.")
            return None
        return {"kind": "freq", "x": t["x"].astype(float).tolist(), "f": t["f"].astype(float).tolist(), "label": "Frequency table"}
    if src == sources[4]:
        st.caption("Each row: a class (**Lower – Upper**) and its frequency **f**. Both 10–20, 20–30 and 10–19, 20–29 styles work.")
        with st.expander("📋 Paste instead (one class per line, e.g. `10-20  5`)"):
            p = st.text_area("Paste classes and frequencies", "", height=110, key="grp_paste")
            if st.button("Use pasted table", key="grp_paste_btn") and p.strip():
                st.session_state.grp_base = parse_grouped_text(p)
                st.session_state.pop("grp_editor", None)
        base = st.session_state.get("grp_base", SAMPLE_GROUPED)
        t = st.data_editor(base, num_rows="dynamic", key="grp_editor", **WIDE,
                           column_config={"Lower": st.column_config.NumberColumn("Lower limit"),
                                          "Upper": st.column_config.NumberColumn("Upper limit"),
                                          "f": st.column_config.NumberColumn("Frequency f", min_value=0)})
        t = t.dropna()
        err = check_classes(t)
        if err:
            st.warning(err)
            return None
        return {"kind": "grouped", "classes": t[["Lower", "Upper", "f"]].astype(float).values.tolist(), "label": "Grouped data"}
    # photo / scan / pdf
    st.caption("Upload a photo, a scanned page or a PDF that shows a table. The AI reads it, then **you check and correct** "
               "the numbers before any calculation.")
    files = st.file_uploader("Photo, scan or PDF", type=["png", "jpg", "jpeg", "webp", "pdf"], accept_multiple_files=True,
                             key="scan_files")
    cam = st.camera_input("…or take a photo", key="scan_cam") if st.toggle("Use camera", key="scan_cam_on") else None
    pick = list(files or []) + ([cam] if cam is not None else [])
    if pick and st.button("🔍 Read the table", type="primary", key="scan_go") and need_ai():
        with st.spinner("Reading the table…"):
            try:
                t = extract_table_from_files(pick)
                st.session_state.scan_table = {"kind": t.get("kind", "grouped"), "title": t.get("title", ""),
                                               **scan_to_frames(t), "text": t.get("source_text", "")}
                for k in ("scan_grp_editor", "scan_freq_editor", "scan_ds_editor", "scan_raw"):
                    st.session_state.pop(k, None)
            except Exception as e:
                st.error(ai_error(e))
    sc = st.session_state.get("scan_table")
    if not sc:
        st.info("Upload a picture or PDF of the table, then press **Read the table**.")
        return None
    kinds = {"grouped": "Grouped data (classes)", "freq": "Frequency table (x, f)", "raw": "Raw data (list)", "dataset": "Dataset (columns)"}
    avail = [k for k in kinds if (k == "raw" and sc["raw"]) or (k == "dataset" and sc["dataset"] is not None)
             or (k in ("grouped", "freq") and len(sc[k]))] or ["grouped"]
    kind = st.selectbox("The table is…", avail, index=avail.index(sc["kind"]) if sc["kind"] in avail else 0,
                        format_func=kinds.get, key="scan_kind")
    st.success(f"Read: **{sc.get('title') or 'table'}**. Check every number against your picture and correct it below.")
    with st.expander("Text the AI read"):
        st.text(sc.get("text", "")[:3000])
    if kind == "grouped":
        t = st.data_editor(sc["grouped"], num_rows="dynamic", key="scan_grp_editor", **WIDE).dropna()
        err = check_classes(t)
        if err:
            st.warning(err)
            return None
        return {"kind": "grouped", "classes": t[["Lower", "Upper", "f"]].astype(float).values.tolist(), "label": sc.get("title") or "Scanned table"}
    if kind == "freq":
        t = st.data_editor(sc["freq"], num_rows="dynamic", key="scan_freq_editor", **WIDE).dropna()
        if len(t) < 2:
            return None
        return {"kind": "freq", "x": t["x"].astype(float).tolist(), "f": t["f"].astype(float).tolist(), "label": sc.get("title") or "Scanned table"}
    if kind == "raw":
        vals = parse_raw_values(st.text_area("Values", sc["raw"], key="scan_raw"))
        return {"kind": "raw", "values": vals, "label": sc.get("title") or "Scanned data"} if len(vals) >= 2 else None
    d = st.data_editor(sc["dataset"], num_rows="dynamic", key="scan_ds_editor", **WIDE)
    return {"kind": "df", "df": d, "label": sc.get("title") or "Scanned dataset"}


def check_classes(t: pd.DataFrame) -> str:
    if len(t) < 2:
        return "Enter at least two classes."
    if (t["Upper"] <= t["Lower"]).any():
        return "Each class needs Upper > Lower."
    if (t["f"] < 0).any() or t["f"].sum() <= 0:
        return "Frequencies must be 0 or more (and not all 0)."
    lo = t["Lower"].tolist()
    if lo != sorted(lo):
        return "Put the classes in increasing order."
    up = t["Upper"].tolist()
    if any(up[i] > lo[i + 1] + 1e-9 for i in range(len(lo) - 1)):
        return "Classes overlap: each class must start at or after the end of the previous one."
    return ""


# ---------- the calculations ----------------------------------------------------------------------------------------
def _S(name, group, formula, work, value, meaning, extra=None, vars=None):
    return {"name": name, "group": group, "formula": formula, "work": work, "value": value, "meaning": meaning,
            "extra": extra or "", "vars": vars or []}


# ---- "Where:" — what every symbol in a formula means, with the value used ------------------------------------------
# (symbol, meaning, key in ctx for its value or None, which data: "raw" | "freq" | "grouped" | "ungrouped" | None = all)
VAR_GLOSS = {
    "Arithmetic mean": [(r"\bar{x}", "the arithmetic mean (average)", "mean", None),
                        (r"\sum x", "the sum of all the values", "sfx", "raw"),
                        ("n", "the number of values", "n", "raw"),
                        ("x", "each value", None, "freq"), ("x", "the midpoint of each class = (lower + upper) ÷ 2", None, "grouped"),
                        ("f", "the frequency of each value (how many times it occurs)", None, "freq"),
                        ("f", "the frequency of each class", None, "grouped"),
                        (r"\sum fx", "the sum of f × x over all rows (from the working table)", "sfx", "freq"),
                        (r"\sum fx", "the sum of f × x over all classes (from the working table)", "sfx", "grouped"),
                        (r"\sum f = n", "the total frequency (number of values)", "n", "freq"),
                        (r"\sum f = n", "the total frequency (number of values)", "n", "grouped")],
    "Median": [(r"\tilde{x}", "the median: the middle value of the ordered data", "median", None)],
    "Mode": [("\\text{Mode}", "the value that occurs most often", "mode", "ungrouped")],
    "Geometric mean": [("G", "the geometric mean", "gm", None), (r"\log x", "the common logarithm (base 10) of each value x", None, None),
                       (r"\sum f\log x", "the sum of f × log x over all rows", "slog", None), (r"\sum f", "the total frequency n", "n", None),
                       ("\\text{antilog}", "the inverse of log: antilog(y) = 10^y", None, None)],
    "Harmonic mean": [("H", "the harmonic mean", "hm", None), (r"\frac{f}{x}", "frequency divided by the value, for each row", None, None),
                      (r"\sum \frac{f}{x}", "the sum of f ÷ x over all rows", "srec", None), (r"\sum f", "the total frequency n", "n", None)],
    "Mid-range": [("x_{min}", "the smallest value", "min", None), ("x_{max}", "the largest value", "max", None)],
    "Empirical relation (check)": [(r"\tilde{x}", "the median", "median", None), (r"\bar{x}", "the mean", "mean", None)],
    "Range": [("R", "the range", "range", None), ("x_{max}", "the largest value", "max", "ungrouped"), ("x_{min}", "the smallest value", "min", "ungrouped"),
              ("\\text{upper boundary}", "the upper class boundary of the last class", "max", "grouped"),
              ("\\text{lower boundary}", "the lower class boundary of the first class", "min", "grouped")],
    "Coefficient of range": [("x_{max}", "the largest value (upper boundary for grouped data)", "max", None),
                             ("x_{min}", "the smallest value (lower boundary for grouped data)", "min", None)],
    "Interquartile range": [("IQR", "the interquartile range", "iqr", None), ("Q_1", "the first (lower) quartile", "q1", None),
                            ("Q_3", "the third (upper) quartile", "q3", None)],
    "Quartile deviation": [("Q.D.", "the quartile deviation (semi-interquartile range)", "qd", None),
                           ("Q_1", "the first quartile", "q1", None), ("Q_3", "the third quartile", "q3", None)],
    "Coefficient of Q.D.": [("Q_1", "the first quartile", "q1", None), ("Q_3", "the third quartile", "q3", None)],
    "Mean deviation about the mean": [("M.D.", "the mean deviation", "md", None), (r"\bar{x}", "the mean", "mean", None),
                                      (r"|x-\bar{x}|", "the distance of each value (or midpoint) from the mean, ignoring the sign", None, None),
                                      (r"\sum f|x-\bar{x}|", "the sum of f × |x − x̄| (from the working table)", "smd", None),
                                      (r"\sum f", "the total frequency n", "n", None)],
    "Mean deviation about the median": [(r"\tilde{x}", "the median", "median", None),
                                        (r"|x-\tilde{x}|", "the distance of each value from the median, ignoring the sign", None, None),
                                        (r"\sum f|x-\tilde{x}|", "the sum of f × |x − x̃|", "smd2", None), (r"\sum f", "the total frequency n", "n", None)],
    "Coefficient of M.D.": [("M.D.(\\bar{x})", "the mean deviation about the mean", "md", None), (r"\bar{x}", "the mean", "mean", None)],
    "Variance (population)": [(r"\sigma^2", "the population variance", "var", None),
                              (r"\sum fx^2", "the sum of f × x² (from the working table)", "sfx2", None),
                              (r"\sum fx", "the sum of f × x", "sfx", None), (r"\sum f", "the total frequency n", "n", None)],
    "Standard deviation (population)": [(r"\sigma", "the population standard deviation", "sd", None), (r"\sigma^2", "the population variance", "var", None)],
    "Variance (sample)": [("s^2", "the sample variance", "var_s", None),
                          (r"\sum f(x-\bar{x})^2", "the sum of f × (x − x̄)² (from the working table)", "ss", None),
                          ("n-1", "the number of values minus 1 (degrees of freedom)", "n1", None)],
    "Standard deviation (sample)": [("s", "the sample standard deviation", "s", None), ("s^2", "the sample variance", "var_s", None)],
    "Standard error of the mean": [("SE", "the standard error of the mean", "se", None), ("s", "the sample standard deviation", "s", None),
                                   ("n", "the number of values", "n", None)],
    "Coefficient of variation": [("C.V.", "the coefficient of variation, in %", "cv", None), (r"\sigma", "the standard deviation", "sd", None),
                                 (r"\bar{x}", "the mean", "mean", None)],
    "Central moments m₂, m₃, m₄": [("m_r", "the r-th central moment: the average of (x − x̄)^r", None, None),
                                   ("r", "the order of the moment (2, 3 or 4)", None, None), ("m_2", "the 2nd moment = the variance σ²", "m2", None),
                                   ("m_3", "the 3rd moment (sign shows the direction of skew)", "m3", None),
                                   ("m_4", "the 4th moment (size shows how peaked)", "m4", None)],
    "Pearson's 1st coefficient of skewness": [("Sk_1", "Pearson's first coefficient of skewness", "sk1", None), (r"\bar{x}", "the mean", "mean", None),
                                              ("\\text{Mode}", "the mode", "mode", None), (r"\sigma", "the standard deviation", "sd", None)],
    "Pearson's 2nd coefficient of skewness": [("Sk_2", "Pearson's second coefficient of skewness", "sk2", None), (r"\bar{x}", "the mean", "mean", None),
                                              (r"\tilde{x}", "the median", "median", None), (r"\sigma", "the standard deviation", "sd", None)],
    "Bowley's (quartile) coefficient of skewness": [("Sk_B", "Bowley's coefficient of skewness", "skb", None), ("Q_1", "the first quartile", "q1", None),
                                                    ("Q_2", "the second quartile = the median", "q2", None), ("Q_3", "the third quartile", "q3", None)],
    "Moment coefficient of skewness": [(r"\beta_1", "the moment coefficient of skewness (always ≥ 0)", "b1", None),
                                       (r"\gamma_1", "the signed skewness: + right tail, − left tail", "g1", None),
                                       ("m_2", "the 2nd central moment", "m2", None), ("m_3", "the 3rd central moment", "m3", None)],
    "Moment coefficient of kurtosis": [(r"\beta_2", "the moment coefficient of kurtosis (normal curve = 3)", "b2", None),
                                       (r"\gamma_2", "the excess kurtosis = β₂ − 3 (normal curve = 0)", "g2", None),
                                       ("m_4", "the 4th central moment", "m4", None), ("m_2", "the 2nd central moment", "m2", None)],
    "Percentile coefficient of kurtosis": [("K", "the percentile coefficient of kurtosis (normal ≈ 0.263)", "kp", None),
                                           ("Q.D.", "the quartile deviation", "qd", None), ("P_{90}", "the 90th percentile", "p90", None),
                                           ("P_{10}", "the 10th percentile", "p10", None)],
    "Outlier fences (1.5 × IQR rule)": [("Q_1", "the first quartile", "q1", None), ("Q_3", "the third quartile", "q3", None),
                                        ("IQR", "the interquartile range Q₃ − Q₁", "iqr", None),
                                        ("1.5", "the usual multiplier: values beyond the fences are called outliers", None, None)],
    "Five-number summary": [("x_{min}", "the smallest value", "min", None), ("Q_1", "the first quartile", "q1", None),
                            (r"\tilde{x}", "the median", "median", None), ("Q_3", "the third quartile", "q3", None),
                            ("x_{max}", "the largest value", "max", None)],
}


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _kind_ok(tag, data_kind):
    return tag is None or tag == data_kind or (tag == "ungrouped" and data_kind in ("raw", "freq"))


def attach_vars(S: list, ctx: dict, data_kind: str) -> None:
    """Fill each step's 'vars' (if not set already) from VAR_GLOSS, with the values used."""
    for s in S:
        if s.get("vars"):
            continue
        out = []
        for sym, meaning, key, tag in VAR_GLOSS.get(s["name"], []):
            if not _kind_ok(tag, data_kind):
                continue
            v = ctx.get(key) if key else None
            out.append((sym, meaning, None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v))
        s["vars"] = out


def vars_markdown(vs: list) -> str:
    return "\n".join(f"- ${sym}$ = {meaning}" + (f" = **{_f(v)}**" if v is not None else "") for sym, meaning, v in vs)


def _skew_words(sk):
    if sk is None or not np.isfinite(sk):
        return ""
    if abs(sk) < 0.1:
        return "the data are (almost) symmetric"
    if sk > 0:
        return "positively skewed: a long tail to the right (a few large values pull the mean up)"
    return "negatively skewed: a long tail to the left (a few small values pull the mean down)"


def _kurt_words(b2):
    if b2 is None or not np.isfinite(b2):
        return ""
    if abs(b2 - 3) < 0.25:
        return "mesokurtic (about as peaked as a normal curve)"
    return "leptokurtic (more peaked, heavier tails than normal)" if b2 > 3 else "platykurtic (flatter than a normal curve)"


def ungrouped_stats(x: list, f: list | None = None) -> dict:
    """Raw data (f=None) or a discrete frequency table. Returns table, steps and key values."""
    raw = f is None
    x = np.asarray(x, float)
    f = np.ones_like(x) if raw else np.asarray(f, float)
    if raw:
        xs = np.sort(x)
        ux, uf = np.unique(xs, return_counts=True)
    else:
        order = np.argsort(x)
        ux, uf = x[order], f[order]
        keep = uf > 0
        ux, uf = ux[keep], uf[keep]
        xs = np.repeat(ux, uf.astype(int))
    n = float(uf.sum())
    S = []
    # ---- table
    cf = np.cumsum(uf)
    mean = float((ux * uf).sum() / n)
    tab = pd.DataFrame({"x": ux, "f": uf, "fx": ux * uf, "fx²": ux ** 2 * uf, "cf": cf,
                        "|x − x̄|": np.abs(ux - mean), "f|x − x̄|": uf * np.abs(ux - mean),
                        "f(x − x̄)²": uf * (ux - mean) ** 2, "f(x − x̄)³": uf * (ux - mean) ** 3, "f(x − x̄)⁴": uf * (ux - mean) ** 4})
    sx = sfx = float((ux * uf).sum())
    G = "Central tendency"
    if raw:
        S.append(_S("Arithmetic mean", G, r"\bar{x}=\frac{\sum x}{n}", rf"\bar{{x}}=\frac{{{_f(sx)}}}{{{_f(n)}}}", mean,
                    f"On average, a value is {_f(mean)}."))
    else:
        S.append(_S("Arithmetic mean", G, r"\bar{x}=\frac{\sum fx}{\sum f}", rf"\bar{{x}}=\frac{{{_f(sfx)}}}{{{_f(n)}}}", mean,
                    f"On average, a value is {_f(mean)}."))

    def pos_value(p):  # value at position p (1-based) with interpolation, (n+1) method
        p = min(max(p, 1.0), n)
        lo = int(np.floor(p))
        frac = p - lo
        a = xs[lo - 1]
        b = xs[min(lo, len(xs) - 1)]
        return a + frac * (b - a), lo, frac, a, b

    loc_vars = {}

    def locate(k, m, label, sym):
        p = k * (n + 1) / m
        v, lo, frac, a, b = pos_value(p)
        loc_vars[(k, m)] = [(sym, f"the required {'median' if m == 2 else {4: 'quartile', 10: 'decile', 100: 'percentile'}[m]}", v),
                            ("n", "the number of values", n),
                            (rf"\frac{{{'n+1' if k == 1 else f'{k}(n+1)'}}}{{{m}}}", "the position of the item in the ordered data", p)] + \
            ([(rf"x_{{({lo})}}", f"the {_ordinal(lo)} value in order", a), (rf"x_{{({lo + 1})}}", f"the {_ordinal(lo + 1)} value in order", b)]
             if 1 < p < n and frac > 1e-12 else [])
        if frac < 1e-12 or p <= 1 or p >= n:
            work = rf"{sym}=\text{{value of the }}{_f(p)}^{{th}}\text{{ item}}={_f(v)}"
        else:
            work = (rf"{sym}=\text{{value of the }}{_f(p)}^{{th}}\text{{ item}}=x_{{({lo})}}+{_f(frac)}"
                    rf"\,(x_{{({lo + 1})}}-x_{{({lo})}})={_f(a)}+{_f(frac)}({_f(b)}-{_f(a)})={_f(v)}")
        return v, work

    med, med_work = locate(1, 2, "Median", r"\tilde{x}")
    S.append(_S("Median", G, r"\tilde{x}=\text{value of the }\left(\frac{n+1}{2}\right)^{th}\text{ item (data in order)}",
                med_work, med, f"Half of the values are at or below {_f(med)} and half are at or above it."))
    top = uf.max()
    modes = ux[uf == top]
    if top == uf.min() and len(ux) > 1:
        S.append(_S("Mode", G, r"\text{Mode = the most frequent value}", r"\text{every value occurs equally often}", None,
                    "There is no mode: no value repeats more than the others."))
        mode = None
    else:
        mode = float(modes[0]) if len(modes) == 1 else None
        txt = ", ".join(_f(m) for m in modes)
        S.append(_S("Mode", G, r"\text{Mode = the value with the highest frequency}",
                    rf"\text{{highest frequency}}={_f(top)}\ \Rightarrow\ \text{{Mode}}={txt}", mode if mode is not None else float(modes[0]),
                    f"{txt} occur{'s' if len(modes) == 1 else ''} most often ({_f(top)} times)." +
                    ("" if len(modes) == 1 else f" The data are {'bimodal' if len(modes) == 2 else 'multimodal'}.")))
    if (ux > 0).all():
        slog = float((uf * np.log10(ux)).sum())
        gm = float(10 ** (slog / n))
        S.append(_S("Geometric mean", G, r"G=\text{antilog}\left(\frac{\sum f\log x}{\sum f}\right)",
                    rf"G=\text{{antilog}}\left(\frac{{{_f(slog)}}}{{{_f(n)}}}\right)=\text{{antilog}}({_f(slog / n)})", gm,
                    "Used for rates and ratios (growth, percentages). G ≤ x̄ always."))
        srec = float((uf / ux).sum())
        hm = n / srec
        S.append(_S("Harmonic mean", G, r"H=\frac{\sum f}{\sum \frac{f}{x}}", rf"H=\frac{{{_f(n)}}}{{{_f(srec)}}}", hm,
                    "Used for averaging speeds and rates per unit. H ≤ G ≤ x̄."))
    S.append(_S("Mid-range", G, r"\text{Mid-range}=\frac{x_{min}+x_{max}}{2}", rf"=\frac{{{_f(ux[0])}+{_f(ux[-1])}}}{{2}}",
                (ux[0] + ux[-1]) / 2, "The point half-way between the smallest and largest values."))
    # ---- position
    G = "Quartiles, deciles, percentiles"
    q = {}
    for k, sym in ((1, "Q_1"), (2, "Q_2"), (3, "Q_3")):
        q[k], w = locate(k, 4, f"Q{k}", sym)
        S.append(_S(f"Quartile Q{k}", G, rf"{sym}=\text{{value of the }}\left(\frac{{{k}(n+1)}}{{4}}\right)^{{th}}\text{{ item}}", w, q[k],
                    f"{25 * k}% of the values are at or below {_f(q[k])}."))
    dec = {k: locate(k, 10, f"D{k}", f"D_{{{k}}}") for k in range(1, 10)}
    pct = {k: locate(k, 100, f"P{k}", f"P_{{{k}}}") for k in (10, 25, 50, 75, 90)}
    for k in (1, 5, 9):
        S.append(_S(f"Decile D{k}", G, rf"D_{{{k}}}=\text{{value of the }}\left(\frac{{{k}(n+1)}}{{10}}\right)^{{th}}\text{{ item}}",
                    dec[k][1], dec[k][0], f"{10 * k}% of the values are at or below {_f(dec[k][0])}."))
    for k in (10, 90):
        S.append(_S(f"Percentile P{k}", G, rf"P_{{{k}}}=\text{{value of the }}\left(\frac{{{k}(n+1)}}{{100}}\right)^{{th}}\text{{ item}}",
                    pct[k][1], pct[k][0], f"{k}% of the values are at or below {_f(pct[k][0])}."))
    extra_ctx = {"sfx": sfx, "n": n, "data_kind": "raw" if raw else "freq", "loc_vars": loc_vars}
    if (ux > 0).all():
        extra_ctx.update({"slog": slog, "gm": gm, "srec": srec, "hm": hm})
    return _dispersion_shape(S, "ungrouped", n, mean, med, mode, q, pct[10][0], pct[90][0], ux, uf, tab, extra_ctx=extra_ctx,
                             xmin=float(ux[0]), xmax=float(ux[-1]), locate=lambda k, m: locate(k, m, "", f"P_{{{k}}}"),
                             raw=raw, xs=xs)


def _dispersion_shape(S, kind, n, mean, med, mode, q, p10, p90, mid, ff, tab, xmin, xmax, locate, raw=False, xs=None, h=None,
                      extra_ctx=None):
    """Dispersion + shape measures shared by ungrouped (mid = values) and grouped (mid = class mid-points) data."""
    G = "Dispersion (spread)"
    rng = xmax - xmin
    S.append(_S("Range", G, r"R=x_{max}-x_{min}" if kind == "ungrouped" else r"R=\text{upper boundary of last class}-\text{lower boundary of first class}",
                rf"R={_f(xmax)}-{_f(xmin)}", rng, "The total spread from the smallest to the largest value."))
    if xmax + xmin:
        S.append(_S("Coefficient of range", G, r"\frac{x_{max}-x_{min}}{x_{max}+x_{min}}",
                    rf"=\frac{{{_f(xmax)}-{_f(xmin)}}}{{{_f(xmax)}+{_f(xmin)}}}", rng / (xmax + xmin),
                    "Range without units, used to compare the spread of two data sets."))
    iqr = q[3] - q[1]
    S.append(_S("Interquartile range", G, r"IQR=Q_3-Q_1", rf"IQR={_f(q[3])}-{_f(q[1])}", iqr,
                "The middle 50% of the data lies in a band this wide. Outliers do not affect it."))
    qd = iqr / 2
    S.append(_S("Quartile deviation", G, r"Q.D.=\frac{Q_3-Q_1}{2}", rf"Q.D.=\frac{{{_f(q[3])}-{_f(q[1])}}}{{2}}", qd,
                "Half of the IQR (also called the semi-interquartile range)."))
    if q[3] + q[1]:
        S.append(_S("Coefficient of Q.D.", G, r"\frac{Q_3-Q_1}{Q_3+Q_1}", rf"=\frac{{{_f(q[3])}-{_f(q[1])}}}{{{_f(q[3])}+{_f(q[1])}}}",
                    (q[3] - q[1]) / (q[3] + q[1]), "Unit-free version of the quartile deviation."))
    smd = float((ff * np.abs(mid - mean)).sum())
    md = smd / n
    S.append(_S("Mean deviation about the mean", G, r"M.D.(\bar{x})=\frac{\sum f\,|x-\bar{x}|}{\sum f}",
                rf"M.D.=\frac{{{_f(smd)}}}{{{_f(n)}}}", md, f"On average, a value is {_f(md)} away from the mean."))
    smd2 = float((ff * np.abs(mid - med)).sum())
    S.append(_S("Mean deviation about the median", G, r"M.D.(\tilde{x})=\frac{\sum f\,|x-\tilde{x}|}{\sum f}",
                rf"M.D.=\frac{{{_f(smd2)}}}{{{_f(n)}}}", smd2 / n, "Average distance from the median (it is the smallest possible M.D.)."))
    if mean:
        S.append(_S("Coefficient of M.D.", G, r"\frac{M.D.(\bar{x})}{\bar{x}}", rf"=\frac{{{_f(md)}}}{{{_f(mean)}}}", md / mean,
                    "Mean deviation compared with the mean (no units)."))
    sfx2 = float((ff * mid ** 2).sum())
    sfx = float((ff * mid).sum())
    var_p = sfx2 / n - (sfx / n) ** 2
    ss = float((ff * (mid - mean) ** 2).sum())
    S.append(_S("Variance (population)", G, r"\sigma^2=\frac{\sum f x^2}{\sum f}-\left(\frac{\sum f x}{\sum f}\right)^2",
                rf"\sigma^2=\frac{{{_f(sfx2)}}}{{{_f(n)}}}-\left(\frac{{{_f(sfx)}}}{{{_f(n)}}}\right)^2", var_p,
                "Average squared distance from the mean (use when the data are the whole population)."))
    sd_p = np.sqrt(max(var_p, 0))
    S.append(_S("Standard deviation (population)", G, r"\sigma=\sqrt{\sigma^2}", rf"\sigma=\sqrt{{{_f(var_p)}}}", sd_p,
                f"A typical value is about {_f(sd_p)} away from the mean."))
    if n > 1:
        var_s = ss / (n - 1)
        S.append(_S("Variance (sample)", G, r"s^2=\frac{\sum f(x-\bar{x})^2}{n-1}", rf"s^2=\frac{{{_f(ss)}}}{{{_f(n)}-1}}", var_s,
                    "Use this when the data are a sample from a bigger population (divide by n − 1)."))
        sd_s = np.sqrt(var_s)
        S.append(_S("Standard deviation (sample)", G, r"s=\sqrt{s^2}", rf"s=\sqrt{{{_f(var_s)}}}", sd_s,
                    "The sample standard deviation (what calculators show as s or σₙ₋₁)."))
        S.append(_S("Standard error of the mean", G, r"SE=\frac{s}{\sqrt{n}}", rf"SE=\frac{{{_f(sd_s)}}}{{\sqrt{{{_f(n)}}}}}",
                    sd_s / np.sqrt(n), "How much the sample mean would vary from sample to sample."))
    else:
        sd_s = sd_p
    if mean:
        cv = sd_p / mean * 100
        S.append(_S("Coefficient of variation", G, r"C.V.=\frac{\sigma}{\bar{x}}\times 100\%",
                    rf"C.V.=\frac{{{_f(sd_p)}}}{{{_f(mean)}}}\times 100", cv,
                    f"The spread is {_f(cv, 2)}% of the mean. Smaller C.V. = more consistent data.", extra="%"))
    # ---- shape
    G = "Shape: skewness and kurtosis"
    m2 = ss / n
    m3 = float((ff * (mid - mean) ** 3).sum()) / n
    m4 = float((ff * (mid - mean) ** 4).sum()) / n
    S.append(_S("Central moments m₂, m₃, m₄", G, r"m_r=\frac{\sum f(x-\bar{x})^r}{\sum f}",
                rf"m_2={_f(m2)},\quad m_3={_f(m3)},\quad m_4={_f(m4)}", m2,
                "Moments describe the shape: m₂ is the variance, m₃ measures lop-sidedness, m₄ peakedness.", extra="moments"))
    if mode is not None and sd_p:
        sk1 = (mean - mode) / sd_p
        S.append(_S("Pearson's 1st coefficient of skewness", G, r"Sk_1=\frac{\bar{x}-\text{Mode}}{\sigma}",
                    rf"Sk_1=\frac{{{_f(mean)}-{_f(mode)}}}{{{_f(sd_p)}}}", sk1, f"Sk₁ = {_f(sk1, 3)}: {_skew_words(sk1)}."))
    if sd_p:
        sk2 = 3 * (mean - med) / sd_p
        S.append(_S("Pearson's 2nd coefficient of skewness", G, r"Sk_2=\frac{3(\bar{x}-\tilde{x})}{\sigma}",
                    rf"Sk_2=\frac{{3({_f(mean)}-{_f(med)})}}{{{_f(sd_p)}}}", sk2, f"Sk₂ = {_f(sk2, 3)}: {_skew_words(sk2)}."))
    if iqr:
        skb = (q[3] + q[1] - 2 * q[2]) / iqr
        S.append(_S("Bowley's (quartile) coefficient of skewness", G, r"Sk_B=\frac{Q_3+Q_1-2Q_2}{Q_3-Q_1}",
                    rf"Sk_B=\frac{{{_f(q[3])}+{_f(q[1])}-2({_f(q[2])})}}{{{_f(q[3])}-{_f(q[1])}}}", skb,
                    f"Sk_B = {_f(skb, 3)} (between −1 and 1): {_skew_words(skb)}."))
    if m2 > 0:
        b1 = m3 ** 2 / m2 ** 3
        g1 = m3 / m2 ** 1.5
        S.append(_S("Moment coefficient of skewness", G, r"\beta_1=\frac{m_3^2}{m_2^3},\qquad \gamma_1=\frac{m_3}{m_2^{3/2}}",
                    rf"\beta_1=\frac{{({_f(m3)})^2}}{{({_f(m2)})^3}}={_f(b1)},\qquad \gamma_1=\frac{{{_f(m3)}}}{{({_f(m2)})^{{3/2}}}}", g1,
                    f"γ₁ = {_f(g1, 3)}: {_skew_words(g1)}."))
        b2 = m4 / m2 ** 2
        S.append(_S("Moment coefficient of kurtosis", G, r"\beta_2=\frac{m_4}{m_2^2},\qquad \gamma_2=\beta_2-3",
                    rf"\beta_2=\frac{{{_f(m4)}}}{{({_f(m2)})^2}}", b2,
                    f"β₂ = {_f(b2, 3)} (normal curve = 3): {_kurt_words(b2)}. Excess kurtosis γ₂ = {_f(b2 - 3, 3)}."))
    if p90 != p10:
        kp = qd / (p90 - p10)
        S.append(_S("Percentile coefficient of kurtosis", G, r"K=\frac{Q.D.}{P_{90}-P_{10}}",
                    rf"K=\frac{{{_f(qd)}}}{{{_f(p90)}-{_f(p10)}}}", kp,
                    f"K = {_f(kp, 3)} (normal curve ≈ 0.263): " + ("more peaked than normal." if kp > 0.263 else "flatter than normal.")))
    # ---- outliers & five-number summary
    lo_f, hi_f = q[1] - 1.5 * iqr, q[3] + 1.5 * iqr
    G = "Five-number summary and outliers"
    if kind == "ungrouped":
        outl = [v for v in np.unique(xs) if v < lo_f or v > hi_f]
        S.append(_S("Outlier fences (1.5 × IQR rule)", G, r"Q_1-1.5\,IQR\ \text{ and }\ Q_3+1.5\,IQR",
                    rf"{_f(q[1])}-1.5({_f(iqr)})={_f(lo_f)},\quad {_f(q[3])}+1.5({_f(iqr)})={_f(hi_f)}", len(outl),
                    ("Outliers: " + ", ".join(_f(v) for v in outl)) if outl else "No outliers: every value is inside the fences.",
                    extra="count"))
    five = {"Minimum": xmin, "Q1": q[1], "Median": q[2], "Q3": q[3], "Maximum": xmax}
    S.append(_S("Five-number summary", G, r"\{x_{min},\ Q_1,\ \tilde{x},\ Q_3,\ x_{max}\}",
                r"\{" + r",\ ".join(_f(v) for v in five.values()) + r"\}", None, "These five numbers draw the box plot.", extra="five"))
    ec = extra_ctx or {}
    ctx = {"n": n, "mean": mean, "median": med, "mode": mode, "min": xmin, "max": xmax, "range": rng, "iqr": iqr, "qd": qd,
           "q1": q[1], "q2": q[2], "q3": q[3], "md": md, "smd": smd, "smd2": smd2, "sfx2": sfx2, "sfx": sfx, "var": var_p,
           "sd": sd_p, "ss": ss, "n1": n - 1, "m2": m2, "m3": m3, "m4": m4, "p10": p10, "p90": p90, **ec}
    if n > 1:
        ctx.update({"var_s": ss / (n - 1), "s": sd_s, "se": sd_s / np.sqrt(n)})
    if mean:
        ctx["cv"] = sd_p / mean * 100
    for k_, v_ in (("sk1", "sk1"), ("sk2", "sk2"), ("skb", "skb"), ("b1", "b1"), ("g1", "g1"), ("b2", "b2"), ("kp", "kp")):
        if v_ in locals():
            ctx[k_] = locals()[v_]
    if "b2" in ctx:
        ctx["g2"] = ctx["b2"] - 3
    lv = ec.get("loc_vars", {})
    for s_ in S:
        mt = re.match(r"(Median|Quartile Q|Decile D|Percentile P)(\d*)$", s_["name"])
        if mt and not s_["vars"]:
            kk_ = int(mt.group(2) or 1)
            m_ = {"Median": 2, "Quartile Q": 4, "Decile D": 10, "Percentile P": 100}[mt.group(1)]
            s_["vars"] = lv.get((kk_, m_), [])
    attach_vars(S, ctx, ec.get("data_kind", "grouped" if kind == "grouped" else "raw"))
    key = {"n": n, "mean": mean, "median": med, "mode": mode, "sd": sd_p, "s": sd_s, "var": var_p, "q": q, "iqr": iqr,
           "min": xmin, "max": xmax, "fences": (lo_f, hi_f), "p10": p10, "p90": p90}
    return {"kind": kind, "raw": raw, "table": tab, "steps": S, "key": key, "locate": locate, "xs": xs, "h": h, "loc_vars": lv}


def grouped_stats(classes: list) -> dict:
    cl = np.asarray(classes, float)
    lo, up, f = cl[:, 0], cl[:, 1], cl[:, 2]
    k = len(cl)
    # class boundaries (works for 10-19, 20-29 style): half the gap between classes
    gaps = [lo[i + 1] - up[i] for i in range(k - 1)]
    g = max(gaps) if gaps and max(gaps) > 0 else 0.0
    lb, ub = lo - g / 2, up + g / 2
    h = ub - lb
    x = (lo + up) / 2
    n = float(f.sum())
    cf = np.cumsum(f)
    mean = float((f * x).sum() / n)
    S = []
    labels = [f"{_f(a)} – {_f(b)}" for a, b in zip(lo, up)]
    tab = pd.DataFrame({"Class": labels, "Boundaries": [f"{_f(a)} – {_f(b)}" for a, b in zip(lb, ub)], "f": f,
                        "Mid-point x": x, "fx": f * x, "fx²": f * x ** 2, "cf": cf, "|x − x̄|": np.abs(x - mean),
                        "f|x − x̄|": f * np.abs(x - mean), "f(x − x̄)²": f * (x - mean) ** 2,
                        "f(x − x̄)³": f * (x - mean) ** 3, "f(x − x̄)⁴": f * (x - mean) ** 4})
    G = "Central tendency"
    sfx = float((f * x).sum())
    S.append(_S("Arithmetic mean", G, r"\bar{x}=\frac{\sum fx}{\sum f}\quad(x=\text{class midpoint})",
                rf"\bar{{x}}=\frac{{{_f(sfx)}}}{{{_f(n)}}}", mean, f"On average, a value is about {_f(mean)}."))

    loc_vars = {}

    def locate(kk, m, name="", sym=None):
        target = kk * n / m
        i = int(np.searchsorted(cf, target - 1e-12))
        i = min(i, k - 1)
        C = cf[i - 1] if i > 0 else 0.0
        L, fi, hi = lb[i], f[i], h[i]
        v = L + (target - C) / fi * hi if fi else L
        sym = sym or name
        what = "median" if m == 2 else {4: "quartile", 10: "decile", 100: "percentile"}[m]
        loc_vars[(kk, m)] = [(sym, f"the required {what}", v),
                             ("L", f"the lower class boundary of the {what} class ({_f(lb[i])} to {_f(ub[i])})", L),
                             ("n", "the total frequency Σf", n),
                             (rf"\frac{{{'' if kk == 1 else kk}n}}{{{m}}}", f"the position of the {what} (tells us which class it is in)", target),
                             ("C", f"the cumulative frequency of the class before the {what} class", C),
                             ("f", f"the frequency of the {what} class", fi), ("h", f"the width of the {what} class", hi)]
        lead = rf"\frac{{{'' if kk == 1 else kk}n}}{{{m}}}"
        work = (rf"{lead}=\frac{{{_f(kk * n)}}}{{{m}}}={_f(target)}\ \Rightarrow\ \text{{class }}{_f(lb[i])}\text{{ to }}{_f(ub[i])};\quad "
                rf"{sym}={_f(L)}+\frac{{{_f(target)}-{_f(C)}}}{{{_f(fi)}}}\times {_f(hi)}")
        return v, work

    med, w = locate(1, 2, sym=r"\tilde{x}")
    S.append(_S("Median", G, r"\tilde{x}=L+\frac{\frac{n}{2}-C}{f}\times h", w, med,
                f"Half of the values are below about {_f(med)}."))
    m_i = int(np.argmax(f))
    f0, f1, f2 = f[m_i], (f[m_i - 1] if m_i > 0 else 0.0), (f[m_i + 1] if m_i < k - 1 else 0.0)
    den = (f0 - f1) + (f0 - f2)
    mode = lb[m_i] + (f0 - f1) / den * h[m_i] if den else x[m_i]
    S.append(_S("Mode", G, r"\text{Mode}=L+\frac{f_m-f_1}{(f_m-f_1)+(f_m-f_2)}\times h",
                rf"\text{{modal class }}{_f(lb[m_i])}\text{{ to }}{_f(ub[m_i])};\quad \text{{Mode}}={_f(lb[m_i])}+\frac{{{_f(f0)}-{_f(f1)}}}{{({_f(f0)}-{_f(f1)})+({_f(f0)}-{_f(f2)})}}\times {_f(h[m_i])}",
                mode, f"The most common values are around {_f(mode)}.",
                vars=[(r"\text{Mode}", "the mode", mode),
                      ("L", f"the lower class boundary of the modal class ({_f(lb[m_i])} to {_f(ub[m_i])}), the class with the highest frequency", lb[m_i]),
                      ("f_m", "the frequency of the modal class", f0), ("f_1", "the frequency of the class before the modal class", f1),
                      ("f_2", "the frequency of the class after the modal class", f2), ("h", "the width of the modal class", h[m_i])]))
    if (x > 0).all():
        slog = float((f * np.log10(x)).sum())
        S.append(_S("Geometric mean", G, r"G=\text{antilog}\left(\frac{\sum f\log x}{\sum f}\right)",
                    rf"G=\text{{antilog}}\left(\frac{{{_f(slog)}}}{{{_f(n)}}}\right)", 10 ** (slog / n),
                    "Used for rates and ratios. G ≤ x̄."))
        srec = float((f / x).sum())
        S.append(_S("Harmonic mean", G, r"H=\frac{\sum f}{\sum \frac{f}{x}}", rf"H=\frac{{{_f(n)}}}{{{_f(srec)}}}", n / srec,
                    "Used for speeds and rates. H ≤ G ≤ x̄."))
    S.append(_S("Empirical relation (check)", G, r"\text{Mode}\approx 3\tilde{x}-2\bar{x}",
                rf"3({_f(med)})-2({_f(mean)})", 3 * med - 2 * mean,
                f"For moderately skewed data this should be close to the mode found above ({_f(mode)})."))
    G = "Quartiles, deciles, percentiles"
    q = {}
    for kk, sym in ((1, "Q_1"), (2, "Q_2"), (3, "Q_3")):
        q[kk], w = locate(kk, 4, sym=sym)
        S.append(_S(f"Quartile Q{kk}", G, rf"{sym}=L+\frac{{\frac{{{kk}n}}{{4}}-C}}{{f}}\times h", w, q[kk],
                    f"{25 * kk}% of the values are below about {_f(q[kk])}."))
    for kk in (1, 5, 9):
        v, w = locate(kk, 10, sym=f"D_{{{kk}}}")
        S.append(_S(f"Decile D{kk}", G, rf"D_{{{kk}}}=L+\frac{{\frac{{{kk}n}}{{10}}-C}}{{f}}\times h", w, v,
                    f"{10 * kk}% of the values are below about {_f(v)}."))
    p = {}
    for kk in (10, 90):
        p[kk], w = locate(kk, 100, sym=f"P_{{{kk}}}")
        S.append(_S(f"Percentile P{kk}", G, rf"P_{{{kk}}}=L+\frac{{\frac{{{kk}n}}{{100}}-C}}{{f}}\times h", w, p[kk],
                    f"{kk}% of the values are below about {_f(p[kk])}."))
    extra_ctx = {"sfx": sfx, "n": n, "data_kind": "grouped", "loc_vars": loc_vars}
    if (x > 0).all():
        extra_ctx.update({"slog": slog, "gm": 10 ** (slog / n), "srec": srec, "hm": n / srec})
    out = _dispersion_shape(S, "grouped", n, mean, med, mode, q, p[10], p[90], x, f, tab, float(lb[0]), float(ub[-1]), extra_ctx=extra_ctx,
                            locate=lambda kk, m: locate(kk, m, sym=f"P_{{{kk}}}"), h=h)
    out.update({"lb": lb, "ub": ub, "mid": x, "f": f, "cf": cf, "labels": labels})
    return out


# ---------- showing the results ---------------------------------------------------------------------------------------
STAT_GROUPS = ["Central tendency", "Quartiles, deciles, percentiles", "Dispersion (spread)", "Shape: skewness and kurtosis",
               "Five-number summary and outliers"]
GROUP_ICONS = {"Central tendency": "🎯", "Quartiles, deciles, percentiles": "📍", "Dispersion (spread)": "📏",
               "Shape: skewness and kurtosis": "🔀", "Five-number summary and outliers": "📦"}


def _show_step(s: dict, colour: str) -> None:
    with st.container(border=True):
        val = "" if s["value"] is None or s["extra"] in ("moments", "five") else (
            f"{_f(s['value'])}" + ("%" if s["extra"] == "%" else ""))
        st.markdown(f"<div style='font-weight:800;color:{colour};font-size:1.02rem;'>{html.escape(s['name'])}"
                    + (f" <span style='float:right;background:{colour}18;border-radius:8px;padding:1px 10px;'>= {html.escape(val)}</span>"
                       if val else "") + "</div>", unsafe_allow_html=True)
        st.latex(s["formula"])
        st.latex(s["work"] + (rf"={_f(s['value'])}" if val and s["extra"] not in ("count",) and not s["work"].rstrip().endswith(_f(s["value"])) else ""))
        if s["extra"] and s["extra"] not in ("%", "moments", "five", "count"):
            st.caption(s["extra"])
        if s.get("vars"):
            st.markdown("**Where:**\n" + vars_markdown(s["vars"]))
        st.markdown(f"💬 {s['meaning']}")


def _results_table(res: dict) -> pd.DataFrame:
    rows = []
    for s in res["steps"]:
        if s["extra"] == "five":
            continue
        v = s["value"]
        rows.append({"Group": s["group"], "Measure": s["name"],
                     "Value": "—" if v is None else (_f(v) + ("%" if s["extra"] == "%" else ""))})
    return pd.DataFrame(rows)


GROUP_COLOURS = {"Central tendency": "#4F46E5", "Quartiles, deciles, percentiles": "#0891B2", "Dispersion (spread)": "#059669",
                 "Shape: skewness and kurtosis": "#D97706", "Five-number summary and outliers": "#DB2777"}


def descriptive_graphs(res: dict, title: str) -> list:
    """Plotly figures with a short 'how to read it' note each."""
    k = res["key"]
    figs = []
    lines = [("Mean", k["mean"], "#DC2626"), ("Median", k["median"], "#2563EB")] + (
        [("Mode", k["mode"], "#059669")] if k["mode"] is not None else [])

    def add_lines(fig, ymax):
        for nm, v, c in lines:  # dashed lines, named in the legend (labels on the chart would overlap)
            fig.add_trace(go.Scatter(x=[v, v], y=[0, ymax * 1.08], mode="lines", line=dict(color=c, dash="dash", width=2),
                                     name=f"{nm} = {_f(v, 2)}"))

    def lay(fig, t, xt, yt):
        fig.update_layout(title=t, xaxis_title=xt, yaxis_title=yt, template="plotly_white", height=400,
                          margin=dict(l=40, r=20, t=60, b=40), bargap=0)
        return fig

    if res["kind"] == "grouped":
        lb, ub, f, mid, cf = res["lb"], res["ub"], res["f"], res["mid"], res["cf"]
        h = ub - lb
        equal = np.allclose(h, h[0])
        y = f if equal else f / h
        fig = go.Figure(go.Bar(x=mid, y=y, width=h, marker=dict(color="#818CF8", line=dict(color="#312E81", width=1.2)),
                               text=[_f(v) for v in f], textposition="outside", name="frequency"))
        add_lines(fig, y.max())
        figs.append((lay(fig, f"Histogram of {title}", "Class boundaries", "Frequency" if equal else "Frequency density (f ÷ h)"),
                     "Bars stand on the class boundaries with no gaps. " + ("" if equal else "The classes have different widths, so the height is frequency density (f ÷ width). ") +
                     "The dashed lines show the mean, median and mode: if mean > median > mode the data are skewed to the right."))
        px_ = np.concatenate([[lb[0] - h[0] / 2], mid, [ub[-1] + h[-1] / 2]])
        py_ = np.concatenate([[0], f, [0]])
        fig = go.Figure(go.Bar(x=mid, y=f, width=h, marker=dict(color="rgba(129,140,248,.25)", line=dict(color="#A5B4FC", width=1)), name="histogram"))
        fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines+markers", line=dict(color="#DC2626", width=3), name="frequency polygon"))
        figs.append((lay(fig, "Frequency polygon", "Class mid-points", "Frequency"),
                     "Join the tops of the bars at the mid-points, and close the shape on the axis half a class before and after."))
        more = n_ = k["n"]
        less_x = np.concatenate([[lb[0]], ub])
        less_y = np.concatenate([[0], cf])
        more_y = np.concatenate([[more], more - cf])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=less_x, y=less_y, mode="lines+markers", name="'Less than' ogive", line=dict(color="#2563EB", width=3)))
        fig.add_trace(go.Scatter(x=less_x, y=more_y, mode="lines+markers", name="'More than' ogive", line=dict(color="#D97706", width=3)))
        fig.add_trace(go.Scatter(x=[k["median"]], y=[n_ / 2], mode="markers+text", text=[f"Median ≈ {_f(k['median'], 2)}"],
                                 textposition="top right", marker=dict(size=12, color="#DC2626"), name="median"))
        for nm, v in (("Q1", k["q"][1]), ("Q3", k["q"][3])):
            fig.add_vline(x=v, line_dash="dot", line_color="#64748B", annotation_text=nm)
        figs.append((lay(fig, "Ogives (cumulative frequency curves)", "Upper / lower class boundaries", "Cumulative frequency"),
                     "The 'less than' ogive plots cumulative frequency at each upper boundary. The two ogives cross at the median. "
                     "Read Q1 and Q3 at n/4 and 3n/4 on the y-axis."))
        pie_labels, pie_vals = res["labels"], f
    else:
        ux, uf = res["table"]["x"].to_numpy(), res["table"]["f"].to_numpy()
        if len(ux) <= (10 if res["raw"] else 25):
            fig = go.Figure(go.Bar(x=ux, y=uf, marker=dict(color="#818CF8", line=dict(color="#312E81", width=1)),
                                   text=[_f(v) for v in uf], textposition="outside", width=0.6 * (np.min(np.diff(ux)) if len(ux) > 1 else 1)))
            add_lines(fig, uf.max())
            figs.append((lay(fig, f"Frequency bar chart of {title}", "Value x", "Frequency f"),
                         "Each bar shows how often a value occurs. The tallest bar is the mode."))
            fig = go.Figure(go.Scatter(x=ux, y=uf, mode="lines+markers", line=dict(color="#DC2626", width=3)))
            figs.append((lay(fig, "Frequency polygon", "Value x", "Frequency f"), "Join the frequencies of the values with straight lines."))
        fig = go.Figure(go.Histogram(x=res["xs"], marker=dict(color="#A78BFA", line=dict(color="#4C1D95", width=1)), name="frequency"))
        add_lines(fig, max(np.histogram(res["xs"], bins="auto")[0].max(), 1))
        figs.append((lay(fig, f"Histogram of {title}", "Value", "Frequency"),
                     "The values are put into equal classes automatically. Look at the shape: a long right tail means positive skew."))
        cfx = np.cumsum(uf)
        fig = go.Figure(go.Scatter(x=ux, y=cfx, mode="lines+markers", line=dict(color="#2563EB", width=3, shape="hv")))
        figs.append((lay(fig, "Cumulative frequency (ogive)", "Value x", "Cumulative frequency"),
                     "Each step shows how many values are at or below x. Read the median at n/2."))
        pie_labels, pie_vals = [_f(v) for v in ux], uf
    q = k["q"]
    fig = go.Figure(go.Box(q1=[q[1]], median=[q[2]], q3=[q[3]], lowerfence=[max(k["min"], k["fences"][0])],
                           upperfence=[min(k["max"], k["fences"][1])], mean=[k["mean"]], name=title, orientation="h",
                           marker_color="#DB2777", boxmean=True))
    if res["kind"] != "grouped":
        out = [v for v in np.unique(res["xs"]) if v < k["fences"][0] or v > k["fences"][1]]
        if out:
            fig.add_trace(go.Scatter(x=out, y=[title] * len(out), mode="markers", marker=dict(color="#DC2626", size=10, symbol="x"), name="outliers"))
    fig.update_layout(title="Box plot (five-number summary)", template="plotly_white", height=300, showlegend=False,
                      margin=dict(l=40, r=20, t=60, b=40))
    figs.append((fig, f"Box from Q1 = {_f(q[1], 2)} to Q3 = {_f(q[3], 2)}, line at the median {_f(q[2], 2)}, dashed line at the mean. "
                      "Whiskers reach the smallest and largest values inside the 1.5 × IQR fences" +
                      (" (estimated from the classes)." if res["kind"] == "grouped" else "; red crosses are outliers.")))
    if len(pie_vals) <= 12:
        fig = go.Figure(go.Pie(labels=pie_labels, values=pie_vals, hole=0.35, sort=False))
        fig.update_layout(title="Share of each class / value (pie chart)", height=380, margin=dict(l=20, r=20, t=60, b=20))
        figs.append((fig, "Each slice is the frequency as a share of the total: angle = f ÷ n × 360°."))
    return figs


def stem_and_leaf(xs) -> str:
    xs = np.asarray(xs, float)
    if not np.allclose(xs, np.round(xs)) or xs.min() < 0 or xs.max() >= 1000:
        return ""
    xs = xs.astype(int)
    stems = {}
    for v in sorted(xs):
        stems.setdefault(v // 10, []).append(v % 10)
    return "\n".join(f"{s:>3} | {' '.join(str(l) for l in stems.get(s, []))}" for s in range(min(stems), max(stems) + 1)) + \
        "\n\nKey: 5 | 2 means 52"


def closing_credit():
    """A centred credit box for the last page of every PDF."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, KeepTogether
    REG, BOLD, _ = _pdf_fonts()
    t = Table([[Paragraph(f"<font name='{BOLD}'>{BRAND_CLOSING}</font>",
                          ParagraphStyle("cc", fontName=REG, fontSize=10, leading=14, alignment=TA_CENTER,
                                         textColor=colors.HexColor("#3730A3")))]])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#A5B4FC")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF2FF")),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return [Spacer(1, 14), KeepTogether([t])]


def desc_graph_pngs(res: dict, title: str) -> list:
    """Two print-quality charts for the PDF (matplotlib): histogram/bar chart with mean-median-mode, and ogive + box plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = res["key"]
    out = []

    def done(fig):
        b = io.BytesIO()
        fig.tight_layout()
        fig.savefig(b, format="png", dpi=170)
        plt.close(fig)
        out.append(b.getvalue())

    fig, ax = plt.subplots(figsize=(9, 3.8))
    if res["kind"] == "grouped":
        lb, ub, f = res["lb"], res["ub"], res["f"]
        h = ub - lb
        y = f if np.allclose(h, h[0]) else f / h
        ax.bar(lb, y, width=h, align="edge", color="#A5B4FC", edgecolor="#312E81")
        mid = (lb + ub) / 2
        ax.plot(np.r_[lb[0] - h[0] / 2, mid, ub[-1] + h[-1] / 2], np.r_[0, y, 0], "o-", color="#DC2626", lw=2, label="frequency polygon")
        ax.set_xlabel("Class boundaries")
    else:
        ux, uf = res["table"]["x"].to_numpy(), res["table"]["f"].to_numpy()
        if len(ux) <= (10 if res["raw"] else 25):
            ax.bar(ux, uf, width=0.6 * (np.min(np.diff(ux)) if len(ux) > 1 else 1), color="#A5B4FC", edgecolor="#312E81")
        else:
            ax.hist(res["xs"], bins="sturges", color="#A5B4FC", edgecolor="#312E81")
        ax.set_xlabel("Value")
    for nm, v, c in (("Mean", k["mean"], "#DC2626"), ("Median", k["median"], "#2563EB"), ("Mode", k["mode"], "#059669")):
        if v is not None:
            ax.axvline(v, ls="--", color=c, lw=1.6, label=f"{nm} = {_f(v, 2)}")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Frequency chart of {title}" if res["kind"] != "grouped" and len(res["table"]) <= (10 if res["raw"] else 25)
                 else f"Histogram of {title}")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    done(fig)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    if res["kind"] == "grouped":
        xs_ = np.r_[res["lb"][0], res["ub"]]
        a1.plot(xs_, np.r_[0, res["cf"]], "o-", color="#2563EB", lw=2, label="less than")
        a1.plot(xs_, np.r_[k["n"], k["n"] - res["cf"]], "o-", color="#D97706", lw=2, label="more than")
        a1.plot([k["median"]], [k["n"] / 2], "o", color="#DC2626", ms=8, label=f"median ≈ {_f(k['median'], 2)}")
        a1.legend(fontsize=8)
    else:
        ux, uf = res["table"]["x"].to_numpy(), res["table"]["f"].to_numpy()
        a1.step(ux, np.cumsum(uf), where="post", color="#2563EB", lw=2)
    a1.set_title("Ogive (cumulative frequency)")
    a1.set_ylabel("Cumulative frequency")
    a1.spines[["top", "right"]].set_visible(False)
    q = k["q"]
    lo_w, hi_w = max(k["min"], k["fences"][0]), min(k["max"], k["fences"][1])
    box_ = [{"med": q[2], "q1": q[1], "q3": q[3], "whislo": lo_w, "whishi": hi_w, "mean": k["mean"], "fliers": []}]
    kw_ = dict(showmeans=True, widths=0.5, patch_artist=True, boxprops=dict(facecolor="#FBCFE8"))
    try:
        a2.bxp(box_, orientation="horizontal", **kw_)
    except TypeError:  # matplotlib older than 3.10
        a2.bxp(box_, vert=False, **kw_)
    a2.set_yticks([])
    a2.set_title("Box plot")
    a2.spines[["top", "right", "left"]].set_visible(False)
    done(fig)
    return out


def build_desc_pdf(res: dict, title: str) -> bytes:
    """All the worked steps as a PDF (maths typeset), with the MathMate footer on every page."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
    from html import escape as _esc
    import tempfile, shutil
    REG, BOLD, ITAL = _pdf_fonts()
    esc = lambda t: _esc(font_safe(t, REG))
    tmp = tempfile.mkdtemp(prefix="mm_desc_")
    cnt = [0]

    def sym_tag(tex, size=10):
        """A symbol drawn as typeset maths, inline in a sentence."""
        tex = tex.replace(r"\sum", r"\Sigma ")
        r = math_image(tex, size)
        if not r:
            return f"<font name='{BOLD}'>{esc(latex_to_text(tex))}</font>"
        png, w, h, d = r
        cnt[0] += 1
        path = os.path.join(tmp, f"s{cnt[0]}.png")
        with open(path, "wb") as fh:
            fh.write(png)
        return f'<img src="{path}" width="{w:.2f}" height="{h:.2f}" valign="{-d:.2f}"/>'
    W = A4[0] - 3.4 * cm
    S_ = lambda nm, size=10, font=None, **kw: ParagraphStyle(nm, fontName=font or REG, fontSize=size, leading=size * 1.4, **kw)

    def img(tex, size=12):
        r = math_image(tex, size, display=True)
        if not r:
            return Paragraph(esc(latex_to_text(tex)), S_("fx", 10))
        png, w, h, _ = r
        if w > W - 12:
            h, w = h * (W - 12) / w, W - 12
        return RLImage(io.BytesIO(png), width=w, height=h, hAlign="LEFT")

    def footer(c, d):
        c.saveState()
        c.setFont(REG, 8)
        c.setFillColor(colors.HexColor("#555555"))
        c.drawString(1.7 * cm, 1.0 * cm, BRAND_FOOTER)
        c.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"Page {d.page}")
        c.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm, bottomMargin=1.7 * cm,
                            title=f"Descriptive statistics: {title}", author="MathMate AI (Dr Assad Rehman)")
    kind = "Grouped data" if res["kind"] == "grouped" else ("Raw (ungrouped) data" if res["raw"] else "Ungrouped frequency table")
    story = [Paragraph(esc(f"Descriptive statistics: {title}"), S_("t", 17, BOLD, textColor=colors.HexColor("#4338CA"))),
             Paragraph(esc(f"{kind} · n = {_f(res['key']['n'])} · made {dt.date.today().strftime('%d %B %Y')}"), S_("st", 9.5, textColor=colors.HexColor("#475569"))),
             Spacer(1, 8)]
    tab = res["table"].copy()
    cols = list(tab.columns)[:9]
    data = [cols] + [[_f(v, 3) if isinstance(v, (int, float, np.floating)) else str(v) for v in r] for r in tab[cols].values.tolist()]
    tot = ["Σ"] + [(_f(tab[c].sum(), 3) if c in ("f", "fx", "fx²", "f|x − x̄|", "f(x − x̄)²") else "") for c in cols[1:]]
    data.append(tot)
    data = [[Paragraph(esc(str(c)), S_("c", 8)) for c in r] for r in data]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E0E7FF")),
                           ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F1F5F9"))]))
    story += [Paragraph("Table of working", S_("h", 12, BOLD)), Spacer(1, 3), t, Spacer(1, 8)]
    try:
        story += [Paragraph("Graphs", S_("h2", 12, BOLD)), Spacer(1, 3)] + \
            [RLImage(io.BytesIO(png), width=W, height=W * 0.42) for png in desc_graph_pngs(res, title)]
    except Exception:
        pass
    for g in STAT_GROUPS:
        steps = [s for s in res["steps"] if s["group"] == g]
        if not steps:
            continue
        col = GROUP_COLOURS[g]
        story += [Spacer(1, 6), Paragraph(esc(g), S_("g", 13, BOLD, textColor=colors.HexColor(col))), Spacer(1, 2)]
        for s in steps:
            val = "" if s["value"] is None or s["extra"] in ("moments", "five") else f" = {_f(s['value'])}" + ("%" if s["extra"] == "%" else "")
            wk = s["work"] + (rf"={_f(s['value'])}" if val and s["extra"] != "count" and not s["work"].rstrip().endswith(_f(s["value"])) else "")
            part = [Paragraph(f"<font name='{BOLD}'>{esc(s['name'])}{esc(val)}</font>", S_("n", 10.5)), img(s["formula"], 11.5),
                    img(wk, 11.5)]
            if s["extra"] and s["extra"] not in ("%", "moments", "five", "count"):
                part.append(Paragraph(esc(s["extra"]), S_("e", 8.5, textColor=colors.HexColor("#64748B"))))
            if s.get("vars"):
                part.append(Paragraph(f"<font name='{BOLD}'>Where:</font>", S_("wh", 9)))
                for sym, meaning, v in s["vars"]:
                    part.append(Paragraph(f"{sym_tag(sym)} = {esc(meaning)}" +
                                          (f" = <font name='{BOLD}'>{esc(_f(v))}</font>" if v is not None else ""),
                                          S_("wv", 9, leftIndent=12, bulletIndent=2, autoLeading="max"), bulletText="•"))
            part.append(Paragraph(esc(s["meaning"]), S_("m", 9.5, textColor=colors.HexColor("#334155"))))
            story.append(KeepTogether(part + [Spacer(1, 6)]))
    story += closing_credit()
    try:
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return buf.getvalue()


def render_descriptive(res: dict, title: str) -> None:
    k = res["key"]
    kind = "Grouped data" if res["kind"] == "grouped" else ("Raw (ungrouped) data" if res["raw"] else "Ungrouped frequency table")
    st.markdown(f"<div style='background:linear-gradient(90deg,#4F46E5,#0891B2);color:white;border-radius:14px;padding:12px 18px;'>"
                f"<b>{html.escape(kind)}</b>" + ("" if title.lower() in kind.lower() else f" · {html.escape(title)}") +
                f" · n = {_f(k['n'])}</div>", unsafe_allow_html=True)
    c = st.columns(6)
    for col, (lbl, v) in zip(c, [("n", k["n"]), ("Mean", k["mean"]), ("Median", k["median"]),
                                 ("Mode", k["mode"]), ("Std dev σ", k["sd"]), ("IQR", k["iqr"])]):
        col.metric(lbl, "—" if v is None else _f(v, 3))
    tabs = st.tabs(["📋 Working table"] + [f"{GROUP_ICONS[g]} {g.split(':')[0]}" for g in STAT_GROUPS] +
                   ["📊 Graphs", "🧾 All results"])
    with tabs[0]:
        st.markdown("Every calculation below uses the sums from this table. **x** = " +
                    ("class mid-point = (lower + upper) ÷ 2" if res["kind"] == "grouped" else "value") +
                    ", **f** = frequency, **cf** = cumulative frequency.")
        tab = res["table"]
        tot = {c_: (tab[c_].sum() if c_ in ("f", "fx", "fx²", "f|x − x̄|", "f(x − x̄)²", "f(x − x̄)³", "f(x − x̄)⁴") else None)
               for c_ in tab.columns}
        fmt = lambda v: _f(v, 4) if isinstance(v, (int, float, np.integer, np.floating)) else ("" if v is None else str(v))
        show = tab.apply(lambda col_: col_.map(fmt))
        show.loc[len(show)] = ["Σ (total)" if i == 0 else ("" if tot[c_] is None else _f(tot[c_], 4)) for i, c_ in enumerate(tab.columns)]
        st.dataframe(show, **WIDE, hide_index=True)
        if res["kind"] == "grouped":
            hh = res["ub"] - res["lb"]
            st.caption(f"Class width h = {_f(hh[0])}" if np.allclose(hh, hh[0]) else "The classes have different widths: each uses its own h.")
            if not np.allclose(res["lb"], res["table"]["Class"].str.split(" – ").str[0].astype(float)):
                st.info("Your classes have gaps (like 10–19, 20–29), so the **class boundaries** (9.5–19.5, …) are used for "
                        "the median, mode, quartiles and the histogram.")
        elif res["raw"]:
            st.markdown("**Data in order (ascending):** " + ", ".join(_f(v) for v in res["xs"]))
            sl = stem_and_leaf(res["xs"])
            if sl:
                with st.expander("🌿 Stem-and-leaf display"):
                    st.code(sl)
    for i, g in enumerate(STAT_GROUPS, 1):
        with tabs[i]:
            for s in [s for s in res["steps"] if s["group"] == g]:
                _show_step(s, GROUP_COLOURS[g])
            if g == "Quartiles, deciles, percentiles":
                with st.container(border=True):
                    st.markdown("**🔎 Find any percentile**")
                    pk = st.slider("Percentile k", 1, 99, 75, key=f"pk_{res['kind']}")
                    v, w = res["locate"](pk, 100)
                    st.latex(w + rf"={_f(v)}")
                    if res.get("loc_vars", {}).get((pk, 100)):
                        st.markdown("**Where:**\n" + vars_markdown(res["loc_vars"][(pk, 100)]))
                    st.markdown(f"💬 {pk}% of the values are {'below' if res['kind'] == 'grouped' else 'at or below'} about **{_f(v)}**.")
            if g == "Shape: skewness and kurtosis":
                st.info("**How to read skewness:** 0 = symmetric · positive = tail to the right (mean > median > mode) · "
                        "negative = tail to the left (mean < median < mode).  \n**Kurtosis:** β₂ = 3 normal (mesokurtic), "
                        "> 3 peaked (leptokurtic), < 3 flat (platykurtic).")
    with tabs[len(STAT_GROUPS) + 1]:
        for fig, note in descriptive_graphs(res, title):
            st.plotly_chart(fig, **WIDE)
            st.caption("📖 " + note)
    with tabs[len(STAT_GROUPS) + 2]:
        st.dataframe(_results_table(res), **WIDE, hide_index=True)
    try:
        pdf = build_desc_pdf(res, title)
        st.download_button("📕 Download all workings (PDF)", pdf, "descriptive_statistics.pdf", "application/pdf",
                           key=f"desc_pdf_{res['kind']}")
    except Exception as e:
        st.caption(f"PDF not available: {e}")


def stats_frame(inp: dict) -> pd.DataFrame:
    """A DataFrame for the Charts and Hypothesis-test sections, whatever the input kind."""
    if inp["kind"] == "df":
        return inp["df"]
    if inp["kind"] == "raw":
        return pd.DataFrame({"value": inp["values"]})
    if inp["kind"] == "freq":
        return pd.DataFrame({"value": np.repeat(inp["x"], np.asarray(inp["f"], int))})
    cl = np.asarray(inp["classes"], float)
    return pd.DataFrame({"value (class mid-point)": np.repeat((cl[:, 0] + cl[:, 1]) / 2, cl[:, 2].astype(int))})


def descriptive_section(inp: dict, df: pd.DataFrame, num: list) -> None:
    if inp["kind"] == "grouped":
        render_descriptive(grouped_stats(inp["classes"]), inp.get("label", "Grouped data"))
        return
    if inp["kind"] == "freq":
        render_descriptive(ungrouped_stats(inp["x"], inp["f"]), inp.get("label", "Frequency table"))
        return
    if inp["kind"] == "raw":
        vals = inp["values"]
        title = inp.get("label", "Raw data")
    else:
        col = st.selectbox("Column", num, key="desc_col")
        vals = df[col].dropna().astype(float).tolist()
        title = col
    mode = st.radio("Treat these values as…", ["Ungrouped (raw) data", "Grouped data (make classes for me)"], horizontal=True,
                    key="desc_treat")
    if mode.startswith("Ungrouped"):
        render_descriptive(ungrouped_stats(vals), title)
        return
    lo_, hi_ = min(vals), max(vals)
    k_sturges = int(np.ceil(1 + 3.322 * np.log10(len(vals))))
    c1, c2, c3 = st.columns(3)
    kcl = c1.number_input("Number of classes", 2, 30, k_sturges, key="desc_k")
    start = c2.number_input("First class starts at", value=float(np.floor(lo_)), key="desc_start")
    width = c3.number_input("Class width h", value=float(max(np.ceil((hi_ - start) / kcl * 100) / 100, 0.01)), min_value=0.01,
                            key="desc_h")
    st.caption(f"Sturges' rule suggests k = 1 + 3.322 log n = {k_sturges} classes. Classes are [lower, upper): a value equal "
               f"to an upper limit goes into the next class.")
    edges = start + width * np.arange(int(kcl) + 1)
    if edges[-1] <= hi_:
        st.warning(f"The classes end at {_f(edges[-1])} but the largest value is {_f(hi_)}: increase the width or the number of classes.")
        return
    if start > lo_:
        st.warning(f"The first class starts at {_f(start)} but the smallest value is {_f(lo_)}.")
        return
    counts = np.histogram(vals, bins=edges)[0]
    # np.histogram puts the max into the last bin inclusively; fine since edges[-1] > max
    classes = [[edges[i], edges[i + 1], counts[i]] for i in range(len(counts))]
    render_descriptive(grouped_stats(classes), f"{title} (grouped)")


def page_stats_lab():
    page_header('📊 Stats Lab', "Enter data any way you like (CSV, typed raw data, a frequency table, grouped classes, or a "
               "photo/PDF of a table) → every descriptive measure with full working, graphs, and hypothesis tests.", style='stats')
    inp = stats_input()
    if not inp:
        return
    df = stats_frame(inp)
    if inp["kind"] == "df":
        st.dataframe(df.head(50), **WIDE)
    num = df.select_dtypes("number").columns.tolist()
    cat = [c for c in df.columns if c not in num or df[c].nunique() <= 10]
    if not num:
        st.error("The data need at least one numeric column.")
        return
    sections = ["📋 Descriptive stats", "📈 Charts (with how-to guides)", "🧪 Hypothesis tests"]
    sec = st.radio("Section", sections, horizontal=True, key="stats_section", label_visibility="collapsed")
    st.divider()
    if sec == sections[0]:
        descriptive_section(inp, df, num)
    if sec != sections[0] and inp["kind"] == "grouped":
        st.caption("ℹ️ For grouped data, each value is taken as its class mid-point here (an approximation).")
    if sec == sections[1]:
        charts_section(df, num, cat)
    if sec == sections[2]:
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
    page_header('📝 Exam Mode', "A timed mock test like the real paper. Your score on every topic is saved and the "
               "📅 Exam Planner uses it to decide which topics need the most time.", style='exam')
    if st.session_state.exam_qs is None:
        kind = st.radio("Type of test", ["📝 Mock test", "🩺 Diagnostic test on my planner topics"],
                        horizontal=True, key="exam_kind")
        if kind.startswith("🩺"):
            tdf = st.session_state.topics_df
            names = [str(t) for t in tdf["Topic"] if str(t).strip() and str(t).lower() != "nan"]
            st.markdown("Checks each topic from your **📅 Exam Planner** with a few questions, so the planner can see "
                        "which topics are **Weak**, **Okay** or **Strong**.")
            chosen = st.multiselect("Topics to test", names, default=names[:10], key="diag_topics")
            c3, c4 = st.columns(2)
            per = c3.slider("Questions per topic", 1, 3, 2)
            n = max(1, len(chosen) * per)
            minutes = c4.slider("Time limit (minutes)", 5, 60, min(60, max(5, int(n * 1.2))))
            st.caption(f"{n} questions in total.")
            if n > 24:
                st.warning("That's a lot of questions for the free tier. Pick up to 12 topics or 1–2 questions per topic.")
            go = st.button("▶️ Start diagnostic test", type="primary", disabled=not chosen or n > 24, key="start_diag")
            ctx_topics = "; ".join(chosen)
            diff, ctx, extra = "mixed easy and medium", f"Topics: {ctx_topics}.", DIAG_SYSTEM_EXTRA.format(k=per, topics=ctx_topics)
        else:
            c1, c2 = st.columns(2)
            subject = c1.selectbox("Subject", SUBJECTS + ["Mixed (math + stats)"], key="exam_subject")
            diff = c2.selectbox("Difficulty", ["easy", "medium", "hard (exam level)"], index=1)
            topics = st.text_input("Topics (optional)", placeholder="e.g. Bayes' theorem, normal distribution, eigenvalues",
                                   key="exam_topics")
            c3, c4 = st.columns(2)
            n = c3.slider("Questions", 5, 20, 10)
            minutes = c4.slider("Time limit (minutes)", 5, 60, max(5, int(n * 1.5)))
            go = st.button("▶️ Start exam", type="primary", key="start_exam")
            ctx, extra, chosen = f"Subject: {subject}. Topics: {topics or 'the main topics of the course'}.", "", []
        if go and need_ai():
            started = False
            with st.spinner("Writing your paper…"):
                try:
                    qs = generate_quiz(ctx + extra, n, diff)
                    if chosen:  # map AI topic labels back onto the planner's topic names
                        for i_q, q in enumerate(qs):
                            exact = [t for t in chosen if q["topic"].strip().lower() == t.lower()]
                            overlap = max(chosen, key=lambda t: len(_words(q["topic"]) & _words(t)))
                            if exact:
                                q["topic"] = exact[0]
                            elif _words(q["topic"]) & _words(overlap):
                                q["topic"] = overlap
                            else:  # questions come in topic order: k per topic
                                q["topic"] = chosen[min(len(chosen) - 1, i_q // max(1, per))]
                    st.session_state.exam_qs = qs
                    st.session_state.exam_is_diag = bool(chosen)
                    st.session_state.exam_end = time.time() + minutes * 60
                    st.session_state.exam_minutes = minutes
                    st.session_state.pop("exam_result", None)
                    for i in range(40):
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
    if st.button("🔁 New exam", key="new_exam"):
        st.session_state.exam_qs = None
        st.session_state.pop("exam_result", None)
        st.rerun()
    if st.session_state.get("exam_result") is not None:
        res = st.session_state.get("exam_result") or {}
        by = {}
        for q, c in zip(st.session_state.exam_qs, res.get("correct", [])):
            by.setdefault(q["topic"], [0, 0])
            by[q["topic"]][0] += int(c)
            by[q["topic"]][1] += 1
        if by:
            st.subheader("Your level on each topic")
            rows = [{"Topic": t, "Score": f"{a}/{b}", "Percent": round(100 * a / b), "Level": level_from_score(a, b)}
                    for t, (a, b) in by.items()]
            st.dataframe(pd.DataFrame(rows).sort_values("Percent"), hide_index=True, **WIDE)
        st.button("📅 Make my study plan from these results", type="primary", on_click=go_page,
                  args=("📅 Exam Planner",), kwargs={"conf_source": "📝 From my test results"})


# --------------------------------------------------------------------------- #
# Graphing Calculator: 1D number line, 2D graphs, 3D surfaces
# --------------------------------------------------------------------------- #
GX, GY, GT, GTH = sp.Symbol("x"), sp.Symbol("y"), sp.Symbol("t"), sp.Symbol("theta")
G_COLORS = ["#6D28D9", "#0EA5E9", "#F59E0B", "#10B981", "#EF4444", "#EC4899"]
_GPOOL = cf.ThreadPoolExecutor(max_workers=2)
_G_UNI = {"π": "pi", "θ": "theta", "−": "-", "–": "-", "×": "*", "·": "*", "÷": "/", "²": "^2", "³": "^3",
          "⁴": "^4", "≤": "<=", "≥": ">=", "≠": "!=", "∞": "oo", "ln(": "log("}

G2_EXAMPLES = {
    "y = f(x)": ["sin(x)\ncos(x)", "x^3 - 3x", "x^2 - 4\n2x + 1", "tan(x)", "e^(-x^2)", "1/x", "abs(x - 2) - 1",
                 "ln(x)\ne^x\nx", "floor(x)"],
    "Parametric x(t), y(t)": ["cos(t), sin(t)", "cos(3t), sin(2t)", "t - sin(t), 1 - cos(t)", "t cos(t), t sin(t)",
                              "16 sin(t)^3, 13cos(t) - 5cos(2t) - 2cos(3t) - cos(4t)"],
    "Polar r(θ)": ["1 + cos(θ)", "sin(4θ)", "2", "θ/2", "1 + 2cos(θ)", "cos(2θ)"],
    "Implicit & regions F(x, y)": ["x^2 + y^2 = 25", "x^2/9 + y^2/4 = 1", "x^2 - y^2 = 1", "y^2 = x^3 - x",
                                   "x^2 + y^2 <= 16", "y >= x^2 - 4\ny <= 2x + 1", "x + y <= 6\n2x - y >= 0"],
}
G3_EXAMPLES = ["sin(sqrt(x^2 + y^2))", "x^2 - y^2", "x^2 + y^2", "e^(-(x^2 + y^2))", "x^3 - 3x + y^2",
               "sin(x) cos(y)", "x y e^(-(x^2 + y^2)/2)", "(x^2 + 3y^2) e^(1 - x^2 - y^2)"]
G1_EXAMPLES = ["x^2 - 4 > 0", "|x - 1| <= 3", "-2 < x <= 3", "(x - 1)(x + 2) <= 0", "2x + 3 >= 7", "x^2 = 9",
               "1/x > 2", "x^3 - x >= 0"]

GRAPH_EXPLAIN_SYSTEM = """You are a friendly math teacher for BS Computing students. You get a description of a graph
the student just drew (equations and the key points the software found). Explain the graph so the student UNDERSTANDS it:
its shape and why it has that shape, what the marked points mean, and how this links to exam questions.
JSON: {"explanation": ["4 to 7 short teaching points, one idea each"], "exam_tip": "one exam tip about this kind of graph"}"""


def g_norm(s: str) -> str:
    s = str(s or "").strip()
    for a, b in _G_UNI.items():
        s = s.replace(a, b)
    for _ in range(3):
        s = re.sub(r"\|([^|]+)\|", r"abs(\1)", s)
    s = re.sub(r"√\s*\(", "sqrt(", s)
    s = re.sub(r"√\s*([A-Za-z0-9.]+)", r"sqrt(\1)", s)
    return s


def g_expr(s: str, allowed) -> sp.Expr:
    """Parse one side of an equation safely and check its variables."""
    s = re.sub(r"^\s*(y|z|r|f\s*\(\s*x\s*\)|g\s*\(\s*x\s*\)|f\s*\(\s*x\s*,\s*y\s*\))\s*=(?!=)", "", g_norm(s))
    if not s.strip():
        raise ValueError("Empty expression.")
    e = safe_sympify(s)
    bad = sorted({str(v) for v in e.free_symbols} - set(allowed))
    if bad:
        names = ", ".join("θ" if a == "theta" else a for a in allowed)
        raise ValueError(f"Use only {names} here (found {', '.join(bad)}).")
    return e


def g_func(expr: sp.Expr, vars_):
    """Fast numpy version of an expression. Complex or invalid results become gaps (NaN)."""
    f = sp.lambdify(vars_, expr, modules=["numpy"])

    def call(*a):
        a = [np.asarray(v, dtype=float) for v in a]
        with np.errstate(all="ignore"):
            try:
                out = np.asarray(f(*a))
            except Exception:
                out = np.vectorize(lambda *p: complex(sp.N(expr.subs(dict(zip(vars_, p))))), otypes=[complex])(*a)
        if np.iscomplexobj(out):
            out = np.where(np.abs(out.imag) < 1e-9, out.real, np.nan)
        out = np.broadcast_to(np.asarray(out, dtype=float), np.broadcast(*a).shape).copy()
        out[~np.isfinite(out)] = np.nan
        return out
    return call


def g_view(ys, user_range=None):
    """Pick a y-range that ignores huge spikes (like tan or 1/x near asymptotes)."""
    if user_range:
        return user_range
    fin = np.concatenate([y[np.isfinite(y)] for y in ys]) if ys else np.array([])
    if fin.size < 2:
        return (-10.0, 10.0)
    q1, q2 = np.percentile(fin, [3, 97])
    span = max(q2 - q1, 1e-6)
    lo, hi = q1 - 0.15 * span, q2 + 0.15 * span
    if hi - lo < 1e-6:
        lo, hi = lo - 1, hi + 1
    return (float(lo), float(hi))


def g_break(y, view):
    """Insert gaps at jumps (asymptotes, steps) so the graph doesn't draw fake vertical lines."""
    y = y.copy()
    span = view[1] - view[0]
    y[(y < view[0] - 3 * span) | (y > view[1] + 3 * span)] = np.nan
    jump = np.abs(np.diff(y)) > 0.6 * span
    y[1:][jump] = np.nan
    return y


def g_nice(v: float) -> str:
    """Show a number exactly when it is a simple fraction, root or multiple of π."""
    try:
        if abs(v) < 1e-12:
            return "0"
        ex = sp.nsimplify(v, [sp.pi], tolerance=1e-9, rational=False)
        txt = str(ex).replace("sqrt", "√").replace("pi", "π").replace("**", "^").replace("*", "")
        if "." not in txt and len(txt) <= 10:
            return txt if re.fullmatch(r"-?\d+", txt) else f"{txt} ≈ {v:.4g}"
    except Exception:
        pass
    return f"{v:.4g}"


def g_roots(f, xs):
    """All places in the window where f(x) = 0 (sign changes refined with Brent's method)."""
    from scipy.optimize import brentq
    y = f(xs)
    out = []
    for i in range(len(xs) - 1):
        a, b = y[i], y[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0:
            if (i == 0 or y[i - 1] != 0) and b != 0:
                out.append(float(xs[i]))
        elif a * b < 0:
            try:
                r = brentq(lambda v: float(f(np.array([v]))[0]), xs[i], xs[i + 1], xtol=1e-12)
            except Exception:
                continue
            fr = f(np.array([r]))[0]
            if np.isfinite(fr) and abs(fr) < 1e-6:
                out.append(float(r))
    clean = []
    for r in sorted(out):
        if not clean or abs(r - clean[-1]) > 1e-6 * (1 + abs(r)):
            clean.append(r)
    return clean[:25]


def g_features(exprs, xs, want_inter=True):
    """Roots, peaks/lows and intersections for y = f(x) graphs."""
    feats = []
    funcs = [g_func(e, GX) for e in exprs]
    for i, (e, f) in enumerate(zip(exprs, funcs)):
        name = f"y{i + 1}" if len(exprs) > 1 else "y"
        for r in g_roots(f, xs):
            feats.append({"Graph": name, "Point": "Root (crosses x-axis)", "x": r, "y": 0.0})
        try:
            d = g_func(sp.diff(e, GX), GX)
            h = (xs[-1] - xs[0]) * 1e-4
            for r in g_roots(d, xs):
                v, l, rr = f(np.array([r - h, r, r + h]))
                if not np.all(np.isfinite([v, l, rr])):
                    continue
                if v > l < rr:
                    feats.append({"Graph": name, "Point": "Lowest point (local min)", "x": r, "y": float(l)})
                elif v < l > rr:
                    feats.append({"Graph": name, "Point": "Highest point (local max)", "x": r, "y": float(l)})
        except Exception:
            pass
        try:
            y0 = f(np.array([0.0]))[0]
            if xs[0] <= 0 <= xs[-1] and np.isfinite(y0):
                feats.append({"Graph": name, "Point": "y-intercept", "x": 0.0, "y": float(y0)})
        except Exception:
            pass
    if want_inter:
        for i in range(len(exprs)):
            for j in range(i + 1, len(exprs)):
                dfun = g_func(exprs[i] - exprs[j], GX)
                for r in g_roots(dfun, xs)[:12]:
                    feats.append({"Graph": f"y{i + 1} & y{j + 1}", "Point": "Intersection", "x": r,
                                  "y": float(funcs[i](np.array([r]))[0])})
    return feats


def g_axes(fig, height=560, equal=False, xr=None, yr=None):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.08, x=0), hovermode="closest")
    fig.update_xaxes(zeroline=True, zerolinewidth=2, zerolinecolor="#15123A", gridcolor="#ECEAF5",
                     range=list(xr) if xr else None, title="x")
    fig.update_yaxes(zeroline=True, zerolinewidth=2, zerolinecolor="#15123A", gridcolor="#ECEAF5",
                     range=list(yr) if yr else None, title="y")
    if equal:
        fig.update_yaxes(scaleanchor="x", scaleratio=1)


def g_ai_explain(description: str, key: str) -> None:
    """'Explain this graph' button with an AI teacher + voice."""
    store = st.session_state.setdefault("graph_explain", {})
    if st.button("🤖 Explain this graph to me", key=f"gexp_{key}"):
        with st.spinner("Your teacher is looking at the graph…"):
            try:
                store[key] = llm_json(GRAPH_EXPLAIN_SYSTEM, description, max_tokens=1500)
            except Exception as e:
                st.error(ai_error(e))
    res = store.get(key)
    if res:
        with st.container(border=True):
            st.markdown("#### 🎓 What this graph tells you")
            pts = [p for p in res.get("explanation", []) if str(p).strip()]
            for p in pts:
                st.markdown(f"- {p}")
            if res.get("exam_tip"):
                st.info(f"📝 Exam tip: {res['exam_tip']}")
            voice_player([(f"Point {i}", speakable(p)) for i, p in enumerate(pts, 1)]
                         + ([("Exam tip", speakable(res["exam_tip"]))] if res.get("exam_tip") else []),
                         key=f"gvoice_{key}", title="Listen to the explanation")


def _g_load(src: str, dst: str) -> None:
    v = st.session_state.get(src)
    if v and v != "—":
        st.session_state[dst] = v


def g_examples(options, dst: str, key: str) -> None:
    st.selectbox("Try an example", ["—"] + list(options), key=key, on_change=_g_load, args=(key, dst),
                 format_func=lambda s: s.replace("\n", "   ·   "))


# ----- 1D: number line -------------------------------------------------------- #
def g_solve_1d(text: str):
    s = g_norm(text)
    parts = re.split(r"(<=|>=|!=|==|<|>|=)", s)
    ops = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge, "=": sp.Eq, "==": sp.Eq, "!=": sp.Ne}
    if len(parts) not in (3, 5):
        raise ValueError("Write an equation or inequality in x, like  x^2 - 4 > 0  or  -2 < x <= 3.")
    exprs = [g_expr(p, ["x"]) for p in parts[0::2]]
    rels = [ops[o](exprs[i], exprs[i + 1]) for i, o in enumerate(parts[1::2])]

    def work():
        sol = sp.S.Reals
        for r in rels:
            sol = sol.intersect(sp.solveset(r, GX, sp.S.Reals))
        return sol
    sol = _GPOOL.submit(work).result(timeout=8)
    return sol, rels


def g_numberline(sol, rels):
    pieces = []
    if isinstance(sol, sp.ConditionSet) or sol.has(sp.ConditionSet) or isinstance(sol, sp.ImageSet):
        raise ValueError("This one is too complex for an exact number line.")
    sets = sol.args if isinstance(sol, sp.Union) else (sol,)
    for st_ in sets:
        if isinstance(st_, sp.Interval):
            pieces.append(("int", st_))
        elif isinstance(st_, sp.FiniteSet):
            for p in st_:
                if p.is_real:
                    pieces.append(("pt", p))
        elif st_ == sp.S.Reals:
            pieces.append(("int", sp.Interval(-sp.oo, sp.oo)))
        elif st_ is sp.S.EmptySet:
            pass
        else:
            raise ValueError("This one is too complex for an exact number line.")
    ends = []
    for kind, p in pieces:
        if kind == "pt":
            ends.append(float(p))
        else:
            ends += [float(v) for v in (p.start, p.end) if v.is_finite]
    if ends:
        lo, hi = min(ends), max(ends)
        pad = max(2.0, 0.35 * (hi - lo))
        lo, hi = np.floor(lo - pad), np.ceil(hi + pad)
    else:
        lo, hi = -10.0, 10.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(color="#9C97C9", width=4),
                             hoverinfo="skip", showlegend=False))
    for v_ in (lo, hi):
        fig.add_annotation(x=v_, y=0, ax=(28 if v_ == lo else -28), ay=0, text="", showarrow=True,
                           arrowhead=2, arrowsize=1.4, arrowwidth=3, arrowcolor="#9C97C9", axref="pixel", ayref="pixel")
    col = "#6D28D9"
    labels = {}
    for kind, p in pieces:
        if kind == "pt":
            x = float(p)
            fig.add_trace(go.Scatter(x=[x], y=[0], mode="markers", marker=dict(size=20, color=col, line=dict(color=col, width=3)),
                                     hovertext=f"x = {p}", hoverinfo="text", showlegend=False))
            labels[x] = str(p)
            continue
        a = float(p.start) if p.start.is_finite else lo
        b = float(p.end) if p.end.is_finite else hi
        fig.add_trace(go.Scatter(x=[a, b], y=[0, 0], mode="lines", line=dict(color=col, width=12),
                                 hoverinfo="skip", showlegend=False))
        for v_, is_open, fin, side in ((p.start, p.left_open, p.start.is_finite, -1), (p.end, p.right_open, p.end.is_finite, 1)):
            if fin:
                x = float(v_)
                fig.add_trace(go.Scatter(x=[x], y=[0], mode="markers", showlegend=False, hoverinfo="text",
                                         hovertext=f"x = {v_} ({'not included' if is_open else 'included'})",
                                         marker=dict(size=22, color="#FFFFFF" if is_open else col,
                                                     line=dict(color=col, width=4))))
                labels[x] = str(v_)
            else:
                edge = lo if side < 0 else hi
                fig.add_annotation(x=edge, y=0, ax=-side * 40, ay=0, text="", showarrow=True, arrowhead=2,
                                   arrowsize=1.2, arrowwidth=5, arrowcolor=col, axref="pixel", ayref="pixel")
    for x, txt in labels.items():
        fig.add_annotation(x=x, y=0.55, text=f"<b>{txt.replace('sqrt', '√')}</b>", showarrow=False,
                           font=dict(size=16, color="#15123A"))
    step = max(1, int(np.ceil((hi - lo) / 20)))
    fig.update_layout(template="plotly_white", height=230, margin=dict(l=20, r=20, t=20, b=20))
    fig.update_xaxes(range=[lo - 0.5, hi + 0.5], dtick=step, showgrid=False, zeroline=False, ticks="outside")
    fig.update_yaxes(range=[-1, 1], visible=False)
    return fig


def page_graph_1d():
    st.markdown("Solve an **equation or inequality in x** and see the answer on a number line.")
    g_examples(G1_EXAMPLES, "g1_text", "g1_ex")
    st.session_state.setdefault("g1_text", "x^2 - 4 > 0")
    text = st.text_input("Equation or inequality", key="g1_text",
                         help="Use <, <=, >, >=, = or a chain like -2 < x <= 3. ≤ and ≥ also work.")
    try:
        sol, _ = g_solve_1d(text)
        fig = g_numberline(sol, None)
    except cf.TimeoutError:
        st.warning("That took too long to solve exactly. Try a simpler form.")
        return
    except Exception as e:
        st.warning(f"Couldn't draw that: {e}")
        return
    st.plotly_chart(fig, **WIDE)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Answer in interval notation**")
        st.latex(r"x \in " + (r"\varnothing" if sol is sp.S.EmptySet else sp.latex(sol)))
    with c2:
        st.markdown("**How to read it**")
        st.markdown("● filled dot = the number **is included** (≤, ≥, =)  \n○ open dot = **not included** (<, >)  \n"
                    "➜ arrow = the answer **goes on forever** that way")
    g_ai_explain(f"Number line for the inequality/equation: {text}. Solution set: {sol}.", f"1d_{text}")


# ----- 2D graphs -------------------------------------------------------------- #
def _g_lines(text: str):
    return [l.strip() for l in str(text or "").splitlines() if l.strip()][:6]


def page_graph_2d():
    kind = st.radio("Type of graph", list(G2_EXAMPLES), horizontal=True, key="g2_type")
    defaults = {"y = f(x)": "sin(x)\nx^2/4 - 1", "Parametric x(t), y(t)": "cos(3t), sin(2t)",
                "Polar r(θ)": "1 + cos(θ)", "Implicit & regions F(x, y)": "x^2 + y^2 = 25"}
    tkey = f"g2_text_{list(G2_EXAMPLES).index(kind)}"
    st.session_state.setdefault(tkey, defaults[kind])
    g_examples(G2_EXAMPLES[kind], tkey, f"g2_ex_{tkey}")
    hint = {"y = f(x)": "One function per line (up to 6), e.g.  sin(x)  or  y = x^2 - 4",
            "Parametric x(t), y(t)": "x(t), y(t) separated by a comma. One curve per line.",
            "Polar r(θ)": "r in terms of θ (type θ or theta). One curve per line.",
            "Implicit & regions F(x, y)": "An equation like x^2 + y^2 = 25, or an inequality to shade a region. One per line."}[kind]
    text = st.text_area("Your equation(s)", key=tkey, height=96, help=hint)
    st.caption(hint)
    lines = _g_lines(text)
    if not lines:
        st.info("Type an equation above.")
        return

    if kind == "y = f(x)":
        c = st.columns(4)
        x0 = c[0].number_input("x from", value=-10.0, step=1.0, key="g2_x0")
        x1 = c[1].number_input("x to", value=10.0, step=1.0, key="g2_x1")
        auto = c[2].checkbox("Auto y-range", True, key="g2_auto")
        yr = None
        if not auto:
            yy = c[3].slider("y range", -100.0, 100.0, (-10.0, 10.0), key="g2_yr")
            yr = (float(yy[0]), float(yy[1]))
        o = st.columns(4)
        show_feat = o[0].checkbox("📍 Roots, peaks & crossings", True, key="g2_feat")
        show_d = o[1].checkbox("f′(x) derivative", False, key="g2_deriv")
        show_area = o[2].checkbox("∫ Area under y1", False, key="g2_area")
        show_tan = o[3].checkbox("Tangent line to y1", False, key="g2_tan")
        if x1 <= x0:
            st.warning("'x to' must be bigger than 'x from'.")
            return
        exprs = []
        for l in lines:
            try:
                exprs.append(g_expr(l, ["x"]))
            except Exception as e:
                st.warning(f"Couldn't read **{l}**: {e}")
                return
        xs = np.linspace(x0, x1, 2001)
        ys = [g_func(e, GX)(xs) for e in exprs]
        view = g_view(ys, yr)
        fig = go.Figure()
        for i, (e, y) in enumerate(zip(exprs, ys)):
            nm = f"y{i + 1} = {lines[i]}" if len(exprs) > 1 else f"y = {lines[i]}"
            fig.add_trace(go.Scatter(x=xs, y=g_break(y, view), mode="lines", name=nm,
                                     line=dict(color=G_COLORS[i % 6], width=3.5)))
        if show_d:
            for i, e in enumerate(exprs[:3]):
                de = sp.simplify(sp.diff(e, GX))
                dy = g_func(de, GX)(xs)
                fig.add_trace(go.Scatter(x=xs, y=g_break(dy, view), mode="lines", name=f"y{i + 1}′ = {de}",
                                         line=dict(color=G_COLORS[i % 6], width=2, dash="dash")))
        info = []
        if show_area:
            a_c = st.columns(2)
            a = a_c[0].number_input("Area from x =", value=float(max(x0, 0.0)), key="g2_a")
            b = a_c[1].number_input("to x =", value=float(min(x1, 2.0)), key="g2_b")
            if b > a:
                from scipy.integrate import quad
                f1 = g_func(exprs[0], GX)
                xa = np.linspace(a, b, 400)
                fig.add_trace(go.Scatter(x=xa, y=f1(xa), fill="tozeroy", mode="none", name="shaded area",
                                         fillcolor="rgba(109,40,217,0.22)"))
                try:
                    val, _ = quad(lambda v: float(f1(np.array([v]))[0]), a, b, limit=200)
                    exact = ""
                    try:
                        ex = _GPOOL.submit(sp.integrate, exprs[0], (GX, sp.nsimplify(a), sp.nsimplify(b))).result(timeout=4)
                        if ex.is_finite and not ex.has(sp.Integral) and len(str(ex)) < 40:
                            exact = f" = {sp.latex(ex)}"
                    except Exception:
                        pass
                    info.append(rf"\int_{{{g_nice(a)}}}^{{{g_nice(b)}}} \left({sp.latex(exprs[0])}\right)dx{exact} \approx {val:.6g}")
                except Exception:
                    st.caption("Couldn't compute this area (the function may blow up inside the interval).")
        if show_tan:
            xt = st.number_input("Tangent at x =", value=1.0, key="g2_xt")
            try:
                m = float(sp.N(sp.diff(exprs[0], GX).subs(GX, xt)))
                yt = float(sp.N(exprs[0].subs(GX, xt)))
                fig.add_trace(go.Scatter(x=xs, y=g_break(yt + m * (xs - xt), view), mode="lines", name="tangent",
                                         line=dict(color="#15123A", width=2, dash="dot")))
                fig.add_trace(go.Scatter(x=[xt], y=[yt], mode="markers", marker=dict(size=12, color="#15123A"),
                                         name=f"point ({xt:g}, {yt:.4g})"))
                info.append(rf"\text{{Tangent at }}x={xt:g}:\; y = {m:.4g}(x - {xt:g}) + {yt:.4g}\quad(\text{{slope }} {m:.4g})")
            except Exception:
                st.caption("Couldn't find a tangent there.")
        feats = []
        if show_feat:
            feats = g_features(exprs, xs)
            sym = {"Root (crosses x-axis)": ("x", "#15123A"), "Lowest point (local min)": ("triangle-down", "#0369A1"),
                   "Highest point (local max)": ("triangle-up", "#DC2626"), "Intersection": ("diamond", "#7C3AED"),
                   "y-intercept": ("square", "#047857")}
            for kind_, (s_, c_) in sym.items():
                pts = [f_ for f_ in feats if f_["Point"] == kind_ and view[0] <= f_["y"] <= view[1]]
                if pts:
                    fig.add_trace(go.Scatter(x=[p["x"] for p in pts], y=[p["y"] for p in pts], mode="markers",
                                             name=kind_, marker=dict(symbol=s_, size=13, color=c_, line=dict(color="white", width=1.5)),
                                             hovertext=[f"{p['Graph']}: ({g_nice(p['x'])}, {g_nice(p['y'])})" for p in pts],
                                             hoverinfo="text"))
        g_axes(fig, xr=(x0, x1), yr=view)
        st.plotly_chart(fig, **WIDE)
        for t in info:
            st.latex(t)
        if feats:
            with st.expander(f"📍 Key points found ({len(feats)})", expanded=len(feats) <= 12):
                st.dataframe(pd.DataFrame([{"Graph": f["Graph"], "Point": f["Point"], "x": g_nice(f["x"]),
                                            "y": g_nice(f["y"])} for f in feats]), hide_index=True, **WIDE)
        desc = (f"y = f(x) graph(s) on x from {x0} to {x1}: " + "; ".join(lines) + ". Key points: "
                + "; ".join(f"{f['Graph']} {f['Point']} at ({f['x']:.4g}, {f['y']:.4g})" for f in feats[:20]))
        g_ai_explain(desc, f"2d_{'|'.join(lines)}_{x0}_{x1}")
        with st.expander("📘 How to read a graph of y = f(x)"):
            st.markdown("- **Roots** (✕) are where the graph crosses the x-axis, so f(x) = 0. They are the solutions of the equation.\n"
                        "- **Peaks ▲ and lows ▼** are where the slope is 0, so f′(x) = 0. Turn on the derivative to see it cross zero there.\n"
                        "- **Intersections ◆** solve f(x) = g(x).\n- **Gaps** mean the function is undefined there (like 1/x at 0 or ln x for x ≤ 0).\n"
                        "- The shaded **area** is the definite integral: parts below the x-axis count as negative.")

    elif kind == "Parametric x(t), y(t)":
        c = st.columns(3)
        t0 = c[0].number_input("t from", value=0.0, key="g2_t0")
        t1 = c[1].number_input("t to", value=float(round(2 * np.pi, 4)), key="g2_t1",
                               help="2π ≈ 6.2832 draws one full turn of cos/sin curves.")
        equal = c[2].checkbox("Equal x/y scale", True, key="g2_eq_p")
        fig = go.Figure()
        ts = np.linspace(t0, t1, 3000)
        for i, l in enumerate(lines):
            parts = _split_top(g_norm(l), ",") if "," in l else []
            if len(parts) != 2:
                st.warning(f"Write **x(t), y(t)** with a comma, e.g. cos(t), sin(t). Couldn't read: {l}")
                return
            try:
                ex, ey = g_expr(parts[0], ["t"]), g_expr(parts[1], ["t"])
            except Exception as e:
                st.warning(f"Couldn't read **{l}**: {e}")
                return
            xv, yv = g_func(ex, GT)(ts), g_func(ey, GT)(ts)
            fig.add_trace(go.Scatter(x=xv, y=yv, mode="lines", name=f"x = {parts[0]},  y = {parts[1]}",
                                     line=dict(color=G_COLORS[i % 6], width=3.5)))
            fig.add_trace(go.Scatter(x=[xv[0]], y=[yv[0]], mode="markers", marker=dict(size=12, color="#10B981"),
                                     name=f"start (t = {t0:g})", showlegend=(i == 0)))
            k = len(ts) // 3
            fig.add_annotation(x=xv[k + 5], y=yv[k + 5], ax=xv[k], ay=yv[k], xref="x", yref="y", axref="x", ayref="y",
                               text="", showarrow=True, arrowhead=3, arrowsize=1.6, arrowwidth=2.5, arrowcolor=G_COLORS[i % 6])
        g_axes(fig, equal=equal)
        st.plotly_chart(fig, **WIDE)
        st.caption("🟢 Green dot = where the curve starts. The arrow shows the direction as t increases.")
        g_ai_explain("Parametric curve(s) for t from " + f"{t0} to {t1}: " + "; ".join(lines), f"par_{'|'.join(lines)}_{t0}_{t1}")

    elif kind == "Polar r(θ)":
        c = st.columns(2)
        th0 = c[0].number_input("θ from (radians)", value=0.0, key="g2_th0")
        th1 = c[1].number_input("θ to (radians)", value=float(round(2 * np.pi, 4)), key="g2_th1")
        fig = go.Figure()
        th = np.linspace(th0, th1, 3000)
        for i, l in enumerate(lines):
            try:
                e = g_expr(l, ["theta"])
            except Exception as ex_:
                st.warning(f"Couldn't read **{l}**: {ex_}")
                return
            r = g_func(e, GTH)(th)
            tt = np.where(r < 0, th + np.pi, th)
            fig.add_trace(go.Scatterpolar(r=np.abs(r), theta=np.degrees(tt), mode="lines", name=f"r = {l}",
                                          line=dict(color=G_COLORS[i % 6], width=3.5)))
        fig.update_layout(template="plotly_white", height=580, margin=dict(l=30, r=30, t=40, b=30),
                          polar=dict(angularaxis=dict(direction="counterclockwise", rotation=0, dtick=30),
                                     radialaxis=dict(gridcolor="#ECEAF5")), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, **WIDE)
        st.caption("θ is the angle from the positive x-axis (counter-clockwise); r is the distance from the centre. "
                   "A negative r is drawn on the opposite side.")
        g_ai_explain("Polar curve(s): " + "; ".join(f"r = {l}" for l in lines) + f", θ from {th0} to {th1}",
                     f"pol_{'|'.join(lines)}_{th0}_{th1}")

    else:  # implicit equations and regions
        c = st.columns(3)
        lim = c[0].number_input("Show x and y from −L to L, L =", value=8.0, min_value=0.5, key="g2_L")
        equal = c[1].checkbox("Equal x/y scale", True, key="g2_eq_i")
        n = 401
        g = np.linspace(-lim, lim, n)
        X, Y = np.meshgrid(g, g)
        fig = go.Figure()
        ops = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater}
        region = np.ones_like(X, dtype=bool)
        has_region = False
        for i, l in enumerate(lines):
            parts = re.split(r"(<=|>=|<|>|=)", g_norm(l))
            if len(parts) != 3:
                st.warning(f"Write one equation or inequality per line, e.g. x^2 + y^2 = 25. Couldn't read: {l}")
                return
            try:
                lhs, rhs = g_expr(parts[0], ["x", "y"]), g_expr(parts[2], ["x", "y"])
            except Exception as e:
                st.warning(f"Couldn't read **{l}**: {e}")
                return
            H = g_func(lhs - rhs, (GX, GY))(X, Y)
            col = G_COLORS[i % 6]
            if parts[1] in ops:
                has_region = True
                with np.errstate(invalid="ignore"):
                    region &= ops[parts[1]](H, 0) & np.isfinite(H)
            fig.add_trace(go.Contour(x=g, y=g, z=H, contours=dict(start=0, end=0, size=1, coloring="lines"),
                                     colorscale=[[0, col], [1, col]], showscale=False, line=dict(width=3.5,
                                     dash="dash" if parts[1] in ("<", ">") else "solid"),
                                     name=l, showlegend=True, hoverinfo="skip"))
        if has_region:
            fig.add_trace(go.Heatmap(x=g, y=g, z=np.where(region, 1.0, np.nan), showscale=False, hoverinfo="skip",
                                     colorscale=[[0, "rgba(109,40,217,0.25)"], [1, "rgba(109,40,217,0.25)"]],
                                     name="region"))
        g_axes(fig, equal=equal, xr=(-lim, lim), yr=(-lim, lim))
        st.plotly_chart(fig, **WIDE)
        if has_region:
            st.caption("🟪 The shaded part is where **all** your inequalities are true. A dashed edge (< or >) is not "
                       "included; a solid edge (≤ or ≥) is included, just like linear programming.")
        else:
            st.caption("The curve shows every point (x, y) that makes the equation true.")
        g_ai_explain("Implicit curves/regions in the xy-plane: " + "; ".join(lines), f"imp_{'|'.join(lines)}_{lim}")


# ----- 3D surfaces ------------------------------------------------------------ #
def g_critical(expr, xr, yr):
    """Critical points of z = f(x, y), classified with the second-derivative (Hessian) test."""
    fx, fy = sp.diff(expr, GX), sp.diff(expr, GY)
    fxx, fyy, fxy = sp.diff(fx, GX), sp.diff(fy, GY), sp.diff(fx, GY)
    pts = []
    try:
        sols = _GPOOL.submit(sp.solve, [fx, fy], [GX, GY], dict=True).result(timeout=6)
        for s_ in sols:
            if GX in s_ and GY in s_:
                a, b = complex(sp.N(s_[GX])), complex(sp.N(s_[GY]))
                if abs(a.imag) < 1e-9 and abs(b.imag) < 1e-9:
                    pts.append((a.real, b.real))
    except Exception:
        sols = None
    if True:  # also search numerically, so points SymPy misses (e.g. trig surfaces) are found too
        from scipy.optimize import root
        gfun = sp.lambdify((GX, GY), [fx, fy], modules=["numpy"])
        for a0 in np.linspace(xr[0], xr[1], 9):
            for b0 in np.linspace(yr[0], yr[1], 9):
                try:
                    with np.errstate(all="ignore"):
                        r_ = root(lambda v: np.array(gfun(v[0], v[1]), dtype=float), [a0, b0])
                    if r_.success and np.all(np.abs(gfun(*r_.x)) < 1e-7):
                        pts.append(tuple(map(float, r_.x)))
                except Exception:
                    continue
    out = []
    for a, b in pts:
        if not (xr[0] <= a <= xr[1] and yr[0] <= b <= yr[1]):
            continue
        if any(abs(a - p["x"]) < 1e-5 and abs(b - p["y"]) < 1e-5 for p in out):
            continue
        try:
            sub = {GX: a, GY: b}
            A, B, C = float(sp.N(fxx.subs(sub))), float(sp.N(fyy.subs(sub))), float(sp.N(fxy.subs(sub)))
            z = float(sp.N(expr.subs(sub)))
        except Exception:
            continue
        D = A * B - C * C
        kind = ("Local minimum (bowl bottom)" if D > 1e-12 and A > 0 else "Local maximum (hill top)" if D > 1e-12 and A < 0
                else "Saddle point" if D < -1e-12 else "Test fails (D = 0)")
        out.append({"x": a, "y": b, "z": z, "D": D, "Type": kind})
        if len(out) >= 25:
            break
    return out, (fx, fy)


def page_graph_3d():
    st.markdown("Draw a **surface z = f(x, y)**. Drag to rotate, scroll to zoom, double-click to reset.")
    st.session_state.setdefault("g3_text", "x^2 - y^2")
    g_examples(G3_EXAMPLES, "g3_text", "g3_ex")
    text = st.text_input("z = f(x, y)", key="g3_text", help="Use x and y, e.g. sin(sqrt(x^2 + y^2)) or x^2 - y^2")
    c = st.columns(4)
    L = c[0].number_input("x and y from −L to L, L =", value=3.0, min_value=0.1, key="g3_L")
    res = c[1].slider("Detail", 30, 150, 80, 10, key="g3_res")
    cmap = c[2].selectbox("Colours", ["Viridis", "Plasma", "Turbo", "Blues", "RdBu", "Earth"], key="g3_cmap")
    view = c[3].radio("View", ["3D surface", "Contour map", "Both"], key="g3_view")
    o = st.columns(3)
    floor = o[0].checkbox("Contour lines on the floor", True, key="g3_floor")
    crit = o[1].checkbox("📍 Find max, min & saddle points", True, key="g3_crit")
    show_pd = o[2].checkbox("Show ∂f/∂x and ∂f/∂y", False, key="g3_pd")
    try:
        e = g_expr(text, ["x", "y"])
    except Exception as ex_:
        st.warning(f"Couldn't read that: {ex_}")
        return
    g = np.linspace(-L, L, int(res))
    X, Y = np.meshgrid(g, g)
    Z = g_func(e, (GX, GY))(X, Y)
    fin = Z[np.isfinite(Z)]
    if fin.size < 4:
        st.warning("This surface has no real values in this window. Try another range.")
        return
    q1, q2 = np.percentile(fin, [1, 99])
    span = max(q2 - q1, 1e-9)
    Z = np.where((Z < q1 - 2 * span) | (Z > q2 + 2 * span), np.nan, Z)
    points = []
    if crit:
        points, _ = g_critical(e, (-L, L), (-L, L))
    colors = {"Local minimum (bowl bottom)": "#0369A1", "Local maximum (hill top)": "#DC2626",
              "Saddle point": "#F59E0B", "Test fails (D = 0)": "#6B7280"}
    if view in ("3D surface", "Both"):
        fig = go.Figure(go.Surface(x=g, y=g, z=Z, colorscale=cmap, opacity=0.95, colorbar=dict(title="z", len=0.7),
                                   contours=dict(z=dict(show=floor, usecolormap=True, project_z=True, highlightcolor="white"))))
        for p in points:
            fig.add_trace(go.Scatter3d(x=[p["x"]], y=[p["y"]], z=[p["z"]], mode="markers+text", name=p["Type"],
                                       text=[p["Type"].split(" (")[0]], textposition="top center",
                                       marker=dict(size=7, color=colors[p["Type"]], line=dict(color="white", width=2))))
        fig.update_layout(template="plotly_white", height=640, margin=dict(l=0, r=0, t=30, b=0), showlegend=False,
                          scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="cube",
                                     camera=dict(eye=dict(x=1.6, y=1.6, z=1.1))))
        st.plotly_chart(fig, **WIDE)
    if view in ("Contour map", "Both"):
        fig2 = go.Figure(go.Contour(x=g, y=g, z=Z, colorscale=cmap, contours=dict(showlabels=True,
                                    labelfont=dict(size=11, color="white")), colorbar=dict(title="z")))
        for p in points:
            fig2.add_trace(go.Scatter(x=[p["x"]], y=[p["y"]], mode="markers", name=p["Type"],
                                      marker=dict(size=14, color=colors[p["Type"]], line=dict(color="white", width=2),
                                                  symbol="x" if p["Type"].startswith("Saddle") else "circle")))
        g_axes(fig2, height=600, xr=(-L, L), yr=(-L, L))
        fig2.update_xaxes(zeroline=False)
        fig2.update_yaxes(zeroline=False, scaleanchor="x", scaleratio=1, constrain="domain")
        fig2.update_xaxes(constrain="domain")
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, **WIDE)
        st.caption("Each line joins points at the same height z (a level curve), like a hiking map. Lines close "
                   "together = steep; circles around a point = a hill top or a bowl; crossing X shape = a saddle.")
    if show_pd:
        fx, fy = sp.diff(e, GX), sp.diff(e, GY)
        st.latex(rf"\frac{{\partial f}}{{\partial x}} = {sp.latex(sp.simplify(fx))} \qquad "
                 rf"\frac{{\partial f}}{{\partial y}} = {sp.latex(sp.simplify(fy))}")
    if crit:
        if points:
            st.markdown("**📍 Critical points (where ∂f/∂x = 0 and ∂f/∂y = 0)**")
            st.dataframe(pd.DataFrame([{"Point (x, y)": f"({g_nice(p['x'])}, {g_nice(p['y'])})", "z": g_nice(p["z"]),
                                        "D = fxx·fyy − fxy²": f"{p['D']:.4g}", "Type": p["Type"]} for p in points]),
                         hide_index=True, **WIDE)
            st.caption("Second-derivative test: D > 0 and fxx > 0 → minimum · D > 0 and fxx < 0 → maximum · "
                       "D < 0 → saddle · D = 0 → the test can't decide.")
        else:
            st.caption("No critical points found in this window.")
    desc = (f"Surface z = {text} for x, y in [-{L}, {L}]. Critical points: "
            + "; ".join(f"{p['Type']} at ({p['x']:.4g}, {p['y']:.4g}, {p['z']:.4g})" for p in points[:12]))
    g_ai_explain(desc, f"3d_{text}_{L}")


def page_graph():
    page_header('📈 Graphing Calculator', "Number lines, 2D graphs and 3D surfaces, drawn instantly and free. Roots, peaks, crossings, "
               "areas and saddle points are found and marked for you.", style='graph')
    mode = st.radio("What do you want to draw?", ["📏 1D · Number line", "📈 2D · Graphs", "🏔️ 3D · Surface"],
                    horizontal=True, key="graph_mode")
    with st.expander("✍️ How to type equations"):
        st.markdown("| You want | Type |\n|---|---|\n| x² , x³ | `x^2`, `x^3` (or x² x³) |\n| 2·x | `2x` or `2*x` |\n"
                    "| √x | `sqrt(x)` or `√x` |\n| \\|x\\| | `abs(x)` or `|x|` |\n| eˣ , ln x | `e^x`, `ln(x)` |\n"
                    "| sin x | `sin(x)` or `sin x` |\n| π , θ | `pi` or π, `theta` or θ |\n| ≤ ≥ | `<=` `>=` (or ≤ ≥) |")
    if mode.startswith("📏"):
        page_graph_1d()
    elif mode.startswith("📈"):
        page_graph_2d()
    else:
        page_graph_3d()




# --------------------------------------------------------------------------- #
# 📘 Complete guide: everything in one place, with checked answers and a PDF
# --------------------------------------------------------------------------- #
# ---- 📝 Detailed notes: easy-language, well-explained notes for every key topic of the pack ----------------------------
FULL_NOTES_SYSTEM = """[task:full_notes] You are an excellent university maths teacher writing COMPLETE STUDY NOTES for BS Computing
students who find maths hard. Use the student's NOTES as the main source, and add the standard textbook facts the topic
needs (definitions, formulas, properties, theorems, conditions) even when the notes skip them.
For EACH topic in TOPICS write one section. Language: short sentences, everyday words, explain every symbol the first time
it appears, give the intuition before the rules. Be detailed and informative, never vague. Every formula must be correct.
Write all maths in LaTeX inside $...$ (display maths may use $$...$$); matrices as \\begin{bmatrix}...\\end{bmatrix}.
Return JSON:
{"sections": [{
  "heading": "topic name",
  "what_it_is": "2-3 simple sentences: what it is, in plain words",
  "explanation": "a well-explained paragraph of 5-8 sentences: the idea, why it works, an everyday picture or analogy, and how it links to the other topics",
  "definitions": [{"term": "a key word", "meaning": "a precise but simple definition"}],
  "formulas": [{"name": "formula name", "latex": "LaTeX WITHOUT dollar signs", "symbols": "what each symbol means, in one line", "when": "when to use it, one line"}],
  "properties": ["an important property or rule, with a tiny example in $...$ where it helps"],
  "theorems": [{"name": "theorem or result name", "statement": "the exact statement, with conditions", "meaning": "what it means in plain words"}],
  "method": ["step 1 of the standard way to solve a typical question on this topic", "step 2", "..."],
  "example": {"problem": "a typical exam question with numbers", "steps": ["each step with its working in $...$ and a few words saying why"], "answer": "the final answer"},
  "mistakes": ["a common mistake and how to avoid it"],
  "tips": ["an exam tip or memory trick"],
  "remember": "one line to remember"
}]}
Give 2-6 items in every list where the topic allows (use [] for theorems if there are truly none).
Check every number in the example: it is re-checked by a computer algebra system. Never invent studies or statistics."""


def _clean_section(s: dict) -> dict:
    txt = lambda v: str(v or "").strip()
    lst = lambda v: [txt(x) for x in (v or []) if txt(x)] if isinstance(v, list) else ([txt(v)] if txt(v) else [])
    ex = s.get("example") if isinstance(s.get("example"), dict) else {}
    return {
        "heading": txt(s.get("heading")) or "Topic",
        "what_it_is": txt(s.get("what_it_is")),
        "explanation": txt(s.get("explanation")),
        "definitions": [{"term": txt(d.get("term")), "meaning": txt(d.get("meaning"))}
                        for d in (s.get("definitions") or []) if isinstance(d, dict) and txt(d.get("term"))],
        "formulas": [{"name": txt(f.get("name")), "latex": clean_latex(f.get("latex", "")), "symbols": txt(f.get("symbols")),
                      "when": txt(f.get("when"))} for f in (s.get("formulas") or []) if isinstance(f, dict) and txt(f.get("latex"))],
        "properties": lst(s.get("properties")),
        "theorems": [{"name": txt(t.get("name")), "statement": txt(t.get("statement")), "meaning": txt(t.get("meaning"))}
                     for t in (s.get("theorems") or []) if isinstance(t, dict) and txt(t.get("statement"))],
        "method": lst(s.get("method")),
        "example": {"problem": txt(ex.get("problem")), "steps": [step_text(x) for x in (ex.get("steps") or []) if step_text(x)],
                    "answer": txt(ex.get("answer"))},
        "mistakes": lst(s.get("mistakes")),
        "tips": lst(s.get("tips")),
        "remember": txt(s.get("remember")),
    }


def note_topics(pack: dict, limit: int = 9) -> list:
    topics, seen = [], set()
    concepts = [c["term"] for c in pack.get("concepts", [])]
    extra = [f["name"] for f in pack.get("formulas", [])] if len(concepts) < 4 else []
    for t in concepts + extra:
        k = re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
        if k and k not in seen and not any(k in s or s in k for s in seen):
            seen.add(k)
            topics.append(str(t))
    return (topics or [pack.get("title") or "This topic"])[:limit]


def make_full_notes(pack: dict, chunks: list, progress=None) -> list:
    topics = note_topics(pack)
    summary = "\n".join(f"- {s}" for s in pack.get("summary", []))
    sections = []
    groups = [topics[i:i + 3] for i in range(0, len(topics), 3)]
    for gi, group in enumerate(groups):
        if progress:
            progress(gi / len(groups), f"Writing notes: {', '.join(group)}")
        ctx = "\n---\n".join(best_chunks(" ".join(group), chunks, 3))[:7000] if chunks else ""
        user = (f"LECTURE: {pack.get('title', '')}\nSUMMARY OF THE NOTES:\n{summary}\n\nTOPICS: {json.dumps(group)}\n\n"
                f"NOTES:\n{ctx or '(no notes text: use standard textbook content)'}")
        out = llm_json(FULL_NOTES_SYSTEM, user, temperature=0.25, max_tokens=7000)
        for s in out.get("sections") or []:
            if isinstance(s, dict):
                sections.append(_clean_section(s))
    if progress:
        progress(1.0, "Notes ready")
    return sections


NOTE_COLOURS = ["#4F46E5", "#0891B2", "#059669", "#D97706", "#DB2777", "#7C3AED", "#2563EB", "#DC2626", "#0F766E"]


def render_full_notes(sections: list, ver: dict) -> None:
    for i, s in enumerate(sections, 1):
        col = NOTE_COLOURS[(i - 1) % len(NOTE_COLOURS)]
        st.markdown(f"<div style='border-left:6px solid {col};background:{col}12;border-radius:12px;padding:10px 16px;"
                    f"margin:14px 0 6px 0;'><div style='font-size:1.15rem;font-weight:800;color:{col};'>{i}. "
                    f"{html.escape(s['heading'])}</div></div>", unsafe_allow_html=True)
        if s["what_it_is"]:
            st.markdown(f"**What it is.** {fix_math(s['what_it_is'])}")
        if s["explanation"]:
            st.markdown(fix_math(s["explanation"]))
        if s["definitions"]:
            st.markdown("📖 **Definitions**")
            for d in s["definitions"]:
                st.markdown(f"- **{fix_math(d['term'])}:** {fix_math(d['meaning'])}")
        if s["formulas"]:
            st.markdown("📐 **Formulas**")
            for f in s["formulas"]:
                with st.container(border=True):
                    st.markdown(f"**{fix_math(f['name'])}**")
                    show_latex(f["latex"])
                    if f["symbols"]:
                        st.caption(f"Symbols: {f['symbols']}")
                    if f["when"]:
                        st.caption(f"Use it when: {f['when']}")
        if s["properties"]:
            st.markdown("🔑 **Properties and rules**")
            for p in s["properties"]:
                st.markdown(f"- {fix_math(p)}")
        for t in s["theorems"]:
            st.info(f"**🏛️ {fix_math(t['name']) or 'Theorem'}.** {fix_math(t['statement'])}" +
                    (f"\n\n*In plain words:* {fix_math(t['meaning'])}" if t["meaning"] else ""))
        if s["method"]:
            st.markdown("🛠️ **How to solve it, step by step**")
            st.markdown("\n".join(f"{j}. {fix_math(m)}" for j, m in enumerate(s["method"], 1)))
        ex = s["example"]
        if ex["problem"]:
            with st.container(border=True):
                st.markdown(f"✏️ **Worked example.** {fix_math(ex['problem'])}")
                for j, (stp, mk) in enumerate(zip(ex["steps"], step_marks(ex["steps"])), 1):
                    st.markdown(f"{j}. {fix_math(stp)}" + step_mark_md(mk), unsafe_allow_html=True)
                if ex["answer"]:
                    st.success(f"**Answer:** {fix_math(ex['answer'])}")
                if ver.get(f"N{i}"):
                    st.markdown(_badge_html(ver[f"N{i}"]), unsafe_allow_html=True)
        if s["mistakes"]:
            st.markdown("⚠️ **Common mistakes**")
            for m in s["mistakes"]:
                st.markdown(f"- {fix_math(m)}")
        if s["tips"]:
            st.markdown("💡 **Exam tips**")
            for t in s["tips"]:
                st.markdown(f"- {fix_math(t)}")
        if s["remember"]:
            st.warning(f"📌 **Remember:** {fix_math(s['remember'])}")


# ---- Step-by-step arithmetic check: every "... = number" line with only numbers is recomputed by SymPy -------------
def _brace_arg(s: str, i: int):
    """s[i] == '{' -> (content, index after the closing brace)."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return None, len(s)


def _tex_to_py(t: str) -> str | None:
    t = t.strip().strip("$").strip()
    t = re.sub(r"\\(left|right|displaystyle|quad|qquad)\b|\\[,;!]", " ", t)
    if re.search(r"\\(log|text|mathrm|operatorname|binom|sum|prod|int|lim|Phi|bar|hat|begin)\b|[%!,|]", t):
        return None
    t = t.replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\div", "/").replace("−", "-").replace(r"\pi", "(pi)")
    t = re.sub(r"\\[dt]frac", r"\\frac", t)
    for _ in range(40):  # \frac{a}{b} and \sqrt{a}, innermost first
        m = re.search(r"\\frac\s*\{", t)
        m2 = re.search(r"\\sqrt\s*(\[[^\]]*\])?\s*\{", t)
        if not m and not m2:
            break
        if m and (not m2 or m.start() < m2.start()):
            a, k = _brace_arg(t, m.end() - 1)
            k2 = t.find("{", k)
            if a is None or k2 < 0 or t[k:k2].strip():
                return None
            b, k3 = _brace_arg(t, k2)
            if b is None:
                return None
            t = t[:m.start()] + f"(({a})/({b}))" + t[k3:]
        else:
            a, k = _brace_arg(t, m2.end() - 1)
            if a is None:
                return None
            root = m2.group(1)
            t = t[:m2.start()] + (f"(({a})**(1/({root[1:-1]})))" if root else f"sqrt({a})") + t[k:]
    t = re.sub(r"\\(sin|cos|tan|ln|exp)\b", lambda m: {"ln": "log"}.get(m.group(1), m.group(1)), t)
    t = t.replace("{", "(").replace("}", ")").replace("^", "**")
    if "\\" in t or re.search(r"[<>]", t) or re.search(r"[A-DF-Za-df-z]", re.sub(r"(sqrt|sin|cos|tan|log|exp|pi)", "", t)):
        return None  # still has letters -> symbolic, not an arithmetic line
    return t


@functools.lru_cache(maxsize=4096)
def arith_check(tex: str):
    """None if the line is not pure arithmetic; else (ok, computed, stated)."""
    import sympy as sp
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
    s = str(tex or "").strip().strip("$")
    s = re.sub(r"\\approx|≈|\\simeq", "=", s)
    if "=" not in s or re.search(r"\\neq|≠", s):
        return None
    segs = [x.strip() for x in s.split("=")]
    last = segs[-1]
    m = re.fullmatch(r"-?\s*\d+(?:\.\d+)?", last.replace(" ", ""))
    if not m:
        return None
    stated = float(last.replace(" ", ""))
    dec = len(last.split(".")[1]) if "." in last else 0
    tol = max(0.6 * 10 ** (-dec), 0.002 * abs(stated), 1e-9)
    tr = standard_transformations + (implicit_multiplication_application,)
    checked = False
    for seg in segs[:-1]:
        py = _tex_to_py(seg)
        if not py or not re.search(r"[-+*/()]|sqrt|log|sin|cos|exp", py):
            continue
        try:
            v = parse_expr(py, transformations=tr, local_dict={"e": sp.E, "pi": sp.pi})
            if v.free_symbols:
                continue
            val = complex(sp.N(v))
            if abs(val.imag) > 1e-9:
                continue
            val = val.real
        except Exception:
            continue
        checked = True
        if abs(val - stated) > tol:
            return False, val, stated
    return (True, None, stated) if checked else None


def math_segments(text: str) -> list:
    """The $...$ pieces of a sentence (or the whole string if it has no $)."""
    text = str(text or "")
    segs = re.findall(r"\$\$(.+?)\$\$|\$(.+?)\$", text, flags=re.S)
    return [a or b for a, b in segs] if segs else ([text] if "=" in text and not re.search(r"[A-Za-z]{4,}", text) else [])


def step_marks(lines: list) -> list:
    """For each step/line: None (not arithmetic), True (checked OK) or (False, computed, stated)."""
    out = []
    for ln in lines:
        res = [arith_check(seg) for seg in math_segments(ln) if "=" in seg]
        res = [r for r in res if r is not None]
        bad = next((r for r in res if not r[0]), None)
        out.append(bad if bad else (True if res else None))
    return out


def pack_step_lines(pack: dict) -> dict:
    """id -> list of step lines whose arithmetic can be checked (worked examples, notes examples, practice)."""
    out = {}
    for i, e in enumerate(pack.get("examples", []), 1):
        out[f"E{i}"] = ["$" + w + "$" for stp in e.get("steps", []) for w in norm_step(stp)["work"]]
    for i, s in enumerate(pack.get("full_notes") or [], 1):
        out[f"N{i}"] = list((s.get("example") or {}).get("steps") or [])
    for i, q in enumerate(pack.get("more_examples", []), 1):
        out[f"P{i}"] = [step_text(x) for x in q.get("steps", [])]
    return out


def step_summary(pack: dict) -> tuple:
    ok = bad = 0
    for lines in pack_step_lines(pack).values():
        for m in step_marks(lines):
            if m is True:
                ok += 1
            elif m:
                bad += 1
    return ok, bad


def _sig(v: float) -> str:
    return f"{v:.6g}"


def step_mark_md(m) -> str:
    if m is True:
        return " <span style='color:#059669;font-weight:700;font-size:.8rem;'>✓ arithmetic checked</span>"
    if m:
        return (f" <span style='color:#B45309;font-weight:700;font-size:.8rem;'>⚠️ arithmetic: should be ≈ {_sig(m[1])}, "
                f"not {_sig(m[2])}</span>")
    return ""


# ---- Second AI checker: reads the notes like a strict examiner and fixes what it finds ---------------------------
REVIEW_SYSTEM = """[task:review_notes] You are a strict university maths examiner proof-reading study notes before they go to
students. Read every ITEM and find real problems only: a wrong formula, a wrong definition or statement, a wrong condition,
a wrong number or step in a worked example, a wrong final answer, a typo that changes meaning, or a confusing sentence.
Do NOT report style preferences. For each problem give the EXACT wrong text copied character for character from the item
(short: just the wrong part, at most one sentence), and the corrected text that should replace it (same format, LaTeX
inside $...$ where the item uses it).
Return JSON: {"issues": [{"id": "item id", "wrong": "exact text from the item", "correct": "replacement text",
"reason": "short reason in simple words", "severity": "error" | "typo" | "unclear"}]}. Return {"issues": []} if all is correct."""


def _review_targets(pack: dict) -> dict:
    tg = {}
    for i, s in enumerate(pack.get("full_notes") or [], 1):
        tg[f"N{i}"] = s
    for i, e in enumerate(pack.get("examples", []), 1):
        tg[f"E{i}"] = e
    for i, c in enumerate(pack.get("concepts", []), 1):
        tg[f"C{i}"] = c
    for i, f in enumerate(pack.get("formulas", []), 1):
        tg[f"F{i}"] = f
    for i, q in enumerate(pack.get("more_examples", []), 1):
        tg[f"P{i}"] = {k: q.get(k) for k in ("problem", "steps", "answer")}
    return tg


def _replace_in(obj, wrong: str, correct: str):
    """Replace wrong -> correct in the string fields of obj (dict/list) in place. Returns how many fields changed."""
    n = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("verify", "from", "level", "answer_index", "subject"):
                continue
            if isinstance(v, str) and wrong in v:
                obj[k] = v.replace(wrong, correct)
                n += 1
            elif isinstance(v, (dict, list)):
                n += _replace_in(v, wrong, correct)
    elif isinstance(obj, list):
        for j, v in enumerate(obj):
            if isinstance(v, str) and wrong in v:
                obj[j] = v.replace(wrong, correct)
                n += 1
            elif isinstance(v, (dict, list)):
                n += _replace_in(v, wrong, correct)
    return n


def review_pack(pack: dict, progress=None) -> dict:
    targets = _review_targets(pack)
    ids = list(targets)
    batches, cur, size = [], [], 0
    for iid in ids:
        txt = json.dumps(targets[iid], ensure_ascii=False)
        if cur and size + len(txt) > 9000:
            batches.append(cur)
            cur, size = [], 0
        cur.append(iid)
        size += len(txt)
    if cur:
        batches.append(cur)
    issues = []
    for bi, b in enumerate(batches):
        if progress:
            progress(bi / max(len(batches), 1), f"AI examiner reading part {bi + 1} of {len(batches)}…")
        user = f"LECTURE: {pack.get('title', '')}\n\n" + "\n\n".join(
            f"ITEM {iid}:\n{json.dumps(targets[iid], ensure_ascii=False)}" for iid in b)
        try:
            out = llm_json(REVIEW_SYSTEM, user, temperature=0.0, max_tokens=4000, plain=True)
        except Exception:
            continue
        for it in out.get("issues") or []:
            if not isinstance(it, dict):
                continue
            iid, wrong, correct = str(it.get("id", "")).strip(), str(it.get("wrong", "")), str(it.get("correct", ""))
            if iid not in targets or not wrong.strip() or wrong == correct or \
                    any(x["id"] == iid and x["wrong"] == wrong for x in issues):
                continue
            fixed = _replace_in(targets[iid], wrong, correct) > 0
            if iid.startswith("P") and fixed:  # copy practice edits back
                q = pack["more_examples"][int(iid[1:]) - 1]
                q.update(targets[iid])
            issues.append({"id": iid, "wrong": wrong, "correct": correct, "reason": str(it.get("reason", "")),
                           "severity": str(it.get("severity", "error")), "fixed": fixed})
    if progress:
        progress(1.0, "Review done")
    return {"issues": issues, "at": dt.datetime.now().strftime("%d %b %Y, %H:%M")}


_ID_NAMES = {"N": "Detailed notes, topic", "E": "Solved example", "C": "Concept", "F": "Formula", "P": "Practice"}


def render_review(rev: dict) -> None:
    issues = rev.get("issues") or []
    fixed = sum(1 for i in issues if i["fixed"])
    if not issues:
        st.success(f"🧐 **AI examiner review ({rev.get('at', '')}):** no problems found.")
        return
    st.info(f"🧐 **AI examiner review ({rev.get('at', '')}):** found {len(issues)} possible problem(s): "
            f"**{fixed} fixed automatically**, {len(issues) - fixed} for you to check.")
    with st.expander("See what the examiner found"):
        for it in issues:
            where = f"{_ID_NAMES.get(it['id'][0], 'Item')} {it['id'][1:]}"
            st.markdown(f"{'✅ Fixed' if it['fixed'] else '👀 Check'} · **{where}** · *{it['severity']}*: {fix_math(it['reason'])}")
            st.markdown(f"&nbsp;&nbsp;&nbsp;~~{fix_math(it['wrong'])}~~ → {fix_math(it['correct'])}")


VERIFY_PACK_SYSTEM = """[task:verify_pack] You turn worked answers into machine checks. For each numbered ITEM, write ONE
"verify" object (format below) that lets SymPy/SciPy recompute the item's FINAL numerical or symbolic answer, with
"expected" = the answer the item states. If the item is theory, a proof, a definition, or the check would need an
operation that is not in the list, use {"operation": "none"}. Never change the expected answer to make it pass.
For a quiz item, "expected" is the value of the option marked correct.
Return JSON: {"checks": [{"id": "E1", "verify": {...}}]}
VERIFY FORMAT: """ + VERIFY_DOC


def _status_badge(status: str) -> tuple:
    return {"verified": ("✅", "Verified by SymPy/SciPy", "#059669"),
            "mismatch": ("⚠️", "Checker disagrees: review this answer", "#D97706"),
            "computed": ("🧮", "Computed independently", "#2563EB"),
            "skipped": ("ℹ️", "Theory or not auto-checkable", "#64748B")}.get(status, ("ℹ️", "Not checked yet", "#64748B"))


def verify_pack(pack: dict) -> dict:
    """Ask the AI for check specs (examples, concept examples, quiz), then recompute everything with SymPy/SciPy."""
    items = []
    for i, e in enumerate(pack.get("examples", []), 1):
        items.append((f"E{i}", f"Problem: {e['problem']}\nStated answer: {e.get('answer', '')}"))
    for i, c in enumerate(pack.get("concepts", []), 1):
        if c.get("example"):
            items.append((f"C{i}", f"Concept example ({c['term']}): {c['example']}"))
    for i, sec in enumerate(pack.get("full_notes") or [], 1):
        ex = sec.get("example") or {}
        if ex.get("problem") and ex.get("answer"):
            items.append((f"N{i}", f"Problem: {ex['problem']}\nStated answer: {ex['answer']}"))
    for i, q in enumerate(pack.get("quiz", []), 1):
        try:
            right = q["options"][q["answer_index"]]
        except Exception:
            continue
        items.append((f"Q{i}", f"Quiz question: {q['question']}\nOptions: {q['options']}\nMarked correct: {right}"))
    specs = {}
    for start in range(0, len(items), 12):  # small batches keep replies complete
        batch = items[start:start + 12]
        if not batch:
            continue
        user = "\n\n".join(f"ITEM {iid}:\n{txt}" for iid, txt in batch)
        try:
            out = llm_json(VERIFY_PACK_SYSTEM, user, temperature=0.0, max_tokens=5000, plain=True)
            for c in out.get("checks") or []:
                if isinstance(c, dict) and c.get("id"):
                    specs[str(c["id"])] = c.get("verify")
        except Exception:
            continue
    for i, q in enumerate(pack.get("more_examples", []), 1):
        specs[f"P{i}"] = q.get("verify")
    results = {}
    for iid, spec in specs.items():
        status, msg, res = verify(spec if isinstance(spec, dict) else None)
        results[iid] = {"status": status, "msg": msg, "result": res}
    return results


def _badge_html(res: dict | None) -> str:
    icon, label, col = _status_badge((res or {}).get("status", "none"))
    return (f"<span style='display:inline-block;background:{col}1a;color:{col};border:1px solid {col}55;"
            f"border-radius:999px;padding:1px 10px;font-size:.8rem;font-weight:700;'>{icon} {label}</span>")


def _guide_section(n: int, title: str, colour: str) -> None:
    st.markdown(f"<div style='background:linear-gradient(90deg,{colour},{colour}bb);color:#fff;border-radius:12px;"
                f"padding:10px 16px;margin:18px 0 8px 0;font-weight:800;font-size:1.1rem;'>{n}. {html.escape(title)}</div>",
                unsafe_allow_html=True)


def render_complete_guide(pack: dict) -> None:
    st.markdown('<div style="background:linear-gradient(110deg,#1e3a8a,#4f46e5 45%,#0891b2);color:#fff;border-radius:16px;'
                'padding:16px 20px;margin-bottom:10px;"><div style="font-size:1.3rem;font-weight:800;">📘 Complete study guide</div>'
                '<div style="opacity:.92;">Full, easy-language notes for every topic (definitions, formulas, properties, '
                'theorems, methods, worked examples, mistakes and tips), plus the summary, concepts, when to use each method, '
                'solved examples, practice and quiz. Final answers that can be calculated are re-checked by SymPy/SciPy, the arithmetic '
                'of every worked step is recomputed, and an AI examiner proof-reads the rest. Theory cannot be proven by a '
                'computer, so please give it a quick read before sharing. Download it as one PDF.</div></div>', unsafe_allow_html=True)
    import importlib.util as _ilu
    if _ilu.find_spec("matplotlib") is None:
        st.warning("⚠️ **matplotlib is not installed**, so the PDF cannot draw maths (symbols like σ, √ and x̄ would be "
                   "lost). Add the line `matplotlib>=3.7` to **requirements.txt** on GitHub, then reboot the app.")
    ver = pack.get("verification") or {}
    has_notes = bool(pack.get("full_notes"))
    c1, c2, c3 = st.columns([1.4, 1, 1])
    build = c1.button("✨ Write detailed notes + check everything" if not has_notes else "🔁 Rewrite the detailed notes",
                      type="primary", key="cg_notes", **WIDE)
    reverify = c2.button("🔍 Verify answers only" if not ver else "🔁 Verify again", key="cg_verify", **WIDE)
    rereview = c3.button("🧐 AI examiner review" if not pack.get("review") else "🧐 Review again", key="cg_review", **WIDE)
    if build and need_ai():
        chunks = st.session_state.get("study_chunks", [])
        bar = st.progress(0.0, "Reading your notes…")
        try:
            pack["full_notes"] = make_full_notes(pack, chunks, lambda f, m: bar.progress(min(f, 1.0) * 0.7, m))
            missing = [c["term"] for c in pack.get("concepts", [])[:3] if c["term"].lower() not in (pack.get("guides") or {})]
            ctx = "\n---\n".join(chunks[:2])[:5000]
            for j, t in enumerate(missing):
                bar.progress(0.7 + 0.15 * j / max(len(missing), 1), f"Writing 'when to use it' for {t}…")
                pack.setdefault("guides", {})[t.lower()] = make_decision_guide(t, ctx)
            pack["review"] = review_pack(pack, lambda f, m: bar.progress(0.85 + 0.07 * min(f, 1.0), m))
            bar.progress(0.93, "Re-checking answers with SymPy/SciPy…")
            pack["verification"] = ver = verify_pack(pack)
            bar.progress(1.0, "Done")
        except Exception as e:
            st.error(ai_error(e))
        bar.empty()
    elif rereview and need_ai():
        bar = st.progress(0.0, "AI examiner is reading the notes…")
        try:
            pack["review"] = review_pack(pack, lambda f, m: bar.progress(min(f, 1.0), m))
            pack["verification"] = ver = verify_pack(pack)
        except Exception as e:
            st.error(ai_error(e))
        bar.empty()
    elif reverify and need_ai():
        with st.spinner("Turning answers into checks and recomputing them with SymPy/SciPy…"):
            try:
                pack["verification"] = ver = verify_pack(pack)
            except Exception as e:
                st.error(ai_error(e))

    if ver:
        counts = {k: sum(1 for r in ver.values() if r["status"] == k) for k in ("verified", "computed", "mismatch", "skipped")}
        cols = st.columns(4)
        for col, (k, lbl) in zip(cols, [("verified", "Verified"), ("computed", "Computed"), ("mismatch", "Need review"),
                                        ("skipped", "Theory / not checkable")]):
            icon, _, colr = _status_badge(k)
            col.markdown(f"<div style='border-radius:14px;padding:10px 14px;background:{colr}14;border:1px solid {colr}44;'>"
                         f"<div style='font-size:1.6rem;font-weight:800;color:{colr};'>{icon} {counts[k]}</div>"
                         f"<div style='font-size:.85rem;color:{colr};font-weight:600;'>{lbl}</div></div>", unsafe_allow_html=True)
        if counts["mismatch"]:
            st.warning("⚠️ The checker disagrees with some answers. They are marked below: trust the checker's value.")
    else:
        st.caption("Press **✨ Write detailed notes + check everything** (or **Verify answers only**) to re-check final answers.")
    s_ok, s_bad = step_summary(pack)
    if s_ok or s_bad:
        (st.warning if s_bad else st.success)(
            f"🧮 **Step-by-step arithmetic:** {s_ok} worked step(s) recomputed and correct" +
            (f", **{s_bad} with a wrong number** (marked ⚠️ below)." if s_bad else "."))
    if pack.get("review"):
        render_review(pack["review"])
    with st.expander("ℹ️ What exactly is checked?"):
        st.markdown("- ✅ **Final answers** that can be calculated (z, t, probabilities, derivatives, ranks…) are recomputed by SymPy/SciPy.\n"
                    "- 🧮 **Every worked step** with only numbers (like $15/\\sqrt{40} = 2.371$) is recomputed.\n"
                    "- 🧐 **The AI examiner** proof-reads definitions, formulas, theorems and steps, and fixes what it finds.\n"
                    "- ℹ️ **Theory** (definitions, explanations, 'which test to use') cannot be *proven* by a computer: "
                    "the examiner reduces mistakes but a quick human read is still the final check.")

    # 0 detailed notes
    notes = pack.get("full_notes") or []
    _guide_section(1, "Detailed notes", "#4338CA")
    if notes:
        render_full_notes(notes, ver)
    else:
        st.info("Press **✨ Write detailed notes + check everything** to turn your notes into full, easy-to-read notes: "
                "definitions, formulas with every symbol explained, properties, theorems, step-by-step methods, a worked "
                "example, common mistakes and exam tips for each topic.")
    # 1 summary
    _guide_section(2, "Quick summary", "#7C3AED")
    for i, p in enumerate(pack.get("summary", []), 1):
        st.markdown(f"**{i}.** {fix_math(p)}")
    # 2 concepts
    _guide_section(3, "Key concepts", "#DB2777")
    for i, c in enumerate(pack.get("concepts", []), 1):
        st.markdown(f"**{i}. {fix_math(c['term'])}** — {fix_math(c['explanation'])}")
        if c.get("example"):
            st.markdown(f"&nbsp;&nbsp;&nbsp;✏️ *Example:* {fix_math(c['example'])}  " +
                        (_badge_html(ver.get(f"C{i}")) if ver else ""), unsafe_allow_html=True)
    # 3 when to use it
    _guide_section(4, "When to use it", "#0F766E")
    guides = list((pack.get("guides") or {}).values())
    if not guides:
        st.caption("No decision guides yet. The ✨ button above writes them, or use the 🧭 When to use it tab.")
    for g in guides:
        g = normalise_guide(g)
        with st.expander(f"🧭 {g['topic']}", expanded=False):
            render_decision_guide(g)
    # 4 formulas
    _guide_section(5, "Formulas", "#059669")
    for f in pack.get("formulas", []):
        st.markdown(f"**{fix_math(f['name'])}**" + (f" — {fix_math(f['meaning'])}" if f.get("meaning") else ""))
        show_latex(f["latex"])
    # 5 solved examples
    _guide_section(6, "Solved examples", "#2563EB")
    for i, e in enumerate(pack.get("examples", []), 1):
        with st.container(border=True):
            st.markdown(f"**Example {i}.** {fix_math(e['problem'])}" + ("  *(written by MathMate)*" if e.get("from") == "made" else ""))
            for j, stp in enumerate(e.get("steps", []), 1):
                d = norm_step(stp)
                st.markdown(f"**Step {j}{': ' + fix_math(d['title']) if d['title'] else ''}** " + fix_math(d["why"]))
                for w in d["work"]:
                    _work_line(w)
                    mk = step_marks(["$" + w + "$"])[0]
                    if mk is not None:
                        st.markdown(step_mark_md(mk), unsafe_allow_html=True)
            if e.get("answer"):
                st.success(f"**Answer:** {fix_math(e['answer'])}")
            if ver.get(f"E{i}"):
                r = ver[f"E{i}"]
                st.markdown(_badge_html(r), unsafe_allow_html=True)
                if r["status"] in ("mismatch", "computed") and r["result"]:
                    show_latex(r["result"])
    # 6 more practice
    _guide_section(7, "More practice", "#D97706")
    more = pack.get("more_examples", [])
    if not more:
        st.caption("No extra practice yet: use the 🆕 More practice tab.")
    for i, q in enumerate(more, 1):
        with st.container(border=True):
            st.markdown(f"**Practice {i}** ({q.get('level', '')}). {fix_math(q['problem'])}")
            with st.expander("Show solution"):
                lines = [step_text(stp) for stp in q.get("steps", [])]
                for j, (ln, mk) in enumerate(zip(lines, step_marks(lines)), 1):
                    st.markdown(f"{j}. {fix_math(ln)}" + step_mark_md(mk), unsafe_allow_html=True)
                st.success(f"**Answer:** {fix_math(q.get('answer', ''))}")
            if ver.get(f"P{i}"):
                st.markdown(_badge_html(ver[f"P{i}"]), unsafe_allow_html=True)
    # 7 quiz
    _guide_section(8, "Quiz with answers", "#DC2626")
    quiz = pack.get("quiz", [])
    if not quiz:
        st.caption("No quiz in this pack.")
    for i, q in enumerate(quiz, 1):
        st.markdown(f"**Q{i}.** {fix_math(q['question'])}")
        for j, o in enumerate(q["options"]):
            mark = " ✅" if j == q.get("answer_index") else ""
            st.markdown(f"&nbsp;&nbsp;&nbsp;{'ABCD'[j]}. {fix_math(o)}{mark}", unsafe_allow_html=True)
        if q.get("explanation"):
            st.caption(f"Why: {q['explanation']}")
        if ver.get(f"Q{i}"):
            st.markdown(_badge_html(ver[f"Q{i}"]), unsafe_allow_html=True)

    st.divider()
    try:
        pdf = build_guide_pdf(pack)
        st.download_button("📕 Download complete guide (PDF)", pdf,
                           f"{re.sub(r'[^A-Za-z0-9]+', '_', pack.get('title') or 'study_guide')[:50]}_complete_guide.pdf",
                           "application/pdf", type="primary", key="cg_pdf", **WIDE)
    except Exception as e:
        st.error(f"The PDF could not be made: {e}")


# ---- LaTeX for print: formulas as pictures (matplotlib mathtext), inline maths as Unicode text --------------------------
_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
          "theta": "θ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
          "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ",
          "Lambda": "Λ", "Sigma": "Σ", "Phi": "Φ", "Omega": "Ω", "Pi": "Π"}
_SYMS = {"times": "×", "cdot": "·", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠", "approx": "≈",
         "pm": "±", "infty": "∞", "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "leftarrow": "←", "sum": "Σ", "prod": "Π",
         "int": "∫", "partial": "∂", "nabla": "∇", "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "cup": "∪",
         "cap": "∩", "emptyset": "∅", "forall": "∀", "exists": "∃", "sim": "~", "propto": "∝", "ldots": "…", "cdots": "⋯",
         "dots": "…", "mid": "|", "circ": "°", "neg": "¬", "land": "∧", "lor": "∨", "equiv": "≡", "perp": "⊥", "angle": "∠"}
_SUP = str.maketrans("0123456789+-=()nTi", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵀⁱ")
_SUB = str.maketrans("0123456789+-=()aeoxijkn", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓᵢⱼₖₙ")


def latex_to_text(s: str) -> str:
    """A readable plain-text version of a LaTeX expression (for PDF text)."""
    t = str(s or "").strip().strip("$")
    def matrix(m):
        rows = [r.strip() for r in m.group(2).split("\\\\") if r.strip()]
        return "[" + "; ".join("  ".join(c.strip() for c in r.split("&")) for r in rows) + "]"
    t = re.sub(r"\\begin\{(b|p|v)?matrix\}(.*?)\\end\{(b|p|v)?matrix\}", lambda m: matrix(m), t, flags=re.S)
    t = re.sub(r"\\begin\{array\}\{[^}]*\}(.*?)\\end\{array\}", lambda m: "[" + "; ".join(
        "  ".join(c.strip() for c in r.split("&")) for r in m.group(1).split("\\\\") if r.strip()) + "]", t, flags=re.S)
    t = re.sub(r"\\(text|mathrm|mathbf|mathit|operatorname|textbf|boldsymbol)\{([^{}]*)\}", r"\2", t)
    t = re.sub(r"\\(left|right|big|Big|bigg|Bigg)\b\.?", "", t)
    for _ in range(4):
        t = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", lambda m: (m.group(1) if re.fullmatch(r"[\w.]+", m.group(1)) else f"({m.group(1)})")
                   + "/" + (m.group(2) if re.fullmatch(r"[\w.]+", m.group(2)) else f"({m.group(2)})"), t)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", lambda m: "√" + (m.group(1) if len(m.group(1)) == 1 else f"({m.group(1)})"), t)
        t = re.sub(r"\\binom\{([^{}]*)\}\{([^{}]*)\}", r"C(\1, \2)", t)
        t = re.sub(r"\\(bar|overline)\{([^{}]*)\}", lambda m: m.group(2) + "\u0304", t)
        t = re.sub(r"\\hat\{([^{}]*)\}", lambda m: m.group(1) + "\u0302", t)
        t = re.sub(r"\\(vec|mathbf)\{([^{}]*)\}", r"\2", t)
    t = re.sub(r"\^\{([^{}]*)\}", lambda m: m.group(1).translate(_SUP) if all(ch in "0123456789+-=()nTi" for ch in m.group(1)) else "^(" + m.group(1) + ")", t)
    t = re.sub(r"\^([0-9nTi])", lambda m: m.group(1).translate(_SUP), t)
    t = re.sub(r"_\{([^{}]*)\}", lambda m: m.group(1).translate(_SUB) if all(ch in "0123456789+-=()aeoxijkn" for ch in m.group(1)) else "_" + m.group(1), t)
    t = re.sub(r"_([0-9ijkn])", lambda m: m.group(1).translate(_SUB), t)
    t = re.sub(r"\\([A-Za-z]+)", lambda m: _GREEK.get(m.group(1)) or _SYMS.get(m.group(1)) or
               (m.group(1) if m.group(1) in ("sin", "cos", "tan", "log", "ln", "exp", "det", "max", "min", "lim", "rank", "dim") else ""), t)
    t = t.replace("\\,", " ").replace("\\;", " ").replace("\\!", "").replace("\\ ", " ").replace("\\{", "{").replace("\\}", "}")
    t = t.replace("&", " ").replace("\\\\", "; ").replace("{", "").replace("}", "")
    t = re.sub(r"\[\s*\[", "[", re.sub(r"\]\s*\]", "]", t))
    return re.sub(r"\s+", " ", t).strip()


def text_with_math(s: str) -> str:
    """Markdown-ish text with $...$ maths -> plain readable text for the PDF."""
    s = str(s or "")
    s = re.sub(r"\$\$(.+?)\$\$", lambda m: latex_to_text(m.group(1)), s, flags=re.S)
    s = re.sub(r"\$(.+?)\$", lambda m: latex_to_text(m.group(1)), s, flags=re.S)
    s = re.sub(r"\\\((.+?)\\\)", lambda m: latex_to_text(m.group(1)), s, flags=re.S)
    return s.replace("**", "").replace("__", "")


# ---- Print-quality maths: LaTeX -> picture (matplotlib mathtext, Computer Modern), with matrices, aligned lines and cases
_MT_DPI = 220


def _mt_sanitise(t: str) -> str:
    t = str(t or "").strip().strip("$").strip()
    t = re.sub(r"\\(dfrac|tfrac)", r"\\frac", t)
    t = re.sub(r"\\(displaystyle|textstyle|limits|nolimits|nonumber|notag)\b", "", t)
    t = re.sub(r"\\tag\{[^{}]*\}", "", t)
    t = re.sub(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", t)
    t = re.sub(r"\\(text|textrm|textnormal|mbox)\{([^{}]*)\}", lambda m: r"\mathrm{" + m.group(2).replace(" ", r"\ ") + "}", t)
    t = re.sub(r"\\textbf\{([^{}]*)\}", lambda m: r"\mathbf{" + m.group(1).replace(" ", r"\ ") + "}", t)
    t = re.sub(r"\\textit\{([^{}]*)\}", lambda m: r"\mathit{" + m.group(1).replace(" ", r"\ ") + "}", t)
    t = re.sub(r"\\operatorname\*?\{([^{}]*)\}", r"\\mathrm{\1}", t)
    t = re.sub(r"\\(bigl|bigr|Bigl|Bigr|biggl|biggr|big|Big|bigg|Bigg)\b", "", t)
    for a, b in ((r"\lvert", "|"), (r"\rvert", "|"), (r"\lVert", r"\Vert"), (r"\rVert", r"\Vert"), (r"\implies", r"\Rightarrow"),
                 (r"\iff", r"\Leftrightarrow"), (r"\le ", r"\leq "), (r"\ge ", r"\geq "), (r"\dots", r"\ldots"),
                 (r"\mid", "|"), (r"\vert", "|"), (r"\land", r"\wedge"), (r"\lor", r"\vee"), (r"\lnot", r"\neg")):
        t = t.replace(a, b)
    t = re.sub(r"\\(le|ge)(?![a-zA-Z])", lambda m: "\\" + m.group(1) + "q", t)
    t = t.replace("%", r"\%").replace(r"\\%", r"\%")
    t = re.sub(r"\\(bar|hat|tilde|vec|dot|ddot|overline|underline|widehat|widetilde|sqrt|mathbf|mathrm|mathit|mathbb|mathcal)\s*(\\[A-Za-z]+|[A-Za-z0-9])",
               r"\\\1{\2}", t)
    t = re.sub(r"\\[dt]?binom\{([^{}]*)\}\{([^{}]*)\}", r"\\left(\\genfrac{}{}{0}{0}{\1}{\2}\\right)", t)
    return t.strip()


def _display_fracs(t: str) -> str:
    """\\frac -> \\dfrac (full-size) except inside sub/superscripts."""
    out, i, stack, script_next = [], 0, [], False
    while i < len(t):
        ch = t[i]
        if t.startswith(r"\frac", i) and not any(stack):
            out.append(r"\dfrac"); i += 5; continue
        if ch in "^_":
            script_next = True; out.append(ch); i += 1; continue
        if ch == "{":
            stack.append(script_next or (bool(stack) and stack[-1]))
        elif ch == "}" and stack:
            stack.pop()
        script_next = False if ch not in " " else script_next
        out.append(ch); i += 1
    return "".join(out)


def _mt_render(tex: str, size: float):
    """One line of mathtext -> (PIL 'L' alpha image, depth px) or None."""
    import matplotlib
    from matplotlib.mathtext import MathTextParser
    from matplotlib.font_manager import FontProperties
    from PIL import Image as PILImage
    tex = tex.strip()
    if not tex:
        return None
    try:
        with matplotlib.rc_context({"mathtext.fontset": "cm"}):
            r = MathTextParser("agg").parse(f"${tex}$", dpi=_MT_DPI, prop=FontProperties(size=size))
        arr = np.asarray(r.image)
        if arr.size == 0:
            return None
        return PILImage.fromarray(arr.astype("uint8"), "L"), int(round(r.depth))
    except Exception:
        return None


def _mt_plain(text: str, size: float):
    """Fallback: draw text as plain (Unicode) text so something always shows."""
    t = latex_to_text(text)
    t = t.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵀⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓᵢⱼₖₙ", "0123456789+-=()nTi0123456789+-=()aeoxijkn"))
    t = re.sub(r"[^\x20-\x7e\u0391-\u03c9]", "", t)
    t = re.sub(r"([\\{}_^$#&%~])", r"\\\1", t)
    return _mt_render(r"\mathrm{" + t.replace(" ", r"\ ") + "}", size)


def _hcat(parts):
    from PIL import Image as PILImage
    parts = [p for p in parts if p]
    if not parts:
        return None
    above = max(im.size[1] - d for im, d in parts)
    below = max(d for im, d in parts)
    W = sum(im.size[0] for im, _ in parts)
    out = PILImage.new("L", (max(W, 1), max(above + below, 1)), 0)
    x = 0
    for im, d in parts:
        out.paste(im, (x, above - (im.size[1] - d)))
        x += im.size[0]
    return out, below


def _space(px):
    from PIL import Image as PILImage
    return PILImage.new("L", (max(int(px), 1), 1), 0), 0


def _axis(size):  # height of the maths axis above the baseline, in px
    return int(round(size * _MT_DPI / 72 * 0.25))


def _split_cells(body):
    rows = [r for r in re.split(r"\\\\(?:\[[^\]]*\])?", body) if r.strip() and not re.fullmatch(r"\s*\\hline\s*", r)]
    return [[c.replace(r"\hline", "").strip() for c in r.split("&")] for r in rows]


def _grid(rows, size, align="c", colsep=1.0):
    """A grid of rendered cells (list of rows of tex strings) -> (image, depth) centred on the maths axis."""
    from PIL import Image as PILImage
    em = size * _MT_DPI / 72
    cells = [[_mt_line(c, size) or _space(1) for c in r] for r in rows]
    ncol = max(len(r) for r in cells)
    for r in cells:
        r += [_space(1)] * (ncol - len(r))
    cw = [max(r[j][0].size[0] for r in cells) for j in range(ncol)]
    ra = [max(im.size[1] - d for im, d in r) for r in cells]
    rb = [max(d for im, d in r) for r in cells]
    gap_c, gap_r = int(em * colsep), int(em * 0.35)
    W = sum(cw) + gap_c * (ncol - 1)
    H = sum(ra) + sum(rb) + gap_r * (len(cells) - 1)
    out = PILImage.new("L", (max(W, 1), max(H, 1)), 0)
    y = 0
    for i, r in enumerate(cells):
        x = 0
        for j, (im, d) in enumerate(r):
            a = align[j] if j < len(align) else align[-1]
            dx = 0 if a == "l" else (cw[j] - im.size[0] if a == "r" else (cw[j] - im.size[0]) // 2)
            out.paste(im, (x + dx, y + ra[i] - (im.size[1] - d)))
            x += cw[j] + gap_c
        y += ra[i] + rb[i] + gap_r
    return out, H // 2 - _axis(size)


def _bracket(img_d, kind, size):
    """Draw brackets of the given kind ('b', 'p', 'v', 'V', 'B', '{', '') around a grid image."""
    from PIL import Image as PILImage, ImageDraw
    img, d = img_d
    if not kind:
        return img_d
    em = size * _MT_DPI / 72
    lw = max(2, int(em * 0.06))
    pad_y, bw = int(em * 0.18), int(em * 0.35)
    gap = int(em * 0.2)
    H = img.size[1] + 2 * pad_y
    W = img.size[0] + 2 * (bw + gap) if kind != "{" else img.size[0] + bw + gap
    sc = 3  # draw large then shrink, for smooth curves
    big = PILImage.new("L", (W * sc, H * sc), 0)
    dr = ImageDraw.Draw(big)
    def side(x0, flip):
        xs = lambda x: (W * sc - x) if flip else x
        if kind == "b":
            dr.line([(xs(x0 + bw * sc), lw * sc / 2), (xs(x0 + lw * sc / 2), lw * sc / 2), (xs(x0 + lw * sc / 2), H * sc - lw * sc / 2),
                     (xs(x0 + bw * sc), H * sc - lw * sc / 2)], fill=255, width=lw * sc, joint="curve")
        elif kind in ("v", "V"):
            for k in ((0,) if kind == "v" else (0, int(em * 0.15))):
                xx = xs(x0 + bw * sc // 2 + k * sc)
                dr.line([(xx, 0), (xx, H * sc)], fill=255, width=lw * sc)
        elif kind == "p":
            box_ = [x0 + lw * sc, 0, x0 + bw * sc * 2.2, H * sc]
            if flip:
                box_ = [W * sc - box_[2], 0, W * sc - box_[0], H * sc]
            dr.arc(box_, 100 if not flip else -80, 260 if not flip else 80, fill=255, width=lw * sc)
        elif kind in ("B", "{"):
            h, m = H * sc, H * sc / 2
            x1, x2 = x0 + bw * sc * 0.9, x0 + bw * sc * 0.45
            pts = [(x1, 0), (x2, h * 0.08), (x2, m - h * 0.06), (x0 + lw * sc, m), (x2, m + h * 0.06), (x2, h * 0.92), (x1, h)]
            if flip:
                pts = [(W * sc - x, y) for x, y in pts]
            dr.line(pts, fill=255, width=lw * sc, joint="curve")
    side(0, False)
    if kind != "{":
        side(0, True)
    big = big.resize((W, H), PILImage.LANCZOS)
    big.paste(PILImage.fromarray(np.maximum(np.asarray(big.crop((bw + gap, pad_y, bw + gap + img.size[0], pad_y + img.size[1]))),
                                            np.asarray(img))), (bw + gap, pad_y))
    return big, d + pad_y


_ENV = re.compile(r"(?:\\left\s*([\[\(\|\.]|\\\{|\\lbrace|\\Vert|\\\|)\s*)?\\begin\{(bmatrix|pmatrix|vmatrix|Vmatrix|Bmatrix|matrix|smallmatrix|array|cases|aligned|align\*?|gathered|split|eqnarray\*?)\}(\{[^{}]*\})?(.*?)\\end\{\2\}(?:\s*\\right\s*([\]\)\|\.]|\\\}|\\rbrace|\\Vert|\\\|))?", re.S)


def _mt_line(tex: str, size: float, display: bool = False):
    """Render one LaTeX expression (may contain environments) -> (image, depth)."""
    tex = _mt_sanitise(tex)
    if display:
        tex = _display_fracs(tex)
    if not tex:
        return None
    parts, pos = [], 0
    for m in _ENV.finditer(tex):
        before = tex[pos:m.start()]
        if before.strip():
            parts += [_mt_simple(before, size), _space(size * _MT_DPI / 72 * 0.15)]
        lb, env, spec, body = m.group(1), m.group(2), m.group(3) or "", m.group(4)
        rows = _split_cells(body)
        if env in ("cases",):
            g = _grid(rows, size, "ll", 1.2)
            parts.append(_bracket(g, "{", size))
        elif env.startswith(("aligned", "align", "split", "eqnarray")):
            parts.append(_grid([["".join(r[:1])] + ["".join(r[1:])] if len(r) > 1 else r for r in rows], size, "rl", 0.15))
        elif env == "gathered":
            parts.append(_grid([[" ".join(r)] for r in rows], size, "c"))
        else:
            kind = {"bmatrix": "b", "pmatrix": "p", "vmatrix": "v", "Vmatrix": "V", "Bmatrix": "B"}.get(env, "")
            if lb:
                kind = {"[": "b", "(": "p", "|": "v", "\\{": "B", "\\lbrace": "B", "\\Vert": "V", "\\|": "V", ".": ""}.get(lb, kind)
            al = "".join(ch for ch in spec if ch in "lcr") or "c"
            parts.append(_bracket(_grid(rows, size, al, 0.9), kind, size))
        parts.append(_space(size * _MT_DPI / 72 * 0.15))
        pos = m.end()
    rest = tex[pos:]
    if not parts:
        if re.search(r"\\\\", rest):  # several lines without an environment
            return _grid([[r.replace("&", " ")] for r in re.split(r"\\\\", rest) if r.strip()], size, "l")
        return _mt_simple(rest.replace("&", " "), size)
    if rest.strip():
        parts.append(_mt_simple(rest, size))
    return _hcat(parts)


def _mt_simple(tex: str, size: float):
    tex = tex.replace("&", " ").strip()
    if not tex:
        return None
    tex = re.sub(r"\\(left|right)\s*\.", "", tex)
    if tex.count(r"\left") != tex.count(r"\right"):
        tex = re.sub(r"\\(left|right)\b", "", tex)
    return _mt_render(tex, size) or _mt_render(re.sub(r"\\(left|right)\b", "", tex), size) or _mt_plain(tex, size)


@functools.lru_cache(maxsize=1024)
def math_image(tex: str, size: float = 11, colour: str = "#0F172A", display: bool = False):
    """LaTeX -> (PNG bytes, width pt, height pt, depth pt) in Computer Modern; None if nothing could be drawn."""
    from PIL import Image as PILImage
    try:
        r = _mt_line(tex, size, display)
    except Exception:
        r = None
    if not r:
        return None
    alpha, depth = r
    pad = 2
    a = PILImage.new("L", (alpha.size[0] + 2 * pad, alpha.size[1] + 2 * pad), 0)
    a.paste(alpha, (pad, pad))
    rgba = PILImage.new("RGBA", a.size, colour)
    rgba.putalpha(a)
    buf = io.BytesIO()
    rgba.save(buf, "PNG")
    k = 72 / _MT_DPI
    return buf.getvalue(), a.size[0] * k, a.size[1] * k, (depth + pad) * k


def latex_png(tex: str, size: int = 15) -> bytes | None:
    r = math_image(tex, size, display=True)
    return r[0] if r else None


_CHAR_FIX = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " ",
             "\u2007": " ", "\u2008": " ", "\u200a": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u2060": "",
             "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "...",
             "\u2022": "-", "\u2192": "->", "\u2190": "<-", "\u2194": "<->", "\u21d2": "=>", "\u2248": "~", "\u2264": "<=",
             "\u2265": ">=", "\u2260": "!=", "\u00d7": "x", "\u221a": "sqrt ", "\u0304": "-bar", "\u0302": "-hat", "\u2713": "OK", "\u2714": "OK", "\u2717": "X"}


def font_safe(text: str, font_name: str) -> str:
    """Replace characters the PDF font cannot draw (they print as solid boxes) with close look-alikes."""
    import unicodedata
    from reportlab.pdfbase import pdfmetrics
    text = str(text or "")
    try:
        f = pdfmetrics.getFont(font_name)
        cmap = getattr(getattr(f, "face", None), "charToGlyph", None)
    except Exception:
        cmap = None
    has = (lambda ch: ord(ch) in cmap) if cmap else (lambda ch: ch.encode("cp1252", "ignore") != b"")
    out = []
    for ch in text:
        if ch in "\n\t" or ord(ch) < 128 or has(ch):
            out.append(ch)
            continue
        rep = _CHAR_FIX.get(ch)
        if rep is None:
            name = next((k for k, v in {**_GREEK, **_SYMS}.items() if v == ch), None)
            rep = "".join(c for c in unicodedata.normalize("NFKD", ch) if ord(c) < 128 or has(c)) or \
                (name if name else "?")
        out.append(rep)
    return "".join(out)


def build_guide_pdf(pack: dict) -> bytes:
    import tempfile, shutil
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
                                    KeepTogether, PageBreak, HRFlowable)
    from html import escape as _esc

    from reportlab.lib.fonts import addMapping
    REG, BOLD, ITAL = _pdf_fonts()
    for bb, ii, nm in ((0, 0, REG), (1, 0, BOLD), (0, 1, ITAL), (1, 1, BOLD)):
        addMapping(REG, bb, ii, nm)
    tmp = tempfile.mkdtemp(prefix="mm_guide_")

    def esc(t):
        return _esc(font_safe(t, REG))

    def tint(hexcol, k=0.1):
        r_, g_, b_ = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
        return colors.Color(1 - k + k * r_ / 255, 1 - k + k * g_ / 255, 1 - k + k * b_ / 255)
    W = A4[0] - 3.4 * cm
    counter = [0]

    def S(name, size=10.5, font=None, lead=None, **kw):
        return ParagraphStyle(name, fontName=font or REG, fontSize=size, leading=lead or size * 1.42, autoLeading="max", **kw)
    body, small = S("b"), S("s", 9, lead=12)

    _MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)

    def img_tag(tex, size, maxw=None):
        r = math_image(tex, size)
        if not r:
            return esc(latex_to_text(tex))
        png, w, h, d = r
        maxw = maxw or W - 1.2 * cm
        if w > maxw:
            k = maxw / w
            w, h, d = w * k, h * k, d * k
        counter[0] += 1
        path = os.path.join(tmp, f"m{counter[0]}.png")
        with open(path, "wb") as fh:
            fh.write(png)
        return f'<img src="{path}" width="{w:.2f}" height="{h:.2f}" valign="{-d:.2f}"/>'

    _rev = {v: k for k, v in {**_SYMS, **_GREEK}.items() if len(v) == 1 and k not in ("le", "ge", "ne", "to", "dots", "mid", "circ", "land", "lor")}
    _cmap = getattr(getattr(__import__("reportlab.pdfbase.pdfmetrics", fromlist=["x"]).getFont(REG), "face", None), "charToGlyph", None)

    def _drawable(ch):
        return ord(ch) < 128 or (ord(ch) in _cmap if _cmap else ch.encode("cp1252", "ignore") != b"")

    def M(text, size=10.5):
        """Text with $maths$ -> Paragraph markup with the maths drawn as typeset pictures."""
        text = fix_math(str(text or ""))
        # Greek letters and maths signs the text font lacks are drawn as maths instead of vanishing
        parts = re.split(r"(\$\$.+?\$\$|\$.+?\$)", text, flags=re.S)
        text = "".join(p if p.startswith("$") else "".join(f"$\\{_rev[ch]}$" if ch in _rev and not _drawable(ch) else ch for ch in p)
                       for p in parts)
        out, pos = [], 0
        for m in _MATH.finditer(text):
            out.append(_plain(text[pos:m.start()]))
            tex = next(g for g in m.groups() if g is not None)
            out.append(img_tag(tex, size * 1.12))
            pos = m.end()
        out.append(_plain(text[pos:]))
        return "".join(out)

    def _plain(t):
        t = esc(t)
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        return re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)

    def P(text, style=body):
        return Paragraph(M(text, style.fontSize), style)

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont(REG, 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(1.7 * cm, 1.0 * cm, BRAND_FOOTER)
        canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"Page {doc_.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.6 * cm, title=pack.get("title") or "Study guide", author="MathMate AI (Dr Assad Rehman)")

    def formula(tex, size=13, indent=0.6 * cm):
        r = math_image(tex, size, display=True)
        if r:
            png, w, h, _ = r
            if w > W - indent - 6:
                h, w = h * (W - indent - 6) / w, W - indent - 6
            t = Table([[RLImage(io.BytesIO(png), width=w, height=h)]], colWidths=[W - indent])
            t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), indent), ("TOPPADDING", (0, 0), (-1, -1), 3),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("ALIGN", (0, 0), (-1, -1), "LEFT")]))
            return t
        return Paragraph(esc(latex_to_text(tex)), S("fx", 11, font=BOLD, leftIndent=indent))

    sec_no = [0]

    def band(title, colour):
        sec_no[0] += 1
        t = Table([[Paragraph(f"{sec_no[0]}.&nbsp;&nbsp;{esc(title)}", S("bh", 13.5, font=BOLD, textColor=colors.white))]],
                  colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(colour)),
                               ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                               ("LEFTPADDING", (0, 0), (-1, -1), 10)]))
        return [Spacer(1, 10), t, Spacer(1, 6)]

    frame_h = A4[1] - 3.1 * cm

    def box(flows, fill="#F8FAFC", edge="#CBD5E1"):
        """A tinted box; long content is left unboxed (between coloured rules) so it can break across pages."""
        t = Table([[flows]], colWidths=[W])
        try:
            _, h_ = t.wrap(W, frame_h)
        except Exception:
            h_ = frame_h
        if h_ > frame_h * 0.6:
            return [HRFlowable(width="100%", thickness=2, color=colors.HexColor(edge), spaceBefore=2, spaceAfter=4)] + \
                   list(flows) + [HRFlowable(width="100%", thickness=0.6, color=colors.HexColor(edge), spaceBefore=4, spaceAfter=2)]
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)),
                               ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(edge)),
                               ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                               ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        return [KeepTogether([t])]

    def label(txt, colour):
        return Paragraph(f"<font name='{BOLD}' color='{colour}'>{esc(txt)}</font>", S("lb", 10.5, spaceBefore=5, spaceAfter=1, keepWithNext=1))

    def bullets(items, size=10, colour=None):
        style = S("bl", size, leftIndent=12, bulletIndent=2, spaceAfter=1.5)
        return [Paragraph(M(x, size), style, bulletText="•") for x in items]

    ver = pack.get("verification") or {}

    def badge(iid):
        r = ver.get(iid)
        if not r:
            return None
        _, lbl, col = _status_badge(r["status"])
        icon = {"verified": "OK", "mismatch": "!", "computed": "=", "skipped": "i"}.get(r["status"], "•")
        txt = f"<font color='{col}' name='{BOLD}'>[{icon}] {esc(lbl)}</font>"
        if r["status"] in ("mismatch", "computed") and r.get("result"):
            txt += f"<font color='{col}'>: checker's value = </font>" + img_tag(r["result"], 10)
        return Paragraph(txt, S("bg", 9, lead=12, spaceBefore=3))

    def mark_txt(mk):
        if mk is True:
            return " <font size='8' color='#059669'>[OK arithmetic checked]</font>"
        if mk:
            return f" <font size='8' color='#B45309'><b>[! arithmetic: should be about {_sig(mk[1])}, not {_sig(mk[2])}]</b></font>"
        return ""

    story = []
    # ---- cover
    cover = Table([[[Paragraph("MathMate AI · Complete study guide (Dr Assad Rehman)", S("c1", 11, font=BOLD, textColor=colors.HexColor("#E0E7FF"))),
                     Spacer(1, 4),
                     Paragraph(esc(text_with_math(pack.get("title") or "Study guide")), S("c2", 20, font=BOLD, lead=25, textColor=colors.white)),
                     Spacer(1, 4),
                     Paragraph(f"Made {dt.date.today().strftime('%d %B %Y')} · detailed notes, formulas, solved examples, "
                               f"practice and quiz", S("c3", 9.5, textColor=colors.HexColor("#E0E7FF")))]]], colWidths=[W])
    cover.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#4338CA")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 14), ("TOPPADDING", (0, 0), (-1, -1), 14),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 16)]))
    story += [cover, Spacer(1, 8)]
    if ver:
        cells = []
        for k in ("verified", "computed", "mismatch", "skipped"):
            n = sum(1 for r in ver.values() if r["status"] == k)
            _, lbl, col = _status_badge(k)
            cells.append(Paragraph(f"<font name='{BOLD}' size='15' color='{col}'>{n}</font><br/><font size='8' color='{col}'>{esc(lbl)}</font>",
                                   S("vc" + k, 9, lead=16, alignment=TA_CENTER)))
        vt = Table([cells], colWidths=[W / 4] * 4)
        vt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                                ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [Paragraph("Answer check (SymPy / SciPy)", S("vh", 10, font=BOLD)), Spacer(1, 3), vt]
    else:
        story.append(Paragraph("Final answers in this guide have not been re-checked yet (press “Verify” in the app).", small))
    s_ok, s_bad = step_summary(pack)
    rev = pack.get("review") or {}
    lines_ = []
    if s_ok or s_bad:
        lines_.append(f"<b>Worked steps:</b> {s_ok} step(s) recomputed and correct" + (f", <font color='#B45309'><b>{s_bad} with a wrong number (marked)</b></font>" if s_bad else "") + ".")
    if rev:
        n_i, n_f = len(rev.get("issues") or []), sum(1 for i in rev.get("issues") or [] if i.get("fixed"))
        lines_.append("<b>AI examiner review:</b> " + ("no problems found." if not n_i else f"{n_i} possible problem(s) found, {n_f} fixed automatically" +
                      (f", <font color='#B45309'>{n_i - n_f} left for a human check</font>" if n_i - n_f else "") + "."))
    lines_.append("<b>What is checked:</b> final answers that can be calculated are recomputed by SymPy/SciPy; every worked step "
                  "containing only numbers is recomputed; definitions and theory are proof-read by an AI examiner but cannot be "
                  "proven by a computer, so a quick human read is the final check.")
    story += [Spacer(1, 5)] + [Paragraph(x, S("ck", 9, lead=12.5, spaceAfter=2)) for x in lines_]

    notes = pack.get("full_notes") or []
    # ---- contents
    contents = (["Detailed notes: " + ", ".join(s["heading"] for s in notes)] if notes else []) + \
               ["Quick summary", "Key concepts"] + (["When to use it"] if pack.get("guides") else []) + \
               (["Formula sheet"] if pack.get("formulas") or notes else []) + (["Solved examples"] if pack.get("examples") else []) + \
               (["More practice"] if pack.get("more_examples") else []) + (["Quiz and answers"] if pack.get("quiz") else [])
    story += [Spacer(1, 8), Paragraph("Inside this guide", S("ih", 11, font=BOLD, textColor=colors.HexColor("#4338CA")))]
    story += [Paragraph(f"{i}.&nbsp;&nbsp;{M(c, 10)}", S("ic", 10, leftIndent=14, firstLineIndent=-14)) for i, c in enumerate(contents, 1)]

    # ---- 1 detailed notes
    if notes:
        story += band("Detailed notes", "#4338CA")
        for i, s in enumerate(notes, 1):
            col = NOTE_COLOURS[(i - 1) % len(NOTE_COLOURS)]
            head = Table([[Paragraph(f"{i}. {M(s['heading'], 13)}", S("nh", 13, font=BOLD, textColor=colors.HexColor(col)))]],
                         colWidths=[W])
            head.setStyle(TableStyle([("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(col)),
                                      ("BACKGROUND", (0, 0), (-1, -1), tint(col, 0.09)),
                                      ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 5),
                                      ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
            part = [Spacer(1, 8), head, Spacer(1, 4)]
            if s["what_it_is"]:
                part.append(Paragraph(f"<font name='{BOLD}'>What it is.</font> " + M(s["what_it_is"]), body))
            if s["explanation"]:
                part += [Spacer(1, 3), P(s["explanation"])]
            story.append(KeepTogether(part))
            if s["definitions"]:
                story.append(label("Definitions", "#1D4ED8"))
                rows = [[Paragraph(M(d["term"], 10).join(["<b>", "</b>"]), S("dt", 10)), P(d["meaning"], S("dm", 10))]
                        for d in s["definitions"]]
                t = Table(rows, colWidths=[4.2 * cm, W - 4.2 * cm])
                t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EFF6FF")),
                                       ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#BFDBFE")),
                                       ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
                story.append(t)
            if s["formulas"]:
                story.append(label("Formulas", "#047857"))
                for f in s["formulas"]:
                    part = [Paragraph(f"<b>{M(f['name'], 10.5)}</b>", body), formula(f["latex"], 14)]
                    if f["symbols"]:
                        part.append(Paragraph(f"<font color='#475569'><i>Symbols:</i> {M(f['symbols'], 9.5)}</font>", S("fs", 9.5)))
                    if f["when"]:
                        part.append(Paragraph(f"<font color='#475569'><i>Use it when:</i> {M(f['when'], 9.5)}</font>", S("fw", 9.5)))
                    story += box(part, "#ECFDF5", "#6EE7B7") + [Spacer(1, 4)]
            if s["properties"]:
                story += [label("Properties and rules", "#7C3AED")] + bullets(s["properties"])
            for t_ in s["theorems"]:
                part = [Paragraph(f"<font name='{BOLD}' color='#B45309'>Theorem: {M(t_['name'] or 'Result', 10.5)}</font>", body),
                        P(t_["statement"])]
                if t_["meaning"]:
                    part.append(Paragraph(f"<i>In plain words:</i> {M(t_['meaning'], 10)}", S("tm", 10, textColor=colors.HexColor("#78350F"))))
                story += [Spacer(1, 4)] + box(part, "#FFFBEB", "#FCD34D")
            if s["method"]:
                story.append(label("How to solve it, step by step", "#0891B2"))
                story += [Paragraph(M(m, 10), S("mt", 10, leftIndent=16, bulletIndent=2), bulletText=f"{j}.")
                          for j, m in enumerate(s["method"], 1)]
            ex = s["example"]
            if ex["problem"]:
                part = [Paragraph(f"<font name='{BOLD}' color='#1D4ED8'>Worked example.</font> " + M(ex["problem"]), body)]
                part += [Paragraph(M(x, 10) + mark_txt(mk), S("ws", 10, leftIndent=16, bulletIndent=2), bulletText=f"{j}.")
                         for j, (x, mk) in enumerate(zip(ex["steps"], step_marks(ex["steps"])), 1)]
                if ex["answer"]:
                    part.append(Paragraph(f"<font name='{BOLD}' color='#047857'>Answer:</font> " + M(ex["answer"]), body))
                b = badge(f"N{i}")
                if b:
                    part.append(b)
                story += [Spacer(1, 5)] + box(part, "#EFF6FF", "#93C5FD")
            if s["mistakes"]:
                story += [label("Common mistakes", "#DC2626")] + bullets(s["mistakes"])
            if s["tips"]:
                story += [label("Exam tips", "#059669")] + bullets(s["tips"])
            if s["remember"]:
                story += [Spacer(1, 4)] + box([Paragraph("<b>Remember:</b> " + M(s["remember"]), body)], "#FEF9C3", "#FDE047")

    # ---- quick summary + concepts
    story += band("Quick summary", "#7C3AED")
    story += [Paragraph(M(p), S("sm", leftIndent=16, bulletIndent=0), bulletText=f"{i}.") for i, p in enumerate(pack.get("summary", []), 1)]
    story += band("Key concepts", "#DB2777")
    for i, c in enumerate(pack.get("concepts", []), 1):
        part = [Paragraph(f"<font name='{BOLD}'>{i}. {M(c['term'])}</font>", body), P(c.get("explanation", ""))]
        if c.get("example"):
            part.append(Paragraph(f"<i>Example:</i> {M(c['example'], 10)}", S("ce", 10, textColor=colors.HexColor("#065F46"))))
        b = badge(f"C{i}")
        if b:
            part.append(b)
        story += box(part, "#FDF2F8", "#F9A8D4") + [Spacer(1, 5)]

    # ---- when to use it
    guides, seen = [], set()
    for g in (pack.get("guides") or {}).values():
        g = normalise_guide(g)
        if g["topic"].lower() not in seen:
            seen.add(g["topic"].lower())
            guides.append(g)
    if guides:
        story += band("When to use it", "#0F766E")
        for g in guides:
            part = [Paragraph(f"<font name='{BOLD}' size='12'>{esc(g['topic'])}</font>", body), P(g["summary"])]
            for title, items, col in (("When we use it", g["when_used"], "#0891B2"), ("Advantages", g["advantages"], "#059669"),
                                      ("Disadvantages", g["disadvantages"], "#DC2626")):
                if items:
                    part += [label(title, col)] + bullets(items)
            if g["use_when"]:
                part.append(label("Use it when…", "#059669"))
                for u in g["use_when"]:
                    part.append(Paragraph(M(u["condition"], 10) + (f"<br/><font color='#065F46'>Example: {M(u['example'], 10)}</font>"
                                                                    if u["example"] else ""), S("gu", 10, leftIndent=12, bulletIndent=2), bulletText="•"))
            if g["avoid_when"]:
                part.append(label("Don't use it when…", "#D97706"))
                for a in g["avoid_when"]:
                    extra = (f" ({M(a['why'], 10)})" if a["why"] else "") + (f" → <b>{M(a['alternative'], 10)}</b>" if a["alternative"] else "")
                    part.append(Paragraph(M(a["situation"], 10) + extra + (f"<br/><font color='#92400E'>Example: {M(a['example'], 10)}</font>"
                                                                           if a["example"] else ""), S("ga", 10, leftIndent=12, bulletIndent=2), bulletText="•"))
            ck = g["checklist"]
            part.append(Paragraph(f"<font name='{BOLD}' color='#059669'>Use if:</font> {M(ck['use_if'], 10)}<br/>"
                                  f"<font name='{BOLD}' color='#DC2626'>Avoid if:</font> {M(ck['avoid_if'], 10)}<br/>"
                                  f"<font name='{BOLD}' color='#2563EB'>Try instead:</font> {M(ck['try_instead'], 10)}", S("gc", 10, spaceBefore=4)))
            story += box(part, "#F0FDFA", "#5EEAD4") + [Spacer(1, 6)]

    # ---- formula sheet (pack formulas + any from the notes not already there)
    fl, seen_f = [], set()
    for f in list(pack.get("formulas", [])) + [f for s in notes for f in s["formulas"]]:
        key = re.sub(r"\s+", "", f.get("latex", ""))
        if key and key not in seen_f:
            seen_f.add(key)
            fl.append(f)
    if fl:
        story += band("Formula sheet", "#059669")
        rows = [[Paragraph(f"<b>{M(f['name'], 10)}</b><br/><font size='8.5' color='#475569'>{M(f.get('meaning') or f.get('symbols') or '', 8.5)}</font>",
                           S("fn", 10)), formula(f["latex"], 13, 0)] for f in fl]
        ft = Table(rows, colWidths=[5.4 * cm, W - 5.4 * cm])
        ft.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F0FDF4")]),
                                ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#CBD5E1")),
                                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story.append(ft)

    # ---- solved examples
    if pack.get("examples"):
        story += band("Solved examples", "#2563EB")
        for i, e in enumerate(pack["examples"], 1):
            part = [Paragraph(f"<font name='{BOLD}' color='#1D4ED8'>Example {i}.</font> " + M(e["problem"]), body)]
            for k, lbl in (("given", "Given"), ("find", "To find"), ("concept", "Concept")):
                if e.get(k):
                    part.append(Paragraph(f"<b>{lbl}:</b> " + M(e[k], 10), S("g" + k, 10)))
            for j, stp in enumerate(e.get("steps", []), 1):
                d = norm_step(stp)
                part.append(Paragraph(f"<font name='{BOLD}'>Step {j}" + (f": {M(d['title'], 10)}" if d["title"] else "") +
                                      "</font> " + M(d["why"], 10), S("st", 10, spaceBefore=3)))
                for w in d["work"]:
                    part.append(formula(w, 12.5))
                    mk = step_marks(["$" + w + "$"])[0]
                    if mk is not None:
                        part.append(Paragraph(mark_txt(mk), S("mk", 8, leftIndent=0.6 * cm, lead=10)))
            if e.get("answer"):
                part.append(Paragraph(f"<font name='{BOLD}' color='#047857'>Answer:</font> " + M(e["answer"]), body))
            b = badge(f"E{i}")
            if b:
                part.append(b)
            story += box(part, "#EFF6FF", "#93C5FD") + [Spacer(1, 6)]

    # ---- more practice
    if pack.get("more_examples"):
        story += band("More practice", "#D97706")
        for i, q in enumerate(pack["more_examples"], 1):
            part = [Paragraph(f"<font name='{BOLD}' color='#B45309'>Practice {i}</font> ({esc(str(q.get('level', '')))}). " + M(q["problem"]), body)]
            plines = [step_text(stp) for stp in q.get("steps", [])]
            part += [Paragraph(M(x, 10) + mark_txt(mk), S("ps", 10, leftIndent=16, bulletIndent=2), bulletText=f"{j}.")
                     for j, (x, mk) in enumerate(zip(plines, step_marks(plines)), 1)]
            part.append(Paragraph(f"<font name='{BOLD}' color='#047857'>Answer:</font> " + M(q.get("answer", "")), body))
            b = badge(f"P{i}")
            if b:
                part.append(b)
            story += box(part, "#FFFBEB", "#FCD34D") + [Spacer(1, 6)]

    # ---- quiz + answers
    if pack.get("quiz"):
        story += band("Quiz", "#DC2626")
        for i, q in enumerate(pack["quiz"], 1):
            part = [Paragraph(f"<font name='{BOLD}'>Q{i}.</font> " + M(q["question"]), body)]
            part += [Paragraph(f"{'ABCD'[j]}.&nbsp;&nbsp;" + M(o, 10), S("qo", 10, leftIndent=14)) for j, o in enumerate(q["options"][:4])]
            story.append(KeepTogether(part + [Spacer(1, 5)]))
        story += [PageBreak(), Paragraph("Quiz answers", S("qa", 13, font=BOLD, textColor=colors.HexColor("#DC2626"))), Spacer(1, 4)]
        for i, q in enumerate(pack["quiz"], 1):
            try:
                right = f"{'ABCD'[q['answer_index']]}. " + M(q["options"][q["answer_index"]], 10)
            except Exception:
                right = "—"
            line = f"<font name='{BOLD}'>Q{i}:</font> {right}"
            if q.get("explanation"):
                line += f"<br/><font size='9' color='#475569'>{M(q['explanation'], 9)}</font>"
            story.append(Paragraph(line, S("qk", 10, leftIndent=10)))
            b = badge(f"Q{i}")
            if b:
                story.append(b)
            story.append(Spacer(1, 4))
    story += closing_credit()
    try:
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 🗂️ Assessment Generator: assignments, quizzes and projects in the NUML format
# --------------------------------------------------------------------------- #
NUML_LOGO_B64 = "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"

ASSESS_DEPTS = {  # short name: (department line, faculty)
    "BSCS": ("COMPUTER SCIENCE", "ENGINEERING & COMPUTING"),
    "BSSE": ("SOFTWARE ENGINEERING", "ENGINEERING & COMPUTING"),
    "Applied Psychology": ("APPLIED PSYCHOLOGY", "SOCIAL SCIENCES"),
    "English": ("ENGLISH", "ENGLISH STUDIES"),
    "BBA": ("BUSINESS ADMINISTRATION", "MANAGEMENT SCIENCES"),
}
ASSESS_CONTEXT = {
    "BSCS": "computer science: algorithms, data, networks, graphics, machine learning, software systems",
    "BSSE": "software engineering: software metrics, testing, project effort, performance data, system design",
    "Applied Psychology": "psychology: experiments, survey and questionnaire scores, reaction times, clinical and social data",
    "English": "English studies: text and corpus data, word frequencies, reading scores, language surveys, linguistics",
    "BBA": "business: sales, prices, costs, profit, marketing surveys, finance and supply chains",
}
ASSESS_COURSES = {
    "Linear Algebra (SELA-203)": {
        "code": "SELA-203", "title": "Linear Algebra",
        "clos": [("CLO-1", "Solve a system of linear equations using Matrices", "C3 (Apply)"),
                 ("CLO-2", "Apply the basic knowledge of vector spaces, eigenvalue and eigenvectors", "C3 (Apply)"),
                 ("CLO-3", "Solve a system of linear equations using different methods", "C3 (Apply)")],
        "weeks": [
            ("CLO-1", "System of linear equations, matrix form of a linear system"),
            ("CLO-1", "Gaussian elimination, Gauss-Jordan method, consistent and inconsistent systems"),
            ("CLO-1", "Homogeneous systems, linear combinations, applications: traffic flow, electric circuits"),
            ("CLO-1", "Determinants: geometric meaning, properties, Cramer's rule"),
            ("CLO-2", "Cofactor method for the inverse; vectors in the plane and in Rn; vector form of a line"),
            ("CLO-2", "Matrix transformations, domain and range, inverse of a matrix"),
            ("CLO-2", "Vector spaces, subspaces, spanning sets, null and column spaces, basis and dimension"),
            ("CLO-2", "Eigenvalues and eigenvectors: computing them and their properties"),
            ("CLO-3", "Diagonalization, inner product, cross product"),
            ("CLO-3", "Gram-Schmidt process, QR decomposition, least squares vector and error"),
            ("CLO-3", "Orthogonal matrices, Hessenberg's theorem, Schur's theorem"),
            ("CLO-3", "Elimination matrix, Ax = b by LU decomposition, the power method"),
            ("CLO-3", "Singular value decomposition (SVD)"),
        ],
        # from the course outline: A1/Q1 -> CLO-1, A2/Q2 -> CLO-2, A3/Q3 -> CLO-3
        "map": {1: ["CLO-1"], 2: ["CLO-2"], 3: ["CLO-3"], 4: ["CLO-3"]},
        "project_clos": ["CLO-2", "CLO-3"],
    },
    "Statistics and Probability (MTSP-303)": {
        "code": "MTSP-303", "title": "Statistics and Probability",
        "clos": [("CLO-1", "Explain fundamental concepts related to probability and statistics and graphical representation", "C2 (Comprehension)"),
                 ("CLO-2", "Solve problems by using probability formulas and probability distributions", "C3 (Application)"),
                 ("CLO-3", "Apply basic statistical techniques such as regression, curve fitting to engineering data", "C3 (Application)")],
        "weeks": [
            ("CLO-1", "Descriptive and inferential statistics, population and sample, types of variables, data collection"),
            ("CLO-1", "Central tendency, dispersion, quartiles; dot plot, stem-and-leaf, box-and-whisker plot"),
            ("CLO-2", "Sets, Venn diagrams, counting sample points, sample space and events"),
            ("CLO-2", "Probability axioms, conditional probability, independent events, additive and product rules, Bayes' rule"),
            ("CLO-2", "Random variables, expectation, variance, linear combinations, Chebyshev's theorem"),
            ("CLO-2", "Binomial and Poisson distributions"),
            ("CLO-2", "Normal and standard normal distribution"),
            ("CLO-2", "Random sampling, sampling distribution of means, Central Limit Theorem"),
            ("CLO-3", "Linear regression with matrices, least squares and the fitted model"),
            ("CLO-3", "Multiple linear regression, coefficient of correlation"),
            ("CLO-2", "Tests of hypotheses, P-values, significance level"),
            ("CLO-2", "Sampling distribution of S², chi-squared and t-distributions"),
        ],
        "map": {1: ["CLO-1", "CLO-2"], 2: ["CLO-2", "CLO-3"], 3: ["CLO-3"], 4: ["CLO-2", "CLO-3"]},
        "project_clos": ["CLO-3"],
        "split": 8,  # topics before the midterm (weeks 1-8) vs after
    },
    "Other course (type your own)": None,
}
ASSESS_LEVELS = ["Excellent", "Good", "Satisfactory", "Needs improvement"]
ORDINALS = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}

ASSESS_SYSTEM = """[task:assessment] You are an experienced university examiner in Pakistan writing ORIGINAL assessments
for undergraduate students. Write in clear, simple academic English.
OUTPUT TEXT RULE: the result is printed in Word and PDF, so NEVER use LaTeX, $ signs or markdown. Write maths in plain
Unicode: x², x³, √x, ∫, Σ, ≤, ≥, ≠, →, ∞, θ, λ, μ, σ, ρ, χ², α, β, x̄, P(A|B), fractions as (a+b)/c. Put every matrix in
"matrices" (each entry a string), and refer to it by name in the question text; never type a matrix inside the text.
Make every question:
- clearly mapped to ONE of the given CLOs, at that CLO's Bloom level;
- built only on the given TOPICS, with complete data (all numbers needed);
- set in the DEPARTMENT's context (real-looking situations from that field);
- original: not copied from textbooks. If PERSONALISE is yes, include at least one question whose data uses the
  student's roll number (e.g. "let k = last digit of your roll number"), so every student's answer is different.
Marks of all questions add up exactly to TOTAL MARKS. The rubric rows' marks add up exactly to TOTAL MARKS.
Rubric: 3-5 criteria matched to the CLOs (e.g. method, accuracy, interpretation, presentation), each with a clear,
measurable descriptor for every level (Excellent, Good, Satisfactory, Needs improvement) that says what the student did.
Return JSON:
{"title": "short title of the task",
 "intro": "1-2 sentences telling students what the task is about (optional)",
 "questions": [{"text": "the full question, plain Unicode", "matrices": [{"name": "A", "rows": [["1","2"],["3","4"]]}],
                "options": ["(only for MCQs) 4 options, no letters"], "marks": 2, "clo": "CLO-1", "bloom": "C3 Apply",
                "answer": "model answer / key steps for the teacher, plain Unicode"}],
 "project": {"objective": "...", "tasks": ["..."], "deliverables": ["..."], "data": "what data to use or collect",
             "group": "group size and roles", "milestones": ["week: what is due"]},
 "rubric": [{"criterion": "...", "clo": "CLO-1", "marks": 4, "levels": ["Excellent ...", "Good ...", "Satisfactory ...", "Needs improvement ..."]}]}
For an Assignment or Quiz, "project" is {}. For a Project, "questions" holds 0-2 short guiding questions."""


def _fit_marks(items: list, total: float, key: str = "marks") -> None:
    """Scale marks so they add up exactly to total (keeps halves for small totals)."""
    if not items or total <= 0:
        return
    vals = []
    for it in items:
        try:
            vals.append(max(0.0, float(it.get(key) or 0)))
        except (TypeError, ValueError):
            vals.append(0.0)
    s_ = sum(vals) or len(vals)
    if not sum(vals):
        vals = [1.0] * len(vals)
    step = 0.5 if total <= 20 else 1.0
    scaled = [round(v * total / s_ / step) * step for v in vals]
    scaled = [max(step, v) for v in scaled]
    diff = round((total - sum(scaled)) / step)
    order = sorted(range(len(scaled)), key=lambda i: -scaled[i])
    k = 0
    while diff != 0 and order:
        i = order[k % len(order)]
        if diff > 0:
            scaled[i] += step; diff -= 1
        elif scaled[i] > step:
            scaled[i] -= step; diff += 1
        k += 1
        if k > 1000:
            break
    for it, v in zip(items, scaled):
        it[key] = int(v) if float(v).is_integer() else v


def _mk(v) -> str:
    return str(int(v)) if float(v).is_integer() else str(v)


def generate_assessment(cfg_: dict) -> dict:
    clo_text = "\n".join(f"{c[0]}: {c[1]} [{c[2]}]" for c in cfg_["clos"])
    kind = cfg_["kind"]
    shape = {
        "Assignment": f"{cfg_['n_questions']} questions (long, multi-part problems allowed)",
        "Quiz": f"{cfg_['n_questions']} questions: {cfg_['quiz_style']}",
        "Project": "a semester project brief (objective, tasks, deliverables, data, group, milestones)",
    }[kind]
    user = (f"TYPE: {kind} no. {cfg_['number']}\nCOURSE: {cfg_['course_title']} ({cfg_['course_code']})\n"
            f"DEPARTMENT: {cfg_['dept']} — context: {ASSESS_CONTEXT[cfg_['dept']]}\n"
            f"CLOs to assess:\n{clo_text}\nTOPICS:\n- " + "\n- ".join(cfg_["topics"]) +
            f"\nSHAPE: {shape}\nDIFFICULTY: {cfg_['difficulty']}\nTOTAL MARKS: {_mk(cfg_['total'])}\n"
            f"PERSONALISE: {'yes' if cfg_['personalise'] else 'no'}\n"
            f"Extra teacher notes: {cfg_.get('notes') or 'none'}")
    out = llm_json(ASSESS_SYSTEM, user, temperature=0.6, max_tokens=7000, plain=True)
    qs = []
    for q in out.get("questions") or []:
        if not isinstance(q, dict) or not str(q.get("text", "")).strip():
            continue
        mats = []
        for m in q.get("matrices") or []:
            if isinstance(m, dict) and isinstance(m.get("rows"), list) and m["rows"]:
                rows = [[str(x) for x in r] if isinstance(r, list) else [str(r)] for r in m["rows"]]
                mats.append({"name": str(m.get("name") or ""), "rows": rows})
        qs.append({"text": str(q["text"]).replace("$", ""), "matrices": mats,
                   "options": [str(o) for o in (q.get("options") or []) if str(o).strip()],
                   "marks": q.get("marks", 1), "clo": str(q.get("clo") or ""), "bloom": str(q.get("bloom") or ""),
                   "answer": str(q.get("answer") or "").replace("$", "")})
    rub = []
    for r in out.get("rubric") or []:
        if isinstance(r, dict) and str(r.get("criterion", "")).strip():
            lv = [str(x) for x in (r.get("levels") or [])][:4]
            lv += [""] * (4 - len(lv))
            rub.append({"criterion": str(r["criterion"]), "clo": str(r.get("clo") or ""), "marks": r.get("marks", 1), "levels": lv})
    proj = out.get("project") if isinstance(out.get("project"), dict) else {}
    if kind != "Project":
        _fit_marks(qs, cfg_["total"])
    _fit_marks(rub, cfg_["total"])
    if not qs and kind != "Project":
        raise ValueError("The AI returned no questions. Please try again.")
    return {"title": str(out.get("title") or ""), "intro": str(out.get("intro") or "").replace("$", ""),
            "questions": qs, "project": proj, "rubric": rub}


def _heading_label(kind: str, number: int) -> str:
    return {"Assignment": f"ASSIGNMENT NO: {number}", "Quiz": f"QUIZ NO: {number}", "Project": f"SEMESTER PROJECT NO: {number}"}[kind]


def _info_rows(h: dict) -> list:
    return [("Faculty", h["faculty"], "Department", h["department"]),
            ("Course Code", h["code"], "Course Title", h["title"]),
            ("Submission Date", h["date"], "Time", h["time"]),
            ("Instructor Name", h["instructor"], "Total Marks", h["total"]),
            ("Class Session", h["session"], "Semester", h["semester"])]


def _roman(n: int) -> str:
    return ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][n - 1] if 1 <= n <= 10 else str(n)


def build_assessment_docx(h: dict, a: dict, kind: str, number: int, key: bool) -> bytes:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor, Cm
    import base64 as _b64

    FONT = "Bookman Old Style"
    doc = Document()
    for sec in doc.sections:
        fp = sec.footer.paragraphs[0]
        fp.alignment = 1
        fr = fp.add_run(BRAND_FOOTER + "  ·  Page ")
        fr.font.size, fr.font.color.rgb = Pt(8.5), RGBColor(0x55, 0x55, 0x55)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        r_ = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "17")
        rpr.append(sz)
        r_.append(rpr)
        t_ = OxmlElement("w:t")
        t_.text = "1"
        r_.append(t_)
        fld.append(r_)
        fp._p.append(fld)
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.top_margin = sec.bottom_margin = Cm(1.6)
        sec.left_margin = sec.right_margin = Cm(1.8)
    st_ = doc.styles["Normal"]
    st_.font.name = FONT
    st_.font.size = Pt(11.5)
    st_.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    def run(p, text, size=None, bold=False, color=None, underline=False, italic=False):
        r = p.add_run(text)
        r.font.name = FONT
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        if size:
            r.font.size = Pt(size)
        r.bold, r.underline, r.italic = bold, underline, italic
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
        return r

    def para(align=None, before=0, after=2):
        p = doc.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        if align:
            p.alignment = align
        return p

    def borders(table, on=True):
        tbl = table._tbl
        tblPr = tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single" if on else "nil")
            e.set(qn("w:sz"), "6"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
            b.append(e)
        tblPr.append(b)

    def fixed(table, widths):
        """Fixed layout + exact column widths (Word otherwise stretches tables)."""
        table.autofit = False
        tblPr = table._tbl.tblPr
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(w.twips if hasattr(w, "twips") else w / 635 for w in widths))))
        tw.set(qn("w:type"), "dxa")
        for old in tblPr.findall(qn("w:tblW")):
            tblPr.remove(old)
        tblPr.append(tw)
        grid = table._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w / 635)))
        for row in table.rows:
            for c, w in zip(row.cells, widths):
                c.width = w

    def shade(cell, hex_):
        tcPr = cell._tc.get_or_add_tcPr()
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_)
        tcPr.append(sh)

    def cell_text(cell, text, bold=False, size=11, align=None, color=None):
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        if align:
            p.alignment = align
        run(p, str(text), size=size, bold=bold, color=color)

    # ---- letterhead
    head = doc.add_table(rows=1, cols=2)
    borders(head, False)
    fixed(head, [Cm(3.3), Cm(14.1)])
    c0, c1 = head.rows[0].cells
    p = c0.paragraphs[0]
    p.add_run().add_picture(io.BytesIO(_b64.b64decode(NUML_LOGO_B64)), width=Cm(3.0))
    lines = [("NATIONAL UNIVERSITY OF MODERN LANGUAGES", 14, "808080"),
             (h["campus"], 13, "F2C94C"),
             (f"DEPARTMENT OF {h['department']}", 13, "8497B0")]
    c1.text = ""
    for i, (t, sz, col) in enumerate(lines):
        pp = c1.paragraphs[0] if i == 0 else c1.add_paragraph()
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pp.paragraph_format.space_after = Pt(2)
        if i == 0:
            pp.paragraph_format.space_before = Pt(14)
        run(pp, t, size=sz, bold=True, color=col)
    rule = para(after=6)
    pPr = rule._p.get_or_add_pPr()
    pb = OxmlElement("w:pBdr"); bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "8"); bot.set(qn("w:space"), "1"); bot.set(qn("w:color"), "A6A6A6")
    pb.append(bot); pPr.append(pb)

    # ---- title + info table
    run(para(WD_ALIGN_PARAGRAPH.CENTER, before=8, after=8), _heading_label(kind, number), size=16, bold=True, underline=True)
    info = doc.add_table(rows=5, cols=4)
    borders(info, True)
    info.alignment = WD_TABLE_ALIGNMENT.CENTER
    fixed(info, [Cm(3.6), Cm(5.8), Cm(2.9), Cm(5.1)])
    for r, row in enumerate(_info_rows(h)):
        for c, val in enumerate(row):
            cell_text(info.rows[r].cells[c], val, bold=(c in (1, 3)), size=11)

    # ---- instructions
    run(para(before=10, after=2), "Instructions:", size=13, bold=True)
    for i, ins in enumerate(h["instructions"], 1):
        p = para(after=1)
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.7)
        run(p, f"{_roman(i)}.   {ins}", size=11)

    if a.get("title") or a.get("intro"):
        p = para(before=10, after=2)
        if a.get("title"):
            run(p, a["title"], size=12.5, bold=True, color="1F3864")
        if a.get("intro"):
            run(para(after=4), a["intro"], size=11, italic=True)

    # ---- project brief
    pj = a.get("project") or {}
    if kind == "Project" and pj:
        def block(title, items):
            if not items:
                return
            run(para(before=8, after=2), title, size=12, bold=True, color="1F3864")
            for it in (items if isinstance(items, list) else [items]):
                p = para(after=1)
                p.paragraph_format.left_indent = Cm(0.6)
                run(p, f"•  {it}", size=11)
        block("Objective", pj.get("objective"))
        block("Tasks", pj.get("tasks"))
        block("Data", pj.get("data"))
        block("Deliverables", pj.get("deliverables"))
        block("Group", pj.get("group"))
        block("Milestones", pj.get("milestones"))

    # ---- questions
    if a["questions"]:
        run(para(before=10, after=4), "Guiding questions" if kind == "Project" else "Questions", size=13, bold=True)
    for i, q in enumerate(a["questions"], 1):
        p = para(before=6, after=2)
        run(p, f"Q{i}.  ", size=11.5, bold=True)
        run(p, q["text"], size=11.5)
        for m in q["matrices"]:
            mp = para(after=0)
            mp.paragraph_format.left_indent = Cm(1.0)
            run(mp, f"{m['name']} =" if m["name"] else "", size=11.5, bold=True)
            ncol = max(len(r) for r in m["rows"])
            t = doc.add_table(rows=len(m["rows"]), cols=ncol)
            t.alignment = WD_TABLE_ALIGNMENT.LEFT
            tblPr = t._tbl.tblPr
            ind = OxmlElement("w:tblInd"); ind.set(qn("w:w"), str(int(Cm(2.2) / 635))); ind.set(qn("w:type"), "dxa")
            tblPr.append(ind)
            bd = OxmlElement("w:tblBorders")
            for edge in ("left", "right"):
                e = OxmlElement(f"w:{edge}")
                e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "12"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
                bd.append(e)
            tblPr.append(bd)
            fixed(t, [Cm(1.3)] * ncol)
            for ri, row in enumerate(m["rows"]):
                for ci in range(ncol):
                    cell_text(t.rows[ri].cells[ci], row[ci] if ci < len(row) else "", size=11.5, align=WD_ALIGN_PARAGRAPH.CENTER)
        for oi, o in enumerate(q["options"]):
            op = para(after=0)
            op.paragraph_format.left_indent = Cm(1.0)
            run(op, f"({'abcdefgh'[oi]})  {o}", size=11)
        tag = para(WD_ALIGN_PARAGRAPH.RIGHT, after=2)
        meta = "[" if kind == "Project" else f"[{_mk(q['marks'])} mark{'s' if float(q['marks']) != 1 else ''}  ·  "
        meta = meta.replace("[  ·  ", "[")
        meta += "  ·  ".join(x for x in (q["clo"], q["bloom"]) if x) + "]"
        run(tag, meta, size=9.5, italic=True, color="595959")

    # ---- rubric
    if a["rubric"]:
        brk = para(before=4)
        brk.add_run().add_break(WD_BREAK.PAGE)
        run(para(WD_ALIGN_PARAGRAPH.CENTER, after=6), "ASSESSMENT RUBRIC", size=14, bold=True, underline=True)
        run(para(WD_ALIGN_PARAGRAPH.CENTER, after=8), f"{h['title']}  ·  {_heading_label(kind, number).title()}  ·  Total marks: {h['total']}", size=10.5, italic=True)
        cols = ["Criterion", "CLO"] + ASSESS_LEVELS + ["Marks"]
        t = doc.add_table(rows=1, cols=len(cols))
        borders(t, True)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        wids = [Cm(3.0), Cm(1.6), Cm(2.6), Cm(2.6), Cm(2.6), Cm(2.6), Cm(1.6)]
        fills = ["1F3864", "1F3864", "2E7D32", "1565C0", "EF6C00", "C62828", "1F3864"]
        for c, name in enumerate(cols):
            cell = t.rows[0].cells[c]
            shade(cell, fills[c])
            cell_text(cell, name, bold=True, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER, color="FFFFFF")
        for r in a["rubric"]:
            cells = t.add_row().cells
            vals = [r["criterion"], r["clo"]] + r["levels"] + [_mk(r["marks"])]
            for c, v in enumerate(vals):
                cell_text(cells[c], v, bold=(c == 0), size=9.5,
                          align=WD_ALIGN_PARAGRAPH.CENTER if c in (1, 6) else None)
        fixed(t, wids)
        tot = t.add_row().cells
        merged = tot[0].merge(tot[5])
        cell_text(merged, "Total", bold=True, size=10, align=WD_ALIGN_PARAGRAPH.RIGHT)
        cell_text(tot[6], _mk(sum(float(r["marks"]) for r in a["rubric"])), bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
        cl = para(before=8)
        run(cl, "CLOs assessed:  ", size=10, bold=True)
        run(cl, ";  ".join(f"{c[0]}: {c[1]}" for c in h["clos"]), size=10)

    # ---- answer key
    if key and any(q["answer"] for q in a["questions"]):
        brk = para()
        brk.add_run().add_break(WD_BREAK.PAGE)
        run(para(WD_ALIGN_PARAGRAPH.CENTER, after=8), "ANSWER KEY (teacher copy, do not distribute)", size=13, bold=True, color="C62828")
        for i, q in enumerate(a["questions"], 1):
            p = para(before=4, after=2)
            run(p, f"Q{i}.  ", bold=True)
            run(p, q["answer"] or "—", size=11)

    p = para(before=16, after=0)
    p.alignment = 1
    run(p, BRAND_CLOSING, bold=True, size=10)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def _pdf_fonts() -> tuple:
    """Register a Unicode serif font for the PDF (DejaVu Serif, else Tinos); returns (regular, bold, italic)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import tempfile as _tf
    sets = [("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf")]
    try:  # matplotlib ships the same DejaVu fonts, so the PDF has full maths symbols wherever matplotlib is installed
        import matplotlib as _mpl
        _d = os.path.join(os.path.dirname(_mpl.__file__), "mpl-data", "fonts", "ttf")
        sets.append(tuple(os.path.join(_d, n) for n in ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf")))
    except Exception:
        pass
    folder = os.path.join(_tf.gettempdir(), "mm_fonts")
    base = "https://raw.githubusercontent.com/google/fonts/main/apache/tinos/"
    tinos = tuple(os.path.join(folder, n) for n in ("Tinos-Regular.ttf", "Tinos-Bold.ttf", "Tinos-Italic.ttf"))
    if not any(all(os.path.exists(p) for p in st_) for st_ in sets) and not all(os.path.exists(p) for p in tinos):
        try:
            import requests as _rq
            os.makedirs(folder, exist_ok=True)
            for pth in tinos:
                r = _rq.get(base + os.path.basename(pth), timeout=20)
                if r.ok and r.content[:4] in (b"\x00\x01\x00\x00", b"true"):
                    open(pth, "wb").write(r.content)
        except Exception:
            pass
    sets.append(tinos)
    for reg, bold, ital in sets:
        if all(os.path.exists(p) for p in (reg, bold, ital)):
            try:
                pdfmetrics.registerFont(TTFont("MMSerif", reg))
                pdfmetrics.registerFont(TTFont("MMSerif-Bold", bold))
                pdfmetrics.registerFont(TTFont("MMSerif-Italic", ital))
                return "MMSerif", "MMSerif-Bold", "MMSerif-Italic"
            except Exception:
                continue
    return "Times-Roman", "Times-Bold", "Times-Italic"


def build_assessment_pdf(h: dict, a: dict, kind: str, number: int, key: bool) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
                                    PageBreak, KeepTogether, HRFlowable)
    import base64 as _b64
    from html import escape as esc

    REG, BOLD, ITAL = _pdf_fonts()
    S = lambda name, **kw: ParagraphStyle(name, fontName=kw.pop("font", REG), fontSize=kw.pop("size", 11),
                                          leading=kw.pop("leading", None) or kw.get("fs", 11) * 1.3 + 3, **kw)
    body = S("b", size=11, leading=15)
    small = S("s", size=9.5, leading=12)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title=_heading_label(kind, number).title(), author=h["instructor"])
    W = A4[0] - 3.6 * cm
    story = []

    logo = RLImage(io.BytesIO(_b64.b64decode(NUML_LOGO_B64)), width=3.0 * cm, height=3.0 * cm)
    lines = [Paragraph("NATIONAL UNIVERSITY OF MODERN LANGUAGES", S("h1", font=BOLD, size=13.2, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#808080"))),
             Paragraph(esc(h["campus"]), S("h2", font=BOLD, size=12, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#E0B43A"))),
             Paragraph(esc(f"DEPARTMENT OF {h['department']}"), S("h3", font=BOLD, size=12.5, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#8497B0")))]
    lh = Table([[logo, lines]], colWidths=[3.3 * cm, W - 3.3 * cm])
    lh.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [lh, HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#A6A6A6"), spaceBefore=4, spaceAfter=10)]
    story.append(Paragraph(f"<u>{esc(_heading_label(kind, number))}</u>", S("t", font=BOLD, size=15, leading=20, alignment=TA_CENTER)))
    story.append(Spacer(1, 8))
    lab = S("lab", size=10.5, leading=13)
    rows = [[Paragraph(esc(r[0]), lab), Paragraph(esc(str(r[1])), S("v", font=BOLD, size=10.5, leading=13)),
             Paragraph(esc(r[2]), lab), Paragraph(esc(str(r[3])), S("v2", font=BOLD, size=10.5, leading=13))] for r in _info_rows(h)]
    info = Table(rows, colWidths=[3.5 * cm, 5.9 * cm, 2.8 * cm, W - 12.2 * cm])
    info.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.6, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [info, Spacer(1, 10), Paragraph("Instructions:", S("i", font=BOLD, size=12.5, leading=16))]
    for i, ins in enumerate(h["instructions"], 1):
        story.append(Paragraph(f"{_roman(i)}.&nbsp;&nbsp;&nbsp;{esc(ins)}", S(f"in{i}", size=10.5, leading=14, leftIndent=26, firstLineIndent=-18)))
    if a.get("title"):
        story += [Spacer(1, 8), Paragraph(esc(a["title"]), S("tt", font=BOLD, size=12.5, leading=16, textColor=colors.HexColor("#1F3864")))]
    if a.get("intro"):
        story.append(Paragraph(esc(a["intro"]), S("ii", font=ITAL, size=10.5, leading=14)))

    pj = a.get("project") or {}
    if kind == "Project" and pj:
        for title, items in (("Objective", pj.get("objective")), ("Tasks", pj.get("tasks")), ("Data", pj.get("data")),
                             ("Deliverables", pj.get("deliverables")), ("Group", pj.get("group")), ("Milestones", pj.get("milestones"))):
            if not items:
                continue
            story += [Spacer(1, 6), Paragraph(title, S("pt" + title, font=BOLD, size=12, leading=15, textColor=colors.HexColor("#1F3864")))]
            for it in (items if isinstance(items, list) else [items]):
                story.append(Paragraph("•&nbsp;&nbsp;" + esc(str(it)), S("pi", size=10.5, leading=14, leftIndent=14)))

    if a["questions"]:
        story += [Spacer(1, 10), Paragraph("Guiding questions" if kind == "Project" else "Questions", S("qh", font=BOLD, size=12.5, leading=16))]
    for i, q in enumerate(a["questions"], 1):
        part = [Spacer(1, 5), Paragraph(f"<font name='{BOLD}'>Q{i}.</font>&nbsp;&nbsp;{esc(q['text'])}", body)]
        for m in q["matrices"]:
            ncol = max(len(r) for r in m["rows"])
            data = [[r[c] if c < len(r) else "" for c in range(ncol)] for r in m["rows"]]
            mt = Table(data, colWidths=[1.3 * cm] * ncol)
            mt.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), REG), ("FONTSIZE", (0, 0), (-1, -1), 11),
                                    ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LINEBEFORE", (0, 0), (0, -1), 1.2, colors.black),
                                    ("LINEAFTER", (-1, 0), (-1, -1), 1.2, colors.black)]))
            name = Paragraph(f"<font name='{BOLD}'>{esc(m['name'])} =</font>" if m["name"] else "", body)
            row = Table([[name, mt]], colWidths=[2.6 * cm, None])
            row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (0, 0), 28)]))
            part += [Spacer(1, 3), row]
        for oi, o in enumerate(q["options"]):
            part.append(Paragraph(f"({'abcdefgh'[oi]})&nbsp;&nbsp;{esc(o)}", S("o", size=10.5, leading=14, leftIndent=28)))
        bits = ([] if kind == "Project" else [f"{_mk(q['marks'])} mark{'s' if float(q['marks']) != 1 else ''}"]) + \
               [x for x in (q["clo"], q["bloom"]) if x]
        meta = "[" + " · ".join(bits) + "]"
        part.append(Paragraph(esc(meta), S("m", font=ITAL, size=9, leading=11, alignment=TA_RIGHT, textColor=colors.HexColor("#595959"))))
        story.append(KeepTogether(part))

    if a["rubric"]:
        story += [PageBreak(), Paragraph("<u>ASSESSMENT RUBRIC</u>", S("rh", font=BOLD, size=14, leading=18, alignment=TA_CENTER)),
                  Paragraph(esc(f"{h['title']} · {_heading_label(kind, number).title()} · Total marks: {h['total']}"),
                            S("rs", font=ITAL, size=10, leading=13, alignment=TA_CENTER)), Spacer(1, 8)]
        hdr = ["Criterion", "CLO"] + ASSESS_LEVELS + ["Marks"]
        wh = ParagraphStyle("wh", fontName=BOLD, fontSize=9, leading=11, textColor=colors.white, alignment=TA_CENTER)
        cell = ParagraphStyle("c", fontName=REG, fontSize=8.5, leading=10.5)
        cellb = ParagraphStyle("cb", fontName=BOLD, fontSize=8.5, leading=10.5)
        data = [[Paragraph(x, wh) for x in hdr]]
        for r in a["rubric"]:
            data.append([Paragraph(esc(r["criterion"]), cellb), Paragraph(esc(r["clo"]), cell)] +
                        [Paragraph(esc(x), cell) for x in r["levels"]] + [Paragraph(_mk(r["marks"]), cellb)])
        data.append([Paragraph("Total", cellb), "", "", "", "", "", Paragraph(_mk(sum(float(r["marks"]) for r in a["rubric"])), cellb)])
        cw = [2.9 * cm, 1.55 * cm] + [(W - 6.0 * cm) / 4] * 4 + [1.55 * cm]
        rt = Table(data, colWidths=cw, repeatRows=1)
        fills = ["#1F3864", "#1F3864", "#2E7D32", "#1565C0", "#EF6C00", "#C62828", "#1F3864"]
        style = [("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("SPAN", (0, -1), (5, -1)), ("ALIGN", (0, -1), (5, -1), "RIGHT"),
                 ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F2F2F2"))]
        style += [("BACKGROUND", (c, 0), (c, 0), colors.HexColor(f)) for c, f in enumerate(fills)]
        rt.setStyle(TableStyle(style))
        story += [rt, Spacer(1, 8), Paragraph("<font name='%s'>CLOs assessed:</font> %s" % (BOLD, esc(";  ".join(f"{c[0]}: {c[1]}" for c in h["clos"]))), small)]

    if key and any(q["answer"] for q in a["questions"]):
        story += [PageBreak(), Paragraph("ANSWER KEY (teacher copy, do not distribute)", S("ak", font=BOLD, size=13, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#C62828"))), Spacer(1, 6)]
        for i, q in enumerate(a["questions"], 1):
            story.append(Paragraph(f"<font name='{BOLD}'>Q{i}.</font>&nbsp;&nbsp;{esc(q['answer'] or '—')}", body))
            story.append(Spacer(1, 4))
    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont(REG, 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(A4[0] / 2, 0.8 * cm, f"{BRAND_FOOTER}  ·  Page {doc_.page}")
        canvas.restoreState()

    story += closing_credit()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def page_assessment():
    page_header("🗂️ Assessment Generator", "Make an **assignment**, **quiz** or **semester project** for BSCS, BSSE, Applied "
                "Psychology, English or BBA, mapped to your CLOs, with a marking rubric, in the NUML format. Download it as "
                "Word or PDF.", style="assess")
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("What do you want to make?", ["Assignment", "Quiz", "Project"], horizontal=True, key="as_kind")
    dept = c2.selectbox("Department", list(ASSESS_DEPTS), index=1, key="as_dept")
    number = c3.selectbox(f"Which {kind.lower()}?", [1, 2, 3, 4], format_func=lambda n: f"{ORDINALS[n]} {kind.lower()}",
                          key="as_num")

    course_name = st.selectbox("Course", list(ASSESS_COURSES), key="as_course")
    course = ASSESS_COURSES[course_name]
    if course is None:
        o1, o2 = st.columns([2, 1])
        c_title = o1.text_input("Course title", placeholder="e.g. Business Statistics", key="as_ctitle")
        c_code = o2.text_input("Course code", placeholder="e.g. BBA-215", key="as_ccode")
        clo_raw = st.text_area("CLOs (one per line, e.g. “CLO-1: Explain … | C2”)", height=90, key="as_clos_raw",
                               placeholder="CLO-1: Describe data using graphs and summary measures | C2\nCLO-2: Apply probability rules to business problems | C3")
        topic_raw = st.text_area("Topics to cover (one per line)", height=90, key="as_topics_raw")
        all_clos = []
        for line in clo_raw.splitlines():
            if line.strip():
                head, _, lvl = line.partition("|")
                cid, _, txt_ = head.partition(":")
                if not txt_:
                    cid, txt_ = f"CLO-{len(all_clos) + 1}", head
                all_clos.append((cid.strip(), txt_.strip(), lvl.strip() or "C3 (Apply)"))
        if not all_clos:
            all_clos = [("CLO-1", "Course learning outcome (type yours above)", "C3 (Apply)")]
        chosen_ids = st.multiselect("CLOs to assess", [c[0] for c in all_clos], default=[c[0] for c in all_clos][:2], key="as_clo_pick_o")
        topics = [t.strip() for t in topic_raw.splitlines() if t.strip()]
        c_title = c_title or "Course"
    else:
        c_title, c_code = course["title"], course["code"]
        all_clos = course["clos"]
        default_ids = course["project_clos"] if kind == "Project" else course["map"].get(number, ["CLO-1"])
        chosen_ids = st.multiselect("CLOs to assess (from the course outline)", [c[0] for c in all_clos], default=default_ids,
                                    format_func=lambda cid: next(f"{c[0]}: {c[1]}" for c in all_clos if c[0] == cid),
                                    key=f"as_clo_pick_{course_name}_{kind}_{number}")
        weeks = course["weeks"]
        if kind == "Project":
            default_topics = [w[1] for w in weeks if w[0] in chosen_ids]
        elif "split" in course:  # stats: 1st = before midterm, 2nd = after
            before, after = weeks[:course["split"]], weeks[course["split"]:]
            pool = before if number == 1 else after if number == 2 else weeks
            default_topics = [w[1] for w in pool if w[0] in chosen_ids] or [w[1] for w in pool]
        else:
            default_topics = [w[1] for w in weeks if w[0] in chosen_ids]
        topics = st.multiselect("Topics (from the weekly plan)", [w[1] for w in weeks], default=default_topics,
                                key=f"as_topics_{course_name}_{kind}_{number}_{'-'.join(chosen_ids)}")
    clos = [c for c in all_clos if c[0] in chosen_ids] or all_clos[:1]

    s1, s2, s3, s4 = st.columns(4)
    default_total = {"Assignment": 10, "Quiz": 10, "Project": 20}[kind]
    total = s1.number_input("Total marks", 1, 100, default_total, key=f"as_total_{kind}")
    nq = s2.number_input("Questions", 1, 25, {"Assignment": 4, "Quiz": 5, "Project": 2}[kind], key=f"as_nq_{kind}",
                         disabled=kind == "Project")
    difficulty = s3.selectbox("Difficulty", ["Easy", "Medium", "Exam level (hard)"], index=1, key="as_diff")
    quiz_style = s4.selectbox("Quiz type", ["Mixed: MCQs + short questions", "Only MCQs", "Only short questions"],
                              key="as_qstyle", disabled=kind != "Quiz")
    k1, k2 = st.columns(2)
    personalise = k1.checkbox("Personalise with roll number (stops copy-paste)", value=kind == "Assignment", key=f"as_pers_{kind}")
    with_key = k2.checkbox("Add answer key (teacher copy, last page)", value=False, key="as_key")
    notes = st.text_input("Extra notes for the AI (optional)", placeholder="e.g. include one real-life application; avoid proofs",
                          key="as_notes")

    dept_line, faculty = ASSESS_DEPTS[dept]
    default_ins = ["Please don't copy-paste the assignment. Copy-paste causes zero marks.",
                   "Submit your assignment in hard format in the given time frame."]
    if kind == "Quiz":
        default_ins = ["Attempt all questions. Mobile phones and notes are not allowed.",
                       "Write your answers clearly; show working for numerical questions."]
    if kind == "Project":
        default_ins = ["Work in the given groups. Every member must contribute and present.",
                       "Copied or AI-written work will get zero marks.",
                       "Submit the report in hard and soft form and present in the given week."]
    with st.expander("📝 Header details (as they will print)", expanded=False):
        h1, h2 = st.columns(2)
        faculty = h1.text_input("Faculty", faculty, key=f"as_fac_{dept}")
        dept_line = h2.text_input("Department", dept_line, key=f"as_dline_{dept}")
        campus = h1.text_input("Campus line", "MIRPUR AJ&K CAMPUS", key="as_campus")
        c_code = h2.text_input("Course code", c_code, key=f"as_code_{course_name}")
        c_title = h1.text_input("Course title", c_title, key=f"as_title_{course_name}")
        due = h2.date_input("Submission date", dt.date.today() + dt.timedelta(days=7 if kind != "Quiz" else 0), key=f"as_due_{kind}")
        time_txt = h1.text_input("Time", {"Assignment": "Before class", "Quiz": "20 minutes", "Project": "—"}[kind], key=f"as_time_{kind}")
        instructor = h2.text_input("Instructor name", "Dr Assad Rehman", key="as_instr")
        session_ = h1.text_input("Class session", "", placeholder="e.g. 2024-2028", key="as_session")
        semester = h2.text_input("Semester", "", placeholder="e.g. 3rd", key="as_sem")
        ins_raw = st.text_area("Instructions (one per line)", "\n".join(default_ins), height=90, key=f"as_ins_{kind}")
    header = {"faculty": faculty.upper(), "department": dept_line.upper(), "campus": campus.upper(), "code": c_code,
              "title": c_title, "date": due.strftime("%d %B %Y"), "time": time_txt, "instructor": instructor,
              "total": _mk(total), "session": session_, "semester": semester,
              "instructions": [x.strip() for x in ins_raw.splitlines() if x.strip()], "clos": clos}

    if st.button(f"✨ Generate {ORDINALS[number]} {kind.lower()} + rubric", type="primary", disabled=not topics,
                 key="as_go") and need_ai():
        with st.spinner(f"Writing the {kind.lower()} and its rubric…"):
            try:
                st.session_state.assess = {
                    "data": generate_assessment(dict(kind=kind, number=number, dept=dept, course_title=c_title,
                                                     course_code=c_code, clos=clos, topics=topics, n_questions=int(nq),
                                                     quiz_style=quiz_style, difficulty=difficulty, total=float(total),
                                                     personalise=personalise, notes=notes)),
                    "kind": kind, "number": number}
            except Exception as e:
                st.error(ai_error(e))
    if not topics:
        st.caption("Pick or type at least one topic.")

    res = st.session_state.get("assess")
    if not res:
        st.info("Choose the options above and press **Generate**. You can edit the header details before downloading.")
        return
    a, kind_r, num_r = res["data"], res["kind"], res["number"]
    st.markdown(f"### {_heading_label(kind_r, num_r)}" + (f" · {a['title']}" if a.get("title") else ""))
    if a.get("intro"):
        st.caption(a["intro"])
    pj = a.get("project") or {}
    if kind_r == "Project" and pj:
        for title, items in (("🎯 Objective", pj.get("objective")), ("🛠️ Tasks", pj.get("tasks")), ("📊 Data", pj.get("data")),
                             ("📦 Deliverables", pj.get("deliverables")), ("👥 Group", pj.get("group")), ("🗓️ Milestones", pj.get("milestones"))):
            if items:
                st.markdown(f"**{title}**")
                for it in (items if isinstance(items, list) else [items]):
                    st.markdown(f"- {it}")
    colours = ["#4f46e5", "#0891b2", "#db2777", "#059669", "#d97706", "#2563eb"]
    for i, q in enumerate(a["questions"], 1):
        with st.container(border=True):
            st.markdown(f"<span style='background:{colours[(i - 1) % 6]};color:#fff;border-radius:999px;padding:2px 12px;"
                        f"font-weight:700;'>Q{i}</span>&nbsp; <span style='color:#64748b;font-size:.9rem;'>"
                        + html.escape(" · ".join(([] if kind_r == "Project" else [f"{_mk(q['marks'])} marks"]) +
                                                 [x for x in (q["clo"], q["bloom"]) if x])) + "</span>", unsafe_allow_html=True)
            st.markdown(q["text"].replace("*", "\\*"))
            for m in q["matrices"]:
                body = r" \\ ".join(" & ".join(r) for r in m["rows"])
                st.latex(f"{m['name']} = " + r"\begin{bmatrix}" + body + r"\end{bmatrix}" if m["name"] else r"\begin{bmatrix}" + body + r"\end{bmatrix}")
            for oi, o in enumerate(q["options"]):
                st.markdown(f"({'abcdefgh'[oi]}) {o}")
            if with_key and q["answer"]:
                with st.expander("🔑 Answer key"):
                    st.markdown(q["answer"])
    if a["rubric"]:
        st.markdown("#### 🧾 Rubric")
        st.dataframe(pd.DataFrame([{"Criterion": r["criterion"], "CLO": r["clo"], **dict(zip(ASSESS_LEVELS, r["levels"])),
                                    "Marks": _mk(r["marks"])} for r in a["rubric"]]), hide_index=True, **WIDE)
        st.caption(f"Rubric total: {_mk(sum(float(r['marks']) for r in a['rubric']))} · Question total: "
                   f"{_mk(sum(float(q['marks']) for q in a['questions']))}" if a["questions"] and kind_r != "Project" else "")
    fname = f"{kind_r}_{num_r}_{re.sub(r'[^A-Za-z0-9]+', '_', header['title'])}_{dept}".replace("__", "_")
    d1, d2 = st.columns(2)
    try:
        d1.download_button("📄 Download Word (.docx)", build_assessment_docx(header, a, kind_r, num_r, with_key), f"{fname}.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document", key="as_dl_docx", **WIDE)
    except Exception as e:
        d1.error(f"Word file could not be made: {e}")
    try:
        d2.download_button("📕 Download PDF", build_assessment_pdf(header, a, kind_r, num_r, with_key), f"{fname}.pdf",
                           "application/pdf", key="as_dl_pdf", **WIDE)
    except Exception as e:
        d2.error(f"PDF could not be made: {e}")
    st.caption("Tip: change the header details above (date, session, semester), and the downloads update straight away.")


ROUTES = {"🏠 Home": page_home, "📂 Study Pack": page_study_pack, "🧮 Solver": page_solver,
          "📈 Graphing Calculator": page_graph,
          "📐 Cheat Sheet": page_cheatsheet, "🎲 Probability Lab": page_probability, "📋 Stat Tables": page_tables,
          "📊 Stats Lab": page_stats_lab, "📝 Exam Mode": page_exam, "📅 Exam Planner": page_planner,
          "🗂️ Assessment Generator": page_assessment}
ROUTES[page]()
st.sidebar.caption("Made with Streamlit · Groq · SymPy · SciPy — all free.")
