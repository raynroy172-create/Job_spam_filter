

import html
import os
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse

import joblib
import streamlit as st

import detector

st.set_page_config(
    page_title="Worth Applying? · Job Posting Checker",
    page_icon="🧭",
    layout="centered",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "fake_job_detector_pipeline.joblib"

SCAM_EXAMPLE = (
    "Urgently hiring Data Science Intern! Immediate joining, no interview required. "
    "Earn ₹25,000/month working from home with no experience. "
    "Pay a Rs 999 refundable registration fee to confirm your seat and receive your offer kit. "
    "Apply via forms.gle/xyz123 or send your details to hr.interns2026@gmail.com."
)

GENUINE_EXAMPLE = (
    "Software Engineering Intern — Backend Platform\n"
    "We're looking for a summer intern comfortable with Python, SQL, and Git to join our "
    "payments engineering team. Over 12 weeks you'll pair with a mentor, contribute to "
    "internal APIs, and participate in weekly code reviews.\n"
    "Location: Hybrid (Bengaluru). Monthly stipend provided. "
    "We never charge any fee to apply or interview. "
    "Please submit your resume directly through our company careers page."
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg: #FAF8F5;
    --surface: #FFFFFF;
    --surface-subtle: #F3EFE9;
    --border: #E6E0D6;
    --border-strong: #D6CEC1;
    --ink: #1F1D1A;
    --ink-muted: #666057;
    --ink-soft: #8A8378;
    --accent: #2C514C;
    --accent-hover: #213E3A;
    --good-bg: #EEF6F1;
    --good-border: #C5E0D0;
    --good-ink: #1D5639;
    --risk-bg: #FCEDEA;
    --risk-border: #EBC3BC;
    --risk-ink: #972B20;
}

/* Base app shell */
.stApp {
    background-color: var(--bg);
    color: var(--ink);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Hide default Streamlit chrome for a cleaner standalone feel */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

.block-container {
    max-width: 680px;
    padding-top: 3rem;
    padding-bottom: 3.5rem;
}

/* Hero / Header */
.hero {
    margin-bottom: 1.8rem;
}
.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.65rem;
}
.eyebrow-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: var(--accent);
    display: inline-block;
}
.hero h1 {
    font-family: 'Fraunces', Georgia, 'Times New Roman', serif;
    font-weight: 600;
    font-size: clamp(2rem, 4.2vw, 2.6rem);
    line-height: 1.15;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0 0 0.65rem 0;
}
.hero p {
    font-size: 1.02rem;
    line-height: 1.6;
    color: var(--ink-muted);
    margin: 0;
    max-width: 54ch;
}

/* Segmented tabs */
div[data-baseweb="tab-list"] {
    gap: 0.35rem;
    background-color: var(--surface-subtle);
    padding: 0.28rem;
    border-radius: 12px;
    border: 1px solid var(--border);
    width: fit-content;
    margin-bottom: 1.1rem;
}
button[data-baseweb="tab"] {
    border-radius: 9px !important;
    padding: 0.45rem 1.05rem !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    color: var(--ink-muted) !important;
    background: transparent !important;
    border: none !important;
    height: auto !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background-color: var(--surface) !important;
    color: var(--ink) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(31, 29, 26, 0.08);
}
div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Text inputs & areas */
.stTextArea label, .stTextInput label {
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--ink) !important;
    margin-bottom: 0.35rem !important;
}
.stTextArea textarea, .stTextInput input {
    background-color: var(--surface) !important;
    color: var(--ink) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 12px !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
    font-size: 0.95rem !important;
    line-height: 1.55 !important;
    padding: 0.85rem 1rem !important;
    box-shadow: 0 1px 2px rgba(31, 29, 26, 0.03) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(44, 81, 76, 0.12) !important;
}

/* Primary action button */
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="stBaseButton-primary"] {
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.62rem 1.4rem !important;
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.005em;
    box-shadow: 0 2px 6px rgba(44, 81, 76, 0.18);
    transition: background-color 0.15s ease, transform 0.1s ease;
}
div.stButton > button[kind="primary"]:hover,
div.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--accent-hover) !important;
}
div.stButton > button[kind="primary"]:active,
div.stButton > button[data-testid="stBaseButton-primary"]:active {
    transform: translateY(1px);
}

/* Subtle secondary buttons (example chips, clear) */
div.stButton > button[kind="secondary"],
div.stButton > button[data-testid="stBaseButton-secondary"] {
    background-color: var(--surface) !important;
    color: var(--ink-muted) !important;
    border: 1px solid var(--border) !important;
    border-radius: 999px !important;
    padding: 0.34rem 0.85rem !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
}
div.stButton > button[kind="secondary"]:hover,
div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--border-strong) !important;
    color: var(--ink) !important;
    background-color: var(--surface-subtle) !important;
}

.try-label {
    font-size: 0.8rem;
    color: var(--ink-soft);
    margin: 0.5rem 0 0.35rem 0;
}

/* Simple verdict card */
.verdict-card {
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    margin-top: 1.5rem;
    border: 1px solid transparent;
    display: flex;
    align-items: center;
    gap: 0.9rem;
}
.verdict-card.good {
    background-color: var(--good-bg);
    border-color: var(--good-border);
    color: var(--good-ink);
}
.verdict-card.risk {
    background-color: var(--risk-bg);
    border-color: var(--risk-border);
    color: var(--risk-ink);
}
.verdict-dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    flex-shrink: 0;
    background-color: currentColor;
}
.verdict-title {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.45rem;
    font-weight: 600;
    line-height: 1.2;
    margin: 0;
}
.verdict-source {
    font-size: 0.8rem;
    opacity: 0.78;
    margin: 0.2rem 0 0 0;
    word-break: break-word;
}

/* History rows */
.history-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    padding: 0.58rem 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.88rem;
}
.history-row:last-child {
    border-bottom: none;
}
.history-snippet {
    color: var(--ink);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.history-badge {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    white-space: nowrap;
}
.history-badge.good { background: var(--good-bg); color: var(--good-ink); }
.history-badge.risk { background: var(--risk-bg); color: var(--risk-ink); }

/* Expander styling */
div[data-testid="stExpander"] {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-top: 1.25rem;
}
div[data-testid="stExpander"] summary {
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--ink-muted);
}

/* Footer note */
.app-footer {
    margin-top: 2.25rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    font-size: 0.82rem;
    line-height: 1.55;
    color: var(--ink-soft);
    text-align: center;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_cached_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find model file at '{MODEL_PATH}'. "
            "Make sure fake_job_detector_pipeline.joblib is in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


def ensure_model_loaded() -> bool:
    try:
        detector._MODEL = get_cached_model()
        return True
    except FileNotFoundError as exc:
        st.error(str(exc))
        return False


def normalize_and_validate_url(raw_url: str) -> Optional[str]:
    """Ensures a URL uses http/https and has a valid host."""
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or "." not in parsed.netloc:
        return None
    return cleaned


def get_gemini_api_key() -> Optional[str]:
    """Reads GEMINI_API_KEY from environment variables or Streamlit secrets."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        return secret_key or None
    except Exception:
        return None


def is_high_risk(result: Dict) -> bool:
    return result.get("verdict") == "Likely Fake / High Risk"


def render_result(result: Dict, source_label: str) -> None:
    """Renders a clean binary verdict: High risk or Not high risk."""
    risky = is_high_risk(result)
    tone = "risk" if risky else "good"
    label = "High risk" if risky else "Not high risk"

    source_html = (
        f'<p class="verdict-source">{html.escape(source_label)}</p>'
        if source_label
        else ""
    )

    st.markdown(
        f"""
        <div class="verdict-card {tone}">
            <span class="verdict-dot"></span>
            <div>
                <p class="verdict-title">{label}</p>
                {source_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def record_history(source_label: str, result: Dict) -> None:
    history = st.session_state.setdefault("check_history", [])
    risky = is_high_risk(result)
    snippet = source_label if len(source_label) <= 68 else source_label[:65].rstrip() + "..."
    history.insert(
        0,
        {
            "snippet": snippet,
            "tone": "risk" if risky else "good",
            "badge": "High risk" if risky else "Not high risk",
        },
    )
    del history[6:]



def load_scam_example() -> None:
    st.session_state["job_text_input"] = SCAM_EXAMPLE


def load_genuine_example() -> None:
    st.session_state["job_text_input"] = GENUINE_EXAMPLE


def clear_text_input() -> None:
    st.session_state["job_text_input"] = ""
    st.session_state["last_result"] = None
    st.session_state["last_source"] = ""


st.session_state.setdefault("job_text_input", "")
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("last_source", "")
st.session_state.setdefault("check_history", [])

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow"><span class="eyebrow-dot"></span> Job Posting Checker</div>
        <h1>Check a job post before you apply</h1>
        <p>
            Paste a job or internship description, or drop in the link, to get a quick
            read on whether it looks high risk.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model_ready = ensure_model_loaded()

tab_text, tab_url = st.tabs(["Paste the description", "Check a link"])

with tab_text:
    raw_text = st.text_area(
        "Job or internship description",
        key="job_text_input",
        height=190,
        placeholder=(
            "Copy and paste the listing, WhatsApp forward, or email here."
        ),
    )

    col_cta, col_clear, _ = st.columns([2.2, 1, 2.8])
    with col_cta:
        check_text_btn = st.button(
            "Check this posting",
            type="primary",
            use_container_width=True,
            disabled=not model_ready,
            key="btn_check_text",
        )
    with col_clear:
        st.button(
            "Clear",
            type="secondary",
            use_container_width=True,
            on_click=clear_text_input,
            key="btn_clear_text",
        )

    st.markdown('<div class="try-label">Try an example:</div>', unsafe_allow_html=True)
    chip_col1, chip_col2, _ = st.columns([1.8, 1.8, 2.4])
    with chip_col1:
        st.button("Suspicious internship", type="secondary", on_click=load_scam_example, use_container_width=True)
    with chip_col2:
        st.button("Normal engineering role", type="secondary", on_click=load_genuine_example, use_container_width=True)

with tab_url:
    raw_url = st.text_input(
        "Posting URL",
        key="job_url_input",
        placeholder="https://example.com/careers/data-science-intern",
    )
    st.caption(
        "Some job boards block automated reading or load text with JavaScript. "
        "If that happens, paste the listing into the first tab instead."
    )
    check_url_btn = st.button(
        "Fetch and check link",
        type="primary",
        disabled=not model_ready,
        key="btn_check_url",
    )

if check_text_btn:
    cleaned = raw_text.strip()
    if len(cleaned) < 20:
        st.warning("Paste a bit more of the posting (at least a sentence or two).")
    else:
        with st.spinner("Checking..."):
            result = detector.analyze_job(
                raw_text=cleaned,
                api_key=get_gemini_api_key(),
            )
        if result.get("status") == "ok":
            snippet = " ".join(cleaned.split())
            label = f"“{snippet[:64]}{'…' if len(snippet) > 64 else ''}”"
            st.session_state["last_result"] = result
            st.session_state["last_source"] = label
            record_history(snippet, result)
        else:
            st.error(result.get("message", "Something went wrong while checking that text."))

if check_url_btn:
    valid_url = normalize_and_validate_url(raw_url)
    if not valid_url:
        st.warning("That doesn't look like a valid web link. Try a full address starting with https://")
    else:
        with st.spinner("Checking link..."):
            result = detector.analyze_job(
                url=valid_url,
                api_key=get_gemini_api_key(),
            )
        status = result.get("status")
        if status == "ok":
            host = urlparse(valid_url).netloc
            label = host
            st.session_state["last_result"] = result
            st.session_state["last_source"] = label
            record_history(valid_url, result)
        elif status == "fallback_needed":
            st.warning(
                f"Couldn't read that page automatically ({result.get('message', 'blocked or dynamic page')}). "
                "Switch to **Paste the description** and copy the text straight in."
            )
        else:
            st.error(result.get("message", "Could not analyze that link."))


if st.session_state.get("last_result"):
    render_result(
        st.session_state["last_result"],
        st.session_state.get("last_source", ""),
    )


if st.session_state.get("check_history"):
    with st.expander(f"Earlier checks ({len(st.session_state['check_history'])})"):
        rows_html = "".join(
            f'<div class="history-row">'
            f'<span class="history-snippet">{html.escape(item["snippet"])}</span>'
            f'<span class="history-badge {item["tone"]}">{html.escape(item["badge"])}</span>'
            f"</div>"
            for item in st.session_state["check_history"]
        )
        st.markdown(rows_html, unsafe_allow_html=True)


st.markdown(
    """
    <div class="app-footer">
        Meant as a quick second opinion — always verify the employer directly before sharing money or sensitive documents.
    </div>
    """,
    unsafe_allow_html=True,
)
