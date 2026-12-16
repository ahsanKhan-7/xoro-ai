import streamlit as st
import time
from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import segments_to_text, transcribe_segments
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XORO AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@300;400;500;600&display=swap');

/* ── Root Variables ── */
:root {
    --bg: #0a0a12;
    --bg-deep: #0f172a;
    --bg-violet: #1e1b4b;
    --bg-indigo: #312e81;
    --surface: rgba(255,255,255,0.045);
    --surface-2: rgba(255,255,255,0.07);
    --border: rgba(255,255,255,0.10);
    --border-strong: rgba(255,255,255,0.18);
    --accent: #7c3aed;
    --accent-glow: #a78bfa;
    --accent-2: #06b6d4;
    --accent-pink: #ec4899;
    --grad-main: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
    --text: #eef0fb;
    --text-muted: #8e8eb8;
    --success: #34d399;
    --warning: #f59e0b;
    --danger: #f87171;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text) !important;
}

.stApp {
    background: linear-gradient(120deg, #0a0a12, #0f172a, #1e1b4b, #312e81, #0a0a12);
    background-size: 400% 400%;
    animation: auroraShift 22s ease-in-out infinite;
    position: relative;
    overflow-x: hidden;
}

@keyframes auroraShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Floating aurora blobs — living background */
.stApp::before {
    content: '';
    position: fixed;
    top: -15%; left: -15%;
    width: 55vw; height: 55vw;
    background: radial-gradient(circle, rgba(124,58,237,0.28), transparent 70%);
    filter: blur(120px);
    animation: blobFloat1 24s ease-in-out infinite;
    z-index: -1;
    pointer-events: none;
}

.stApp::after {
    content: '';
    position: fixed;
    bottom: -20%; right: -15%;
    width: 50vw; height: 50vw;
    background: radial-gradient(circle, rgba(6,182,212,0.22), transparent 70%);
    filter: blur(130px);
    animation: blobFloat2 28s ease-in-out infinite;
    z-index: -1;
    pointer-events: none;
}

/* Belt-and-suspenders: force every known Streamlit content wrapper above the blobs,
   regardless of which DOM structure this Streamlit version uses. */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
.main,
.block-container {
    position: relative;
    z-index: 1;
}

@keyframes blobFloat1 {
    0%, 100% { transform: translate(0,0) scale(1); }
    50%      { transform: translate(10%, 12%) scale(1.18); }
}
@keyframes blobFloat2 {
    0%, 100% { transform: translate(0,0) scale(1); }
    50%      { transform: translate(-8%, -10%) scale(1.12); }
}

/* Subtle texture grid above aurora, below content */
.main .block-container {
    position: relative;
    z-index: 1;
    background-image:
        linear-gradient(rgba(255,255,255,0.015) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.015) 1px, transparent 1px);
    background-size: 42px 42px;
    padding-top: 1.5rem !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10,10,18,0.55) !important;
    backdrop-filter: blur(22px) saturate(160%);
    border-right: 1px solid var(--border) !important;
    z-index: 2;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.2rem;
}

/* ── Headings ── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

/* ── Hero — TypeScript / terminal style window ── */
.terminal-window {
    display: inline-block;
    min-width: 340px;
    max-width: 100%;
    background: linear-gradient(160deg, rgba(255,255,255,0.07), rgba(255,255,255,0.015) 65%);
    backdrop-filter: blur(26px) saturate(180%);
    -webkit-backdrop-filter: blur(26px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 16px;
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.22),
        inset 0 -1px 0 rgba(0,0,0,0.3),
        0 30px 60px -12px rgba(0,0,0,0.6),
        0 0 50px -15px rgba(124,58,237,0.35);
    overflow: hidden;
    animation: fadeInUp 0.6s ease both;
}

.terminal-bar {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.65rem 1rem;
    background: rgba(255,255,255,0.035);
    border-bottom: 1px solid rgba(255,255,255,0.08);
}

.t-dot { width: 10px; height: 10px; border-radius: 50%; box-shadow: 0 0 6px rgba(0,0,0,0.4); }
.t-dot.red    { background: #f87171; }
.t-dot.yellow { background: #fbbf24; }
.t-dot.green  { background: #34d399; }

.terminal-body {
    font-family: 'JetBrains Mono', monospace;
    padding: 1.2rem 1.5rem 1.4rem;
}

.terminal-prompt {
    color: var(--accent-2);
    margin-right: 0.55rem;
    font-weight: 600;
}

.hero-title-ts {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: clamp(1.5rem, 3.6vw, 2.5rem);
    letter-spacing: 0.01em;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 45%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* Typewriter — plays once per session via st.session_state, sized to "XORO AI" (7 chars) */
.hero-type {
    display: inline-block;
    overflow: hidden;
    white-space: nowrap;
    vertical-align: bottom;
    animation: xoroType 0.5s steps(7, end) forwards;
}
@keyframes xoroType { from { width: 0; } to { width: 100%; } }

.cursor-block {
    display: inline-block;
    width: 0.55em;
    height: 1.05em;
    background: var(--accent-2);
    margin-left: 5px;
    vertical-align: -0.12em;
    box-shadow: 0 0 10px var(--accent-2), 0 0 20px rgba(6,182,212,0.5);
    animation: blinkBlock 0.9s step-end infinite;
}
@keyframes blinkBlock { 0%, 49% { opacity: 1; } 50%, 100% { opacity: 0; } }

.hero-comment {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-top: 0.7rem;
    opacity: 0;
    animation: fadeInUp 0.7s ease forwards;
    animation-delay: 0.6s;
}
.hero-comment.played { opacity: 1; animation: none; }

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Glass Cards — true 3D depth ── */
.card {
    background: linear-gradient(160deg, rgba(255,255,255,0.07), rgba(255,255,255,0.015) 65%);
    backdrop-filter: blur(24px) saturate(180%);
    -webkit-backdrop-filter: blur(24px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 22px;
    padding: 1.7rem;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.22),
        inset 0 -1px 0 rgba(0,0,0,0.32),
        0 2px 6px rgba(0,0,0,0.25),
        0 26px 50px -14px rgba(0,0,0,0.55),
        0 0 40px -16px rgba(124,58,237,0.3);
    transition: transform 0.4s cubic-bezier(.2,.8,.2,1), box-shadow 0.4s cubic-bezier(.2,.8,.2,1), border-color 0.4s;
    animation: fadeInUp 0.6s ease both;
}

.card:hover {
    transform: translateY(-9px) scale(1.015);
    border-color: rgba(255,255,255,0.26);
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.28),
        inset 0 -1px 0 rgba(0,0,0,0.38),
        0 36px 64px -14px rgba(124,58,237,0.4),
        0 0 0 1px rgba(167,139,250,0.3);
}

/* Specular highlight — a soft glass reflection in the top-left corner */
.card::before {
    content: '';
    position: absolute;
    top: -45%; left: -15%;
    width: 75%; height: 75%;
    background: radial-gradient(circle, rgba(255,255,255,0.16), transparent 72%);
    transform: rotate(-12deg);
    pointer-events: none;
}

/* Signature glow-border card — used once, for the session title */
.card-glow { position: relative; z-index: 1; }
.card-glow::after {
    content: '';
    position: absolute;
    inset: -2px;
    border-radius: 22px;
    background: conic-gradient(from 0deg, #6366f1, #8b5cf6, #ec4899, #06b6d4, #6366f1);
    z-index: -1;
    filter: blur(10px);
    opacity: 0.55;
    animation: spinBorder 7s linear infinite;
}
@keyframes spinBorder { to { transform: rotate(360deg); } }

.card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    font-size: 0.9rem;
    line-height: 1.75;
    color: var(--text);
}

/* ── Feature cards (empty state) ── */
.feature-card {
    background: linear-gradient(160deg, rgba(255,255,255,0.07), rgba(255,255,255,0.015) 65%);
    backdrop-filter: blur(24px) saturate(180%);
    -webkit-backdrop-filter: blur(24px) saturate(180%);
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 20px;
    padding: 1.6rem 1.3rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.2),
        inset 0 -1px 0 rgba(0,0,0,0.3),
        0 22px 44px -14px rgba(0,0,0,0.55);
    transition: transform 0.4s cubic-bezier(.2,.8,.2,1), box-shadow 0.4s cubic-bezier(.2,.8,.2,1), border-color 0.4s;
    opacity: 0;
    animation: fadeInUp 0.7s ease forwards;
    height: 100%;
}
.feature-card::before {
    content: '';
    position: absolute;
    top: -45%; left: -15%;
    width: 75%; height: 75%;
    background: radial-gradient(circle, rgba(255,255,255,0.14), transparent 72%);
    transform: rotate(-12deg);
    pointer-events: none;
}
.feature-card:hover {
    transform: translateY(-8px) scale(1.02);
    border-color: rgba(255,255,255,0.26);
    box-shadow:
        inset 0 1px 0 rgba(255,255,255,0.26),
        inset 0 -1px 0 rgba(0,0,0,0.36),
        0 30px 56px -14px rgba(6,182,212,0.3),
        0 0 0 1px rgba(103,232,249,0.25);
}
.feature-icon {
    font-size: 1.9rem;
    margin-bottom: 0.6rem;
    filter: drop-shadow(0 0 12px rgba(167,139,250,0.5));
    position: relative;
}
.feature-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.35rem;
    position: relative;
}
.feature-desc {
    font-size: 0.78rem;
    color: var(--text-muted);
    line-height: 1.6;
}

/* ── Accent Badge ── */
.badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 6px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple { background: rgba(124,58,237,0.18); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.35); }
.badge-cyan   { background: rgba(6,182,212,0.15);  color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.35); }
.badge-green  { background: rgba(52,211,153,0.15); color: var(--success);     border: 1px solid rgba(52,211,153,0.35); }
.badge-pink   { background: rgba(236,72,153,0.15); color: var(--accent-pink); border: 1px solid rgba(236,72,153,0.35); }

/* ── Inputs ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    backdrop-filter: blur(10px);
    transition: border-color 0.25s, box-shadow 0.25s;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent-glow) !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.22) !important;
}

/* ── Premium Buttons ── */
.stButton > button {
    background: var(--grad-main) !important;
    background-size: 160% 160% !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.04em !important;
    padding: 0.65rem 1.6rem !important;
    transition: transform 0.25s cubic-bezier(.2,.8,.2,1), box-shadow 0.25s cubic-bezier(.2,.8,.2,1), background-position 0.6s !important;
    text-transform: uppercase !important;
    box-shadow: 0 4px 18px rgba(139,92,246,0.35), 0 0 0 1px rgba(255,255,255,0.06) inset !important;
}

.stButton > button:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 14px 34px rgba(139,92,246,0.5), 0 0 0 1px rgba(255,255,255,0.1) inset !important;
    background-position: 100% 50% !important;
}

.stButton > button:active {
    transform: translateY(-1px) scale(0.97) !important;
}

.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    box-shadow: none !important;
}

/* ── Status / pipeline rows ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(12px);
    border-radius: 10px;
    margin: 0.4rem 0;
    border: 1px solid var(--border);
    font-size: 0.82rem;
    transition: border-color 0.3s, background 0.3s;
}

.status-dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active   { background: var(--accent-glow); box-shadow: 0 0 10px var(--accent-glow), 0 0 20px rgba(167,139,250,0.5); animation: pulse 1.4s infinite; }
.dot-done     { background: var(--success); box-shadow: 0 0 8px var(--success); }
.dot-pending  { background: rgba(255,255,255,0.18); }

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.45; transform: scale(0.85); }
}

/* ── Thinking / loading experience ── */
.thinking-loader {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    background: rgba(99,102,241,0.09);
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 12px;
    padding: 0.85rem 1.2rem;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--text);
    box-shadow: 0 0 24px rgba(124,58,237,0.18);
}
.thinking-dots { display: flex; gap: 0.3rem; }
.thinking-dots span {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--accent-2);
    display: inline-block;
    animation: dotPulse 1.2s infinite ease-in-out;
}
.thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes dotPulse {
    0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
    40%           { transform: scale(1);   opacity: 1; }
}

/* ── Chat ── */
.chat-container {
    background: rgba(255,255,255,0.03);
    backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.3rem;
    max-height: 440px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-row {
    display: flex;
    align-items: flex-end;
    gap: 0.6rem;
    margin-bottom: 1.1rem;
}
.chat-row.row-user { justify-content: flex-end; }
.chat-row.row-bot  { justify-content: flex-start; }

.chat-avatar {
    width: 30px; height: 30px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.95rem;
    flex-shrink: 0;
}
.avatar-user { background: linear-gradient(135deg, #8b5cf6, #ec4899); box-shadow: 0 0 14px rgba(139,92,246,0.55); }
.avatar-bot  { background: linear-gradient(135deg, #06b6d4, #6366f1); box-shadow: 0 0 14px rgba(6,182,212,0.55); }

.chat-bubble-wrap { display: flex; flex-direction: column; gap: 0.2rem; max-width: 78%; }
.chat-row.row-user .chat-bubble-wrap { align-items: flex-end; }

.chat-label {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}
.user-label  { color: var(--accent-glow); }
.bot-label   { color: var(--accent-2); }

.chat-bubble {
    display: inline-block;
    padding: 0.65rem 1rem;
    border-radius: 14px;
    font-size: 0.88rem;
    line-height: 1.6;
    backdrop-filter: blur(10px);
}

.user-bubble {
    background: rgba(139,92,246,0.16);
    border: 1px solid rgba(167,139,250,0.3);
    box-shadow: 0 0 18px rgba(139,92,246,0.22);
    animation: slideInRight 0.4s ease both;
}
.bot-bubble {
    background: rgba(6,182,212,0.10);
    border: 1px solid rgba(6,182,212,0.25);
    box-shadow: 0 0 18px rgba(6,182,212,0.18);
    animation: slideInLeft 0.4s ease both;
}

@keyframes slideInRight { from { opacity: 0; transform: translateX(18px); } to { opacity: 1; transform: translateX(0); } }
@keyframes slideInLeft  { from { opacity: 0; transform: translateX(-18px); } to { opacity: 1; transform: translateX(0); } }

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.6rem 0 !important;
}

/* ── Transcript box ── */
.transcript-box {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.25rem;
    font-size: 0.83rem;
    line-height: 1.8;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Sidebar control center ── */
.sidebar-logo {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 800;
    font-size: 1.5rem;
    line-height: 1.15;
    background: linear-gradient(135deg, #ffffff, #a5b4fc 45%, #67e8f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-shadow: 0 0 30px rgba(124,58,237,0.25);
}
.sidebar-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--text-muted);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-top: 0.15rem;
}
.system-status {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    color: var(--success);
    margin-top: 0.9rem;
    text-transform: uppercase;
}
.status-pulse {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 10px var(--success);
    animation: pulse 1.6s infinite;
}

/* ── Stale Streamlit elements ── */
.stProgress > div > div > div { background: var(--grad-main) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
label { color: var(--text-muted) !important; font-size: 0.8rem !important; }
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(16px);
}

/* scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(167,139,250,0.4); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* Respect reduced motion preferences */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; }
}
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
    "hero_played": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Helpers ────────────────────────────────────────────────────────────────────
def step_status(steps: dict, key: str) -> str:
    s = steps.get(key, "pending")
    if s == "active":  return "dot-active"
    if s == "done":    return "dot-done"
    return "dot-pending"

def render_step_bar(label: str, key: str, icon: str):
    css = step_status(st.session_state.pipeline_steps, key)
    st.markdown(f"""
    <div class="status-bar">
        <div class="status-dot {css}"></div>
        <span>{icon} {label}</span>
    </div>""", unsafe_allow_html=True)

def render_hero():
    """Typewriter plays once per session (st.session_state-gated), then settles into a static premium title."""
    if not st.session_state.hero_played:
        st.markdown(
            '<div class="terminal-window">'
            '<div class="terminal-bar"><span class="t-dot red"></span><span class="t-dot yellow"></span><span class="t-dot green"></span></div>'
            '<div class="terminal-body">'
            '<span class="terminal-prompt">$</span>'
            '<span class="hero-title-ts hero-type">XORO AI</span>'
            '<span class="cursor-block"></span>'
            '<div class="hero-comment">// Turning conversations into intelligence.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        st.session_state.hero_played = True
    else:
        st.markdown(
            '<div class="terminal-window">'
            '<div class="terminal-bar"><span class="t-dot red"></span><span class="t-dot yellow"></span><span class="t-dot green"></span></div>'
            '<div class="terminal-body">'
            '<span class="terminal-prompt">$</span>'
            '<span class="hero-title-ts">XORO AI</span>'
            '<span class="cursor-block"></span>'
            '<div class="hero-comment played">// Turning conversations into intelligence.</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

def render_thinking(label: str = "XORO is thinking"):
    return f"""
    <div class="thinking-loader">
        <span>🧠 {label}</span>
        <span class="thinking-dots"><span></span><span></span><span></span></span>
    </div>"""

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sidebar-logo">⚡ XORO<br/>Control Center</div>'
        '<div class="sidebar-tag">Meeting Intelligence Engine</div>'
        '<div class="system-status"><span class="status-pulse"></span> System Online</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<span class="badge badge-purple">Input</span>', unsafe_allow_html=True)
    source = st.text_input("YouTube URL or File Path", placeholder="https://youtube.com/watch?v=... or /path/to/file.mp4")

    language = st.selectbox("Language", ["english"], index=0)

    run_btn = st.button("⚡  Analyse", use_container_width=True)

    if st.session_state.pipeline_done:
        st.markdown("---")
        st.markdown('<span class="badge badge-green">Pipeline Status</span>', unsafe_allow_html=True)
        for step, icon, label in [
            ("audio",      "🔊", "Audio Processing"),
            ("transcript", "📝", "Transcription"),
            ("title",      "🏷️", "Title Generation"),
            ("summary",    "📋", "Summarisation"),
            ("extract",    "🔍", "Extraction"),
            ("rag",        "🧠", "RAG Engine"),
        ]:
            render_step_bar(label, step, icon)

# ─── Main Area ──────────────────────────────────────────────────────────────────
render_hero()
st.markdown("---")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip():
        st.error("Please enter a YouTube URL or file path.")
    else:
        st.session_state.pipeline_done = False
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}

        progress_placeholder = st.empty()

        def update_step(key, state):
            st.session_state.pipeline_steps[key] = state

        try:
            with progress_placeholder.container():
                st.markdown(render_thinking("XORO is thinking — running the pipeline"), unsafe_allow_html=True)

            update_step("audio", "active")
            chunks = process_input(source)
            update_step("audio", "done")

            update_step("transcript", "active")
            segments = transcribe_segments(chunks, language)
            transcript = segments_to_text(segments)
            update_step("transcript", "done")

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items  = extract_action_items(transcript)
            decisions     = extract_key_decisions(transcript)
            questions     = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript, segments)
            update_step("rag", "done")

            st.session_state.result = {
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
            }
            st.session_state.pipeline_done = True
            progress_placeholder.success("✅ Analysis complete!")
            time.sleep(0.5)
            progress_placeholder.empty()
            st.rerun()

        except Exception as e:
            for k in ["audio","transcript","title","summary","extract","rag"]:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            progress_placeholder.error(f"❌ Error: {e}")

# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    # Title banner — the one signature glow-border accent in the page
    st.markdown(f"""
    <div class="card card-glow">
        <div class="card-title">📌 Session Title</div>
        <div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:700;color:var(--text)">
            {r['title']}
        </div>
    </div>""", unsafe_allow_html=True)

    # Top row: summary + transcript
    col1, col2 = st.columns([3, 2], gap="medium")

    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📋 Summary</div>
            <div class="card-content">{r['summary']}</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        with st.expander("📝 Full Transcript", expanded=False):
            st.markdown(f'<div class="transcript-box">{r["transcript"]}</div>', unsafe_allow_html=True)

    # Second row: action items | decisions | questions
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">✅ Action Items</div>
            <div class="card-content">{r['action_items']}</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🔑 Key Decisions</div>
            <div class="card-content">{r['key_decisions']}</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">❓ Open Questions</div>
            <div class="card-content">{r['open_questions']}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    st.markdown('<div style="font-family:\'Space Grotesk\',sans-serif;font-size:1.25rem;font-weight:700;margin-bottom:1rem">💬 Chat with your Meeting</div>', unsafe_allow_html=True)

    # Chat history display
    if st.session_state.chat_history:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += f"""
                <div class="chat-row row-user">
                    <div class="chat-bubble-wrap">
                        <span class="chat-label user-label">You</span>
                        <div class="chat-bubble user-bubble">{msg['content']}</div>
                    </div>
                    <div class="chat-avatar avatar-user">🧑</div>
                </div>"""
            else:
                chat_html += f"""
                <div class="chat-row row-bot">
                    <div class="chat-avatar avatar-bot">🤖</div>
                    <div class="chat-bubble-wrap">
                        <span class="chat-label bot-label">Assistant</span>
                        <div class="chat-bubble bot-bubble">{msg['content']}</div>
                    </div>
                </div>"""
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2.2rem">
            <div style="font-size:2rem;margin-bottom:0.5rem">💬</div>
            <div style="color:var(--text-muted);font-size:0.85rem">Ask anything about your meeting transcript</div>
        </div>""", unsafe_allow_html=True)

    # Chat input
    chat_col1, chat_col2 = st.columns([5, 1], gap="small")
    with chat_col1:
        user_input = st.text_input("Your question", placeholder="What were the main decisions made?", label_visibility="collapsed")
    with chat_col2:
        send_btn = st.button("Send →", use_container_width=True)

    if send_btn and user_input.strip():
        think_placeholder = st.empty()
        think_placeholder.markdown(render_thinking("XORO is thinking"), unsafe_allow_html=True)
        answer = ask_question(r["rag_chain"], user_input.strip())
        think_placeholder.empty()
        st.session_state.chat_history.append({"role": "user",      "content": user_input.strip()})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

else:
    # ── Premium empty-state landing ──────────────────────────────────────────
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:3.5rem 2rem 1.5rem;text-align:center">
        <div style="font-size:3.6rem;margin-bottom:1rem;filter:drop-shadow(0 0 24px rgba(167,139,250,0.55))">⚡</div>
        <div style="font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:800;color:var(--text);margin-bottom:0.5rem">
            Ready when you are
        </div>
        <div style="color:var(--text-muted);font-size:0.9rem;max-width:420px;line-height:1.75">
            Paste a YouTube URL or local file path in the XORO Control Center, choose your language, and hit <strong>Analyse</strong> to turn your meeting into intelligence.
        </div>
    </div>""", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns(4, gap="medium")
    features = [
        ("🎙️", "AI Transcription", "Studio-grade speech-to-text across long-form audio and video.", "0.05s"),
        ("🧭", "Meeting Intelligence", "Summaries, decisions, and action items extracted automatically.", "0.15s"),
        ("🔎", "Semantic Search", "Vector-indexed transcripts ready to be queried in natural language.", "0.25s"),
        ("💬", "RAG Chat", "Ask follow-up questions and get grounded answers from your own meeting.", "0.35s"),
    ]
    for col, (icon, title, desc, delay) in zip([f1, f2, f3, f4], features):
        with col:
            st.markdown(f"""
            <div class="feature-card" style="animation-delay:{delay}">
                <div class="feature-icon">{icon}</div>
                <div class="feature-title">{title}</div>
                <div class="feature-desc">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:2.2rem;display:flex;gap:1rem;flex-wrap:wrap;justify-content:center">
        <span class="badge badge-purple">Transcription</span>
        <span class="badge badge-cyan">Summarisation</span>
        <span class="badge badge-pink">Extraction</span>
        <span class="badge badge-green">RAG Chat</span>
    </div>""", unsafe_allow_html=True)