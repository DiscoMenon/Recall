import os
import json
import streamlit as st
from dotenv import load_dotenv
from main import classify_content, extract_content, save_results
from rag import index_transcript, answer_question, chroma_client
from transcriber import transcribe_audio
from exporter import generate_pdf

load_dotenv()

st.set_page_config(
    page_title="Recall",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"] {
    background-color: #0d0f12 !important;
    color: #e2e4e9 !important;
    font-family: 'Inter', sans-serif !important;
}

/* Kill Streamlit chrome */
#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stToolbar"] { display: none !important; }
.stDeployButton { display: none !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #111318 !important;
    border-right: 1px solid #1e2028 !important;
    padding-top: 0 !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 0 !important;
}

/* ── Top bar (fake) ── */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 28px 14px;
    border-bottom: 1px solid #1e2028;
    margin-bottom: 28px;
    background: #0d0f12;
    position: sticky;
    top: 0;
    z-index: 100;
}
.topbar-brand {
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.3px;
    color: #f0f2f7;
}
.topbar-status {
    font-size: 12px;
    color: #5c6070;
    font-family: 'JetBrains Mono', monospace;
}
.status-dot {
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #2ecc71;
    margin-right: 6px;
    vertical-align: middle;
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.35; }
}

/* ── Sidebar header ── */
.sidebar-section-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: #454856;
    margin: 22px 0 10px;
}

/* ── Input method tabs ── */
.stRadio > label { display: none !important; }
.stRadio [data-testid="stMarkdownContainer"] p {
    font-size: 13px !important;
    color: #8b8fa8 !important;
}
div[role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
}
div[role="radiogroup"] label {
    background: #17191f !important;
    border: 1px solid #1e2028 !important;
    border-radius: 7px !important;
    padding: 9px 14px !important;
    cursor: pointer !important;
    transition: all 0.15s !important;
    font-size: 13px !important;
    color: #8b8fa8 !important;
}
div[role="radiogroup"] label:hover {
    border-color: #3a3d4d !important;
    color: #c8cad6 !important;
}
div[role="radiogroup"] label[data-testid*="stMarkdown"] { display: none; }

/* ── Inputs ── */
.stTextArea textarea {
    background: #17191f !important;
    border: 1px solid #1e2028 !important;
    border-radius: 8px !important;
    color: #d4d6e0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12.5px !important;
    resize: vertical !important;
}
.stTextArea textarea:focus {
    border-color: #4f52d4 !important;
    box-shadow: 0 0 0 3px rgba(79,82,212,0.12) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #17191f !important;
    border: 1px dashed #2a2d38 !important;
    border-radius: 8px !important;
    padding: 12px !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #4f52d4 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: #4f52d4 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 9px 18px !important;
    letter-spacing: 0.2px !important;
    transition: background 0.15s, transform 0.1s !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: #4143b8 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* Secondary / ghost button */
.btn-ghost > button {
    background: transparent !important;
    border: 1px solid #2a2d38 !important;
    color: #8b8fa8 !important;
}
.btn-ghost > button:hover {
    border-color: #4f52d4 !important;
    color: #c8cad6 !important;
    background: rgba(79,82,212,0.06) !important;
}

/* Download button */
[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    border: 1px solid #2a2d38 !important;
    color: #8b8fa8 !important;
    font-size: 12px !important;
    padding: 7px 14px !important;
}
[data-testid="stDownloadButton"] > button:hover {
    border-color: #4f52d4 !important;
    color: #c8cad6 !important;
}

/* ── Select slider ── */
.stSlider [data-baseweb="slider"] { margin-top: 4px; }

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 18px;
    padding-bottom: 12px;
    border-bottom: 1px solid #1e2028;
}
.section-title {
    font-size: 14px;
    font-weight: 600;
    color: #c8cad6;
    letter-spacing: -0.1px;
}
.section-badge {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    background: rgba(79,82,212,0.15);
    color: #8b8fd4;
    border: 1px solid rgba(79,82,212,0.25);
    padding: 2px 8px;
    border-radius: 4px;
}

/* ── Extraction card ── */
.extraction-card {
    background: #111318;
    border: 1px solid #1e2028;
    border-radius: 10px;
    padding: 20px 22px;
    margin-bottom: 12px;
    font-size: 13.5px;
    line-height: 1.75;
    color: #c8cad6;
}
.extraction-card h1, .extraction-card h2, .extraction-card h3 {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #f0f2f7 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
    margin-bottom: 8px !important;
    margin-top: 18px !important;
}
.extraction-card ul {
    padding-left: 16px;
    margin: 6px 0;
}
.extraction-card li {
    margin-bottom: 4px;
    color: #9ea1b4;
}
.extraction-card strong {
    color: #e2e4e9;
}

/* ── Empty state ── */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 60px 20px;
    text-align: center;
    gap: 10px;
}
.empty-state-icon {
    width: 48px; height: 48px;
    border: 1px solid #1e2028;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #17191f;
    margin-bottom: 6px;
}
.empty-state-title {
    font-size: 14px;
    font-weight: 500;
    color: #5c6070;
}
.empty-state-sub {
    font-size: 12.5px;
    color: #3a3d4d;
    max-width: 220px;
    line-height: 1.6;
}

/* ── Chat ── */
[data-testid="stChatMessageContent"] {
    font-size: 13.5px !important;
    line-height: 1.7 !important;
}
[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: 10px 0 !important;
    border-bottom: 1px solid #1a1c22 !important;
}
[data-testid="stChatMessage"]:last-child {
    border-bottom: none !important;
}
.stChatInputContainer {
    border-top: 1px solid #1e2028 !important;
    background: #0d0f12 !important;
    padding: 10px 0 0 !important;
}
.stChatInputContainer textarea {
    background: #17191f !important;
    border: 1px solid #1e2028 !important;
    border-radius: 8px !important;
    color: #d4d6e0 !important;
    font-size: 13.5px !important;
    font-family: 'Inter', sans-serif !important;
}
.stChatInputContainer textarea:focus {
    border-color: #4f52d4 !important;
    box-shadow: 0 0 0 3px rgba(79,82,212,0.12) !important;
}

/* ── Step indicator ── */
.steps-bar {
    display: flex;
    align-items: center;
    gap: 0;
    margin: 14px 0 20px;
}
.step {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 11.5px;
    color: #454856;
    font-weight: 500;
}
.step.active { color: #8b8fd4; }
.step.done { color: #2ecc71; }
.step-num {
    width: 20px; height: 20px;
    border-radius: 50%;
    border: 1px solid #2a2d38;
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 600;
    background: #17191f;
    color: #454856;
    flex-shrink: 0;
}
.step.active .step-num {
    border-color: #4f52d4;
    color: #8b8fd4;
    background: rgba(79,82,212,0.1);
}
.step.done .step-num {
    border-color: #2ecc71;
    color: #2ecc71;
    background: rgba(46,204,113,0.08);
    content: "✓";
}
.step-divider {
    flex: 1;
    height: 1px;
    background: #1e2028;
    margin: 0 8px;
}

/* ── Info / success / warning overrides ── */
.stAlert {
    background: #17191f !important;
    border: 1px solid #1e2028 !important;
    border-radius: 8px !important;
    color: #8b8fa8 !important;
    font-size: 13px !important;
}

/* ── Spinner text ── */
[data-testid="stSpinner"] p {
    font-size: 13px !important;
    color: #5c6070 !important;
}

/* ── Divider ── */
hr { border-color: #1e2028 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0d0f12; }
::-webkit-scrollbar-thumb { background: #2a2d38; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #3a3d4d; }

/* ── Select / dropdown overrides ── */
[data-baseweb="select"] {
    background: #17191f !important;
}
[data-baseweb="select"] > div {
    background: #17191f !important;
    border-color: #1e2028 !important;
    color: #c8cad6 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "extraction" not in st.session_state:
    st.session_state.extraction = None
if "content_type" not in st.session_state:
    st.session_state.content_type = None
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "processing_step" not in st.session_state:
    st.session_state.processing_step = 0  # 0=idle,1=upload,2=process,3=ready

# ── Helpers ───────────────────────────────────────────────────────────────
def step_class(step_n, current):
    if current > step_n:
        return "done"
    if current == step_n:
        return "active"
    return ""

def render_steps(current):
    steps = ["Upload", "Transcribe", "Extract", "Ready"]
    html = '<div class="steps-bar">'
    for i, label in enumerate(steps, 1):
        cls = step_class(i, current)
        marker = "✓" if cls == "done" else str(i)
        html += f'<div class="step {cls}"><span class="step-num">{marker}</span>{label}</div>'
        if i < len(steps):
            html += '<div class="step-divider"></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="padding: 20px 6px 0;">', unsafe_allow_html=True)
    st.markdown('<div style="font-size:18px;font-weight:700;letter-spacing:-0.5px;color:#f0f2f7;margin-bottom:2px;">Recall</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:11.5px;color:#454856;margin-bottom:20px;">Meeting & lecture intelligence</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label" style="padding: 0 6px;">Input source</div>', unsafe_allow_html=True)

    input_method = st.radio(
        "Input method",
        ["Paste text", "Upload transcript (.txt)", "Upload audio or video"],
        label_visibility="collapsed"
    )

    transcript_text = None

    st.markdown('<div style="margin-top:14px;">', unsafe_allow_html=True)

    if input_method == "Paste text":
        transcript_text = st.text_area(
            "Transcript",
            height=280,
            placeholder="Paste transcript text here...",
            label_visibility="collapsed"
        )
        if transcript_text:
            st.session_state.processing_step = max(st.session_state.processing_step, 1)

    elif input_method == "Upload transcript (.txt)":
        uploaded_file = st.file_uploader(
            "Upload .txt",
            type=["txt"],
            label_visibility="collapsed"
        )
        if uploaded_file:
            transcript_text = uploaded_file.read().decode("utf-8")
            st.session_state.processing_step = max(st.session_state.processing_step, 1)
            st.markdown(
                f'<div style="font-size:12px;color:#5c6070;margin-top:6px;">'
                f'{len(transcript_text.split()):,} words &nbsp;·&nbsp; {uploaded_file.name}</div>',
                unsafe_allow_html=True
            )

    elif input_method == "Upload audio or video":
        audio_file = st.file_uploader(
            "Audio or video file",
            type=["mp3", "mp4", "wav", "m4a", "ogg", "webm"],
            label_visibility="collapsed"
        )
        model_size = st.select_slider(
            "Whisper model",
            options=["tiny", "base", "small", "medium"],
            value="base",
        )
        st.markdown(
            '<div style="font-size:11px;color:#454856;margin-top:-8px;margin-bottom:10px;">'
            'Larger model = more accurate, slower</div>',
            unsafe_allow_html=True
        )

        if audio_file:
            st.session_state.processing_step = max(st.session_state.processing_step, 1)
            temp_path = f"data/temp_{audio_file.name}"
            with open(temp_path, "wb") as f:
                f.write(audio_file.read())

            if st.button("Transcribe file"):
                with st.spinner(f"Running Whisper ({model_size})..."):
                    raw, formatted = transcribe_audio(temp_path, model_size)
                    st.session_state.transcript_text_from_audio = formatted
                    os.remove(temp_path)
                st.session_state.processing_step = max(st.session_state.processing_step, 2)
                st.success("Transcription complete")

            if "transcript_text_from_audio" in st.session_state:
                transcript_text = st.session_state.transcript_text_from_audio
                wc = len(transcript_text.split())
                st.markdown(
                    f'<div style="font-size:12px;color:#5c6070;margin-top:6px;">{wc:,} words transcribed</div>',
                    unsafe_allow_html=True
                )

    st.markdown('</div>', unsafe_allow_html=True)

    # Step progress
    st.markdown('<div class="sidebar-section-label" style="padding: 0 6px;margin-top:24px;">Progress</div>', unsafe_allow_html=True)
    render_steps(st.session_state.processing_step)

    # Process button
    process_clicked = st.button("Process transcript", use_container_width=True)

    if process_clicked:
        if transcript_text and transcript_text.strip():
            with st.spinner("Classifying..."):
                content_type = classify_content(transcript_text)
            st.session_state.processing_step = 2

            with st.spinner(f"Extracting from {content_type}..."):
                extraction = extract_content(transcript_text, content_type)
            st.session_state.processing_step = 3

            with st.spinner("Indexing for Q&A..."):
                try:
                    chroma_client.delete_collection("transcript_default")
                except:
                    pass
                index_transcript(transcript_text, "default")

            st.session_state.transcript = transcript_text
            st.session_state.extraction = extraction
            st.session_state.content_type = content_type
            st.session_state.indexed = True
            st.session_state.messages = []
            st.session_state.processing_step = 4

            save_results(content_type, extraction)
            st.rerun()
        else:
            st.warning("Provide a transcript first.")

    # Session info when ready
    if st.session_state.indexed:
        st.markdown('<div style="margin-top:20px;padding:12px 14px;background:#111318;border:1px solid #1e2028;border-radius:8px;">', unsafe_allow_html=True)
        wc = len(st.session_state.transcript.split()) if st.session_state.transcript else 0
        st.markdown(
            f'<div style="font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:#454856;margin-bottom:8px;">Session</div>'
            f'<div style="font-size:12px;color:#5c6070;line-height:1.8;">'
            f'Type &nbsp;<span style="color:#8b8fa8;font-family:JetBrains Mono,monospace;font-size:11px;">{st.session_state.content_type.upper()}</span><br>'
            f'Words &nbsp;<span style="color:#8b8fa8;font-family:JetBrains Mono,monospace;font-size:11px;">{wc:,}</span><br>'
            f'Q&amp;A turns &nbsp;<span style="color:#8b8fa8;font-family:JetBrains Mono,monospace;font-size:11px;">{len(st.session_state.messages) // 2}</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # New session button
        st.markdown('<div style="margin-top:8px;">', unsafe_allow_html=True)
        if st.button("Clear session", use_container_width=True):
            for key in ["messages", "transcript", "extraction", "content_type", "indexed", "transcript_text_from_audio"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.processing_step = 0
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

# ── Top bar ───────────────────────────────────────────────────────────────
status_label = "Ready" if st.session_state.indexed else "No session"
status_color = "#2ecc71" if st.session_state.indexed else "#454856"
st.markdown(
    f'<div class="topbar">'
    f'<span class="topbar-brand">Recall</span>'
    f'<span class="topbar-status">'
    f'<span class="status-dot" style="background:{status_color};"></span>'
    f'{status_label}'
    f'</span>'
    f'</div>',
    unsafe_allow_html=True
)

# ── Main columns ──────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown(
        '<div class="section-header">'
        '<span class="section-title">Extracted information</span>'
        + (f'<span class="section-badge">{st.session_state.content_type.upper()}</span>' if st.session_state.content_type else '')
        + '</div>',
        unsafe_allow_html=True
    )

    if st.session_state.extraction:
        st.markdown(
            f'<div class="extraction-card">{st.session_state.extraction}</div>',
            unsafe_allow_html=True
        )

        wc = len(st.session_state.transcript.split()) if st.session_state.transcript else 0
        st.markdown(
            f'<div style="font-size:11.5px;color:#454856;margin-top:2px;margin-bottom:10px;">'
            f'{wc:,} words processed</div>',
            unsafe_allow_html=True
        )
        col_txt, col_pdf = st.columns(2)

        with col_txt:
            st.download_button(
                label="⬇️ Download .txt",
                data=st.session_state.extraction,
                file_name="extraction.txt",
                mime="text/plain",
                use_container_width=True
            )

        with col_pdf:
            include_transcript = st.checkbox("Include full transcript in PDF")
            pdf_buffer = generate_pdf(
                st.session_state.content_type,
                st.session_state.extraction,
                st.session_state.transcript if include_transcript else None
            )
            st.download_button(
                label="⬇️ Download PDF",
                data=pdf_buffer,
                file_name="summary.pdf",
                mime="application/pdf",
                use_container_width=True
            )
    else:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-state-icon">'
            '<svg width="20" height="20" fill="none" viewBox="0 0 24 24" stroke="#454856" stroke-width="1.5">'
            '<path stroke-linecap="round" stroke-linejoin="round" d="M9 12h3.75M9 15h3.75M9 18h3.75m3 .75H18a2.25 2.25 0 002.25-2.25V6.108c0-1.135-.845-2.098-1.976-2.192a48.424 48.424 0 00-1.123-.08m-5.801 0c-.065.21-.1.433-.1.664 0 .414.336.75.75.75h4.5a.75.75 0 00.75-.75 2.25 2.25 0 00-.1-.664m-5.8 0A2.251 2.251 0 0113.5 2.25H15c1.012 0 1.867.668 2.15 1.586m-5.8 0c-.376.023-.75.05-1.124.08C9.095 4.01 8.25 4.973 8.25 6.108V8.25m0 0H4.875c-.621 0-1.125.504-1.125 1.125v11.25c0 .621.504 1.125 1.125 1.125h9.75c.621 0 1.125-.504 1.125-1.125V9.375c0-.621-.504-1.125-1.125-1.125H8.25z"/>'
            '</svg>'
            '</div>'
            '<div class="empty-state-title">Nothing extracted yet</div>'
            '<div class="empty-state-sub">Process a transcript to see a structured summary here.</div>'
            '</div>',
            unsafe_allow_html=True
        )

with col2:
    st.markdown(
        '<div class="section-header">'
        '<span class="section-title">Ask about the transcript</span>'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.indexed:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-state-icon">'
            '<svg width="20" height="20" fill="none" viewBox="0 0 24 24" stroke="#454856" stroke-width="1.5">'
            '<path stroke-linecap="round" stroke-linejoin="round" d="M8.625 9.75a.375.375 0 11-.75 0 .375.375 0 01.75 0zm0 0H8.25m4.125 0a.375.375 0 11-.75 0 .375.375 0 01.75 0zm0 0H12m4.125 0a.375.375 0 11-.75 0 .375.375 0 01.75 0zm0 0h-.375m-13.5 3.01c0 1.6 1.123 2.994 2.707 3.227 1.087.16 2.185.283 3.293.369V21l4.184-4.183a1.14 1.14 0 01.778-.332 48.294 48.294 0 005.83-.498c1.585-.233 2.708-1.626 2.708-3.228V6.741c0-1.602-1.123-2.995-2.707-3.228A48.394 48.394 0 0012 3c-2.392 0-4.744.175-7.043.513C3.373 3.746 2.25 5.14 2.25 6.741v6.018z"/>'
            '</svg>'
            '</div>'
            '<div class="empty-state-title">No transcript loaded</div>'
            '<div class="empty-state-sub">Process a transcript first, then ask anything about it.</div>'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        # Chat history
        chat_container = st.container()
        with chat_container:
            if not st.session_state.messages:
                st.markdown(
                    '<div style="padding:20px 0 10px;text-align:center;">'
                    '<div style="font-size:12.5px;color:#3a3d4d;">Transcript indexed. Ask anything.</div>'
                    '</div>',
                    unsafe_allow_html=True
                )
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

        question = st.chat_input("What were the key decisions made?")

        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner(""):
                    answer = answer_question(
                        question,
                        st.session_state.transcript,
                        st.session_state.extraction
                    )
                st.write(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})