"""Page for turning typed text into natural speech."""

from __future__ import annotations

import asyncio
from pathlib import Path

import streamlit as st

from create_voice import (
    VOICES,
    WORDS_PER_PART,
    ffmpeg_bin,
    speak_part,
    split_words,
    voice_plan,
)

OUTPUT_DIR = Path("voice_audio")
VOICE_LABELS = {
    "aria": "Aria (US, female)",
    "jenny": "Jenny (US, female)",
    "guy": "Guy (US, male)",
    "davis": "Davis (US, male)",
    "sonia": "Sonia (UK, female)",
    "ryan": "Ryan (UK, male)",
    "natasha": "Natasha (Australia, female)",
    "neerja": "Neerja (India, female)",
    "prabhat": "Prabhat (India, male)",
}

st.set_page_config(page_title="Text to Voice", page_icon="🔊")
st.title("Text to Voice")
st.caption(
    "Paste your text, choose one or more voices, and convert it. "
    f"Text longer than {WORDS_PER_PART:,} words is spoken in parts."
)

try:
    ffmpeg_bin()
except SystemExit as exc:
    st.error(str(exc))
    st.stop()

text = st.text_area("Your text", height=220, placeholder="Paste or type the text to speak.")
word_count = len(text.split())
st.caption(f"{word_count:,} words")

selected = st.multiselect(
    "Voices",
    options=list(VOICES),
    default=["aria", "guy", "jenny"],
    format_func=lambda name: VOICE_LABELS.get(name, name),
)
mode = st.radio(
    "When several voices are selected",
    options=("rotate", "all"),
    format_func=lambda value: {
        "rotate": "Use the next voice for each part",
        "all": "Speak every part with every voice",
    }[value],
    horizontal=True,
)

if st.button("Convert to voice", type="primary", disabled=not text.strip() or not selected):
    voices = [(name, VOICES[name]) for name in selected]
    parts = split_words(text, WORDS_PER_PART)
    plan = voice_plan(len(parts), voices, mode)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    errors: list[str] = []

    with st.spinner("Creating audio..."):
        for part_index, (part, part_voices) in enumerate(zip(parts, plan), start=1):
            for label, voice_id in part_voices:
                destination = OUTPUT_DIR / f"part_{part_index:03d}_{label}.mp3"
                try:
                    asyncio.run(speak_part(part, voice_id, destination, "mp3", "-4%"))
                except Exception as exc:
                    errors.append(f"{label}, part {part_index}: {exc}")
                    continue
                written.append(destination)

    st.session_state.voice_files = written
    st.session_state.voice_errors = errors

files = st.session_state.get("voice_files") or []
errors = st.session_state.get("voice_errors") or []

for message in errors:
    st.error(message)

if files:
    st.subheader("Audio")
    for path in files:
        if not path.exists():
            continue
        st.write(path.name)
        audio = path.read_bytes()
        st.audio(audio, format="audio/mp3")
        st.download_button(
            "Download",
            data=audio,
            file_name=path.name,
            mime="audio/mpeg",
            key=f"download_{path.name}",
        )
