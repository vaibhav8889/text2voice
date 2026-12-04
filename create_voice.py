"""Convert long text to clean natural speech, 5000 words at a time.

Each part is spoken by a neural voice. Several voices are included, and a
long text rotates through them. Short speech requests are joined, trimmed,
and loudness-matched so the finished file stays even and free of clicks.

Requires ffmpeg (https://ffmpeg.org) and the edge-tts package.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import edge_tts

WORDS_PER_PART = 5000
# Edge speech requests stay reliable below this size. A 5000-word part is
# spoken in several requests, then joined into one file.
MAX_CHARS_PER_REQUEST = 3500
PAUSE_BETWEEN_REQUESTS_SEC = 0.18

VOICES = {
    "aria": "en-US-AriaNeural",
    "jenny": "en-US-JennyNeural",
    "guy": "en-US-GuyNeural",
    "davis": "en-US-DavisNeural",
    "sonia": "en-GB-SoniaNeural",
    "ryan": "en-GB-RyanNeural",
    "natasha": "en-AU-NatashaNeural",
    "neerja": "en-IN-NeerjaNeural",
    "prabhat": "en-IN-PrabhatNeural",
}
DEFAULT_VOICES = ["aria", "guy", "jenny", "davis"]


def resolve_voice(name: str) -> tuple[str, str]:
    """Return a short label and the neural voice id."""
    key = name.strip().lower()
    if key in VOICES:
        return key, VOICES[key]
    if name in VOICES.values():
        label = next(label for label, voice_id in VOICES.items() if voice_id == name)
        return label, name
    # Allow any Edge neural voice id, such as en-US-EmmaNeural.
    label = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower() or "voice"
    return label, name


def split_words(text: str, words_per_part: int) -> list[str]:
    """Split text into parts of about `words_per_part` words.

    Breaks on paragraph and sentence boundaries when it can, so a part does
    not stop in the middle of a sentence.
    """
    text = text.strip()
    if not text:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    parts: list[str] = []
    current: list[str] = []
    count = 0

    def flush() -> None:
        nonlocal current, count
        if current:
            parts.append("\n\n".join(current))
            current = []
            count = 0

    for paragraph in paragraphs:
        words = paragraph.split()
        if count and count + len(words) > words_per_part:
            flush()
        if len(words) <= words_per_part:
            current.append(paragraph)
            count += len(words)
            continue

        flush()
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        bucket: list[str] = []
        bucket_count = 0
        for sentence in sentences:
            sentence_words = sentence.split()
            if not sentence_words:
                continue
            if len(sentence_words) > words_per_part:
                if bucket:
                    parts.append(" ".join(bucket))
                    bucket, bucket_count = [], 0
                for start in range(0, len(sentence_words), words_per_part):
                    parts.append(" ".join(sentence_words[start : start + words_per_part]))
                continue
            if bucket and bucket_count + len(sentence_words) > words_per_part:
                parts.append(" ".join(bucket))
                bucket, bucket_count = [], 0
            bucket.append(sentence)
            bucket_count += len(sentence_words)
        if bucket:
            current.append(" ".join(bucket))
            count = bucket_count

    flush()
    return parts


def split_for_request(text: str, max_chars: int = MAX_CHARS_PER_REQUEST) -> list[str]:
    """Split one part into requests small enough for a single speech call."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    chunks: list[str] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            chunks.append(" ".join(current))
            current = []
            size = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > max_chars:
            flush()
            chunks.append(sentence[:max_chars].rsplit(" ", 1)[0] or sentence[:max_chars])
            sentence = sentence[len(chunks[-1]) :].strip()
        if current and size + len(sentence) + 1 > max_chars:
            flush()
        current.append(sentence)
        size += len(sentence) + 1

    flush()
    return chunks


def ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    sys.exit(
        "ffmpeg is required to build clean audio.\n"
        "Install it with: brew install ffmpeg"
    )


def run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "ffmpeg failed").strip()
        raise RuntimeError(detail)


def clean_and_join(pieces: list[Path], destination: Path, audio_format: str) -> None:
    """Trim each piece, insert a short pause, and match loudness."""
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)
        silence = folder / "pause.wav"
        run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=24000:cl=mono",
                "-t",
                str(PAUSE_BETWEEN_REQUESTS_SEC),
                "-c:a",
                "pcm_s16le",
                str(silence),
            ]
        )

        prepared: list[Path] = []
        for index, piece in enumerate(pieces):
            wav_path = folder / f"piece_{index:03d}.wav"
            run_ffmpeg(
                [
                    "-i",
                    str(piece),
                    "-ac",
                    "1",
                    "-ar",
                    "24000",
                    "-af",
                    "highpass=f=80,"
                    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,"
                    "areverse,"
                    "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-42dB,"
                    "areverse",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ]
            )
            prepared.append(wav_path)

        concat_list = folder / "concat.txt"
        lines: list[str] = []
        for index, wav_path in enumerate(prepared):
            lines.append(f"file '{wav_path}'")
            if index != len(prepared) - 1:
                lines.append(f"file '{silence}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        encode = ["-c:a", "pcm_s16le"] if audio_format == "wav" else ["-c:a", "libmp3lame", "-b:a", "128k"]
        run_ffmpeg(
            [
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ac",
                "1",
                "-ar",
                "24000",
                *encode,
                str(destination),
            ]
        )


async def synthesize(text: str, voice_id: str, destination: Path, rate: str) -> None:
    communicator = edge_tts.Communicate(text, voice_id, rate=rate, volume="+0%")
    await communicator.save(str(destination))


async def speak_part(
    text: str,
    voice_id: str,
    destination: Path,
    audio_format: str,
    rate: str,
) -> None:
    chunks = split_for_request(text)
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)
        pieces: list[Path] = []
        for index, chunk in enumerate(chunks):
            piece = folder / f"request_{index:03d}.mp3"
            await synthesize(chunk, voice_id, piece, rate)
            pieces.append(piece)
        clean_and_join(pieces, destination, audio_format)


def voice_plan(part_count: int, voices: list[tuple[str, str]], mode: str) -> list[list[tuple[str, str]]]:
    """Decide which voices speak each part."""
    if mode == "all" or part_count == 1:
        return [voices for _ in range(part_count)]
    return [[voices[index % len(voices)]] for index in range(part_count)]


async def create_voice(
    text: str,
    output_dir: Path,
    voices: list[tuple[str, str]],
    words_per_part: int,
    mode: str,
    audio_format: str,
    rate: str,
) -> list[Path]:
    parts = split_words(text, words_per_part)
    if not parts:
        raise SystemExit("The input text is empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    plan = voice_plan(len(parts), voices, mode)
    written: list[Path] = []

    print(f"{len(parts)} part(s), up to {words_per_part} words each.")
    for part_index, (part, part_voices) in enumerate(zip(parts, plan), start=1):
        word_count = len(part.split())
        for label, voice_id in part_voices:
            destination = output_dir / f"part_{part_index:03d}_{label}.{audio_format}"
            print(f"Speaking part {part_index} ({word_count} words) with {label}...")
            await speak_part(part, voice_id, destination, audio_format, rate)
            written.append(destination)
            print(f"  wrote {destination}")

    return written


def read_input(path: str | None) -> str:
    if path is None or path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert text to clean natural speech, 5000 words at a time."
    )
    parser.add_argument("text_file", nargs="?", help="Text file to read. Omit or use - to read stdin.")
    parser.add_argument(
        "--voices",
        nargs="+",
        default=DEFAULT_VOICES,
        metavar="VOICE",
        help=(
            "Voices to use, by short name or Edge voice id. "
            f"Short names: {', '.join(VOICES)}. Default: {' '.join(DEFAULT_VOICES)}."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("rotate", "all"),
        default="rotate",
        help=(
            "rotate uses the next voice for each 5000-word part. "
            "all speaks every part with every selected voice. "
            "A single part is always spoken by every selected voice."
        ),
    )
    parser.add_argument("--words", type=int, default=WORDS_PER_PART, help="Words per audio part. Default: 5000.")
    parser.add_argument("--output", type=Path, default=Path("voice_audio"), help="Folder for the audio files.")
    parser.add_argument("--format", choices=("mp3", "wav"), default="mp3", help="Audio format. Default: mp3.")
    parser.add_argument("--rate", default="-4%", help="Speech rate, for example -4%% or +0%%. Default: -4%%.")
    parser.add_argument("--list-voices", action="store_true", help="Print the built-in voices and exit.")
    args = parser.parse_args()
    if args.words < 1:
        parser.error("--words must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    if args.list_voices:
        for label, voice_id in VOICES.items():
            print(f"{label:10} {voice_id}")
        return

    ffmpeg_bin()
    voices = [resolve_voice(name) for name in args.voices]
    text = read_input(args.text_file)
    written = asyncio.run(
        create_voice(
            text=text,
            output_dir=args.output,
            voices=voices,
            words_per_part=args.words,
            mode=args.mode,
            audio_format=args.format,
            rate=args.rate,
        )
    )
    print(f"Finished. {len(written)} file(s) in {args.output}")


if __name__ == "__main__":
    main()
