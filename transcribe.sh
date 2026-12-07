#!/usr/bin/env bash

# Transcribes audio to text using whisper.cpp. Accepts either a local audio file
# or a URL (YouTube or other yt-dlp-supported sites). Local audio files are
# converted to MP3 via ffmpeg; URLs are downloaded and extracted as MP3 via yt-dlp.
# In both cases, whisper-cli produces .txt and .vtt transcription files.
# whisper runs on a free GPU (see whisper-gpu), so two transcriptions can run at once.
# Usage: ./transcribe.sh <audio-file-or-url>

set -euo pipefail

# --- CONFIG ---
# Your whisper.cpp checkout; set WHISPER_ROOT in the environment to use another one.
WHISPER_ROOT="${WHISPER_ROOT:-${HOME}/github.com/ggerganov/whisper.cpp}"
PGM="${WHISPER_ROOT}/build/bin/whisper-cli"
MODEL="${WHISPER_ROOT}/models/ggml-medium.en.bin"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- FUNCTIONS ---
convert_audio_to_mp3() {
    local RAW=$1
    local MP3="${RAW%.*}.mp3"

    if [[ -e "${MP3}" ]]; then
        echo "========================================" >&2
        echo "Audio file already exists: ${MP3}" >&2
        echo "========================================" >&2
        echo "" >&2
        echo "${MP3}"
        return
    fi

    ffmpeg -i "${RAW}" -codec:a libmp3lame -q:a 0 "${MP3}" >&2
    echo "${MP3}"
}

download_and_extract_audio() {
    local URL=$1

    yt-dlp \
        --extractor-args "youtube:player-client=android" \
        --no-playlist \
        --restrict-filenames \
        -o "%(title).80s.%(ext)s" \
        --extract-audio \
        --audio-format mp3 \
        --audio-quality 0 \
        "$URL"
}

transcribe_audio() {
    local MP3=$1
    local SOURCE=${2:-$1}
    local BASENAME="${MP3%.mp3}"

    # Holds a GPU until this script exits.
    source "${SCRIPT_DIR}/whisper-gpu"

    echo
    echo "================================================="
    echo "[$(date +"%Y%m%d.%H%M%S")] Transcribing: ${MP3}"
    echo "================================================="
    echo

    "${PGM}" \
        --output-txt \
        --output-vtt \
        --output-file "${BASENAME}" \
        --model "${MODEL}" \
        "${MP3}"

    # Remove empty lines from .vtt to reduce token usage during analysis
    sed -i.bak '/^$/d' "${BASENAME}.vtt"
    rm -f "${BASENAME}.vtt.bak"

    # Re-decode any stretch where whisper got stuck repeating itself.
    python3 "${SCRIPT_DIR}/loop-guard.py" "${BASENAME}.vtt" "${MP3}" --whisper "${PGM}" --model "${MODEL}" \
        || echo "WARNING: loop-guard.py failed; the transcript is left as first decoded" >&2

    # Duration from the source: an unfinalized recording keeps claiming its full length.
    local DUR WORDS
    DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "${SOURCE}" 2>/dev/null || true)
    WORDS=$(wc -w < "${BASENAME}.txt")
    if [[ -n "${DUR}" ]] && awk -v d="${DUR}" -v w="${WORDS}" 'BEGIN { exit !(d > 120 && w / (d / 60) < 60) }'; then
        echo "WARNING: ${WORDS} words for $(awk -v d="${DUR}" 'BEGIN { printf "%.0f", d / 60 }') min of audio." >&2
        echo "  That is a failed decode, not a quiet room. If ffmpeg reported AAC errors, the recording is" >&2
        echo "  unfinalized: recover it with ${SCRIPT_DIR}/recover-truncated-m4a.py and transcribe the .recovered.wav" >&2
    fi

    echo "✅ Done: ${BASENAME}.txt and ${BASENAME}.vtt"
}

# --- MAIN ---
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <audio-file-or-url>"
    exit 1
fi

INPUT=$1

if [[ "$INPUT" == http://* || "$INPUT" == https://* ]]; then
    # URL input: download via yt-dlp, then transcribe
    if [[ "$INPUT" == *.mp3 ]]; then
        MP3="$INPUT"
    else
        download_and_extract_audio "$INPUT"
        # Find the last mp3 created by yt-dlp
        MP3=$(ls -t *.mp3 | head -1)
    fi

    if [[ -z "$MP3" ]]; then
        echo "Error: No MP3 file found."
        exit 1
    fi

    NEW_MP3=$(sed 's/\.\+\.mp3$/.mp3/' <<< "$MP3")

    if [[ "$MP3" != "$NEW_MP3" ]]; then
        mv -f "$MP3" "$NEW_MP3"
    fi

    MP3="$NEW_MP3"
    SOURCE="$MP3"

    if [[ ! -e "${MP3}" ]]; then
        echo "File not found: ${MP3}"
        exit 1
    fi
else
    # Local file input: convert to MP3, then transcribe
    if [[ ! -e "${INPUT}" ]]; then
        echo "File not found: ${INPUT}"
        exit 1
    fi

    SOURCE="${INPUT}"
    MP3=$(convert_audio_to_mp3 "${INPUT}")
fi

transcribe_audio "$MP3" "$SOURCE"
