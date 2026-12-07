#!/usr/bin/env python3
"""
Recover audio from a truncated / unfinalized AAC .m4a recording.

WHEN TO USE THIS
----------------
Phone voice recorders write the MP4 `mdat` (audio payload) incrementally and
patch the header + sample tables only when the recording is finalized. If the
app is killed mid-recording, you get a file whose `moov` index claims the full
duration but whose payload is truncated, and whose sample-size/chunk-offset
tables no longer describe the bytes that actually survived.

Symptoms:
  * `ffprobe` reports the full duration, but the file is far too small for it.
  * `ffmpeg -i in.m4a out.mp3` produces a near-empty file and floods stderr with
    "Reserved bit set", "Number of bands (N) exceeds limit", "channel element
    X.Y is not allocated", "Decode error rate 0.99 exceeds maximum".
  * whisper then transcribes silence.

ffmpeg cannot recover these because it trusts the (now wrong) sample tables.
This script ignores them entirely: it finds the real audio payload, then walks
the raw AAC bitstream with libfaad, which reports how many bytes each frame
actually consumed. That reconstructs true frame boundaries, and lets us resync
past the non-audio (timed-metadata) chunks interleaved into the mdat.

You only ever get back the bytes that survived -- if 15% of the payload was
written before the recorder died, you get ~15% of the recording, from the start.

USAGE
-----
    ./recover-truncated-m4a.py INPUT.m4a [-o OUTPUT.wav] [--verbose]

Then feed the result to transcribe.sh, e.g.:

    ./recover-truncated-m4a.py recording.m4a      # writes recording.recovered.wav
    ./transcribe.sh recording.recovered.wav

REQUIREMENTS
------------
    libfaad.so.2 from faad2 -- the faad2 package on Arch, libfaad2 on Debian/Ubuntu

ACCURACY / LIMITATIONS
----------------------
Validated on a phone voice recording (HE-AAC v1 / SBR, 24 kHz core, mono) against an
intact recording from the same device: median windowed waveform correlation
**0.975** vs ffmpeg's own decode. The audio content is faithful.

BUT the output is **not time-accurate**. Timed-metadata chunks interleaved into
the mdat occasionally decode as plausible AAC frames, inserting a fraction of a
second of junk each time. On the 50-minute reference file the recovered audio
ran ~2% long (about 67 s of accumulated drift by the end).

Consequences:
  * Fine for transcription -- whisper reads content, and the drift is gradual
    enough that speech stays intelligible throughout.
  * Any timestamps in the resulting .vtt drift progressively and should NOT be
    trusted for seeking back into the original recording.
  * Do not use this output for anything that needs sample-accurate timing
    (A/V sync, subtitle alignment).
"""

import argparse
import ctypes
import os
import struct
import sys
import wave

# --------------------------------------------------------------------------
# libfaad bindings
# --------------------------------------------------------------------------


class FrameInfo(ctypes.Structure):
    _fields_ = [
        ("bytesconsumed", ctypes.c_ulong),
        ("samples", ctypes.c_ulong),
        ("channels", ctypes.c_ubyte),
        ("error", ctypes.c_ubyte),
        ("samplerate", ctypes.c_ulong),
        ("sbr", ctypes.c_ubyte),
        ("object_type", ctypes.c_ubyte),
        ("header_type", ctypes.c_ubyte),
        ("num_front_channels", ctypes.c_ubyte),
        ("num_side_channels", ctypes.c_ubyte),
        ("num_back_channels", ctypes.c_ubyte),
        ("num_lfe_channels", ctypes.c_ubyte),
        ("channel_position", ctypes.c_ubyte * 64),
        ("ps", ctypes.c_ubyte),
    ]


class Config(ctypes.Structure):
    _fields_ = [
        ("defObjectType", ctypes.c_ubyte),
        ("defSampleRate", ctypes.c_ulong),
        ("outputFormat", ctypes.c_ubyte),
        ("downMatrix", ctypes.c_ubyte),
        ("useOldADTSFormat", ctypes.c_ubyte),
        ("dontUpSampleImplicitSBR", ctypes.c_ubyte),
    ]


def load_faad():
    try:
        lib = ctypes.CDLL("libfaad.so.2")
    except OSError:
        sys.exit("error: libfaad.so.2 not found. Install the faad2 library.")
    lib.NeAACDecOpen.restype = ctypes.c_void_p
    lib.NeAACDecGetCurrentConfiguration.restype = ctypes.POINTER(Config)
    lib.NeAACDecGetCurrentConfiguration.argtypes = [ctypes.c_void_p]
    lib.NeAACDecSetConfiguration.argtypes = [ctypes.c_void_p, ctypes.POINTER(Config)]
    lib.NeAACDecInit2.restype = ctypes.c_char
    lib.NeAACDecInit2.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ubyte),
    ]
    lib.NeAACDecDecode.restype = ctypes.c_void_p
    lib.NeAACDecDecode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(FrameInfo),
        ctypes.POINTER(ctypes.c_ubyte), ctypes.c_ulong,
    ]
    lib.NeAACDecClose.argtypes = [ctypes.c_void_p]
    return lib


# --------------------------------------------------------------------------
# MP4 parsing -- just enough to find the audio config and the payload
# --------------------------------------------------------------------------


def find_audio_asc(data, verbose=False):
    """Pull the AudioSpecificConfig out of the mp4a sample entry's esds box.

    Returns bytes, or None if it can't be located.
    """
    pos = data.find(b"mp4a")
    while pos != -1:
        esds = data.find(b"esds", pos, pos + 512)
        if esds != -1:
            # esds payload: 4 bytes version/flags, then descriptor chain.
            # Walk to the DecoderSpecificInfo descriptor (tag 0x05).
            p = esds + 8
            end = min(len(data), esds + 512)
            while p < end:
                tag = data[p]
                p += 1
                length = 0
                for _ in range(4):  # expandable length encoding
                    b = data[p]
                    p += 1
                    length = (length << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                if tag == 0x05:
                    asc = data[p:p + length]
                    if verbose:
                        print(f"  AudioSpecificConfig: {asc.hex()}", file=sys.stderr)
                    return asc
                if tag == 0x03:      # ES_Descriptor: skip its 3-byte header
                    p += 3
                elif tag == 0x04:    # DecoderConfigDescriptor: skip 13-byte header
                    p += 13
                else:
                    p += length
        pos = data.find(b"mp4a", pos + 1)
    return None


def describe_asc(asc):
    """Decode the leading fields of an AudioSpecificConfig for reporting."""
    if len(asc) < 2:
        return "unknown"
    bits = int.from_bytes(asc[:4].ljust(4, b"\0"), "big")
    aot = (bits >> 27) & 0x1F
    freq_idx = (bits >> 23) & 0x0F
    chan_cfg = (bits >> 19) & 0x0F
    table = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050,
             16000, 12000, 11025, 8000, 7350, 0, 0, 0]
    names = {1: "AAC-LC", 2: "AAC-LC", 5: "HE-AAC (SBR)", 29: "HE-AACv2 (PS)"}
    return (f"objectType={aot} ({names.get(aot, '?')}), "
            f"coreRate={table[freq_idx]} Hz, channels={chan_cfg}")


def find_mdat_payload(data):
    """Return the offset of the first byte of mdat payload.

    Handles the unfinalized case where the atom's size field is 0 or the
    64-bit-size placeholder, which is exactly what a killed recorder leaves.
    """
    pos = data.find(b"mdat")
    if pos == -1:
        return None
    type_off = pos              # 'mdat' fourcc
    size_off = type_off - 4
    size = struct.unpack(">I", data[size_off:size_off + 4])[0]
    # size == 1 means a 64-bit size follows the fourcc (8 more bytes).
    return type_off + 4 + (8 if size == 1 else 0)


# --------------------------------------------------------------------------
# Bitstream walk
# --------------------------------------------------------------------------


class Decoder:
    """Thin RAII wrapper so we never leak libfaad handles."""

    def __init__(self, lib, asc):
        self.lib = lib
        self.h = lib.NeAACDecOpen()
        cfg = lib.NeAACDecGetCurrentConfiguration(self.h)
        cfg.contents.outputFormat = 1  # FAAD_FMT_16BIT
        lib.NeAACDecSetConfiguration(self.h, cfg)
        sr = ctypes.c_ulong(0)
        ch = ctypes.c_ubyte(0)
        buf = (ctypes.c_ubyte * len(asc)).from_buffer_copy(asc)
        lib.NeAACDecInit2(self.h, buf, len(asc), ctypes.byref(sr), ctypes.byref(ch))
        self.samplerate = sr.value
        self.channels = ch.value

    def close(self):
        if self.h:
            self.lib.NeAACDecClose(self.h)
            self.h = None


def recover(data, lib, asc, verbose=False, max_scan=6000):
    n = len(data)
    buf = (ctypes.c_ubyte * n).from_buffer_copy(data)
    base = ctypes.addressof(buf)

    def ptr(p):
        return ctypes.cast(base + p, ctypes.POINTER(ctypes.c_ubyte))

    window = 1 << 16

    def can_decode_run(start, count=8):
        """Fresh decoder: do `count` consecutive frames decode cleanly from here?

        Requiring a run (not a single frame) is what keeps resync honest -- a
        lone frame decodes by chance often enough to derail the whole walk.
        """
        dec = Decoder(lib, asc)
        info = FrameInfo()
        p = start
        try:
            for k in range(count):
                if p >= n - 2:
                    return False
                lib.NeAACDecDecode(dec.h, ctypes.byref(info), ptr(p), min(window, n - p))
                if info.error != 0 or info.bytesconsumed == 0:
                    return False
                if k > 0 and info.samples == 0:
                    return False
                p += int(info.bytesconsumed)
            return True
        finally:
            dec.close()

    payload = find_mdat_payload(data)
    if payload is None:
        sys.exit("error: no mdat atom found -- this does not look like an MP4/M4A.")
    if verbose:
        print(f"  mdat payload starts at {payload}", file=sys.stderr)

    # The first audio frame is usually a few bytes into the payload (these
    # recorders prepend a small preamble). Find it by trial decode rather than
    # assuming a fixed offset.
    start = None
    for cand in range(payload, min(payload + 4096, n - 16)):
        if data[cand] & 0xE0:      # AAC mono frames open with SCE (bits 000)
            continue
        if can_decode_run(cand, 8):
            start = cand
            break
    if start is None:
        sys.exit("error: could not find a decodable AAC frame in the mdat payload.\n"
                 "       The audio data itself may be absent or encrypted.")
    if verbose:
        print(f"  first audio frame at {start} (payload+{start - payload})", file=sys.stderr)

    # Main walk. Keep ONE decoder alive across resyncs: reopening loses the SBR
    # priming frame each time, which silently drops ~42 ms per resync and makes
    # the output drift progressively out of sync.
    dec = Decoder(lib, asc)
    info = FrameInfo()
    pcm = bytearray()
    p = start
    frames = resyncs = skipped = 0
    first = True
    try:
        while p < n - 16:
            out = lib.NeAACDecDecode(dec.h, ctypes.byref(info), ptr(p), min(window, n - p))
            if info.error == 0 and info.bytesconsumed > 0 and (info.samples > 0 or first):
                if out and info.samples:
                    pcm += ctypes.string_at(out, int(info.samples) * 2)
                p += int(info.bytesconsumed)
                frames += 1
                first = False
                continue
            # Hit interleaved metadata (or damage): scan forward for the next
            # position that sustains a run of clean frames.
            found = None
            for d in range(1, max_scan):
                q = p + d
                if q >= n - 16:
                    break
                if data[q] & 0xE0:
                    continue
                if can_decode_run(q, 8):
                    found = q
                    break
            if found is None:
                break
            skipped += found - p
            p = found
            resyncs += 1
        sr = dec.samplerate or 48000
        ch = dec.channels or 1
    finally:
        dec.close()

    return pcm, sr, ch, {
        "frames": frames, "resyncs": resyncs, "skipped": skipped,
        "end": p, "size": n, "start": start,
    }


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(
        description="Recover audio from a truncated/unfinalized AAC .m4a.",
        epilog="Feed the output to transcribe.sh.")
    ap.add_argument("input", help="the corrupted .m4a file")
    ap.add_argument("-o", "--output", help="output .wav (default: alongside input)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        sys.exit(f"error: no such file: {args.input}")

    data = open(args.input, "rb").read()
    stem = os.path.splitext(args.input)[0]
    out_wav = args.output or stem + ".recovered.wav"

    print(f"Reading {args.input} ({len(data):,} bytes)", file=sys.stderr)
    lib = load_faad()

    asc = find_audio_asc(data, args.verbose)
    if asc is None:
        # HE-AAC mono 24 kHz core / 48 kHz output -- the common phone-recorder default.
        asc = bytes.fromhex("2b098800")
        print("  warning: no esds found; assuming HE-AAC mono 24kHz", file=sys.stderr)
    print(f"  codec: {describe_asc(asc)}", file=sys.stderr)

    pcm, sr, ch, stats = recover(data, lib, asc, args.verbose)
    if not pcm:
        sys.exit("error: recovered no audio.")

    duration = len(pcm) / 2 / ch / sr
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(pcm))

    consumed = stats["end"] - stats["start"]
    total = stats["size"] - stats["start"]
    print(f"\nRecovered {stats['frames']:,} frames -> {duration/60:.1f} min "
          f"({duration:.0f}s) at {sr} Hz, {ch}ch", file=sys.stderr)
    print(f"  resyncs: {stats['resyncs']:,} ({stats['skipped']:,} non-audio bytes skipped)",
          file=sys.stderr)
    print(f"  consumed {consumed:,}/{total:,} payload bytes "
          f"({100.0*consumed/total:.1f}%)", file=sys.stderr)
    print(f"  wrote {out_wav}", file=sys.stderr)

    print("\nNOTE: only the bytes the recorder actually flushed are recoverable.",
          file=sys.stderr)
    print("      A short result means the rest of the recording was never written.",
          file=sys.stderr)
    print("      Content is faithful (~0.97 correlation) but timing drifts ~2% long,",
          file=sys.stderr)
    print("      so treat any resulting .vtt timestamps as unreliable.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
