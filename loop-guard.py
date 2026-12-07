#!/usr/bin/env python3
"""
Find and repair whisper repetition loops in a .vtt (and its .txt twin).

WHEN THIS HAPPENS
-----------------
whisper.cpp feeds each 30 s window the text it decoded before (its "context").
In silence, applause or an off-mic Q&A that context can take over: the decoder
repeats one phrase ("I have a question. I have a question. ...") window after
window, often to the end of the file, and the speech underneath is lost.

WHAT THIS DOES
--------------
1. Flags looped cues: a cue of 8+ words with under 35% distinct words, or 3+
   consecutive cues with the same text, plus any short fragment right after a
   flagged cue that uses only that cue's words (where loops usually end).
2. Merges flagged cues less than 30 s apart into regions; a region needs 3+
   flagged cues or 20+ s to count (a single odd cue is only reported).
3. Re-decodes each region with NO carried context (-mc 0), starting at a cue
   boundary ~30 s before the loop (the first pass's timing drifts as it slides
   into a loop, so a closer seam repeats or drops words) and ending where the
   clean cues resume, or at the end of the audio. whisper keeps absolute
   timestamps with -ot/-d.
4. Splices the new cues in, marked by a NOTE line, rewrites the .vtt and .txt
   in place, and re-checks the region. A loop that survives -mc 0 is reported,
   not hidden.

USAGE
-----
    loop-guard.py FILE.vtt AUDIO --whisper whisper-cli --model ggml-medium.en.bin

AUDIO is what the first pass decoded (the same clock as the .vtt). The .txt is
taken to be FILE.txt and is rebuilt from the cues (whisper writes one line per
cue in both files). transcribe.sh runs this after every decode.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

TS = re.compile(r"(\d+):(\d\d):(\d\d)\.(\d{3}) --> (\d+):(\d\d):(\d\d)\.(\d{3})")


def secs(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def fmt(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def parse(path):
    """Return (header lines, cues); a cue is [start, end, [text lines]]."""
    header, cues = [], []
    for line in open(path, encoding="utf-8").read().splitlines():
        m = TS.match(line)
        if m:
            g = m.groups()
            cues.append([secs(*g[:4]), secs(*g[4:]), []])
        elif cues:
            if line.strip():
                cues[-1][2].append(line)
        elif line.strip():
            header.append(line)
    return header or ["WEBVTT"], cues


def words(cue):
    return re.findall(r"[a-z0-9']+", " ".join(cue[2]).lower())


def flagged(cues):
    """Indices of cues that look like a repetition loop."""
    bad = set()
    for i, c in enumerate(cues):
        w = words(c)
        if len(w) >= 8 and len(set(w)) / len(w) < 0.35:
            bad.add(i)
    i = 0
    while i < len(cues):
        j = i
        key = " ".join(words(cues[i]))
        while key and j + 1 < len(cues) and " ".join(words(cues[j + 1])) == key:
            j += 1
        if j - i >= 2:
            bad.update(range(i, j + 1))
        i = j + 1
    # A loop often ends in a fragment too short to judge ("a question."): absorb a cue
    # that follows a flagged one and uses only that cue's words.
    for i in range(1, len(cues)):
        w = set(words(cues[i]))
        if i - 1 in bad and i not in bad and w and w <= set(words(cues[i - 1])):
            bad.add(i)
    return sorted(bad)


def regions(cues, bad):
    out = []
    for i in bad:
        if out and cues[i][0] - cues[out[-1][1]][1] <= 30:
            out[-1][1] = i
        else:
            out.append([i, i])
    keep = []
    for a, b in out:
        n = sum(1 for i in bad if a <= i <= b)
        if n >= 3 or cues[b][1] - cues[a][0] >= 20:
            keep.append((a, b))
        else:
            print(f"loop-guard: odd cue at {fmt(cues[a][0])} left as is: {' '.join(cues[a][2])[:70]}",
                  file=sys.stderr)
    return keep


def phrase(cues, a, b):
    from collections import Counter
    grams = Counter()
    for c in cues[a:b + 1]:
        w = words(c)
        grams.update(" ".join(w[k:k + 4]) for k in range(max(0, len(w) - 3)))
    return grams.most_common(1)[0][0] if grams else ""


def redecode(audio, t0, t1, whisper, model, tmp):
    out = os.path.join(tmp, f"fix_{int(t0)}")
    cmd = [whisper, "-m", model, "-mc", "0", "--output-vtt", "-ot", str(int(t0 * 1000))]
    if t1 is not None:
        cmd += ["-d", str(int((t1 - t0) * 1000))]
    cmd += ["--output-file", out, audio]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return parse(out + ".vtt")[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("vtt")
    ap.add_argument("audio")
    ap.add_argument("--whisper", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()

    header, cues = parse(a.vtt)
    found = regions(cues, flagged(cues))
    if not found:
        return
    out, notes, last = [], [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for ra, rb in found:
            target = max(0.0, cues[ra][0] - 30)
            i0 = max([k for k in range(last, ra + 1) if cues[k][0] <= target] or [last])
            t0 = cues[i0][0] if i0 > last or last > 0 else 0.0
            t1 = cues[rb + 1][0] if rb + 1 < len(cues) else None
            rep = phrase(cues, ra, rb)
            print(f"loop-guard: loop {fmt(cues[ra][0])}-{fmt(cues[rb][1])} (\"{rep}\"); "
                  f"re-decoding {fmt(t0)}-{fmt(t1) if t1 is not None else 'end'} with -mc 0",
                  file=sys.stderr)
            new = [c for c in redecode(a.audio, t0, t1, a.whisper, a.model, tmp)
                   if t1 is None or c[0] < t1]
            out.extend(cues[last:i0])
            note = (f"NOTE loop guard: {fmt(t0)} to {fmt(t1) if t1 is not None else 'end'} re-decoded "
                    f"without carried context (-mc 0); the first pass repeated \"{rep}\". The first pass's "
                    f"timing drifts as it slides into a loop, so a few words at this seam may be repeated or "
                    f"missing")
            out.append(note)
            out.extend(new)
            still = regions(new, flagged(new)) if new else []
            for sa, sb in still:
                print(f"loop-guard: WARNING: still looping after -mc 0 at {fmt(new[sa][0])}-{fmt(new[sb][1])}",
                      file=sys.stderr)
            notes.append((t0, t1, len(new)))
            last = rb + 1
        out.extend(cues[last:])

    lines, text = list(header), []
    for c in out:
        if isinstance(c, str):
            lines.append(c)
            continue
        lines.append(f"{fmt(c[0])} --> {fmt(c[1])}")
        lines.extend(c[2])
        text.extend(c[2])
    open(a.vtt, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    txt = os.path.splitext(a.vtt)[0] + ".txt"
    if os.path.exists(txt):
        open(txt, "w", encoding="utf-8").write("\n".join(text) + "\n")
    for t0, t1, n in notes:
        print(f"loop-guard: spliced {n} new cues into {fmt(t0)}-{fmt(t1) if t1 is not None else 'end'}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
