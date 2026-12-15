#!/usr/bin/env python
"""
diarize_ass.py - tag the speakers of .ass subtitle lines from the audio, and
from the picture if a video is given.

For each Dialogue line, the matching stretch of audio is cut out and given:
  * a speaker embedding (SpeechBrain ECAPA-TDNN, trained on VoxCeleb)
  * a pitch track (librosa pYIN)

The lines are clustered by voice, clusters with the same pitch are merged
(--pitch-tol), each cluster is labelled Female/Male by its voice, and the
result goes into the Actor (Name) field: Female1, Female2, Male1, ...
numbered by speaking time, most talkative first.

With a video, faces.py finds who is visibly talking in each line. Those lines go
to that person, whatever the voice; the rest are matched to the voices of the
people seen, or become a new speaker if they sound like none of them.

The audio must already be aligned with the subtitles. If the audio starts
later on the subtitle timeline, give its start time with --offset.

    python diarize_ass.py episode.mp4 episode.ass        sound and picture
    python diarize_ass.py episode.wav episode.ass        sound only
    python diarize_ass.py clip.wav episode.ass --offset 0:01:15.38
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

SR = 16000
NARRATOR = 0.08          # head start of the main speaker in narration
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv"}
HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- ASS

def parse_time(s: str) -> float:
    s = s.strip()
    parts = s.split(":")
    sec = 0.0
    for p in parts:
        sec = sec * 60 + float(p)
    return sec


@dataclass
class Line:
    idx: int            # index into the file's list of text lines
    start: float
    end: float
    style: str
    name: str
    text: str
    emb: np.ndarray | None = None
    f0: np.ndarray = field(default_factory=lambda: np.zeros(0))
    voiced_ratio: float = 0.0
    cluster: int = -1
    score: float = float("nan")    # cosine similarity to its speaker's centroid
    note: str = ""
    how: str = "voice"             # what decided the speaker: given, face, voice+face, voice
    given: str = ""                # name typed into the Actor field of the input

    @property
    def dur(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def plain(self) -> str:
        import re
        t = re.sub(r"\{[^}]*\}", "", self.text)
        return t.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ").strip()


class AssFile:
    def __init__(self, path: str):
        raw = open(path, "rb").read()
        self.bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        self.nl = "\r\n" if "\r\n" in text else "\n"
        self.rows = text.split(self.nl)
        self.lines: list[Line] = []
        self.fmt: list[str] | None = None
        section = ""
        for i, row in enumerate(self.rows):
            s = row.strip()
            if s.startswith("[") and s.endswith("]"):
                section = s.lower()
                continue
            if section != "[events]":
                continue
            if s.lower().startswith("format:"):
                self.fmt = [f.strip().lower() for f in s.split(":", 1)[1].split(",")]
                continue
            if row.startswith("Dialogue:"):
                if self.fmt is None:
                    raise SystemExit("No Format: line in [Events]")
                vals = row.split(":", 1)[1].lstrip().split(",", len(self.fmt) - 1)
                d = dict(zip(self.fmt, vals))
                self.lines.append(Line(i, parse_time(d["start"]), parse_time(d["end"]),
                                       d.get("style", ""), d.get("name", ""), d.get("text", "")))
        if self.fmt is None or "name" not in self.fmt:
            raise SystemExit("[Events] Format has no Name field")

    def set_name(self, line: Line, name: str):
        row = self.rows[line.idx]
        head, body = row.split(":", 1)
        lead = body[: len(body) - len(body.lstrip())]
        vals = body.lstrip().split(",", len(self.fmt) - 1)
        vals[self.fmt.index("name")] = name
        self.rows[line.idx] = f"{head}:{lead}{','.join(vals)}"

    def save(self, path: str):
        data = self.nl.join(self.rows).encode("utf-8")
        with open(path, "wb") as f:
            f.write((b"\xef\xbb\xbf" if self.bom else b"") + data)


# ------------------------------------------------------------------------- audio

def load_audio(path: str) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 (ffmpeg if present)."""
    ff = shutil.which("ffmpeg")
    if ff:
        cmd = [ff, "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1",
               "-ar", str(SR), "-f", "s16le", "-"]
        pcm = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    import soundfile as sf
    import torch
    import torchaudio.functional as AF
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(1)
    if sr != SR:
        a = AF.resample(torch.from_numpy(a), sr, SR).numpy()
    return a


def cut(audio: np.ndarray, s: float, e: float) -> np.ndarray:
    a, b = max(0, int(s * SR)), min(len(audio), int(e * SR))
    return audio[a:b] if b > a else np.zeros(0, np.float32)


# ---------------------------------------------------------------------- features

def load_encoder(device: str):
    from speechbrain.inference.speaker import EncoderClassifier
    kw = {}
    try:  # Windows without developer mode cannot symlink model files
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY
    except ImportError:
        pass
    return EncoderClassifier.from_hparams(
        "speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.join(HERE, "pretrained_models", "spkrec-ecapa-voxceleb"),
        run_opts={"device": device}, **kw)


def embed(encoder, seg: np.ndarray, win: float = 3.0) -> np.ndarray:
    """ECAPA embedding; long segments are averaged over ~3 s windows."""
    import torch
    n = int(win * SR)
    if len(seg) <= int(1.5 * n):
        chunks = [seg]
    else:
        k = int(math.ceil(len(seg) / n))
        chunks = np.array_split(seg, k)
    batch = torch.zeros(len(chunks), max(len(c) for c in chunks))
    lens = torch.zeros(len(chunks))
    for i, c in enumerate(chunks):
        batch[i, : len(c)] = torch.from_numpy(np.ascontiguousarray(c))
        lens[i] = len(c) / batch.shape[1]
    with torch.no_grad():
        v = encoder.encode_batch(batch, lens).squeeze(1).cpu().numpy()
    w = np.array([len(c) for c in chunks], float)
    v = (v / np.linalg.norm(v, axis=1, keepdims=True) * w[:, None]).sum(0)
    return v / (np.linalg.norm(v) + 1e-9)


def pitch(seg: np.ndarray) -> tuple[np.ndarray, float]:
    import librosa
    if len(seg) < 2048:
        return np.zeros(0), 0.0
    f0, voiced, _ = librosa.pyin(seg, fmin=60, fmax=500, sr=SR,
                                 frame_length=1024, hop_length=320)
    f0 = f0[voiced & np.isfinite(f0)]
    return f0.astype(np.float32), float(voiced.mean())


def semitones(a: float, b: float) -> float:
    return abs(12 * math.log2(a / b)) if a > 0 and b > 0 else float("inf")


# -------------------------------------------------------------------- clustering

def agglomerate(E: np.ndarray, threshold: float, n: int | None) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering
    if len(E) == 1:
        return np.zeros(1, int)
    kw = dict(metric="cosine", linkage="average")
    if n:
        ac = AgglomerativeClustering(n_clusters=min(n, len(E)), **kw)
    else:
        ac = AgglomerativeClustering(n_clusters=None, distance_threshold=1 - threshold, **kw)
    return ac.fit_predict(E)


def centroids(E, labels):
    C = {}
    for c in np.unique(labels):
        if c < 0:
            continue
        v = E[labels == c].mean(0)
        C[int(c)] = v / (np.linalg.norm(v) + 1e-9)
    return C


def cluster_pitch(lines, members) -> float:
    f = np.concatenate([lines[i].f0 for i in members] + [np.zeros(0)])
    return float(np.median(f)) if len(f) >= 5 else 0.0


def diarize(lines: list[Line], args) -> dict[int, dict]:
    usable = [i for i, l in enumerate(lines) if l.emb is not None]
    if not usable:
        return {}
    E = np.stack([lines[i].emb for i in usable])
    dur = np.array([lines[i].dur for i in usable])

    # 1. cluster the longer lines (their embeddings are trustworthy) ...
    anchor = dur >= args.min_anchor
    if anchor.sum() < 2:
        anchor[:] = True
    lab = np.full(len(usable), -1)
    lab[anchor] = agglomerate(E[anchor], args.threshold, args.num_speakers)

    # 2. ... then give each short line to its nearest speaker centroid
    #    (optionally also re-place the long ones, --refine rounds)
    C = centroids(E, lab)
    keys = list(C)
    M = np.stack([C[k] for k in keys])
    near = np.array([keys[j] for j in (E @ M.T).argmax(1)])
    lab[~anchor] = near[~anchor]
    for _ in range(args.refine):
        C = centroids(E, lab)
        keys = list(C)
        M = np.stack([C[k] for k in keys])
        lab = np.array([keys[j] for j in (E @ M.T).argmax(1)])

    def groups():
        g = {}
        for j, c in enumerate(lab):
            g.setdefault(int(c), []).append(usable[j])
        return g

    def same_gender(pa, pb):
        return (pa >= args.female_hz) == (pb >= args.female_hz)

    # 3. same pitch = same speaker: merge clusters whose median pitch is
    #    within --pitch-tol semitones, closest pair first
    def merge_by_pitch():
        if args.pitch_tol <= 0 or args.num_speakers:
            return
        while True:
            g = groups()
            P = {c: cluster_pitch(lines, m) for c, m in g.items()}
            best = None
            for a in g:
                for b in g:
                    if a >= b or not P[a] or not P[b] or not same_gender(P[a], P[b]):
                        continue
                    d = semitones(P[a], P[b])
                    if d <= args.pitch_tol and (best is None or d < best[0]):
                        best = (d, a, b)
            if not best:
                return
            lab[lab == best[2]] = best[1]

    # 4. speakers with almost no speech are usually stray lines of someone
    #    else: hand each of their lines to the most similar voice, but only
    #    among speakers of compatible pitch (a clearly different pitch stays
    #    a different speaker)
    def fold_small():
        while True:
            g = groups()
            secs = {c: sum(lines[i].dur for i in m) for c, m in g.items()}
            small = sorted((c for c in g if secs[c] < args.min_speaker_sec), key=secs.get)
            if len(g) <= 1:
                return
            C = centroids(E, lab)
            P = {c: cluster_pitch(lines, m) for c, m in g.items()}
            done = False
            for c in small:
                big = [k for k in g if k != c and secs[k] >= args.min_speaker_sec]
                # the pitch of one or two lines (a shout, a whisper) proves
                # nothing, so the pitch guard needs at least 3 lines
                if len(g[c]) >= 3 and P[c]:
                    ok = [k for k in big if not P[k] or
                          (same_gender(P[c], P[k]) and semitones(P[c], P[k]) <= args.fold_pitch_tol)]
                else:
                    ok = big
                if not ok:
                    continue
                for j in np.where(lab == c)[0]:
                    lab[j] = max(ok, key=lambda k: float(E[j] @ C[k]))
                    lines[usable[j]].note = "stray voice, given to closest speaker"
                done = True
                break
            if not done:
                return

    # 3b. merge whole speakers whose average voices are very alike; this may
    #     cross the female/male pitch line (a narrator's softer lines can sit
    #     a few Hz below it)
    def merge_by_voice():
        if args.merge_sim >= 1 or args.num_speakers:
            return
        while True:
            C = centroids(E, lab)
            keys = list(C)
            if len(keys) < 2:
                return
            M = np.stack([C[k] for k in keys])
            S = M @ M.T
            np.fill_diagonal(S, -1)
            a, b = np.unravel_index(S.argmax(), S.shape)
            if S[a, b] < args.merge_sim:
                return
            lab[lab == keys[b]] = keys[a]

    merge_by_pitch()
    merge_by_voice()
    fold_small()
    merge_by_pitch()
    merge_by_voice()

    # names typed into the Actor field: a cluster takes the name most of its
    # named lines carry, clusters with the same name merge, named lines stay
    given = [lines[i].given for i in usable]
    col: dict[str, int] = {}
    for c in sorted(set(lab)):
        g = Counter(given[j] for j in np.where(lab == c)[0] if given[j])
        if g:
            col.setdefault(g.most_common(1)[0][0], c)
    for c in sorted(set(lab)):
        g = Counter(given[j] for j in np.where(lab == c)[0] if given[j])
        if g and col[g.most_common(1)[0][0]] != c:
            lab[lab == c] = col[g.most_common(1)[0][0]]
    for g in sorted({x for x in given if x} - set(col)):
        col[g] = max([int(lab.max())] + list(col.values())) + 1
    fixed = np.array([bool(x) for x in given])
    for j in np.where(fixed)[0]:
        lab[j] = col[given[j]]

    # 3c. turn smoothing: a speaker change between two lines that follow
    #     each other closely costs --smooth (fading with the gap), so a short
    #     line between two lines of the same voice joins that voice unless its
    #     own audio clearly says otherwise (Viterbi over the lines in time order)
    if args.smooth > 0:
        order = sorted(range(len(usable)), key=lambda j: lines[usable[j]].start)
        for _ in range(2):
            C = centroids(E, lab)
            keys = list(C)
            M = np.stack([C[k] for k in keys])
            raw = E[order] @ M.T                      # (n, K)
            # short lines ("Mad?", a shout) carry little voice evidence, so
            # their vote counts less and the surrounding turn decides more
            w = np.clip(dur[order] / args.smooth_full, 0.25, 1.0)
            em = raw * w[:, None]
            # ... but a line is never pulled to a voice it clearly does not
            # match (below --smooth-floor), unless it matches nobody at all
            veto = (raw < args.smooth_floor) & (raw.max(1, keepdims=True) >= args.smooth_floor)
            em[veto] = -10.0
            for t, j in enumerate(order):
                if fixed[j]:
                    em[t] = -10.0
                    em[t, keys.index(lab[j])] = 10.0
            path = best_path([lines[usable[j]] for j in order], em, args)
            new = lab.copy()
            for t, j in enumerate(order):
                new[j] = keys[path[t]]
            if np.array_equal(new, lab):
                break
            lab[:] = new

    # final scores
    C = centroids(E, lab)
    for j, i in enumerate(usable):
        lines[i].cluster = int(lab[j])
        lines[i].score = float(E[j] @ C[int(lab[j])])

    info = {}
    for c, m in groups().items():
        p = cluster_pitch(lines, m)
        info[c] = dict(members=m, pitch=p, secs=sum(lines[i].dur for i in m),
                       female=p >= args.female_hz, name=next((g for g, k in col.items() if k == c), ""))
    for i in usable:
        if lines[i].given:
            lines[i].how = "given"
    return info


def best_path(lines: list[Line], em: np.ndarray, args) -> np.ndarray:
    """Viterbi: the best speaker per line (lines in time order), where changing
    speaker between closely spaced lines costs --smooth."""
    n, K = em.shape
    score = em[0].copy()
    back = np.zeros((n, K), int)
    for t in range(1, n):
        gap = max(0.0, lines[t].start - lines[t - 1].end)
        best = int(score.argmax())
        switch = score[best] - args.smooth * math.exp(-gap / args.smooth_gap)
        back[t] = np.where(score >= switch, np.arange(K), best)
        score = np.maximum(score, switch) + em[t]
    path = np.zeros(n, int)
    path[-1] = int(score.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def diarize_with_faces(lines: list[Line], person: np.ndarray, hint: np.ndarray, args) -> dict[int, dict]:
    """Lines with a visible talker belong to that person. Their audio shows what
    each person sounds like, and that decides the remaining lines."""
    order = sorted(range(len(lines)), key=lambda i: lines[i].start)
    lines, person, hint = [lines[i] for i in order], person[order], hint[order]
    dim = next((len(l.emb) for l in lines if l.emb is not None), 192)
    E = np.stack([l.emb if l.emb is not None else np.zeros(dim) for l in lines])
    dur = np.array([l.dur for l in lines])
    has = np.array([l.emb is not None for l in lines])
    person, hint, col = apply_given(lines, person, hint, E, dur)
    lab = person.copy()

    def voices(K, skip=-1):
        use = np.arange(len(lab)) != skip
        V = np.stack([(E[m] * np.minimum(dur[m], 2.0)[:, None]).sum(0) for m in ((lab == k) & use for k in range(K))])
        return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)

    # voice-over on a slightly moving mouth: the line clearly sounds like somebody else
    over = []
    for i in np.where((person >= 0) & has)[0]:
        if hint[i, person[i]] < 2.0 and not lines[i].given:
            sim = voices(hint.shape[1], skip=i) @ E[i]
            own = sim[person[i]] if (person == person[i]).sum() > 1 else 0.3
            if sim.max() >= 0.5 and sim.max() - own >= 0.3:
                over.append(i)
    hint[over, person[over]] = 0.0
    person[over] = lab[over] = -1
    # a visible closed mouth is no evidence against a voice: inner voice and
    # narration often play over a silent face
    hint = np.clip(hint, 0, 1)

    # voices that never talk on screen (narrator, phone): a group of unseen
    # lines that sounds alike, and unlike everybody seen, is a new speaker
    K = hint.shape[1]
    free = np.where((lab < 0) & has & (dur >= args.min_anchor))[0]
    if len(free) > 1:
        V = voices(K)
        g = agglomerate(E[free], args.threshold, None)
        for c in np.unique(g):
            m = free[g == c]
            v = E[m].mean(0)
            v /= np.linalg.norm(v) + 1e-9
            if dur[m].sum() >= args.min_speaker_sec and float((V @ v).max()) < args.new_voice:
                lab[m] = K
                K += 1
    hint = np.hstack([hint, np.zeros((len(lines), K - hint.shape[1]))])

    V = voices(K)
    raw = E @ V.T
    em = raw * np.clip(dur / args.smooth_full, 0.25, 1.0)[:, None] + args.face_hint * hint
    # a long stretch in which nobody on screen talks is probably narration:
    # there, between voices that sound alike, favour the main speaker
    talk = np.array([dur[lab == k].sum() for k in range(K)])
    silent = (person < 0) & (hint.max(1, initial=-1) < 0.3)
    for run in np.split(np.arange(len(lines)), np.where(np.diff(silent))[0] + 1):
        if silent[run[0]] and len(run) >= args.narration:
            em[run, int(talk.argmax())] += NARRATOR
    em[:, np.bincount(lab[lab >= 0], minlength=K) == 0] = -10.0      # nobody left there
    seen = np.where(person >= 0)[0]
    em[seen] = -10.0
    em[seen, person[seen]] = 10.0
    path = best_path(lines, em, args)

    info = {}
    for i, l in enumerate(lines):
        l.cluster = int(path[i])
        l.score = float(raw[i, path[i]]) if has[i] else float("nan")
        l.how = ("given" if l.given else "face" if person[i] >= 0
                 else "voice+face" if hint[i, path[i]] > 0.3 else "voice")
        l.note = ""
        info.setdefault(l.cluster, []).append(i)
    out = {}
    for c, m in info.items():
        p = cluster_pitch(lines, m)
        out[c] = dict(members=[order[i] for i in m], pitch=p, secs=float(dur[m].sum()),
                      female=p >= args.female_hz, name=next((g for g, k in col.items() if k == c), ""))
    return out


def apply_given(lines: list[Line], person: np.ndarray, hint: np.ndarray, E: np.ndarray, dur: np.ndarray):
    """Names typed into the Actor field are certain.
    * A named line on screen names its face group - unless its voice says the
      face was the wrong one (then only that line takes the name).
    * Other names join the unnamed person whose voice they clearly match,
      or become a person of their own.
    * Groups with the same name are one person.
    Returns the new person and hint arrays and {name: person}."""
    n, K0 = len(lines), hint.shape[1]
    person = person.copy()

    def voice(mask):
        v = (E[mask] * np.minimum(dur[mask], 2.0)[:, None]).sum(0)
        return v / (np.linalg.norm(v) + 1e-9)

    named = [i for i, l in enumerate(lines) if l.given]
    vote: dict[int, Counter] = {}
    for i in named:
        k = person[i]
        if k < 0:
            continue
        others = np.arange(n) != i
        if E[i].any() and ((person == k) & others).any():
            s = np.array([voice((person == j) & others) for j in range(K0)]) @ E[i]
            if s.max() - s[k] > 0.15:
                person[i] = -1                   # the face was the wrong one
                continue
        vote.setdefault(int(k), Counter())[lines[i].given] += 1
    col: dict[str, int] = {}
    remap = np.arange(K0)
    for k in sorted(vote):
        g = vote[k].most_common(1)[0][0]
        if g in col:
            remap[k] = col[g]
        else:
            col[g] = k
    person = np.where(person >= 0, remap[np.maximum(person, 0)], -1)
    K = K0
    free = [k for k in range(K0) if remap[k] == k and k not in col.values() and (person == k).any()]
    for g in sorted({lines[i].given for i in named} - set(col)):
        m = np.array([lines[i].given == g and E[i].any() for i in range(n)])
        s = np.array([voice((person == k) & ~m) @ voice(m) for k in free]) if m.any() and free else np.zeros(0)
        top = np.argsort(-s)
        if len(s) and s[top[0]] >= 0.25 and (len(s) == 1 or s[top[0]] - s[top[1]] >= 0.12):
            col[g] = free.pop(int(top[0]))
        else:
            col[g], K = K, K + 1
    new = np.full((n, K), -np.inf)
    for k in range(K0):
        new[:, remap[k]] = np.maximum(new[:, remap[k]], hint[:, k])
    new[np.isinf(new)] = 0.0
    for i in named:
        person[i] = col[lines[i].given]
        new[i, person[i]] = max(new[i, person[i]], 1.0)
    return person, new, col


def set_gender(lines: list[Line], info: dict[int, dict], args):
    """Female or male by the sound of the voice, not by pitch alone: shouting men
    and low-voiced women fool a pitch limit. What female and male voices sound
    like is learned from this episode's lines with an unmistakable pitch."""
    hz = [(l, float(np.median(l.f0))) for l in lines if l.emb is not None and len(l.f0) >= 10]
    low = [l.emb for l, f in hz if 85 <= f <= 130]
    high = [l.emb for l, f in hz if 165 <= f <= 260]
    for d in info.values():
        d["unsure"] = bool(d["pitch"]) and semitones(d["pitch"], args.female_hz) < 0.6
    if args.by_pitch or len(low) < 5 or len(high) < 5:
        return
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    axis = unit(np.mean(high, 0)) - unit(np.mean(low, 0))
    for d in info.values():
        e = [lines[i].emb for i in d["members"] if lines[i].emb is not None]
        if e:
            s = float(unit(np.mean(e, 0)) @ axis)
            d["female"], d["unsure"] = s > 0, abs(s) < 0.1


KIN = {"mom": "Mom", "mother": "Mom", "mum": "Mom", "mommy": "Mom", "mama": "Mom", "dad": "Dad",
       "father": "Dad", "daddy": "Dad", "papa": "Dad", "grandma": "Grandma", "granny": "Grandma",
       "grandmother": "Grandma", "grandpa": "Grandpa", "grandfather": "Grandpa", "aunt": "Aunt",
       "auntie": "Aunt", "uncle": "Uncle"}
FEMALE_KIN = {"Mom", "Grandma", "Aunt"}
NOT_NAMES = set("""Sorry Fine Not Here Home Back Done Okay Ok Just So Really Going The A An Your His Her
Their My Our Pregnant Serious Coming Telling Leaving Afraid Glad Happy Ready Sure Single Married Busy
Free Alone Still Already Also Always Never No Only On In At With From Tired Late God Mom Dad Sir Madam
Yours Totally Very Too Being Doing Getting Trying Talking Asking Here There Right Good Well Out Off""".split())
INTRO = re.compile(r"\b(?:I'm|I am|[Mm]y name is|[Mm]y name's|[Cc]all me)\s+"
                   r"((?:(?:Mr|Mrs|Ms|Dr)\.?\s)?[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
VOCATIVE = re.compile(r"(?:^|,\s*)(" + "|".join(KIN) + r")\s*(?:[,.!?…]|$)", re.I)


def name_speakers(lines: list[Line], info: dict[int, dict], read_names: bool = True) -> dict[int, str]:
    """Each speaker's label: a name typed into the Actor field, else a name the
    dialogue gives away ("I'm Morgan." names the speaker, "Stop it, Mom." the
    person spoken to: Morgan's Mom), else Female1, Male1, ... by speaking time."""
    names = {c: d["name"] for c, d in info.items() if d.get("name")}
    typed = set(names.values())
    if read_names:
        votes: dict[int, Counter] = {}
        for l in lines:
            for m in INTRO.finditer(l.plain):
                n = m.group(1)
                if l.cluster in info and n.split()[0].rstrip(".") not in NOT_NAMES:
                    votes.setdefault(l.cluster, Counter())[n] += 1
        for c in sorted(votes, key=lambda c: -votes[c].most_common(1)[0][1]):
            n = votes[c].most_common(1)[0][0]
            if c not in names and (n not in names.values() or n in typed):
                names[c] = n                  # same as a typed name: the same person
        # kinship words used as a form of address name the person spoken to:
        # the nearest earlier (else later) line within 8 s by somebody else
        timed = sorted((l for l in lines if l.cluster in info), key=lambda l: l.start)
        votes = {}
        for n, l in enumerate(timed):
            for m in VOCATIVE.finditer(l.plain):
                kin = KIN[m.group(1).lower()]
                near = [o for o in timed[n - 1::-1] if l.start - o.end < 8][:6] if n else []
                near += [o for o in timed[n + 1:] if o.start - l.end < 8][:6]
                to = next((o for o in near if o.cluster != l.cluster), None)
                if to is None or (kin in FEMALE_KIN) != info[to.cluster]["female"]:
                    continue
                who = names.get(l.cluster)
                who = who if who and "'s " not in who else None
                votes.setdefault(to.cluster, Counter())[f"{who}'s {kin}" if who else kin] += 1
        for c in sorted(votes, key=lambda c: -votes[c].most_common(1)[0][1]):
            if c in names:
                continue
            n, k = votes[c].most_common(1)[0][0], 2
            base = n
            while n in names.values():
                n, k = f"{base} {k}", k + 1
            names[c] = n
    k = {"Female": 0, "Male": 0}
    for c, d in sorted(info.items(), key=lambda kv: -kv[1]["secs"]):
        if c not in names:
            g = "Female" if d["female"] else "Male"
            k[g] += 1
            while f"{g}{k[g]}" in names.values():
                k[g] += 1
            names[c] = f"{g}{k[g]}"
    return names


def fill_gaps(lines: list[Line], names: dict[int, str]):
    """Lines with no usable audio take the speaker of the nearest line in time."""
    known = [l for l in lines if l.cluster >= 0]
    for l in lines:
        if l.cluster < 0 and known:
            nb = min(known, key=lambda k: abs((k.start + k.end) - (l.start + l.end)))
            l.cluster = nb.cluster
            l.note = (l.note + "; " if l.note else "") + "guessed from neighbour"


# ---------------------------------------------------------------------------- main

def look(args, lines: list[Line], offset: float, out: str):
    """Find the visible talkers; the slow part is cached in <output>.faces.npz."""
    import faces
    cache = os.path.splitext(out)[0] + ".faces.npz"
    spans = [(l.start - offset, l.end - offset) for l in lines]
    dim = next((len(l.emb) for l in lines if l.emb is not None), 192)
    voices = np.stack([l.emb if l.emb is not None else np.zeros(dim) for l in lines])
    key = np.array(spans).ravel()
    akey = "|".join(f"{os.path.abspath(p)}|{os.path.getsize(p)}|{int(os.path.getmtime(p))}"
                    for p in (args.video, args.audio))
    if os.path.exists(cache) and not args.no_cache:
        z = np.load(cache, allow_pickle=False)
        if (str(z["akey"]) == akey and "size" in z and z["key"].shape == key.shape
                and np.allclose(z["key"], key)):
            print("using cached faces", cache)
            tracks = [dict(start=int(a), score=s, emb=e, size=float(w)) for a, s, e, w in
                      zip(z["start"], np.split(z["score"], z["split"]), z["emb"], z["size"])]
            return faces.identify(tracks, spans, voices)
    print("watching the video (the slow part) ...", flush=True)
    tracks = faces.analyse(args.video, load_audio(args.audio), spans,
                           lambda sec: print(f"  {sec / 60:.0f} min", flush=True))
    np.savez(cache, akey=akey, key=key,
             start=np.array([t["start"] for t in tracks], int),
             size=np.array([t["size"] for t in tracks], float),
             score=np.concatenate([t["score"] for t in tracks] + [np.zeros(0, np.float32)]),
             split=np.cumsum([len(t["score"]) for t in tracks])[:-1],
             emb=np.stack([t["emb"] for t in tracks]) if tracks else np.zeros((0, 128)))
    return faces.identify(tracks, spans, voices)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="the episode, aligned with the subtitles: a video (mp4, mkv, ...: uses sound "
                                  "and picture) or an audio file (wav, m4a, ...: uses the sound)")
    ap.add_argument("subs", help="input .ass file")
    ap.add_argument("--video", help="take the picture from this video, when the first file is audio only "
                                    "(both must start at the same moment)")
    ap.add_argument("--audio-only", action="store_true", help="ignore the picture even if a video is given")
    ap.add_argument("-o", "--output", help="output .ass (default: <subs>.speakers.ass)")
    ap.add_argument("--offset", default="0",
                    help="where the audio starts on the subtitle timeline, seconds or H:MM:SS.cc (default 0)")
    ap.add_argument("--num-speakers", type=int, help="force this many speakers (turns off pitch merging)")
    ap.add_argument("--threshold", type=float, default=0.35,
                    help="voice similarity needed to join a speaker, 0-1; higher = more speakers (default 0.35)")
    ap.add_argument("--pitch-tol", type=float, default=0.5,
                    help="same pitch = same speaker: merge speakers whose median pitch is within this many "
                         "semitones; 0 = off (default 0.5, about 3%%)")
    ap.add_argument("--fold-pitch-tol", type=float, default=2.0,
                    help="a tiny speaker is only folded into one within this many semitones (default 2)")
    ap.add_argument("--female-hz", type=float,
                    help="label by pitch alone: Female at or above this many Hz (default: judge by the voice)")
    ap.add_argument("--min-anchor", type=float, default=1.0,
                    help="lines shorter than this (s) join a speaker but do not found one (default 1.0)")
    ap.add_argument("--min-speaker-sec", type=float, default=4.0,
                    help="speakers with less total speech than this are folded into the closest one (default 4)")
    ap.add_argument("--min-line", type=float, default=0.25, help="ignore audio of lines shorter than this (s)")
    ap.add_argument("--skip-styles", default="",
                    help="comma-separated styles to leave untouched (signs, songs, ...)")
    ap.add_argument("--keep-names", action="store_true", help=argparse.SUPPRESS)   # now always on
    ap.add_argument("--ignore-names", action="store_true",
                    help="ignore names already in the Actor field (by default they are kept and used as "
                         "examples of each person)")
    ap.add_argument("--no-read-names", action="store_true",
                    help="do not take names from the dialogue (\"I'm Morgan.\", \"..., Mom.\")")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--no-cache", action="store_true",
                    help="re-analyse the audio even if <output>.features.npz matches")
    ap.add_argument("--merge-sim", type=float, default=1.0,
                    help="merge two speakers whose average voices are at least this similar, 0-1; 1 = off "
                         "(default; try 0.7 if one person is split into several labels)")
    ap.add_argument("--smooth", type=float, default=0.15,
                    help="turn smoothing: cost of a speaker change between closely spaced lines; "
                         "higher = short lines follow their neighbours more; 0 = off (default 0.15)")
    ap.add_argument("--smooth-gap", type=float, default=1.0,
                    help="seconds of silence over which the change cost fades (default 1.0)")
    ap.add_argument("--smooth-full", type=float, default=1.5,
                    help="lines at least this long (s) get a full vote in smoothing; shorter ones less "
                         "(default 1.5)")
    ap.add_argument("--smooth-floor", type=float, default=0.18,
                    help="smoothing never moves a line to a voice it matches below this (default 0.18)")
    ap.add_argument("--face-hint", type=float, default=0.15,
                    help="with picture: weight of unclear mouth movement next to the voice (default 0.15)")
    ap.add_argument("--narration", type=int, default=12,
                    help="with picture: this many lines in a row with nobody talking on screen count as "
                         "narration and lean towards the main speaker (default 12; 9999 = off)")
    ap.add_argument("--new-voice", type=float, default=0.5,
                    help="with picture: an unseen voice less similar than this to everybody seen becomes "
                         "a speaker of its own (default 0.5)")
    ap.add_argument("--refine", type=int, default=0,
                    help="rounds of moving every line to its nearest speaker centroid (default 0)")
    ap.add_argument("--report", help="write a per-line CSV report here (default: <output>.csv)")
    args = ap.parse_args()
    if args.audio_only:
        args.video = None
    elif not args.video and os.path.splitext(args.audio)[1].lower() in VIDEO_EXT:
        args.video = args.audio
    if args.video and args.num_speakers:
        print("note: --num-speakers is ignored when the picture is used (add --audio-only to use it)")
    args.by_pitch = args.female_hz is not None
    args.female_hz = args.female_hz or 165.0

    t0 = time.time()
    out = args.output or os.path.splitext(args.subs)[0] + ".speakers.ass"
    report = args.report or os.path.splitext(out)[0] + ".csv"
    offset = parse_time(args.offset)
    skip = {s.strip() for s in args.skip_styles.split(",") if s.strip()}

    ass = AssFile(args.subs)
    todo = [l for l in ass.lines if l.style not in skip and l.plain]
    for l in todo:
        l.given = "" if args.ignore_names else l.name.strip()
    named = sorted({l.given for l in todo if l.given})
    print(f"{len(ass.lines)} dialogue lines, {len(todo)} to tag")
    if named:
        print(f"names given in the Actor field ({sum(bool(l.given) for l in todo)} lines): {', '.join(named)}")

    # features are cached so re-running with other clustering options is quick
    cache = os.path.splitext(out)[0] + ".features.npz"
    key = np.array([offset, args.min_line] + [x for l in todo for x in (l.start, l.end)])
    st = os.stat(args.audio)
    akey = f"{os.path.abspath(args.audio)}|{st.st_size}|{int(st.st_mtime)}"
    cached = None
    if os.path.exists(cache) and not args.no_cache:
        z = np.load(cache, allow_pickle=False)
        if str(z["akey"]) == akey and z["key"].shape == key.shape and np.allclose(z["key"], key):
            cached = z
    if cached is not None:
        print("using cached features", cache)
        f0s = np.split(cached["f0"], cached["f0_split"])
        for j, l in enumerate(todo):
            if cached["has"][j]:
                l.emb, l.f0 = cached["emb"][j], f0s[j]
            else:
                l.note = "no usable audio"
    else:
        print("loading audio ...", flush=True)
        audio = load_audio(args.audio)
        print(f"  {len(audio) / SR / 60:.1f} min")
        print("loading speaker model ...", flush=True)
        enc = load_encoder(args.device)
        print("analysing lines ...", flush=True)
        for n, l in enumerate(todo, 1):
            seg = cut(audio, l.start - offset, l.end - offset)
            if len(seg) < args.min_line * SR or np.abs(seg).max() < 1e-4:
                l.note = "no usable audio"
            else:
                l.emb = embed(enc, seg)
                l.f0, l.voiced_ratio = pitch(seg)
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
        dim = next((l.emb.shape[0] for l in todo if l.emb is not None), 192)
        np.savez(cache, akey=akey, key=key,
                 has=np.array([l.emb is not None for l in todo]),
                 emb=np.stack([l.emb if l.emb is not None else np.zeros(dim) for l in todo]),
                 f0=np.concatenate([l.f0 for l in todo] + [np.zeros(0, np.float32)]),
                 f0_split=np.cumsum([len(l.f0) for l in todo])[:-1])

    if args.video:
        person, hint = look(args, todo, offset, out)
        if hint.shape[1]:
            print(f"{(person >= 0).sum()} of {len(todo)} lines have a visible talker, {hint.shape[1]} people")
            info = diarize_with_faces(todo, person, hint, args)
        else:
            print("no talking faces found, using the voices only")
            info = diarize(todo, args)
    else:
        info = diarize(todo, args)
    set_gender(todo, info, args)
    names = name_speakers(todo, info, not args.no_read_names)
    fill_gaps(todo, names)

    for l in todo:
        if l.given or l.cluster in names:
            ass.set_name(l, l.given or names[l.cluster])
    ass.save(out)

    try:
        f = open(report, "w", newline="", encoding="utf-8-sig")
    except PermissionError:                     # open in Excel
        busy, report = report, os.path.splitext(report)[0] + time.strftime("-%H%M%S.csv")
        print(f"{busy} is open in another program (Excel?), writing {report} instead")
        f = open(report, "w", newline="", encoding="utf-8-sig")
    with f:
        w = csv.writer(f)
        w.writerow(["line", "start", "end", "speaker", "median_hz", "similarity", "decided_by", "note", "text"])
        for n, l in enumerate(ass.lines, 1):
            if l not in todo:
                continue
            w.writerow([n, f"{l.start:.2f}", f"{l.end:.2f}", l.given or names.get(l.cluster, ""),
                        f"{np.median(l.f0):.0f}" if len(l.f0) else "",
                        "" if math.isnan(l.score) else f"{l.score:.2f}", l.how, l.note, l.plain])

    wide = max([9] + [len(n) for n in names.values()])
    print("\nspeakers:")
    rows: dict[str, dict] = {}                 # one row per name
    for c, d in info.items():
        r = rows.setdefault(names[c], dict(female=d["female"], lines=0, secs=0.0, m=[], unsure=False))
        r["lines"] += len(d["members"])
        r["secs"] += d["secs"]
        r["m"] += d["members"]
        r["unsure"] |= d["unsure"]
    for nm, r in sorted(rows.items(), key=lambda kv: (not kv[1]["female"], -kv[1]["secs"])):
        p = cluster_pitch(todo, r["m"])
        flag = ""
        if p and (p < 70 or p > 350):
            flag = "  <- unusual pitch: shouting, music or noise?"
        elif r["unsure"]:
            flag = "  <- check gender"
        print(f"  {nm:<{wide}} {r['lines']:4d} lines  {r['secs'] / 60:5.1f} min  {p:5.0f} Hz{flag}")
    low = [l for l in todo if not math.isnan(l.score) and l.score < 0.3]
    print(f"\n{len(low)} lines with a weak voice match (similarity < 0.30) - see the report")
    print(f"wrote {out}\n      {report}\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
