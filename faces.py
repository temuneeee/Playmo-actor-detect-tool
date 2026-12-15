"""
faces.py - who is visibly talking in a video?

  1. OpenCV YuNet finds faces; boxes are linked into tracks inside each shot
  2. LR-ASD (active speaker detection, Liao et al., MIT licence, in lr_asd/)
     scores every frame of a track: is this mouth producing this sound?
  3. OpenCV SFace turns each track into a face embedding, so the same person
     can be recognised across shots

analyse() returns one dict per face track; identify() turns the tracks into
people and says who is visibly talking in each subtitle line.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")    # read when cv2 is first imported

FPS = 25                 # LR-ASD is trained on 25 fps video and 100 Hz MFCCs
LONG_SIDE = 848          # frames are scaled down to this
DET_SCALE, DET_STEP = 0.5, 2
MIN_ID = 48              # faces narrower than this (px) are too small to recognise
MAX_SHOT = 10 * FPS      # long shots are handled in pieces to bound memory
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained_models", "faces")


def read_frames(path: str):
    """Yield BGR frames at 25 fps, scaled so the long side is at most LONG_SIDE."""
    import cv2
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("--video needs ffmpeg on PATH (winget install Gyan.FFmpeg)")
    cap = cv2.VideoCapture(path)
    ok, probe = cap.read()          # already rotated the way a player shows it
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read any picture from {path}")
    h, w = probe.shape[:2]
    k = min(1.0, LONG_SIDE / max(h, w))
    w, h = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    p = subprocess.Popen([ff, "-v", "error", "-nostdin", "-i", path, "-an", "-sn",
                          "-vf", f"fps={FPS}:start_time=0,scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3 * 4)
    try:
        while True:
            buf = p.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def load_asd(path: str | None = None):
    import torch
    from lr_asd.model.Model import ASD_Model
    sd = torch.load(path or os.path.join(MODELS, "lr_asd_talkset.model"), map_location="cpu", weights_only=True)
    net, fc = ASD_Model(), torch.nn.Linear(128, 2)
    net.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")})
    fc.load_state_dict({k[10:]: v for k, v in sd.items() if k.startswith("lossAV.FC.")})
    return net.eval(), fc.eval()


def iou(a, b) -> float:
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih)


def link(dets: list[np.ndarray]) -> list[dict]:
    """Link per-frame detections of one shot into tracks by box overlap."""
    open_, done = [], []
    for f, faces in enumerate(dets):
        free = list(range(len(faces)))
        for tr in sorted(open_, key=lambda t: -len(t["f"])):
            if not free:
                break
            j = max(free, key=lambda j: iou(tr["d"][-1], faces[j]))
            if iou(tr["d"][-1], faces[j]) > 0.4:
                tr["f"].append(f)
                tr["d"].append(faces[j])
                free.remove(j)
        open_ += [dict(f=[f], d=[faces[j]]) for j in free]
        done += [t for t in open_ if f - t["f"][-1] > 10]
        open_ = [t for t in open_ if f - t["f"][-1] <= 10]
    return [t for t in done + open_ if t["f"][-1] - t["f"][0] >= 8 and len(t["f"]) >= 4]


def mouth_clip(gray: list[np.ndarray], tr: dict) -> tuple[int, np.ndarray]:
    """112x112 grey crops, framed exactly as LR-ASD was trained."""
    import cv2
    from scipy.ndimage import median_filter
    f, d = np.array(tr["f"]), np.array(tr["d"])
    t = np.arange(f[0], f[-1] + 1)
    sm = lambda v: median_filter(np.interp(t, f, v), 13, mode="nearest")
    s = sm(np.maximum(d[:, 2], d[:, 3]) / 2)
    x, y = sm(d[:, 0] + d[:, 2] / 2), sm(d[:, 1] + d[:, 3] / 2)
    out = np.empty((len(t), 112, 112), np.uint8)
    for i, n in enumerate(t):
        k = 112 / (1.4 * s[i])
        M = np.array([[k, 0, -k * (x[i] - 0.7 * s[i])], [0, k, -k * (y[i] - 0.3 * s[i])]])
        out[i] = cv2.warpAffine(gray[n], M, (112, 112), borderValue=110,
                                flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return int(t[0]), out


def analyse(video: str, audio: np.ndarray, spans: list[tuple[float, float]], progress=None,
            asd_path: str | None = None) -> list[dict]:
    """Face tracks in the parts of the video covered by `spans` (seconds).

    audio: 16 kHz mono float, same timeline as the video.
    Each track: start (frame), score (per frame, >0 = talking), emb, size.
    """
    import cv2
    import torch
    from python_speech_features import mfcc

    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(2)                      # errors only
    net, fc = load_asd(asd_path)
    det = cv2.FaceDetectorYN.create(os.path.join(MODELS, "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.7)
    rec = cv2.FaceRecognizerSF.create(os.path.join(MODELS, "face_recognition_sface_2021dec.onnx"), "")
    feat = mfcc((audio * 32768).astype(np.float32), 16000, numcep=13, winlen=0.025, winstep=0.010).astype(np.float32)

    need = np.zeros(int(max(e for _, e in spans) * FPS) + 2, bool)
    for s, e in spans:
        need[max(0, int(s * FPS)): int(e * FPS) + 1] = True
    tracks: list[dict] = []

    def full_detail(im, box):
        """The same face, located again in the full-size picture: recognition
        needs exact eye, nose and mouth positions."""
        m = max(box[2], box[3])
        x, y = max(0, int(box[0] - m * 0.6)), max(0, int(box[1] - m * 0.6))
        crop = np.ascontiguousarray(im[y: int(box[1] + box[3] + m * 0.6), x: int(box[0] + box[2] + m * 0.6)])
        det.setInputSize(crop.shape[1::-1])
        r = det.detect(crop)[1]
        if r is None:
            return box
        r[:, [0, 4, 6, 8, 10, 12]] += x
        r[:, [1, 5, 7, 9, 11, 13]] += y
        b = max(r, key=lambda b: iou(b, box))
        return b if iou(b, box) > 0.4 else box

    def finish(first, color, gray):
        """Process one shot that starts at frame `first`."""
        dets = []
        for i, im in enumerate(color):
            # finding faces is the slow step, so it looks at a smaller picture
            # and skips frames; boxes are interpolated in between
            r = None
            if i % DET_STEP == 0:
                small = cv2.resize(im, None, fx=DET_SCALE, fy=DET_SCALE, interpolation=cv2.INTER_AREA)
                det.setInputSize(small.shape[1::-1])
                r = det.detect(small)[1]
            if r is None:
                r = np.zeros((0, 15), np.float32)
            r[:, :14] /= DET_SCALE
            dets.append(r[np.minimum(r[:, 2], r[:, 3]) >= 24])
        for tr in link(dets):
            t0, clip = mouth_clip(gray, tr)
            a = feat[(first + t0) * 4: (first + t0 + len(clip)) * 4]
            n = len(a) // 4
            if n < 8:
                continue
            with torch.inference_mode():
                va = net.forward_audio_frontend(torch.from_numpy(a[None, : n * 4]))
                vv = net.forward_visual_frontend(torch.from_numpy(clip[None, :n]).float())
                score = fc(net.forward_audio_visual_backend(va, vv))[:, 1].numpy()
            # identity: average over the sharpest, most confident detections
            best = sorted(range(len(tr["f"])), key=lambda i: -tr["d"][i][14] * min(tr["d"][i][2], 80))[:24:3]
            e = np.stack([rec.feature(rec.alignCrop(color[tr["f"][i]], full_detail(color[tr["f"][i]], tr["d"][i]))).ravel()
                          for i in best])
            e = (e / np.linalg.norm(e, axis=1, keepdims=True)).mean(0)
            tracks.append(dict(start=first + t0, score=score.astype(np.float32), emb=e / np.linalg.norm(e),
                               size=float(np.median([d[2] for d in tr["d"]])),
                               x=float(np.median([d[0] + d[2] / 2 for d in tr["d"]])),
                               y=float(np.median([d[1] + d[3] / 2 for d in tr["d"]]))))

    color, gray, first, prev = [], [], 0, None
    for n, im in enumerate(read_frames(video)):
        if n >= len(need):
            break
        tiny = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.int16)
        is_cut = prev is not None and np.abs(tiny - prev).mean() > 18
        prev = tiny
        if color and (is_cut or len(color) >= MAX_SHOT or not need[n]):
            finish(first, color, gray)
            color, gray = [], []
        if need[n]:
            if not color:
                first = n
            color.append(im)
            gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if progress and n % (60 * FPS) == 0:
            progress(n / FPS)
    if color:
        finish(first, color, gray)
    return tracks


def line_scores(tracks: list[dict], start: float, end: float) -> list[tuple[float, int, int]]:
    """(mean talking score, frames shared, track index) of every face in a line, best first."""
    a, b = int(round(start * FPS)), int(round(end * FPS))
    out = []
    for i, t in enumerate(tracks):
        s = t["score"][max(0, a - t["start"]): max(0, b - t["start"])]
        if len(s) >= min(8, max(4, (b - a) // 2)):
            out.append((float(s.mean()), len(s), i))
    return sorted(out, reverse=True)


def identify(tracks: list[dict], spans: list[tuple[float, float]], voices: np.ndarray, sure: float = 1.0,
             same_face: float = 0.45, same_person: float = 0.46) -> tuple[np.ndarray, np.ndarray]:
    """Who talks on screen in each line (span)? voices holds one voice
    embedding per line (zeros if none): it helps to tell apart look-alikes.

    Returns
      person  (lines,)         index of the clearly visible talker, or -1
      hint    (lines, people)  talking score of everybody who is visible:
                               evidence for (>0) or against (<0) them
    """
    from sklearn.cluster import AgglomerativeClustering
    sc = [line_scores(tracks, *s) for s in spans]
    seen = []
    for n, r in enumerate(sc):
        if not r or r[0][0] < sure or tracks[r[0][2]].get("size", 999) < MIN_ID:
            continue
        top = tracks[r[0][2]]["emb"]
        # the runner-up must be clearly quieter - unless it is the same person
        # again, after a cut inside the line
        rival = [s for s, _, i in r[1:] if float(tracks[i]["emb"] @ top) < same_face]
        if not rival or r[0][0] - rival[0] >= 1.0:
            seen.append((n, r[0][2]))
    person = np.full(len(spans), -1)
    if not seen:
        return person, np.zeros((len(spans), 0))
    F = np.stack([tracks[i]["emb"] for _, i in seen])
    V = voices[[n for n, _ in seen]]
    dist = np.clip(1 - (F @ F.T + 0.25 * (V @ V.T)) / 1.25, 0, None)
    np.fill_diagonal(dist, 0)
    lab = np.zeros(1, int) if len(F) == 1 else AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="average", distance_threshold=1 - same_person).fit_predict(dist)
    for (n, _), k in zip(seen, lab):
        person[n] = k
    C = np.stack([F[lab == k].mean(0) for k in range(lab.max() + 1)])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    hint = np.zeros((len(spans), len(C)))
    for n, r in enumerate(sc):
        for s, _, i in reversed(r):                 # best score written last
            if tracks[i].get("size", 999) < MIN_ID:
                continue
            q = C @ tracks[i]["emb"]
            if q.max() >= same_face:
                hint[n, int(q.argmax())] = s
    return person, hint
