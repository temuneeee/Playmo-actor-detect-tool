# diarize_ass – tag speakers in .ass subtitles

Puts the speaker's name into the **Actor / Name** field of every Dialogue line. It
uses the sound, and the picture too if you give it a video. Names come from you
(see [Names](#names)) or from the dialogue ("I'm Morgan."); everyone else is `Female1`,
`Male1`, ….

## Setup (once)

Needs Python 3.10+ and ffmpeg on PATH. Keep the folder on a short path (e.g.
`D:\tools\diarize_ass`): Windows refuses to load some of PyTorch's DLLs from deeply
nested folders ("The filename or extension is too long").

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

All models are in `pretrained_models\`; everything runs on this PC.

## Run

With picture (recommended, much more accurate):

```powershell
.\diarize.cmd episode.mp4 episode.ass
```

Sound only:

```powershell
.\diarize.cmd episode.wav episode.ass
```

`--audio-only` ignores the picture of a video. `--video episode.mp4` adds the picture to
a separate audio file.

The file must be on the same timeline as the subtitles. If it is a clip that starts
later, give the subtitle time where it starts:

```powershell
.\diarize.cmd clip.mp4 episode.ass --offset 0:01:15.38
```

Output (the input file is never changed):

* `episode.speakers.ass`: only the Name field differs from the input
* `episode.speakers.csv`: one row per line with speaker, median pitch (Hz) and
  `similarity` (how well the line's voice matches its speaker, 0–1). Sort by
  similarity to find the lines to check first. With picture, `decided_by` says what
  settled the line: `given` (your name), `face` (seen talking, reliable),
  `voice+face` or `voice` (check these first).
* `episode.speakers.features.npz`, `episode.speakers.faces.npz`: cached analysis. Re-running with other
  clustering options (`--threshold`, `--pitch-tol`, …) takes seconds instead of
  minutes. Use `--no-cache` to force a fresh analysis.

Time on CPU: a 42-minute episode with 1,200 lines took 16 minutes with picture, about 4 with
sound only. Running it again on the same files takes seconds.

Any format ffmpeg can read works.

## Names

Type a name into the Actor field of a line in Aegisub (one line per character is
enough to start), save, and run the same command again: it takes seconds.

* A line you named keeps its name, and so does everyone the tool groups with it.
* Lines with the same name are one person, even if they look or sound different
  (a shout, a phone call, another camera angle). Their voices also teach the tool what
  that person sounds like, which fixes other lines.
* Best: name a line where the person is visibly talking. That names everyone the tool
  recognises as that face. A name on an off-screen line joins a speaker only if the
  voice clearly matches; otherwise it stays with the lines you named.
* Correcting a mistake works the same way: type the right name on the wrong line.

Names read from the dialogue, when nobody typed one: "I'm Morgan." / "My name is
Morgan." names the speaker; "Stop it, Mom." names the person spoken to, as
`Alexander's Mom` if the speaker's name is known. `--no-read-names` turns this off,
`--ignore-names` ignores names already in the input.

## How the picture is used

1. Find faces in every line and follow them within a shot (OpenCV YuNet).
2. Score whether each mouth is producing the sound that is heard (LR-ASD active
   speaker detection). A silent face in a reaction shot is therefore not mistaken for
   the speaker.
3. Group the talking faces into people (OpenCV SFace, plus a little voice to separate
   look-alikes). A line with a clear talker goes to that person, unless the mouth only
   moves slightly and the voice clearly belongs to somebody else (voice-over).
4. Those lines show what each person sounds like. The other lines (speaker off screen,
   turned away, masked) go to the closest voice, with turn smoothing as below.
   Unclear mouth movement counts as a small hint (`--face-hint`).
5. A voice that is never seen talking and sounds like nobody seen (radio, narrator)
   becomes a speaker of its own (`--new-voice`).
6. Twelve or more lines in a row with nobody talking on screen count as narration and
   lean towards the main speaker when voices are close (`--narration`).

The pitch rule, `--threshold`, `--merge-sim` and `--num-speakers` below do not merge or split people
found by face.

## How sound only works

1. For each Dialogue line, cut its time range from the audio.
2. Per line, compute a voice embedding (ECAPA) and a pitch track (pYIN).
3. Cluster lines of 1 s or longer by voice (average-linkage, cosine). Then
   attach every line, short ones included, to its closest voice.
4. **Same pitch = same speaker:** speakers whose median pitch is within
   `--pitch-tol` semitones (default 0.5, ≈3 %) are merged. Female and male are
   never merged with each other.
5. Speakers with under `--min-speaker-sec` of speech are folded into the
   closest voice, but only into one within `--fold-pitch-tol` semitones. A
   clearly different pitch stays a separate speaker. (A speaker of only 1–2 lines
   is folded regardless, since one shout's pitch proves nothing.)
6. **Turn smoothing:** in time order, a speaker change between two closely
   spaced lines costs `--smooth` (0.15). The cost fades over `--smooth-gap`
   seconds of silence. A short line between two lines of the same voice ("Tonight,"
   in the middle of narration) therefore joins that voice. Lines shorter than
   `--smooth-full` (1.5 s) count for less. A line is never moved to a voice it
   matches below `--smooth-floor` (0.18), so a man's short reply in the middle of
   narration stays his.
7. `Female` or `Male` is judged by the sound of the voice, compared with the lines of
   this episode whose pitch is unmistakable. Pitch alone gets shouting men and
   low-voiced women wrong. Numbering follows speaking time: `Male1` talks the most.

## Tuning (sound only)

| Symptom | Try |
|---|---|
| One person split into several speakers | lower `--threshold` (e.g. 0.30) or raise `--pitch-tol` (e.g. 0.8) |
| Different people merged into one | raise `--threshold` (e.g. 0.45) or lower `--pitch-tol` (0.3; 0 turns pitch merging off) |
| Short lines inside one person's turn get other labels | raise `--smooth` (0.2–0.3) |
| Short replies from someone else get swallowed by the surrounding speaker | lower `--smooth` (0.1) or raise `--smooth-floor` (0.25) |
| One person split into several labels that sound alike | `--merge-sim 0.7` |
| You know how many speakers there are | `--num-speakers N` (turns off pitch merging) |
| Woman labelled Male or vice versa | label by pitch instead: `--female-hz 150` |
| Signs/songs/typesetting lines | `--skip-styles "Signs,OP,ED"` |

The summary at the end flags speakers whose gender is unclear, or whose pitch is implausible for speech (<70 Hz or >350 Hz: usually shouting, music or
noise).

`python diarize_ass.py --help` lists every option.

## Limits

With picture:

* Lines decided by `voice` are right about 7 to 8 times out of 10 (measured on two shows
  by hiding the faces of lines whose speaker was known). Lines decided by `face` are far
  more reliable.
* Someone seen mostly in side profile, in very different light or with/without
  sunglasses can become two people. Faces narrower than 48 px (wide shots) are not
  recognised; those lines are decided by voice.
* Phone calls, shouting and whispers change a voice a lot: such lines are often wrong.
  Type the name on one of them.
* Minor characters with one or two lines get labels of their own.

In general:

* Speaker labels are per file. `Male1` in episode 1 and `Male1` in episode 2 are not
  necessarily the same person.
* Lines under about 0.5 s ("Mad?", "No!") hold little voice information, and
  shouts change pitch. These are the most common errors: check the low-similarity
  rows in the CSV.
* Two people talking inside one subtitle line get one label.
* Shouts ("No way!") and excited lines barely match anyone's normal voice, so
  they are guessed mostly from their neighbours.
* A female speaker whose voice is close to the narrator's (a doctor, a maid) can be
  absorbed into the narrator when her lines sit inside narration.
* Two men (or two women) with nearly the same pitch are merged when
  `--pitch-tol` is wide. That is the rule you asked for, so keep the tolerance tight
  if you have similar-sounding voices.

## Credits

LR-ASD by Junhua Liao et al. (MIT licence, `lr_asd/LICENSE`), YuNet and SFace from OpenCV Zoo,
ECAPA-TDNN from SpeechBrain.
