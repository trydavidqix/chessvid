"""Layer 2 — one explained segment: board animation + title/notation/caption
+ optional narration + teacher avatar. Layer 3 stitches many of these.

A segment is plain data (JSON-able):
  {title, notation, spoken, caption, moves[], highlights[], arrows[[from,to]]}
`spoken` is for the ear (coordinates spelled out), `caption` for the eye
(notation kept verbatim). They are deliberately separate fields.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import wave
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field

import chess
from PIL import ImageDraw

from .board import AnimMove, apply_anim_to_dict, dict_from_board, resolve_moves
from .clip import draw_moving, ease, moving_pieces
from .render import (CJK, DEFAULT_THEME, draw_eval_bar, draw_teacher, font,
                     get_layout, render_lesson_base)

DEFAULT_VOICE_ZH = "avocado_v2:MAI_03_zh_cn_033d776d"  # warm friendly masculine Chinese
PAD_HEAD, PAD_TAIL = 0.35, 0.55


@dataclass
class Segment:
    title: str
    notation: str = ""
    spoken: str = ""
    caption: str = ""
    moves: list = field(default_factory=list)        # UCI or SAN strings
    highlights: list = field(default_factory=list)   # squares, e.g. ["d5"]
    arrows: list = field(default_factory=list)       # [[from, to], ...]
    fen: str | None = None                           # explicit start (else sequential)
    id: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(title=d.get("title", ""), notation=d.get("notation", ""),
                   spoken=d.get("spoken", ""), caption=d.get("caption", ""),
                   moves=list(d.get("moves", [])), highlights=list(d.get("highlights", [])),
                   arrows=[tuple(a) for a in d.get("arrows", [])],
                   fen=d.get("fen"), id=d.get("id", ""))

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "notation": self.notation,
                "spoken": self.spoken, "caption": self.caption, "moves": self.moves,
                "highlights": self.highlights,
                "arrows": [list(a) for a in self.arrows], "fen": self.fen}


@dataclass
class ResolvedSegment:
    seg: Segment
    start_board: chess.Board
    anim: list  # list[AnimMove]
    end_board: chess.Board


def resolve_segment(seg: Segment, start_board: chess.Board) -> ResolvedSegment:
    anim, end = resolve_moves(start_board, seg.moves)
    return ResolvedSegment(seg, start_board.copy(), anim, end)


def estimate_seconds(spoken: str, language: str = "zh") -> float:
    """Rough narration duration for planning/validation (zh ~5 chars/s)."""
    if not spoken:
        return 3.0
    rate = 5.0 if language.startswith("zh") else 14.0  # chars per second
    return max(2.0, len(spoken) / rate)


def _tts_signature() -> str:
    """Version the narration cache by backend, command and local backend files."""
    import shlex
    from .render_cache import digest_data, file_digest
    template = os.environ.get("CHESSVID_TTS_CMD")
    command = shlex.split(template) if template else ["/opt/hatch/bin/tts"]
    files = []
    for i, token in enumerate(command):
        if "{" not in token:
            path = shutil.which(token) if i == 0 else token
            if path and os.path.isfile(path):
                files.append([i, file_digest(path)])
    return digest_data([template, files, os.environ.get("CHESSVID_TTS_CACHE_VERSION", "")])


def _tts_cache_key(text, voice, language, speed, backend):
    from .render_cache import digest_data
    return digest_data([text, voice, language, speed, backend])


def synth_tts(text: str, out_mp3: str, voice: str = DEFAULT_VOICE_ZH,
              language: str = "zh", speed: int = 95) -> str:
    """Synthesize one segment's narration.

    TTS backend resolution:
    1. $CHESSVID_TTS_CMD — a command template; placeholders {voice},
       {language}, {speed}, {output} are substituted and the narration text
       is passed on stdin. Example:
         CHESSVID_TTS_CMD="my-tts --voice {voice} --out {output}"
    2. The Muse `tts` CLI, if present (the environment this was built in).
    Otherwise raise with guidance; use --silent to render without narration.
    """
    # Include the backend signature, not just spoken text; a backend update
    # must not silently serve stale narration. Publish complete files only.
    from .render_cache import file_digest
    digest = _tts_cache_key(text, voice, language, speed, _tts_signature())
    manifest = out_mp3 + ".json"
    if os.path.exists(out_mp3) and os.path.exists(manifest):
        try:
            with open(manifest) as f:
                saved = json.load(f)
            if saved.get("sha256") == digest and saved.get("audio_sha256") == file_digest(out_mp3):
                return out_mp3
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    parent = os.path.dirname(os.path.abspath(out_mp3))
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        output = os.path.join(tmp, "narration.mp3")
        template = os.environ.get("CHESSVID_TTS_CMD")
        if template:
            import shlex
            # Split first, substitute per token: paths with spaces stay intact.
            cmd = [tok.format(voice=voice, language=language, speed=speed,
                              output=output) for tok in shlex.split(template)]
        elif os.path.exists("/opt/hatch/bin/tts"):
            cmd = ["/opt/hatch/bin/tts", "speak", "--voice", voice,
                   "--language", language, "--speed", str(speed),
                   "--output", output, "--text-stdin"]
        else:
            raise RuntimeError(
                "No TTS backend found. Set CHESSVID_TTS_CMD (see README) "
                "or render with --silent.")
        try:
            r = subprocess.run(cmd, input=text, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError(
                f"TTS executable not found: {cmd[0]!r}. Check CHESSVID_TTS_CMD "
                "or render with --silent.") from None
        if r.returncode != 0 or not os.path.isfile(output) or not os.path.getsize(output):
            raise RuntimeError(f"TTS failed: {r.stdout[-300:]} {r.stderr[-300:]}")
        manifest_tmp = os.path.join(tmp, "manifest.json")
        with open(manifest_tmp, "w") as f:
            json.dump({"sha256": digest, "audio_sha256": file_digest(output)}, f)
        os.replace(output, out_mp3)
        os.replace(manifest_tmp, manifest)
    return out_mp3


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install ffmpeg "
            "(e.g. `apt install ffmpeg` / `brew install ffmpeg`) and retry.")
    return path


def move_windows(dur: float, n_moves: int) -> list[tuple[float, float]]:
    """Animation windows for n moves inside a segment of `dur` seconds.

    Windows never overlap, never exceed the segment, and always leave a
    final-position hold (so the end position + arrows are reached) — even
    for very short segments or many moves (issue #9)."""
    if n_moves <= 0:
        return []
    head = min(0.5, dur * 0.15)
    tail = min(0.4, dur * 0.2)
    span = max(0.05, dur - head - tail)
    slot = span / n_moves
    win = min(0.75, slot * 0.9)
    return [(head + slot * k, head + slot * k + win) for k in range(n_moves)]


def _wav_samples(mp3: str, workdir: str) -> tuple[list, float]:
    wav = os.path.join(workdir, os.path.basename(mp3) + ".wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp3,
                    "-ar", "22050", "-ac", "1", wav], check=True)
    with wave.open(wav) as w:
        frames = w.readframes(w.getnframes())
        dur = w.getnframes() / w.getframerate()
    return list(struct.unpack(f"<{len(frames)//2}h", frames)), dur


def _segment_visuals(rs: ResolvedSegment, index: int, count: int, frame_count: int,
                     fps: int, kicker: str, layout: str, scores):
    """Yield run-length encoded segment-local RGB frames, without global overlays."""
    lay = get_layout(layout)
    board_dict = dict_from_board(rs.start_board)
    bases = []
    for mv in (rs.anim or [None]):
        bases.append((render_lesson_base(rs.seg, board_dict, index, count, kicker=kicker,
                                        show_arrows=not rs.anim, layout=lay.name), board_dict, mv))
        if mv:
            board_dict = apply_anim_to_dict(board_dict, mv)
    final = render_lesson_base(rs.seg, board_dict, index, count, kicker=kicker,
                               show_arrows=True, layout=lay.name)
    windows = move_windows(frame_count / fps, len(rs.anim))
    last_state, last_frame, repeat = None, None, 0
    for fi in range(frame_count):
        t = fi / fps
        step, anim_prog = 0, None
        for k, (a, b) in enumerate(windows):
            if t >= b:
                step = k + 1
            elif a <= t < b:
                step, anim_prog = k, (t - a) / (b - a)
        state = step, anim_prog
        if state == last_state:
            repeat += 1
            continue
        if repeat:
            yield last_frame, repeat
        if step >= len(bases):
            frame = final.copy()
        else:
            base, board_dict, mv = bases[step]
            frame = base.copy()
            if anim_prog is not None and mv:
                draw_moving(frame, lay.board_origin, lay.sq,
                            moving_pieces(board_dict, mv, anim_prog), highlights=rs.seg.highlights)
        if scores is not None:
            if anim_prog is not None and step < len(scores) - 1:
                a, b = scores[step], scores[step + 1]
                frac = a.win_prob + (b.win_prob - a.win_prob) * ease(anim_prog)
                lab = b.label if anim_prog > 0.5 else a.label
            else:
                cur = scores[min(step, len(scores) - 1)]
                frac, lab = cur.win_prob, cur.label
            draw_eval_bar(frame, lay.eval_x, lay.eval_y, lay.eval_w, lay.eval_h, frac, lab)
        last_state, last_frame, repeat = state, frame.convert("RGB"), 1
    if repeat:
        yield last_frame, repeat


def _cached_segment(path, key, args, size):
    # Top-level worker: spawn works on Windows as well as Unix.
    from .render_cache import write_cache
    return write_cache(path, key, _segment_visuals(*args), args[3], size)


def render_segments(resolved: list[ResolvedSegment], out_mp4: str, workdir: str,
                    kicker: str = "国际象棋老师 · 局面讲解", fps: int = 24,
                    voice: str = DEFAULT_VOICE_ZH, language: str = "zh",
                    use_tts: bool = True, audio_dir: str | None = None,
                    teacher: bool = True, eval_bar: bool = False,
                    eval_depth: int = 16, layout: str = "horizontal", jobs: int = 1,
                    cache_dir: str | None = None) -> list[dict]:
    """Render 1..N resolved segments into one MP4. Returns timeline entries
    [{title, notation, caption, start, end, duration}].
    audio_dir: reuse seg{i}.mp3 files from a previous render instead of TTS.
    jobs > 1 uses separate segment-rendering processes and a content-addressed
    cache (by default in workdir/segment-cache). Pass cache_dir to use it with
    sequential rendering or share the cache between workdirs.
    """
    if jobs < 1:
        raise ValueError("jobs must be at least one")
    require_ffmpeg()
    lay = get_layout(layout)
    cache_dir = cache_dir or (os.path.join(workdir, "segment-cache") if jobs > 1 else None)
    os.makedirs(workdir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    sr = 22050
    seg_samples, durations, audio_keys = [], [], []
    for i, rs in enumerate(resolved):
        if audio_dir and os.path.exists(os.path.join(audio_dir, f"seg{i}.mp3")):
            audio_path = os.path.join(audio_dir, f"seg{i}.mp3")
            samples, dur = _wav_samples(audio_path, workdir)
            audio_key = ("external",)
        elif use_tts and rs.seg.spoken:
            output = os.path.join(workdir, f"seg{i}.mp3")
            backend = _tts_signature()
            if cache_dir is not None:
                audio_digest = _tts_cache_key(rs.seg.spoken, voice, language, 95, backend)
                cached_audio = os.path.join(cache_dir, "tts", audio_digest + ".mp3")
                mp3 = synth_tts(rs.seg.spoken, cached_audio, voice, language)
                # Preserve the documented index-based files for --audio-dir.
                shutil.copyfile(mp3, output)
                shutil.copyfile(mp3 + ".json", output + ".json")
            else:
                synth_tts(rs.seg.spoken, output, voice, language)
            samples, dur = _wav_samples(output, workdir)
            audio_key = ("tts", backend)
        else:
            dur = estimate_seconds(rs.seg.spoken, language)
            samples = [0] * int(dur * sr)
            audio_key = ("silent",)
        audio_keys.append([*audio_key, hashlib.sha256(struct.pack(f"<{len(samples)}h", *samples)).hexdigest()])
        seg_samples.append(samples)
        durations.append(PAD_HEAD + dur + PAD_TAIL)
    # Quantize to whole frames so video frames, WAV samples, timeline
    # timestamps, and loudness sampling agree exactly (issue #9 drift).
    frame_counts = [max(1, round(d * fps)) for d in durations]
    durations = [n / fps for n in frame_counts]
    total = sum(durations)

    flat: list[int] = []
    for samples, dur in zip(seg_samples, durations):
        target = round(dur * sr)
        seg_flat = [0] * round(PAD_HEAD * sr) + samples
        seg_flat = seg_flat[:target] + [0] * max(0, target - len(seg_flat))
        flat += seg_flat
    narration = os.path.join(workdir, "narration.wav")
    with wave.open(narration, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(struct.pack(f"<{len(flat)}h", *flat))

    def loudness(t: float) -> float:
        chunk = flat[int(t * sr):int((t + 1 / fps) * sr)]
        if not chunk:
            return 0.0
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
        return min(1.0, rms / 5200)

    # Engine scores per segment position (start + after each move), same depth.
    seg_scores = None
    if eval_bar:
        from .eval import Evaluator, find_stockfish
        from .render_cache import file_digest
        engine_path = find_stockfish()
        engine_id = file_digest(engine_path) if engine_path else "none"
        cache = os.path.join(workdir, f"eval-cache-{engine_id}.json")
        seg_scores = []
        with Evaluator(depth=eval_depth, cache_path=cache) as ev:
            for rs in resolved:
                boards, work = [rs.start_board.copy()], rs.start_board.copy()
                for mv in rs.anim:
                    work.push_uci(mv.uci)
                    boards.append(work.copy())
                seg_scores.append(ev.evaluate_positions(boards))

    # Resolve scores and audio in the parent, preserving one engine/depth and
    # the original sample/frame quantization. Workers draw only segment visuals.
    visual_args = [(rs, i, len(resolved), frame_counts[i], fps, kicker, lay.name,
                    seg_scores[i] if seg_scores is not None else None)
                   for i, rs in enumerate(resolved)]
    cached_paths = None
    if cache_dir is not None:
        from .render_cache import (cache_path, digest_data, is_valid, read_cache,
                                   renderer_digest)
        render_id = renderer_digest()
        size = lay.width, lay.height
        cached_paths, misses = [], {}
        for i, args in enumerate(visual_args):
            rs, index, count, nframes, _, _, _, scores = args
            key = digest_data({
                "renderer": render_id, "segment": rs.seg.to_dict(),
                "start": rs.start_board.fen(en_passant="fen"), "end": rs.end_board.fen(en_passant="fen"),
                "moves": [asdict(mv) for mv in rs.anim], "index": index, "count": count,
                "frames": nframes, "fps": fps, "kicker": kicker, "layout": asdict(lay),
                "teacher": teacher, "voice": voice, "language": language,
                "audio": audio_keys[i], "use_tts": use_tts,
                "eval_depth": eval_depth if scores is not None else None,
                "eval_engine": engine_id if scores is not None else None,
                "eval_scores": [score.to_dict() for score in scores] if scores is not None else None,
            })
            path = cache_path(cache_dir, key)
            if not is_valid(path, key, nframes, size):
                misses[key] = (path, key, args, size)
            cached_paths.append(path)
        if len(misses) > 1 and jobs > 1:
            with ProcessPoolExecutor(max_workers=min(jobs, len(misses))) as executor:
                futures = [executor.submit(_cached_segment, *args) for args in misses.values()]
                for future in futures:
                    future.result()
        else:
            for args in misses.values():
                _cached_segment(*args)

    silent = os.path.join(workdir, "silent.mp4")
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{lay.width}x{lay.height}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", silent],
        stdin=subprocess.PIPE)
    timeline, t_global = [], 0.0
    try:
        for si, rs in enumerate(resolved):
            dur = durations[si]
            entry = {"title": rs.seg.title, "notation": rs.seg.notation,
                     "caption": rs.seg.caption, "start": round(t_global, 2),
                     "end": round(t_global + dur, 2), "duration": round(dur, 2)}
            if seg_scores is not None:
                entry["evals"] = [s.label for s in seg_scores[si]]
            timeline.append(entry)
            visuals = (read_cache(cached_paths[si], (lay.width, lay.height))
                       if cached_paths is not None else _segment_visuals(*visual_args[si]))
            fi = 0
            for body, repeat in visuals:
                for _ in range(repeat):
                    t = fi / fps
                    frame = body.copy()
                    d = ImageDraw.Draw(frame)
                    if teacher:
                        draw_teacher(d, lay.teacher_cx, lay.teacher_cy, loudness(t_global + t))
                        d.text((lay.teacher_cx, lay.teacher_label_y), "Muse 老师",
                               font=font(CJK, lay.teacher_label_size), anchor="mm",
                               fill=(110, 110, 105))
                    prog = (t_global + t) / total if total else 0
                    d.rectangle([0, lay.height - lay.progress_h, lay.width, lay.height],
                                fill=(225, 218, 200))
                    d.rectangle([0, lay.height - lay.progress_h, lay.width * prog, lay.height],
                                fill=DEFAULT_THEME.accent)
                    proc.stdin.write(frame.tobytes())
                    fi += 1
            if fi != frame_counts[si]:
                raise RuntimeError("Segment frame count mismatch")
            t_global += dur
        proc.stdin.close()
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError("ffmpeg frame encoding failed")
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", narration,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", out_mp4],
                   check=True)
    return timeline
