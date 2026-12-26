"""Run: PYTHONPATH=. <venv>/python -m pytest tests/ -q   (or plain python, see bottom)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import chess

from chessvid.board import board_at_ply, resolve_moves
from chessvid.plan import Plan
from chessvid.segment import Segment, estimate_seconds

PGN = open(os.path.join(os.path.dirname(__file__), "..", "examples", "rodrigue.pgn")).read()


def test_san_and_uci_resolution():
    board, _ = board_at_ply(PGN, 22)
    anim, end = resolve_moves(board, ["Nd5", "e6d5", "exd5+"])
    assert [a.san for a in anim] == ["Nd5", "exd5", "exd5+"]
    assert end.piece_at(chess.D5).symbol() == "P"


def test_castling_carries_rook():
    board, _ = board_at_ply(PGN, 6)
    anim, _ = resolve_moves(board, ["O-O"])
    assert anim[0].rook_move == ("h1", "f1")


def test_illegal_move_fails_loud():
    board, _ = board_at_ply(PGN, 57)  # after 29.d7, rook f6 cannot jump f7 pawn
    try:
        resolve_moves(board, ["f6f8"])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_example_plan_validates_and_is_continuous():
    plan = Plan.load(os.path.join(os.path.dirname(__file__), "..",
                                  "examples", "rodrigue-plan.json"))
    report = plan.validate()
    assert report["ok"], report
    assert report["segments"] == 14
    resolved, warnings = plan.resolve()
    assert warnings == []  # no branch/reset in this plan
    assert resolved[-1].end_board.piece_at(chess.F6).symbol() == "B"


def test_branch_segment_warns():
    plan = Plan(meta={}, fen=chess.STARTING_FEN, segments=[
        Segment(title="a", moves=["e2e4"]),
        Segment(title="b", fen=chess.STARTING_FEN, moves=["d2d4"]),
    ])
    _resolved, warnings = plan.resolve()
    assert len(warnings) == 1 and "branch/reset" in warnings[0]


def test_duration_estimate():
    assert 18 < estimate_seconds("字" * 100, "zh") < 22




def test_eval_score_math():
    from chessvid.eval import EvalScore
    assert EvalScore(cp=0).win_prob == 0.5
    assert EvalScore(cp=300).win_prob > 0.7
    assert EvalScore(cp=-300).win_prob < 0.3
    assert EvalScore(cp=123).label == "+1.2"
    assert EvalScore(cp=-45).label == "-0.4" or EvalScore(cp=-45).label == "-0.5"
    assert EvalScore(mate=3).label == "M3" and EvalScore(mate=3).win_prob == 1.0
    assert EvalScore(mate=-2).label == "-M2"
    assert EvalScore(mate=1, checkmate=True).label == "1-0"


def test_evaluator_cache_and_stockfish():
    from chessvid.eval import Evaluator, find_stockfish
    if not find_stockfish():
        print("skip: no stockfish")
        return
    import tempfile
    cache = os.path.join(tempfile.mkdtemp(), "eval-cache.json")
    board, _ = board_at_ply(PGN, 22)  # before 12.Nd5
    with Evaluator(depth=14, cache_path=cache) as ev:
        s1 = ev.evaluate(board)
        s2 = ev.evaluate(board)  # cache hit
    assert s1.label == s2.label and -100 < (s1.cp or 0) < 200, s1
    assert os.path.exists(cache)


def test_vertical_layout_geometry_and_validation():
    from chessvid.board import dict_from_board
    from chessvid.render import DEFAULT_THEME, VERT_H, VERT_ORIGIN, VERT_W, get_layout, render_lesson_base

    try:
        get_layout("diagonal")
        raise AssertionError("expected ValueError for unknown layout")
    except ValueError:
        pass

    bad_plan = Plan(meta={"layout": "square"}, fen=chess.STARTING_FEN,
                    segments=[Segment(title="t", moves=["e2e4"])])
    bad_report = bad_plan.validate()
    assert not bad_report["ok"] and any("meta.layout" in e for e in bad_report["errors"])

    good_plan = Plan(meta={"layout": "vertical"}, fen=chess.STARTING_FEN,
                     segments=[Segment(title="t", moves=["e2e4"])])
    assert good_plan.validate()["ok"]

    # Stress-test vertical text fit with multi-line notation + long caption
    board, _ = board_at_ply(PGN, 22)
    long_seg = Segment(
        title="12.Nd5!! 位置性弃马与中心突破",
        notation="35.Bh6 Rd8 36.Bd5 Ba4 37.b3 Bxb3 38.Bxb3 Rxb3 39.Bg5 Rc3 40.Rd5 f6 41.Bxf6 1-0 (extra variation Moves)",
        caption="12.Nd5!! exd5 13.exd5+ Ne5。位置性弃子：暂时少子，买的是黑王留中心、中心线打开与通路兵 d5→d7 的长期主动权。",
        highlights=["d5"],
        arrows=[("c3", "d5")],
    )
    frame = render_lesson_base(long_seg, dict_from_board(board), 5, 14, layout="vertical")
    assert frame.size == (VERT_W, VERT_H)
    # Right margin outside board alignment must stay untouched (no horizontal overflow)
    bg_rgba = DEFAULT_THEME.bg + (255,)
    right_x = VERT_W - VERT_ORIGIN[0] + 8
    for y in range(1040, 1620, 4):
        assert frame.getpixel((right_x, y)) == bg_rgba, f"overflow pixel at ({right_x}, {y})"


def test_vertical_segment_mp4_render():
    import json
    import shutil
    import subprocess
    import tempfile
    from chessvid.cli import main

    if not shutil.which("ffmpeg"):
        print("skip: no ffmpeg")
        return
    tmp = tempfile.mkdtemp()
    spec_path = os.path.join(tmp, "short-seg.json")
    with open(spec_path, "w") as f:
        json.dump({
            "title": "12.Nd5!! 弃马",
            "notation": "12.Nd5!! exd5",
            "spoken": "第十二步，马跳 d 五！",
            "caption": "12.Nd5!! exd5：位置性弃子。",
            "fen": "r3kb1r/1bqp1ppp/ppn1p3/8/4P3/2N5/PPP2PPP/R1BQRBK1 w kq - 3 12",
            "moves": ["c3d5", "e6d5"],
            "highlights": ["d5"],
            "arrows": [["c3", "d5"]],
        }, f, ensure_ascii=False)
    out_mp4 = os.path.join(tmp, "vert.mp4")
    rc = main(["segment", spec_path, "--silent", "--layout", "vertical", "--out", out_mp4])
    assert rc == 0 and os.path.getsize(out_mp4) > 0
    if shutil.which("ffprobe"):
        dims = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", out_mp4
        ]).decode().strip()
        assert dims == "1080x1920", dims



def test_pgn_illegal_moves_fail_loud():
    from chessvid.board import pgn_sans
    for bad in ["1. e4 e5 2. Nf3 IllegalMove 3. Bb5 *\n", ""]:
        try:
            pgn_sans(bad)
            raise AssertionError(f"expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_plan_validate_rejects_bad_squares():
    plan = Plan(meta={}, fen=chess.STARTING_FEN, segments=[
        Segment(title="x", moves=["e2e4"], highlights=["z9"],
                arrows=[["e2", "e9"]])])
    report = plan.validate()
    assert not report["ok"] and len(report["errors"]) == 2, report


def test_move_windows_never_overlap_or_overrun():
    from chessvid.segment import move_windows
    for dur, n in [(20, 4), (3, 13), (1.0, 1), (0.8, 5), (18.9, 13), (2.0, 20)]:
        w = move_windows(dur, n)
        assert len(w) == n
        assert all(w[i][1] <= w[i + 1][0] for i in range(n - 1)), (dur, n, w)
        assert w[-1][1] < dur, (dur, n, w)  # final-position hold guaranteed


def test_tts_cache_keyed_by_content():
    import tempfile
    from chessvid.segment import synth_tts
    calls = []
    fake = os.path.join(tempfile.mkdtemp(), "fake-tts")
    with open(fake, "w") as f:
        f.write("#!/bin/sh\ncat > /dev/null\n"
                "for a in \"$@\"; do last=\"$a\"; done\n"
                "printf 'audio-%s' \"$(date +%s%N)\" > \"$last\"\n")
    os.chmod(fake, 0o755)
    out = os.path.join(tempfile.mkdtemp(), "seg0.mp3")
    old = os.environ.get("CHESSVID_TTS_CMD")
    os.environ["CHESSVID_TTS_CMD"] = fake + " {output}"
    try:
        synth_tts("第一版", out)
        first = open(out, "rb").read()
        synth_tts("第一版", out)  # cache hit, unchanged
        assert open(out, "rb").read() == first
        synth_tts("第二版改了", out)  # must re-synthesize
        assert open(out, "rb").read() != first
    finally:
        if old is None:
            os.environ.pop("CHESSVID_TTS_CMD", None)
        else:
            os.environ["CHESSVID_TTS_CMD"] = old


def test_wrap_text_keeps_san_tokens_whole():
    from PIL import Image, ImageDraw
    from chessvid.render import CJK, font, wrap_text
    d = ImageDraw.Draw(Image.new("RGB", (1280, 720)))
    lines = wrap_text(d, "GM Shawn Rodrigue-Lemieux plays 12.Nd5!! "
                         "positional sacrifice", font(CJK, 30), 516)
    assert any("12.Nd5!!" in ln for ln in lines), lines
    assert wrap_text(d, "第一行。\n第二行", font(CJK, 30), 516) == \
        ["第一行。", "第二行"]


def test_horizontal_long_notation_fits_canvas():
    from chessvid.board import dict_from_board
    from chessvid.render import render_lesson_base
    plan = Plan.load(os.path.join(os.path.dirname(__file__), "..",
                                  "examples", "rodrigue-plan.json"))
    resolved, _ = plan.resolve()
    img = render_lesson_base(resolved[12].seg,
                             dict_from_board(resolved[12].end_board), 12, 14)
    # notation pill is panel-green; nothing of it may touch the right edge
    px = img.convert("RGB").load()
    green = (38, 74, 64)
    assert all(px[1279, y] != green for y in range(720))


def test_eval_label_near_zero():
    from chessvid.eval import EvalScore
    assert [EvalScore(cp=c).label for c in (-4, -1, 0, 1, 4)] == ["0.0"] * 5



def test_best_move_comparison_scores():
    from chessvid.eval import EvalScore, compare_moves
    board = chess.Board()
    scores = [EvalScore(cp=40, depth=9, bestmove="d2d4"),
              EvalScore(cp=10, depth=9, bestmove="c7c5"),
              EvalScore(cp=60, depth=9)]
    moves = ["e2e4", "e7e5"]
    white, black = compare_moves(board, moves, scores)
    assert (white.played, white.best) == ("e2e4", "d2d4")
    assert white.text == "Played e4 | Best d4 | White Δ -0.3"
    assert black.text == "Played e5 | Best c5 | White Δ +0.5"
    assert board.fen() == chess.STARTING_FEN
    scores[0].bestmove = "e2e4"
    scores[1].bestmove = ""
    assert compare_moves(board, moves, scores) == [None, None]
    scores[0].bestmove = "d2d4"
    scores[0].mate = 3
    comparison, _ = compare_moves(board, moves, scores)
    assert comparison.text.endswith("White M3 → +0.1")
    scores[0].depth = 8
    try:
        compare_moves(board, moves, scores)
        raise AssertionError("expected a depth mismatch to fail")
    except ValueError as exc:
        assert "depth" in str(exc)

    promotion = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    alternatives = compare_moves(promotion, ["a7a8r"], [
        EvalScore(cp=900, depth=9, bestmove="a7a8q"), EvalScore(cp=500, depth=9)])
    assert alternatives[0].played == "a7a8r" and alternatives[0].best == "a7a8q"
    assert "a8=R+" in alternatives[0].text and "a8=Q+" in alternatives[0].text


class _ComparisonEvaluator:
    def __init__(self, depth, cache_path=None):
        assert depth == 9
        self.depth = depth

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def evaluate_positions(self, boards):
        from chessvid.eval import EvalScore
        assert [b.peek().uci() if b.move_stack else "" for b in boards] == ["", "e2e4"]
        return [EvalScore(cp=40, depth=self.depth, bestmove="d2d4"),
                EvalScore(cp=10, depth=self.depth)]


def _has_blue_arrow(image, origin=(0, 0), sq=40):
    # The midpoint of d2 -> d4 is d3, an empty square in these positions.
    from chessvid.render import cell_center
    x, y = cell_center(origin, sq, 3, 2)
    r, g, b = image.convert("RGB").getpixel((x, y))
    return b > r + 30 and b > g + 10


def test_clip_best_move_arrow():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from PIL import Image
    from chessvid.cli import main
    from chessvid.clip import render_clip
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "comparison.gif")
        args = ["clip", "--moves", "e2e4", "--size", "320", "--fps", "6",
                "--best-move-arrow", "--eval-depth", "9", "--out", path]
        with patch("chessvid.eval.Evaluator", _ComparisonEvaluator):
            assert main(args) == 0
        with Image.open(path) as gif:
            assert _has_blue_arrow(gif), "best arrow missing before the move"
            gif.seek(gif.n_frames - 1)
            assert not _has_blue_arrow(gif), "stale best arrow after the move"
            assert gif.width == 320, "best arrow alone should not enable the eval bar"
        plain = str(Path(tmp) / "plain.gif")
        with patch("chessvid.eval.Evaluator", side_effect=AssertionError("unexpected engine")):
            render_clip(chess.Board(), ["e2e4"], plain, fps=6, size=320)
        with Image.open(plain) as gif:
            assert gif.size == (320, 320)
            assert not _has_blue_arrow(gif)
        # Matching best moves must not create even a coloured comparison band.
        from chessvid.eval import EvalScore
        with patch.object(_ComparisonEvaluator, "evaluate_positions", return_value=[
                EvalScore(cp=40, depth=9, bestmove="e2e4"), EvalScore(cp=35, depth=9)]):
            with patch("chessvid.eval.Evaluator", _ComparisonEvaluator):
                same = str(Path(tmp) / "same.gif")
                render_clip(chess.Board(), ["e2e4"], same, fps=6, size=320,
                            best_move_arrow=True, eval_depth=9)
        with Image.open(same) as gif:
            assert gif.size == (320, 320)
            assert not _has_blue_arrow(gif)


def test_segment_best_move_arrow():
    import json
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from PIL import Image
    from chessvid.cli import main
    from chessvid.render import get_layout
    from chessvid.segment import render_segments, resolve_segment
    seg = Segment(title="Comparison", notation="1.e4", moves=["e2e4"])
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "segment.json"
        spec.write_text(json.dumps(seg.to_dict()))
        out = str(Path(tmp) / "segment.mp4")
        with patch("chessvid.cli.render_segments", return_value=[]) as render:
            assert main(["segment", str(spec), "--silent", "--out", out,
                         "--best-move-arrow", "--eval-depth", "9"]) == 0
            assert render.call_args.kwargs["best_move_arrow"]
            assert render.call_args.kwargs["eval_depth"] == 9
        if not shutil.which("ffmpeg"):
            print("skip: no ffmpeg for segment comparison render")
            return
        rs = resolve_segment(seg, chess.Board())
        with patch("chessvid.eval.Evaluator", _ComparisonEvaluator):
            timeline = render_segments([rs], out, str(Path(tmp) / "work"), fps=5,
                                       use_tts=False, teacher=False, best_move_arrow=True,
                                       eval_depth=9)
        assert timeline[0]["notation"] == seg.notation == "1.e4"
        assert timeline[0]["evals"] == ["+0.4", "+0.1"]
        lay = get_layout()
        for name, args, expected in (("first", [], True), ("final", ["-ss", "3.4"], False)):
            frame = str(Path(tmp) / (name + ".png"))
            subprocess.run(["ffmpeg", "-y", "-v", "error", *args, "-i", out,
                            "-frames:v", "1", frame], check=True)
            with Image.open(frame) as img:
                assert img.size == (lay.width, lay.height)
                assert _has_blue_arrow(img, lay.board_origin, lay.sq) == expected


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all tests passed")
