"""Local-only tests for the lossless plan-rendering cache."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from chessvid.plan import Plan
from chessvid.render_cache import digest_data, is_valid, read_cache, write_cache
from chessvid.segment import Segment, render_segments, synth_tts


def test_cache_artifact_is_validated_and_lossless():
    with tempfile.TemporaryDirectory() as tmp:
        key = digest_data({"example": 1})
        path = Path(tmp) / (key + ".zip")
        a, b = Image.new("RGB", (5, 6), "red"), Image.new("RGB", (5, 6), "blue")
        write_cache(path, key, [(a, 4), (b, 2)], 6, a.size)
        assert is_valid(path, key, 6, a.size)
        assert not is_valid(path, "wrong-key", 6, a.size)
        assert not is_valid(path, key, 5, a.size)
        assert not is_valid(path, key, 6, (6, 5))
        frames = list(read_cache(path, a.size))
        assert [n for _, n in frames] == [4, 2]
        assert frames[0][0].tobytes() == a.tobytes() and frames[1][0].tobytes() == b.tobytes()
        with open(path, "ab") as f:
            f.write(b"corrupt")
        assert not is_valid(path, key, 6, a.size)


def test_parallel_plan_cache_preserves_timeline_and_only_invalidates_changed_segment():
    if not shutil.which("ffmpeg"):
        print("skip: no ffmpeg")
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cache = folder / "cache"
        plan = Plan(meta={}, segments=[
            Segment(title="Opening", spoken="First move", moves=["e4"], highlights=["e4"]),
            Segment(title="Reply", spoken="Another move", moves=["e5"], highlights=["e5"]),
        ])
        def render(name, jobs=1, cached=True, **kwargs):
            resolved, warnings = plan.resolve()
            assert not warnings
            work = folder / (name + "_work")
            out = folder / (name + ".mp4")
            timeline = render_segments(resolved, str(out), str(work), fps=4,
                                       use_tts=False, jobs=jobs, language="en",
                                       cache_dir=str(cache) if cached else None, **kwargs)
            decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(out),
                                               "-map", "0:v:0", "-f", "framemd5", "-"])
            return timeline, decoded, (work / "narration.wav").read_bytes()
        def manifest_times():
            return {p.name: p.stat().st_mtime_ns for p in cache.glob("*.zip")}

        sequential = render("sequential", cached=False)
        parallel = render("parallel", jobs=2)
        assert sequential == parallel
        artifacts = manifest_times()
        assert len(artifacts) == 2
        assert render("warm", jobs=2) == parallel
        assert manifest_times() == artifacts

        # First segment changes duration: progress overlays and timeline must be
        # restitched, but the second segment's own cached visuals stay reusable.
        plan.segments[0].caption = "Edited"
        plan.segments[0].spoken += " " + "a" * 56
        edited = render("edited", jobs=2)
        assert edited[0][1]["start"] != parallel[0][1]["start"]
        after = manifest_times()
        assert len(after) == 3 and all(after[k] == v for k, v in artifacts.items())
        assert edited == render("edited-sequential", cached=False)

        # Same plan in a different theme/layout: both segment entries change.
        render("vertical", jobs=2, layout="vertical")
        assert len(manifest_times()) == 5
        # Cache metadata has hashes, counts and dimensions; no private paths.
        import zipfile
        for artifact in cache.glob("*.zip"):
            with zipfile.ZipFile(artifact) as archive:
                manifest = archive.read("manifest.json")
                assert set(json.loads(manifest)) == {"key", "size", "repeats"}
                assert tmp.encode() not in manifest


def test_tts_cache_invalidates_backend_content_and_version():
    # Python executable/script rather than an executable POSIX shell script: portable.
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "fake backend.py"
        path = Path(tmp) / "audio.mp3"
        original = os.environ.get("CHESSVID_TTS_CMD")
        version = os.environ.get("CHESSVID_TTS_CACHE_VERSION")
        os.environ["CHESSVID_TTS_CMD"] = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}" {{output}}'
        def backend(label):
            script.write_text("import sys, time\nfrom pathlib import Path\n"
                              f"Path(sys.argv[1]).write_bytes(({label!r} + str(time.time_ns())).encode())\n",
                              encoding="utf-8")
        try:
            backend("one")
            synth_tts("same words", str(path))
            first = path.read_bytes()
            synth_tts("same words", str(path))
            assert path.read_bytes() == first
            synth_tts("edited words", str(path))
            assert path.read_bytes() != first
            synth_tts("same words", str(path), voice="other-voice")
            assert path.read_bytes() != first
            backend("two")
            synth_tts("same words", str(path))
            second = path.read_bytes()
            assert second != first and second.startswith(b"two")
            os.environ["CHESSVID_TTS_CACHE_VERSION"] = "updated"
            synth_tts("same words", str(path))
            assert path.read_bytes() != second
            path.write_bytes(b"corrupt")
            synth_tts("same words", str(path))
            assert path.read_bytes().startswith(b"two")
        finally:
            for key, value in [("CHESSVID_TTS_CMD", original), ("CHESSVID_TTS_CACHE_VERSION", version)]:
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def test_shared_cache_reuses_narration_across_workdirs():
    if not shutil.which("ffmpeg"):
        print("skip: no ffmpeg")
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        backend = folder / "local_tts.py"
        # Synthetic deterministic PCM: no network or installed speech model.
        backend.write_text("import sys, wave, struct\n"
                           "text=sys.stdin.read()\n"
                           "pcm=[int(sum(map(ord,text))%5000)]*22050\n"
                           "with wave.open(sys.argv[1], 'wb') as w:\n"
                           " w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)\n"
                           " w.writeframes(struct.pack(f'<{len(pcm)}h', *pcm))\n", encoding="utf-8")
        previous = os.environ.get("CHESSVID_TTS_CMD")
        os.environ["CHESSVID_TTS_CMD"] = f'"{Path(sys.executable).as_posix()}" "{backend.as_posix()}" {{output}}'
        try:
            plan = Plan(meta={}, segments=[Segment(title="A", spoken="a", moves=["e4"]),
                                           Segment(title="B", spoken="b", moves=["e5"])])
            cache = folder / "cache"
            def run(name):
                resolved, _ = plan.resolve()
                return render_segments(resolved, str(folder / (name + ".mp4")),
                                       str(folder / name), use_tts=True, fps=4,
                                       cache_dir=str(cache), jobs=2)
            before = run("first")
            audios = {p.name: p.stat().st_mtime_ns for p in (cache / "tts").glob("*.mp3")}
            assert len(audios) == 2
            assert before == run("second")
            assert audios == {p.name: p.stat().st_mtime_ns for p in (cache / "tts").glob("*.mp3")}
            assert (folder / "first" / "narration.wav").read_bytes() == (folder / "second" / "narration.wav").read_bytes()
            plan.segments[0].spoken = "changed"
            run("edited")
            after = {p.name: p.stat().st_mtime_ns for p in (cache / "tts").glob("*.mp3")}
            assert len(after) == 3 and all(after[k] == v for k, v in audios.items())
            assert len(list(cache.glob("*.zip"))) == 3
        finally:
            if previous is None:
                os.environ.pop("CHESSVID_TTS_CMD", None)
            else:
                os.environ["CHESSVID_TTS_CMD"] = previous


if __name__ == "__main__":
    for test in (test_cache_artifact_is_validated_and_lossless,
                 test_parallel_plan_cache_preserves_timeline_and_only_invalidates_changed_segment,
                 test_tts_cache_invalidates_backend_content_and_version,
                 test_shared_cache_reuses_narration_across_workdirs):
        test()
        print("ok", test.__name__)
