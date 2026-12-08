"""Unit tests for main.py — pipeline orchestrator."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, call, patch

import pytest

from config import Config
from pipeline.exceptions import PipelineError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_transcript(n: int = 2):
    """Return a mock Transcript with n segments."""
    from pipeline.models import Segment, Transcript
    segs = [Segment(start=i * 5.0, end=i * 5.0 + 4.0, text=f"segment {i}") for i in range(n)]
    return Transcript(segments=segs)


def _make_scored_segments(transcript):
    from pipeline.models import ScoredSegment
    return [
        ScoredSegment(segment=seg, text_score=0.5, audio_score=0.5,
                      llm_score=0.0, clip_score=0.5)
        for seg in transcript.segments
    ]


def _make_clips(n: int = 2):
    from pipeline.models import Clip
    return [
        Clip(start=i * 30.0, end=i * 30.0 + 25.0, score=0.9 - i * 0.1,
             rank=i + 1, segment_indices=[i])
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Tests: CLI argument parsing
# ---------------------------------------------------------------------------

class TestCLIArguments:
    """Tests for CLI argument handling."""

    def test_missing_input_video_exits_with_error(self, capsys):
        """No input_video argument → usage message on stderr, exit code 2."""
        with pytest.raises(SystemExit) as exc_info:
            with patch("sys.argv", ["main.py"]):
                import importlib
                import main as m
                importlib.reload(m)
                m.main()
        assert exc_info.value.code != 0

    def test_missing_input_video_argparse(self):
        """argparse exits with code 2 when required positional arg is missing."""
        import argparse
        # Simulate what argparse does when input_video is missing
        with patch("sys.argv", ["main.py"]):
            with pytest.raises(SystemExit) as exc_info:
                import main as m
                # Call parser directly
                parser = argparse.ArgumentParser()
                parser.add_argument("input_video")
                parser.parse_args([])
        assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# Tests: run_pipeline stage ordering
# ---------------------------------------------------------------------------

class TestRunPipelineStageOrdering:
    """Stages are called in the correct sequence with correct arguments."""

    def test_all_stages_called_in_order(self, tmp_path):
        """All 6 pipeline stages are called in sequence."""
        import main as m

        transcript = _make_transcript(3)
        scored = _make_scored_segments(transcript)
        clips = _make_clips(2)
        clip_paths = [str(tmp_path / "clip_1_0s.mp4"), str(tmp_path / "clip_2_30s.mp4")]
        final_paths = [str(tmp_path / "clip_1_0s.mp4"), str(tmp_path / "clip_2_30s.mp4")]

        call_order = []

        def mock_extract_audio(config, video_path):
            call_order.append("extract_audio")
            return str(tmp_path / "audio.wav")

        def mock_transcribe(config, wav_path, **kwargs):
            call_order.append("transcribe")
            return transcript

        def mock_score_segments(config, transcript_, wav_path):
            call_order.append("score_segments")
            return scored

        def mock_select_clips(config, scored_, transcript_, video_duration, video_path=None, wav_path=None):
            call_order.append("select_clips")
            return clips

        def mock_extract_clips(config, clips_, video_path):
            call_order.append("extract_clips")
            return clip_paths

        def mock_generate_subtitles(config, clips_, transcript_, clip_paths_):
            call_order.append("generate_subtitles")
            return final_paths

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", mock_extract_audio), \
             patch("main.transcribe", mock_transcribe), \
             patch("main.score_segments", mock_score_segments), \
             patch("main.select_clips", mock_select_clips), \
             patch("main.extract_clips", mock_extract_clips), \
             patch("main.generate_subtitles", mock_generate_subtitles), \
             patch("main._get_video_duration", return_value=300.0):

            result = m.run_pipeline("/fake/video.mp4", config)

        assert call_order == [
            "extract_audio",
            "transcribe",
            "score_segments",
            "select_clips",
            "extract_clips",
            "generate_subtitles",
        ]
        assert result == (final_paths, clips, [])

    def test_wav_path_passed_to_transcribe(self, tmp_path):
        """The WAV path returned by extract_audio is passed to transcribe."""
        import main as m

        transcript = _make_transcript(2)
        scored = _make_scored_segments(transcript)
        clips = _make_clips(1)
        expected_wav = str(tmp_path / "audio.wav")
        received_wav = []

        def mock_transcribe(config, wav_path, **kwargs):
            received_wav.append(wav_path)
            return transcript

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", return_value=expected_wav), \
             patch("main.transcribe", mock_transcribe), \
             patch("main.score_segments", return_value=scored), \
             patch("main.select_clips", return_value=clips), \
             patch("main.extract_clips", return_value=[str(tmp_path / "clip.mp4")]), \
             patch("main.generate_subtitles", return_value=[str(tmp_path / "clip.mp4")]), \
             patch("main._get_video_duration", return_value=300.0):

            m.run_pipeline("/fake/video.mp4", config)

        assert received_wav == [expected_wav]


# ---------------------------------------------------------------------------
# Tests: error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Pipeline errors are caught, logged to stderr, and exit with code 1."""

    def test_pipeline_error_exits_with_code_1(self, tmp_path, capsys):
        """PipelineError → error logged to stderr, exit code 1."""
        import main as m

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", side_effect=PipelineError("audio failed")), \
             patch("main._get_video_duration", return_value=300.0), \
             patch("tempfile.mkdtemp", return_value=str(tmp_path)), \
             patch("main.build_config", return_value=config), \
             patch("sys.argv", ["main.py", "/fake/video.mp4"]):

            with pytest.raises(SystemExit) as exc_info:
                m.main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "audio failed" in captured.err

    def test_pipeline_error_temp_dir_not_deleted(self, tmp_path, capsys):
        """On PipelineError, the temp directory is NOT deleted."""
        import main as m

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", side_effect=PipelineError("stage failed")), \
             patch("main._get_video_duration", return_value=300.0), \
             patch("tempfile.mkdtemp", return_value=str(tmp_path)), \
             patch("main.build_config", return_value=config), \
             patch("shutil.rmtree") as mock_rmtree, \
             patch("sys.argv", ["main.py", "/fake/video.mp4"]):

            with pytest.raises(SystemExit):
                m.main()

        # rmtree should NOT have been called on failure
        mock_rmtree.assert_not_called()

    def test_no_segments_raises_pipeline_error(self, tmp_path):
        """Empty scored_segments raises PipelineError."""
        import main as m
        from pipeline.models import Transcript

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", return_value=str(tmp_path / "audio.wav")), \
             patch("main.transcribe", return_value=Transcript(segments=[])), \
             patch("main.score_segments", return_value=[]), \
             patch("main._get_video_duration", return_value=300.0):

            with pytest.raises(PipelineError, match="No segments"):
                m.run_pipeline("/fake/video.mp4", config)


# ---------------------------------------------------------------------------
# Tests: successful run
# ---------------------------------------------------------------------------

class TestSuccessfulRun:
    """On success, temp dir is deleted and clip paths are printed."""

    def test_temp_dir_deleted_on_success(self, tmp_path, capsys):
        """Temp directory is deleted after a successful pipeline run."""
        import main as m

        transcript = _make_transcript(2)
        scored = _make_scored_segments(transcript)
        clips = _make_clips(1)
        final_paths = [str(tmp_path / "output" / "clip_1_0s.mp4")]

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", return_value=str(tmp_path / "audio.wav")), \
             patch("main.transcribe", return_value=transcript), \
             patch("main.score_segments", return_value=scored), \
             patch("main.select_clips", return_value=clips), \
             patch("main.extract_clips", return_value=final_paths), \
             patch("main.generate_subtitles", return_value=final_paths), \
             patch("main.generate_report", return_value=str(tmp_path / "output" / "clip_1_0s_why_chosen.txt")), \
             patch("main._get_video_duration", return_value=300.0), \
             patch("tempfile.mkdtemp", return_value=str(tmp_path)), \
             patch("main.build_config", return_value=config), \
             patch("shutil.rmtree") as mock_rmtree, \
             patch("sys.argv", ["main.py", "/fake/video.mp4"]):

            m.main()

        mock_rmtree.assert_called_once_with(str(tmp_path), ignore_errors=True)

    def test_clip_paths_printed_on_success(self, tmp_path, capsys):
        """Final clip filenames are printed to stdout on success."""
        import main as m

        transcript = _make_transcript(2)
        scored = _make_scored_segments(transcript)
        clips = _make_clips(2)
        final_paths = ["/output/clip_1_0s.mp4", "/output/clip_2_30s.mp4"]

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", return_value=str(tmp_path / "audio.wav")), \
             patch("main.transcribe", return_value=transcript), \
             patch("main.score_segments", return_value=scored), \
             patch("main.select_clips", return_value=clips), \
             patch("main.extract_clips", return_value=final_paths), \
             patch("main.generate_subtitles", return_value=final_paths), \
             patch("main.generate_report", return_value="/output/clip_1_0s_why_chosen.txt"), \
             patch("main._get_video_duration", return_value=300.0), \
             patch("tempfile.mkdtemp", return_value=str(tmp_path)), \
             patch("main.build_config", return_value=config), \
             patch("shutil.rmtree"), \
             patch("sys.argv", ["main.py", "/fake/video.mp4"]):

            m.main()

        captured = capsys.readouterr()
        assert "clip_1_0s.mp4" in captured.out
        assert "clip_2_30s.mp4" in captured.out

    def test_summary_includes_duration_and_score(self, tmp_path, capsys):
        """CLI summary shows duration in seconds and score for each clip."""
        import main as m

        transcript = _make_transcript(2)
        scored = _make_scored_segments(transcript)
        # clip: start=0.0, end=25.0, score=0.9 → "25s  score=0.90"
        clips = _make_clips(1)
        final_paths = ["/output/clip_1_0s.mp4"]

        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path / "output"))

        with patch("main.extract_audio", return_value=str(tmp_path / "audio.wav")), \
             patch("main.transcribe", return_value=transcript), \
             patch("main.score_segments", return_value=scored), \
             patch("main.select_clips", return_value=clips), \
             patch("main.extract_clips", return_value=final_paths), \
             patch("main.generate_subtitles", return_value=final_paths), \
             patch("main.generate_report", return_value="/output/clip_1_0s_why_chosen.txt"), \
             patch("main._get_video_duration", return_value=300.0), \
             patch("tempfile.mkdtemp", return_value=str(tmp_path)), \
             patch("main.build_config", return_value=config), \
             patch("shutil.rmtree"), \
             patch("sys.argv", ["main.py", "/fake/video.mp4"]):

            m.main()

        captured = capsys.readouterr()
        # clip_1_0s.mp4  25s  score=0.90
        assert "25s" in captured.out
        assert "score=0.90" in captured.out


# ---------------------------------------------------------------------------
# Tests: Creator Profile Integration
# ---------------------------------------------------------------------------

class TestCreatorProfileIntegration:
    """Tests for --creator-id flag and profile loading."""

    def test_creator_id_flag_loads_existing_profile(self, tmp_path):
        """When --creator-id is provided and profile exists, it is loaded."""
        import main as m
        from pipeline.creator_profile import save_creator_profile, create_default_profile

        # Create a profile on disk
        profile_dir = tmp_path / "profiles"
        profile_dir.mkdir()
        profile = create_default_profile("test_creator", content_type="gaming", energy_level="high")
        profile.video_count = 5
        save_creator_profile(profile, profile_dir)

        # Mock argparse namespace
        args = MagicMock()
        args.creator_id = "test_creator"
        args.output_dir = str(tmp_path / "output")
        args.whisper_model = "base"
        args.top_n = 5
        args.llm = False
        args.llm_endpoint = None
        args.llm_model = "llama3"
        args.keywords = None
        args.no_subtitles = False
        args.no_cache = False
        args.language = "auto"
        args.no_trim_silence = False
        args.shorts = False
        args.clip_tail_padding = 1.5

        with patch("pipeline.creator_profile.DEFAULT_PROFILE_DIR", profile_dir):
            config = m.build_config(args, str(tmp_path))

        assert config.creator_id == "test_creator"
        assert config.creator_profile is not None
        assert config.creator_profile.creator_id == "test_creator"
        assert config.creator_profile.content_type == "gaming"
        assert config.creator_profile.energy_level == "high"
        assert config.creator_profile.video_count == 5

    def test_creator_id_flag_creates_default_profile_if_not_found(self, tmp_path):
        """When --creator-id is provided but profile doesn't exist, create default."""
        import main as m

        profile_dir = tmp_path / "profiles"
        profile_dir.mkdir()

        args = MagicMock()
        args.creator_id = "new_creator"
        args.output_dir = str(tmp_path / "output")
        args.whisper_model = "base"
        args.top_n = 5
        args.llm = False
        args.llm_endpoint = None
        args.llm_model = "llama3"
        args.keywords = None
        args.no_subtitles = False
        args.no_cache = False
        args.language = "auto"
        args.no_trim_silence = False
        args.shorts = False
        args.clip_tail_padding = 1.5

        with patch("pipeline.creator_profile.DEFAULT_PROFILE_DIR", profile_dir):
            config = m.build_config(args, str(tmp_path))

        assert config.creator_id == "new_creator"
        assert config.creator_profile is not None
        assert config.creator_profile.creator_id == "new_creator"
        assert config.creator_profile.content_type == "vlog"  # default
        assert config.creator_profile.energy_level == "moderate"  # default
        assert config.creator_profile.video_count == 0

        # Verify profile was saved to disk
        profile_path = profile_dir / "new_creator.json"
        assert profile_path.exists()

    def test_no_creator_id_flag_leaves_profile_none(self, tmp_path):
        """When --creator-id is not provided, creator_profile remains None."""
        import main as m

        args = MagicMock()
        args.creator_id = None
        args.output_dir = str(tmp_path / "output")
        args.whisper_model = "base"
        args.top_n = 5
        args.llm = False
        args.llm_endpoint = None
        args.llm_model = "llama3"
        args.keywords = None
        args.no_subtitles = False
        args.no_cache = False
        args.language = "auto"
        args.no_trim_silence = False
        args.shorts = False
        args.clip_tail_padding = 1.5

        config = m.build_config(args, str(tmp_path))

        assert config.creator_id is None
        assert not hasattr(config, "creator_profile") or config.creator_profile is None



# ---------------------------------------------------------------------------
# Tests: --shorts (vertical versions)
# ---------------------------------------------------------------------------

class TestShorts:

    @pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
    def test_run_pipeline_shorts_produces_vertical(self, tmp_path):
        """Regression: ShortsFormatter was an empty stub, so --shorts crashed
        with AttributeError after all the clips had been made."""
        import os
        import subprocess
        import main as m

        clip_path = str(tmp_path / "clip_1_0s.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=3",
             "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
             "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-shortest", clip_path],
            check=True,
        )
        transcript = _make_transcript(1)
        config = Config(work_dir=str(tmp_path), output_dir=str(tmp_path))
        config.shorts_enabled = True

        with patch("main.extract_audio", return_value=str(tmp_path / "a.wav")), \
             patch("main.transcribe", return_value=transcript), \
             patch("main.score_segments", return_value=_make_scored_segments(transcript)), \
             patch("main.select_clips", return_value=_make_clips(1)), \
             patch("main.extract_clips", return_value=[clip_path]), \
             patch("main.generate_subtitles", return_value=[clip_path]), \
             patch("main._get_video_duration", return_value=300.0), \
             patch("pipeline.shorts_formatter.FacecamRelocator.detect_facecam", return_value=None):
            _, _, shorts_paths = m.run_pipeline("/fake/video.mp4", config)

        assert shorts_paths == [str(tmp_path / "clip_1_0s_vertical.mp4")]
        assert os.path.exists(shorts_paths[0])

    def test_shorts_flag_keeps_clean_copy(self, tmp_path):
        import argparse
        import main as m
        args = argparse.Namespace(
            output_dir=str(tmp_path), whisper_model="base", top_n=5, llm=False,
            llm_endpoint=None, llm_model="llama3", keywords=None, no_subtitles=False,
            no_cache=False, language="auto", no_trim_silence=False, shorts=True,
            clip_tail_padding=1.5, creator_id=None, input_video="x.mp4", url=None,
            quality=720,
        )
        assert m.build_config(args, str(tmp_path)).keep_clean_copy is True
        args.shorts = False
        assert m.build_config(args, str(tmp_path)).keep_clean_copy is False
