"""Unit tests for pipeline/clip_extractor.py."""

from __future__ import annotations

import os
import subprocess
from unittest.mock import call, patch

import pytest

from config import Config
from pipeline.clip_extractor import extract_clips
from pipeline.exceptions import ClipExtractionError
from pipeline.models import Clip


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_config(tmp_path) -> Config:
    cfg = Config(work_dir=str(tmp_path))
    cfg.output_dir = str(tmp_path / "output")
    cfg.trim_silence = False  # disable by default so existing tests aren't affected
    return cfg


def make_clip(rank: int, start: float, end: float, score: float = 0.9) -> Clip:
    return Clip(start=start, end=end, score=score, rank=rank, segment_indices=[])


def completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode,
                                       stdout=stdout, stderr=stderr)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestExtractClipsSuccess:
    """Happy-path: stream-copy succeeds and duration matches."""

    def test_returns_correct_output_path(self, tmp_path):
        """Returns the expected clip_<rank>_<start>s.mp4 path."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=10.0, end=35.0)

        # stream-copy succeeds; ffprobe returns matching duration
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(0),                    # ffmpeg stream-copy
                completed(0, stdout="25.0\n"),   # ffprobe
            ]
            paths = extract_clips(config, [clip], "/fake/video.mp4")

        assert len(paths) == 1
        assert paths[0].endswith("clip_1_10s.mp4")

    def test_output_file_in_output_dir(self, tmp_path):
        """Output file is placed inside config.output_dir."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=5.0, end=30.0)

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(0),
                completed(0, stdout="25.0\n"),
            ]
            paths = extract_clips(config, [clip], "/fake/video.mp4")

        assert paths[0].startswith(config.output_dir)

    def test_ffmpeg_called_with_stream_copy_flags(self, tmp_path):
        """FFmpeg is invoked with libx264 re-encode for reliable extraction."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=0.0, end=25.0)

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0)]
            extract_clips(config, [clip], "/fake/video.mp4")

        first_call_cmd = mock_run.call_args_list[0][0][0]
        assert "libx264" in first_call_cmd

    def test_multiple_clips_returned_in_rank_order(self, tmp_path):
        """Multiple clips are returned in ascending rank order."""
        config = make_config(tmp_path)
        clips = [
            make_clip(rank=2, start=60.0, end=85.0, score=0.7),
            make_clip(rank=1, start=10.0, end=35.0, score=0.9),
        ]

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0), completed(0)]
            paths = extract_clips(config, clips, "/fake/video.mp4")

        assert len(paths) == 2
        assert "clip_1_" in paths[0]
        assert "clip_2_" in paths[1]


class TestOutputDirectoryCreation:
    """Output directory is created if it does not exist."""

    def test_creates_output_dir_if_missing(self, tmp_path):
        """config.output_dir is created before writing clips."""
        config = make_config(tmp_path)
        assert not os.path.exists(config.output_dir)
        clip = make_clip(rank=1, start=0.0, end=25.0)
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0)]
            extract_clips(config, [clip], "/fake/video.mp4")
        assert os.path.exists(config.output_dir)

    def test_does_not_fail_if_output_dir_already_exists(self, tmp_path):
        """No error if output_dir already exists."""
        config = make_config(tmp_path)
        os.makedirs(config.output_dir, exist_ok=True)
        clip = make_clip(rank=1, start=0.0, end=25.0)
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0)]
            extract_clips(config, [clip], "/fake/video.mp4")


class TestReEncodeOnDurationMismatch:
    """Single-pass re-encode always produces correct duration."""

    def test_reencode_invoked_on_duration_mismatch(self, tmp_path):
        """Single FFmpeg call always re-encodes — no stream-copy fallback."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=10.0, end=35.0)

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0)]
            extract_clips(config, [clip], "/fake/video.mp4")

        assert mock_run.call_count == 1
        cmd = mock_run.call_args_list[0][0][0]
        assert "libx264" in cmd

    def test_no_reencode_when_duration_within_1s(self, tmp_path):
        """Single-pass extraction — always exactly one FFmpeg call."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=10.0, end=35.0)

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0)]
            extract_clips(config, [clip], "/fake/video.mp4")

        assert mock_run.call_count == 1

    def test_no_reencode_when_ffprobe_fails(self, tmp_path):
        """Single-pass extraction — ffprobe not called during extraction."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=10.0, end=35.0)

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [completed(0)]
            extract_clips(config, [clip], "/fake/video.mp4")

        assert mock_run.call_count == 1


class TestFFmpegFailure:
    """FFmpeg non-zero exit → ClipExtractionError with stderr in message."""

    def test_raises_on_nonzero_exit(self, tmp_path):
        """ClipExtractionError is raised when FFmpeg exits with non-zero code."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=0.0, end=25.0)
        stderr_msg = "Invalid data found when processing input"

        with patch("subprocess.run", return_value=completed(1, stderr=stderr_msg)):
            with pytest.raises(ClipExtractionError) as exc_info:
                extract_clips(config, [clip], "/fake/video.mp4")

        assert stderr_msg in str(exc_info.value)

    def test_error_message_includes_exit_code(self, tmp_path):
        """ClipExtractionError message includes the FFmpeg exit code."""
        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=0.0, end=25.0)

        with patch("subprocess.run", return_value=completed(2, stderr="some error")):
            with pytest.raises(ClipExtractionError) as exc_info:
                extract_clips(config, [clip], "/fake/video.mp4")

        assert "2" in str(exc_info.value)

    def test_empty_clips_returns_empty_list(self, tmp_path):
        """Empty clips list returns empty list without calling FFmpeg."""
        config = make_config(tmp_path)

        with patch("subprocess.run") as mock_run:
            result = extract_clips(config, [], "/fake/video.mp4")

        assert result == []
        mock_run.assert_not_called()


# ---------------------------------------------------------------------------
# generate_thumbnail tests
# ---------------------------------------------------------------------------

class TestGenerateThumbnail:
    """Tests for generate_thumbnail()."""

    from pipeline.clip_extractor import generate_thumbnail

    def test_returns_thumb_path_on_success(self, tmp_path):
        """Returns the thumbnail path when ffprobe and ffmpeg both succeed."""
        from pipeline.clip_extractor import generate_thumbnail

        clip_path = str(tmp_path / "clip_1_10s.mp4")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(0, stdout="20.0\n"),  # ffprobe duration
                completed(0),                   # ffmpeg thumbnail
            ]
            result = generate_thumbnail(clip_path)

        assert result == str(tmp_path / "clip_1_10s_thumb.jpg")

    def test_thumbnail_saved_alongside_clip(self, tmp_path):
        """Thumbnail path uses <clip_stem>_thumb.jpg naming."""
        from pipeline.clip_extractor import generate_thumbnail

        clip_path = str(tmp_path / "clip_2_60s.mp4")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(0, stdout="30.0\n"),
                completed(0),
            ]
            result = generate_thumbnail(clip_path)

        assert result is not None
        assert result.endswith("clip_2_60s_thumb.jpg")
        assert os.path.dirname(result) == str(tmp_path)

    def test_midpoint_passed_to_ffmpeg(self, tmp_path):
        """ffmpeg -ss is called with the midpoint (duration / 2)."""
        from pipeline.clip_extractor import generate_thumbnail

        clip_path = str(tmp_path / "clip_1_0s.mp4")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(0, stdout="40.0\n"),  # duration = 40s → mid = 20.0
                completed(0),
            ]
            generate_thumbnail(clip_path)

        ffmpeg_cmd = mock_run.call_args_list[1][0][0]
        assert "-ss" in ffmpeg_cmd
        ss_idx = ffmpeg_cmd.index("-ss")
        assert float(ffmpeg_cmd[ss_idx + 1]) == 20.0

    def test_falls_back_to_1s_when_ffprobe_fails(self, tmp_path):
        """Falls back to 1.0s midpoint when ffprobe returns non-zero."""
        from pipeline.clip_extractor import generate_thumbnail

        clip_path = str(tmp_path / "clip_1_0s.mp4")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(1, stderr="ffprobe error"),  # ffprobe fails
                completed(0),                          # ffmpeg still runs
            ]
            result = generate_thumbnail(clip_path)

        assert result is not None
        ffmpeg_cmd = mock_run.call_args_list[1][0][0]
        ss_idx = ffmpeg_cmd.index("-ss")
        assert float(ffmpeg_cmd[ss_idx + 1]) == 1.0

    def test_returns_none_when_ffmpeg_fails(self, tmp_path):
        """Returns None (non-fatal) when ffmpeg thumbnail extraction fails."""
        from pipeline.clip_extractor import generate_thumbnail

        clip_path = str(tmp_path / "clip_1_0s.mp4")

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                completed(0, stdout="20.0\n"),
                completed(1, stderr="ffmpeg error"),
            ]
            result = generate_thumbnail(clip_path)

        assert result is None

    def test_returns_none_on_unexpected_exception(self, tmp_path):
        """Returns None (non-fatal) when an unexpected exception occurs."""
        from pipeline.clip_extractor import generate_thumbnail

        clip_path = str(tmp_path / "clip_1_0s.mp4")

        with patch("subprocess.run", side_effect=OSError("no ffmpeg")):
            result = generate_thumbnail(clip_path)

        assert result is None


# ---------------------------------------------------------------------------
# trim_clip_silence tests
# ---------------------------------------------------------------------------

class TestURLValidation:
    """Test that URLs are rejected as output directories."""

    def test_rejects_http_url_as_output_dir(self, tmp_path):
        """HTTP URLs are rejected as output directories."""
        config = make_config(tmp_path)
        config.output_dir = "http://example.com"
        clip = make_clip(rank=1, start=0.0, end=25.0)

        with pytest.raises(ClipExtractionError, match="Invalid output directory.*URL"):
            extract_clips(config, [clip], "/fake/video.mp4")

    def test_rejects_https_url_as_output_dir(self, tmp_path):
        """HTTPS URLs are rejected as output directories."""
        config = make_config(tmp_path)
        config.output_dir = "https://youtu.be/E98O-HlcjtY"
        clip = make_clip(rank=1, start=0.0, end=25.0)

        with pytest.raises(ClipExtractionError, match="Invalid output directory.*URL"):
            extract_clips(config, [clip], "/fake/video.mp4")

    def test_rejects_ftp_url_as_output_dir(self, tmp_path):
        """FTP URLs are rejected as output directories."""
        config = make_config(tmp_path)
        config.output_dir = "ftp://example.com/path"
        clip = make_clip(rank=1, start=0.0, end=25.0)

        with pytest.raises(ClipExtractionError, match="Invalid output directory.*URL"):
            extract_clips(config, [clip], "/fake/video.mp4")


class TestComputeSilenceTrim:
    """Pure trimming logic: only silence at the clip edges is removed."""

    def test_no_silence_keeps_everything(self):
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([], 30.0) == (0.0, 30.0)

    def test_leading_silence_trimmed_keeping_half_second(self):
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([(0.0, 3.0)], 30.0) == (2.5, 30.0)

    def test_trailing_silence_trimmed_keeping_half_second(self):
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([(26.0, 30.0)], 30.0) == (0.0, 26.5)

    def test_trailing_silence_without_end_time(self):
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([(26.0, None)], 30.0) == (0.0, 26.5)

    def test_mid_clip_pause_is_not_trimmed(self):
        """Regression: silenceremove(stop_periods=1) used to cut the clip at
        the first pause; a pause in the middle must be kept."""
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([(10.0, 12.0)], 30.0) == (0.0, 30.0)

    def test_both_edges(self):
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([(0.0, 2.0), (10.0, 11.0), (28.0, 30.0)], 30.0) == (1.5, 28.5)

    def test_fully_silent_clip_is_left_alone(self):
        from pipeline.clip_extractor import compute_silence_trim
        assert compute_silence_trim([(0.0, None)], 30.0) == (0.0, 30.0)


class TestDetectSilences:
    """Parsing of FFmpeg silencedetect output."""

    def test_parses_pairs_and_open_silence(self):
        from pipeline.clip_extractor import _detect_silences

        stderr = (
            "[silencedetect @ 0x1] silence_start: 0\n"
            "[silencedetect @ 0x1] silence_end: 1.5 | silence_duration: 1.5\n"
            "[silencedetect @ 0x1] silence_start: 27.25\n"
        )
        with patch("subprocess.run", return_value=completed(0, stderr=stderr)) as mock_run:
            result = _detect_silences("/fake/video.mp4", 100.0, 30.0)

        assert result == [(0.0, 1.5), (27.25, None)]
        cmd = mock_run.call_args[0][0]
        # Audio-only analysis of the clip window
        assert cmd[cmd.index("-ss") + 1] == "100.0"
        assert cmd[cmd.index("-t") + 1] == "30.0"
        assert "-vn" in cmd

    def test_returns_none_on_ffmpeg_failure(self):
        from pipeline.clip_extractor import _detect_silences

        with patch("subprocess.run", return_value=completed(1, stderr="boom")):
            assert _detect_silences("/fake/video.mp4", 0.0, 30.0) is None


class TestTrimClipWindow:
    """trim_clip_window() moves the clip boundaries before encoding."""

    def test_moves_boundaries(self, tmp_path):
        from pipeline.clip_extractor import trim_clip_window

        config = make_config(tmp_path)
        config.min_clip_duration = 20.0
        clip = make_clip(rank=1, start=100.0, end=140.0)
        with patch("pipeline.clip_extractor._detect_silences", return_value=[(0.0, 3.0), (36.0, None)]):
            trim_clip_window(config, clip, "/fake/video.mp4")

        assert clip.start == pytest.approx(102.5)
        assert clip.end == pytest.approx(136.5)

    def test_skips_when_result_below_min_duration(self, tmp_path):
        from pipeline.clip_extractor import trim_clip_window

        config = make_config(tmp_path)
        config.min_clip_duration = 30.0
        clip = make_clip(rank=1, start=100.0, end=140.0)
        with patch("pipeline.clip_extractor._detect_silences", return_value=[(0.0, 15.0)]):
            trim_clip_window(config, clip, "/fake/video.mp4")

        assert (clip.start, clip.end) == (100.0, 140.0)

    def test_keeps_clip_when_detection_fails(self, tmp_path):
        from pipeline.clip_extractor import trim_clip_window

        config = make_config(tmp_path)
        clip = make_clip(rank=1, start=100.0, end=140.0)
        with patch("pipeline.clip_extractor._detect_silences", return_value=None):
            trim_clip_window(config, clip, "/fake/video.mp4")
        assert (clip.start, clip.end) == (100.0, 140.0)

        with patch("pipeline.clip_extractor._detect_silences", side_effect=OSError("no ffmpeg")):
            trim_clip_window(config, clip, "/fake/video.mp4")
        assert (clip.start, clip.end) == (100.0, 140.0)

    def test_trim_silence_disabled_skips_trim(self, tmp_path):
        """When config.trim_silence=False, no silence detection runs."""
        config = make_config(tmp_path)
        config.trim_silence = False
        clip = make_clip(rank=1, start=10.0, end=40.0)

        with patch("subprocess.run") as mock_run, \
             patch("pipeline.clip_extractor.trim_clip_window") as mock_trim:
            mock_run.return_value = completed(0)
            extract_clips(config, [clip], "/fake/video.mp4")

        mock_trim.assert_not_called()

    def test_trim_happens_before_encoding(self, tmp_path):
        """The encode uses the trimmed start/duration, and the filename the
        trimmed start, so subtitles (timed from clip.start) stay aligned."""
        config = make_config(tmp_path)
        config.trim_silence = True
        config.min_clip_duration = 20.0
        clip = make_clip(rank=1, start=10.0, end=40.0)

        with patch("subprocess.run") as mock_run, \
             patch("pipeline.clip_extractor._detect_silences", return_value=[(0.0, 4.0)]):
            mock_run.return_value = completed(0)
            paths = extract_clips(config, [clip], "/fake/video.mp4")

        cmd = mock_run.call_args_list[-1][0][0]
        assert float(cmd[cmd.index("-ss") + 1]) == pytest.approx(13.5)
        assert float(cmd[cmd.index("-t") + 1]) == pytest.approx(26.5)
        assert paths[0].endswith("clip_1_13s.mp4")
        assert clip.start == pytest.approx(13.5)
