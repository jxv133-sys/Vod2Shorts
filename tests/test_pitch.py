"""The pitch tracker behind the excitement and emotion scores."""

import logging

import numpy as np
import pytest
import scipy.io.wavfile

from config import Config
from pipeline.emotion_detector import extract_emotion_features
from pipeline.pitch import pitch_per_window
from pipeline.scorer import compute_audio_features

RATE = 16000


def _tone(hz, seconds, volume=0.3):
    return volume * np.sin(2 * np.pi * hz * np.arange(int(RATE * seconds)) / RATE)


@pytest.mark.parametrize("hz", [80, 220, 440, 1000, 1900])
def test_finds_the_pitch(hz):
    tone = _tone(hz, 4) + _tone(hz * 2, 4, 0.2)     # a voice has overtones
    assert pitch_per_window(tone, RATE, 0.5, 8) == pytest.approx([hz] * 8, rel=0.01)


def test_noise_and_silence_have_no_pitch():
    noise = np.random.default_rng(0).normal(size=RATE * 4)
    assert not pitch_per_window(noise, RATE, 0.5, 8).any()
    assert not pitch_per_window(np.zeros(RATE * 4), RATE, 0.5, 8).any()


def test_each_window_has_its_own_pitch_also_across_batches(monkeypatch):
    monkeypatch.setattr("pipeline.pitch.BATCH", 7)
    y = np.concatenate([_tone(200, 2), np.zeros(RATE * 2), _tone(600, 2)])
    pitch = pitch_per_window(y, RATE, 0.5, 13)      # one window more than there's audio for
    assert pitch[:4] == pytest.approx([200] * 4, rel=0.02)
    assert not pitch[4:8].any() and pitch[8:12] == pytest.approx([600] * 4, rel=0.02)
    assert pitch[12] == 0


def test_audio_shorter_than_a_frame():
    assert pitch_per_window(np.ones(100), RATE, 0.5, 1).tolist() == [0]


def test_both_scores_get_a_pitch_with_the_default_settings(tmp_path, caplog):
    wav = str(tmp_path / "a.wav")
    y = np.concatenate([_tone(200, 5), _tone(800, 5)])
    scipy.io.wavfile.write(wav, RATE, (y * 32767).astype(np.int16))
    with caplog.at_level(logging.WARNING):
        features = compute_audio_features(Config(work_dir=str(tmp_path)), wav)
        emotions = extract_emotion_features(wav, window_size=0.5)
    assert "Pitch extraction failed" not in caplog.text
    assert features[2].pitch_score < 0.1 and features[15].pitch_score > 0.9
    assert emotions[15].pitch_mean == pytest.approx(800, rel=0.02)
