import os
from dataclasses import dataclass, field


def _default_llm_endpoint() -> str:
    host = os.getenv("OLLAMA_HOST", "").strip()
    if host:
        host = host.rstrip("/")
        if host.endswith("/api/generate"):
            return host
        return f"{host}/api/generate"
    return "http://localhost:11434/api/generate"



def default_whisper_url() -> str:
    """WHISPER_URL without a trailing /v1, or "" to transcribe on this machine."""
    url = os.getenv("WHISPER_URL", "").strip().rstrip("/").removesuffix("/v1").rstrip("/")
    return url if not url or "://" in url else f"http://{url}"


@dataclass
class Config:
    # Paths
    work_dir: str                    # Temporary working directory (set at runtime)
    output_dir: str = "output"       # Where final clips are saved

    # Whisper
    whisper_model: str = "base"      # Whisper model size: tiny/base/small/medium/large
    whisper_url: str = field(default_factory=default_whisper_url)  # Whisper server on another machine; "" = local
    whisper_on_pc: bool = False      # transcribe through Idle Hands instead (pipeline/pc_whisper.py)
    language: str = "auto"           # Transcription language: "auto" for detection, or e.g. "en", "es"

    # Scoring weights (must sum to 1.0 when LLM is enabled)
    # Default: balanced text/audio. When LLM enabled, weights auto-adjust in main.py.
    text_weight: float = 0.5         # Raised from 0.4 — text interest matters more
    audio_weight: float = 0.5        # Lowered from 0.6 — audio alone isn't enough
    llm_weight: float = 0.0          # 0.0 = LLM disabled

    # LLM pre-filter weights — used by _build_candidate_windows to rank candidates
    # before sending them to the LLM.  Audio-heavy so energetic silent moments
    # surface even when their text score is low.
    # These are intentionally separate from text_weight/audio_weight, which are
    # used for the final clip_score combination after LLM scoring.
    llm_prefilter_text_weight: float = 0.2
    llm_prefilter_audio_weight: float = 0.8

    # LLM (optional)
    llm_enabled: bool = False
    idle_hands: bool = False            # web jobs take turns for the PC's GPU (pipeline/gpu_turn.py)
    llm_endpoint: str = field(default_factory=_default_llm_endpoint)
    llm_model: str = "llama3"
    vision_model: str = ""           # looks at frames when llm_model can't see (pipeline/clip_eyes.py)
    # Maximum number of candidate windows sent to the LLM.
    # The scorer picks the top-scoring moments (spaced >= min_clip_duration apart)
    # and calls the LLM once per window — never once per Whisper segment.
    # Rule of thumb: top_n_clips * 3 gives the LLM enough candidates to choose from.
    llm_max_candidates: int = 20
    # Percentage of clips reserved for pure audio spike moments (0.0 to 1.0).
    # These slots are filled by the top segments ranked by spike_score alone,
    # guaranteeing that high-energy silent moments (sudden loud sounds) always
    # reach LLM scoring even when their text score is low.
    # The remaining slots are filled by the text+audio combined pre-score.
    # Set to 0.0 to disable the audio-only track entirely.
    # Example: with top_n_clips=10 and llm_audio_spike_percentage=0.2, 2 clips
    # will be reserved for audio spikes.
    llm_audio_spike_percentage: float = 0.2
    # Number of segments before/after the seed to include as context in the LLM window.
    # Ignored — window is now built by time range (min_clip_duration / 2 each side).
    llm_context_window: int = 2

    # Keywords for text scoring — broad set covering gaming, commentary, reactions
    keywords: list = field(default_factory=lambda: [
        # Excitement / reactions
        "crazy", "insane", "unbelievable", "incredible", "no way", "oh my god",
        "what the", "are you kidding", "seriously", "actually",
        # Gaming specific
        "watch this", "look at this", "did you see", "clutch", "let's go",
        "gg", "ez", "rip", "destroyed", "carried", "goat",
        # Emphasis
        "important", "wait", "hold on", "oh wow", "bro", "dude",
        "that was", "i can't believe", "never seen",
    ])

    # Single-word reaction exclamations that Whisper reliably transcribes from brief outbursts.
    # Matched as whole words (word-boundary aware) and case-insensitively.
    # Weighted higher than regular keywords because they indicate a pure reaction moment.
    reaction_keywords: list = field(default_factory=lambda: [
        "oh", "wow", "whoa", "no", "yes", "what", "ahhh", "omg", "noo", "yoo", "bro",
        "wait", "stop", "go", "run", "help", "dead", "gone", "hit", "fly", "fall",
    ])

    # Score added per occurrence of a reaction keyword (vs 2.0 for regular keywords).
    reaction_weight: float = 3.0

    # Clip selection
    top_n_clips: int = 6             # Raised from 5
    min_clip_duration: float = 20.0
    max_clip_duration: float = 45.0
    clip_hard_max: float = 60.0      # the LLM may stretch a cut to this if the story needs it
    max_expansion_gap: float = 15.0  # Stop expanding across silence gaps > this many seconds
    # Minimum seconds of content to capture *after* the seed segment (reaction tail).
    # Expansion always fills forward first to guarantee the reaction is included;
    # remaining budget is then filled backward (setup).  If the seed is near the
    # video end and there is not enough content forward, whatever is available is used.
    min_reaction_duration: float = 8.0
    # Seconds of video to keep after the last transcript segment ends.
    # Prevents clips from feeling cut off mid-breath by adding a natural pause
    # after the final word.  Clamped to video_duration and max_clip_duration.
    clip_tail_padding: float = 1.5
    # Minimum text score required for a segment to be considered for selection.
    # Segments below this threshold (and with no keywords) are skipped unless
    # there are not enough above-threshold candidates to fill top_n_clips.
    min_text_score_for_selection: float = 0.05

    # Spike detection weight — contribution of audio spike score to clip_score
    # A spike score detects sudden bursts of audio energy relative to a rolling baseline.
    # Set to 0.0 to disable spike detection entirely.
    spike_weight: float = 0.2

    # Burst detection weight — contribution of silence-then-burst score to clip_score.
    # A burst score detects the "silence → loud" transition pattern: a segment that is
    # preceded by near-silence (< 10% of global mean RMS) and is itself loud
    # (> 50% of global max RMS).  Binary: 1.0 if the pattern matches, 0.0 otherwise.
    # Set to 0.0 to disable burst detection entirely.
    burst_weight: float = 0.3

    # Transcript deduplication — Jaccard similarity threshold.
    # After the spacing pass, pairs of clips whose transcript word-set Jaccard
    # similarity exceeds this value are considered near-duplicates; the
    # lower-scoring clip is discarded.  Set to 1.0 to disable deduplication.
    dedup_similarity_threshold: float = 0.7

    # Minimum time gap between selected clips (seconds).
    # After ranking, a greedy pass ensures no two accepted clips start within
    # this many seconds of each other.  Clips that are too close to a
    # higher-scoring clip are skipped; if there are not enough spaced candidates
    # to fill top_n_clips, the closest remaining candidates are used as fallback.
    min_clip_spacing: float = 300.0  # default 5 minutes

    # LLM audio gate — when True, the LLM score contribution is scaled down
    # linearly when audio_score < 0.3.  This prevents a high LLM score on a
    # quiet/silent moment from overriding strong audio signals.
    # effective_llm = llm_score * min(1.0, audio_score / 0.3)
    # At audio_score >= 0.3 the LLM score is used at full weight.
    llm_audio_gate: bool = True

    # Repetition penalty — detects Whisper hallucinations (repeated phrases) and
    # genuinely repetitive content.  If unique_words / total_words is below the
    # threshold, the final normalized text score is multiplied by the penalty
    # multiplier.  Single-word segments are never penalized.
    repetition_penalty_threshold: float = 0.4   # ratio below which penalty applies
    repetition_penalty_multiplier: float = 0.5  # multiply text score by this when penalized

    # Transcript caching
    use_cache: bool = True           # Set to False to force re-transcription (--no-cache)
    cache_dir: str = field(default_factory=lambda: os.path.expanduser("~/.cache/local-clipper"))

    # Scene-change aware clip boundaries
    # When True, clip start/end times are snapped to the nearest I-frame (scene cut)
    # within ±2 seconds.  Requires ffprobe to be available and the source video path
    # to be passed to select_clips.  Defaults to False because ffprobe on the source
    # video is not always available at clip selection time.
    snap_to_scene_cuts: bool = False

    # Silence trimming at clip boundaries
    trim_silence: bool = True        # Set to False to skip silence trimming (--no-trim-silence)

    # Subtitles
    burn_subtitles: bool = True      # Set to False to skip burning captions into clips
    # Keep a caption-free copy (<clip>_clean.mp4) before burning, so a
    # vertical version can be made later without doubled captions
    keep_clean_copy: bool = False

    # Enhanced Audio Features (new scoring system)
    # Temporal resolution for audio feature extraction (seconds)
    audio_feature_window: float = 0.5
    # Percentile clipping range to prevent outliers (5th-95th percentile)
    audio_percentile_low: float = 5.0
    audio_percentile_high: float = 95.0
    # Excitement score weights: excitement = volume_weight × volume + pitch_weight × pitch
    excitement_volume_weight: float = 0.6
    excitement_pitch_weight: float = 0.4

    # Heuristic text pattern scoring (Task 2.1)
    # Weight blended into the final text score: final = (1 - w) * keyword_score + w * pattern_score
    # Set to 0.0 to disable pattern scoring entirely.
    text_pattern_weight: float = 0.3

    # LLM hook detection (Task 2.3)
    # When True and llm_enabled is True, run hook detection on the full transcript
    # before scoring and apply a multiplicative boost to text scores.
    # One LLM call per few transcript lines: hours on a long VOD with a large
    # model. clip_picker judges each finished cut's opening instead.
    hook_detection_enabled: bool = False
    # Maximum multiplicative boost from a hook: final = base * (1 + hook_boost_max * hook_score)
    # e.g. 0.4 means a perfect hook (score=1.0) boosts the text score by up to 40%.
    hook_boost_max: float = 0.4
    # Sliding window size (number of segments) for hook detection
    hook_window_size: int = 3
    # Stride between windows (2 = 50% overlap)
    hook_stride: int = 2
    # Minimum word count per window to bother calling the LLM
    hook_min_words: int = 5
    # Minimum LLM score (0.0–1.0) for a window to be considered a hook.
    # 0.6 ≈ score 6.4/10 — filters out the "meh, maybe" responses small models
    # tend to give for ordinary speech.  Windows with type=none are also skipped
    # regardless of score.
    hook_score_threshold: float = 0.6
    # Genre & platform (Task 6.1 / 6.2)
    # Genre affects scoring weights; platform affects clip length constraints.
    # genre: "gaming" | "podcast" | "comedy" | "auto"
    genre: str = "auto"
    # platform: "shorts" | "tiktok" | "reels" | "none"
    platform: str = "none"

    # Genre-specific scoring weights (used when genre != "auto")
    # Each tuple is (audio_weight, semantic_weight) where semantic = text + llm combined.
    # Visual weight is omitted (visual analysis not implemented).
    # Weights are normalised internally so they don't need to sum to 1.0.
    genre_weights: dict = field(default_factory=lambda: {
        "podcast": {"audio": 0.35, "semantic": 0.65},
        "gaming":  {"audio": 0.55, "semantic": 0.45},
        "comedy":  {"audio": 0.40, "semantic": 0.60},
    })

    # Platform clip-length constraints (seconds)
    platform_constraints: dict = field(default_factory=lambda: {
        "tiktok":  {"min": 7.0,  "max": 60.0},
        "shorts":  {"min": 10.0, "max": 60.0},
        "reels":   {"min": 5.0,  "max": 90.0},
        "none":    {"min": 10.0, "max": 100.0},
    })

    # ---------------------------------------------------------------------------
    # Clip Selection Improvements (Phase 1) — New Feature Flags and Parameters
    # ---------------------------------------------------------------------------

    # Creator Profile
    creator_id: str | None = None
    creator_profile_path: str = field(default_factory=lambda: 
        os.path.expanduser("~/.cache/local-clipper/profiles"))
    creator_profile: "CreatorProfile | None" = None  # Loaded at runtime
    
    # Phrase Detection
    phrase_keywords: list[str] = field(default_factory=lambda: [
        "oh my god", "no way", "watch this", "look at this",
        "are you kidding", "i can't believe", "what the hell"
    ])
    phrase_weight: float = 4.0
    
    # Emotion Detection
    emotion_detection_enabled: bool = True
    emotion_boost_multiplier: float = 0.3
    
    # Semantic Deduplication
    semantic_dedup_enabled: bool = True
    semantic_dedup_threshold: float = 0.8
    semantic_dedup_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Adaptive Spacing
    adaptive_spacing_enabled: bool = True
    adaptive_spacing_min_floor: float = 30.0
    
    # Hook Detection (extended)
    hook_boost_multiplier: float = 0.4
    hook_score_threshold_extended: float = 0.6
    
    # Engagement Prediction
    engagement_prediction_enabled: bool = True
    engagement_high_threshold: float = 0.7
    engagement_low_threshold: float = 0.3
    engagement_high_boost: float = 1.2
    engagement_low_penalty: float = 0.8
    
    # Video Context
    video_summary_enabled: bool = True
    video_summary_sample_rate: int = 20  # Take every Nth segment
    video_summary_max_words: int = 500

    # ---------------------------------------------------------------------------
    # Shorts / Vertical Formatter (Stage 8) — ShortsConfig fields
    # ---------------------------------------------------------------------------

    # Master switch — set via --shorts CLI flag
    shorts_enabled: bool = False

    # Canvas dimensions for the 9:16 vertical output
    shorts_width: int = 1080
    shorts_height: int = 1920

    # Layout split: fraction of canvas height reserved for the facecam (top region)
    facecam_top_fraction: float = 0.35

    # Facecam detection settings
    facecam_detection_enabled: bool = True
    # Minimum fraction of frame area a pip must occupy to be considered a facecam
    facecam_min_area_fraction: float = 0.01
    # Maximum fraction of frame area (to exclude full-frame faces / gameplay region)
    facecam_max_area_fraction: float = 0.30

    # Finished Shorts (pipeline/edit_plan.py, edit_renderer.py)
    edit_style: str = "clean"        # "off" | "clean" | "hype"
    short_preset: str = "veryfast"
    short_crf: int = 20
    sfx_dir: str = ""                # folder with your own whoosh/ and boom.*

    # Animated subtitle settings
    # Style: "bubble" | "popup" | "highlight" | "karaoke"
    subtitle_style: str = "bubble"
    subtitle_font_size: int = 72
    subtitle_font_name: str = "Impact"
    subtitle_primary_color: str = "&H00FFFFFF"    # ASS color: white
    subtitle_outline_color: str = "&H00000000"    # ASS color: black outline
    subtitle_highlight_color: str = "&H0000FFFF"  # ASS color: yellow highlight
    subtitle_outline_width: float = 4.0
    subtitle_shadow_depth: float = 2.0
    subtitle_margin_bottom: int = 80              # px from bottom of gameplay region
    subtitle_words_per_group: int = 3

    def adjust_weights_for_creator_profile(self) -> None:
        """Adjust text_weight and audio_weight based on creator profile energy_level.
        
        This method should be called after the creator profile is loaded and stored
        in config.creator_profile. It adjusts the scoring weights to match the
        creator's content style:
        
        - High-energy (gaming, comedy): Increase audio_weight to emphasize reactions
        - Calm (podcast, educational): Increase text_weight to emphasize semantic content
        - Moderate: Keep balanced weights
        
        The weights are adjusted proportionally while maintaining their sum.
        """
        if self.creator_profile is None:
            return
        
        energy_level = self.creator_profile.energy_level
        
        # Calculate the non-LLM weight budget (text + audio)
        non_llm_budget = self.text_weight + self.audio_weight
        
        if energy_level == "high":
            # High-energy: 40% text, 60% audio (emphasize audio reactions)
            self.text_weight = 0.40 * non_llm_budget
            self.audio_weight = 0.60 * non_llm_budget
        elif energy_level == "calm":
            # Calm: 60% text, 40% audio (emphasize semantic content)
            self.text_weight = 0.60 * non_llm_budget
            self.audio_weight = 0.40 * non_llm_budget
        elif energy_level == "moderate":
            # Moderate: 50% text, 50% audio (balanced)
            self.text_weight = 0.50 * non_llm_budget
            self.audio_weight = 0.50 * non_llm_budget
        # else: unknown energy_level, keep existing weights

    def __post_init__(self) -> None:
        """Validate config fields after construction."""
        _TOL = 1e-9

        # Weight sum check — only when LLM is enabled (weights are set after
        # construction in build_config, so skip when llm_enabled is False)
        if self.llm_enabled:
            weight_sum = self.text_weight + self.audio_weight + self.llm_weight
            if abs(weight_sum - 1.0) > _TOL:
                raise ValueError(
                    f"text_weight + audio_weight + llm_weight must equal 1.0 "
                    f"when LLM is enabled, got {weight_sum:.6f}"
                )

        if self.min_clip_duration > self.max_clip_duration:
            raise ValueError(
                f"min_clip_duration ({self.min_clip_duration}) must be <= "
                f"max_clip_duration ({self.max_clip_duration})"
            )

        if not (0.0 <= self.llm_audio_spike_percentage <= 1.0):
            raise ValueError(
                f"llm_audio_spike_percentage must be between 0.0 and 1.0, "
                f"got {self.llm_audio_spike_percentage}"
            )

        if self.audio_percentile_low >= self.audio_percentile_high:
            raise ValueError(
                f"audio_percentile_low ({self.audio_percentile_low}) must be < "
                f"audio_percentile_high ({self.audio_percentile_high})"
            )

        excitement_sum = self.excitement_volume_weight + self.excitement_pitch_weight
        if abs(excitement_sum - 1.0) > _TOL:
            raise ValueError(
                f"excitement_volume_weight + excitement_pitch_weight must equal 1.0, "
                f"got {excitement_sum:.6f}"
            )
