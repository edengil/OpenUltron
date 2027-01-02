"""Ultron's voice: a deep Edge neural voice plus a metallic, layered effect.

Used by the desktop app, the HUD (/v1/ultron/speak) and Telegram voice notes.
ponytail: plain numpy/scipy filters (comb + doubling + ring mod), no DSP library.
Tune with ULTRON_VOICE / ULTRON_PITCH / ULTRON_FX (0 = clean, 1 = default, 2 = heavy).
"""

from __future__ import annotations

import asyncio
import functools
import io
import os
import re
import threading

import numpy as np

from ultron import languages

VOICE = os.environ.get("ULTRON_VOICE", "en-US-ChristopherNeural")
PITCH = os.environ.get("ULTRON_PITCH", "-12Hz")
RATE = os.environ.get("ULTRON_RATE", "-6%")
# A non-English script read by an English voice comes out mangled, so every
# language pack carries its own voice, and detection is data-driven off the packs:
# a pack claims a text whose letters are its script, or whose Latin-letter words
# are mostly its own (the model often writes Hindi or Hebrew that way, and the
# matching voice reads it far better: Whisper check 0.97 vs 0.78 for Hindi).
# ponytail: word lists, not a language model; grow them from what Ultron says.
_LEGACY_ENV = {"hi": "ULTRON_HINDI_VOICE"}


def _pack_voice(code: str) -> str:
    env = os.environ.get(_LEGACY_ENV.get(code, "")) or os.environ.get(
        f"ULTRON_{code.upper()}_VOICE"
    )
    return env or languages.get(code)["tts_voice"]


_VOICES = {code: _pack_voice(code) for code in languages.packs() if code != "en"}
_LATIN_WORDS = {
    code: set(pack["latin_words"])
    for code, pack in languages.packs().items()
    if pack.get("latin_words")
}


def detect_language(text: str) -> str | None:
    """The code of the pack that claims this text, or None for English."""
    for code, pack in languages.packs().items():
        if pack.get("script") and re.search(pack["script"], text):
            return code
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return None
    best, best_hits = None, 0
    for code, known in _LATIN_WORDS.items():
        hits = sum(w in known for w in words)
        if hits > best_hits:
            best, best_hits = code, hits
    if best_hits >= 2 and best_hits >= 0.25 * len(words):
        return best
    return None


def voice_for(text: str) -> str | None:
    """The pack voice for this text's language, or None to use the default."""
    code = detect_language(text)
    return _VOICES.get(code) if code else None


# Backwards-compatible names for the first non-English pack.
HINDI_VOICE = _VOICES["hi"]
_HINGLISH = _LATIN_WORDS["hi"]
HEBREW_VOICE = _VOICES.get("he")


def is_hindi(text: str) -> bool:
    """Devanagari, or mostly Hindi words written in Latin letters."""
    return detect_language(text) == "hi"


def is_hebrew(text: str) -> bool:
    """Hebrew letters, or mostly Hebrew words written in Latin letters."""
    return detect_language(text) == "he"


def fx(audio: np.ndarray, sr: int, amount: float | None = None) -> np.ndarray:
    """Metallic resonance + a second, slightly late voice + a faint digital buzz."""
    k = float(os.environ.get("ULTRON_FX", "1")) if amount is None else amount
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if k <= 0:
        return x
    try:
        from scipy.signal import butter, lfilter
    except ImportError:
        return x  # no scipy: speak clean rather than not at all
    d = int(sr * 0.0085)  # ~118 Hz comb = hollow metal-mask ring
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.5
    comb = lfilter([1.0], a, x)
    late = np.concatenate([np.zeros(int(sr * 0.021), np.float32), x])[
        : len(x)
    ]  # layered "many voices"
    b, a2 = butter(2, 260 / (sr / 2))
    low = lfilter(b, a2, x)
    t = np.arange(len(x)) / sr
    ring = x * np.sin(2 * np.pi * 46 * t)
    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


def trim(audio: np.ndarray, sr: int) -> np.ndarray:
    """Cut the silence around a sentence down to a breath: Edge adds about a second,
    which was heard as Ultron being slow, before and between its sentences."""
    loud = np.flatnonzero(
        np.abs(audio if audio.ndim == 1 else audio.mean(axis=1)) > 0.01
    )
    if not len(loud):
        return audio
    return audio[max(0, loud[0] - int(sr * 0.03)) : loud[-1] + int(sr * 0.2)]


def warm() -> None:
    """Import the voice libraries in the background so the first reply isn't late.

    scipy.signal alone took ~40 s to import on a busy PC, and the HUD waited on
    it before speaking the first sentence after every server start.
    """

    def load() -> None:
        import edge_tts  # noqa: F401
        import scipy.signal  # noqa: F401
        import soundfile  # noqa: F401

    threading.Thread(target=load, name="ultron-voice-warm", daemon=True).start()


def synth(text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
    """Text -> (mono float32 audio with the Ultron effect, sample rate). Needs internet
    (Edge TTS), about a second: short lines it says often ("Done.") are kept."""
    if len(text) <= 60:
        return _short(text, voice)
    return _synth(text, voice)


@functools.lru_cache(maxsize=64)
def _short(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    audio, sr = _synth(text, voice)
    audio.flags.writeable = False  # shared by every later caller
    return audio, sr


def _synth(text: str, voice: str | None) -> tuple[np.ndarray, int]:
    import edge_tts
    import soundfile as sf

    async def grab(**kwargs: str) -> bytes:
        buf = b""
        async for chunk in edge_tts.Communicate(
            text,
            voice_for(text) or voice or VOICE,
            **kwargs,
        ).stream():
            if chunk["type"] == "audio":
                buf += chunk["data"]
        return buf

    # Some voices reject the deep default pitch: both Hebrew voices
    # (he-IL-AvriNeural, he-IL-HilaNeural) return NoAudioReceived below
    # about -8Hz, while PITCH defaults to -12Hz for the English voice.
    # Degrade the prosody step by step instead of failing the utterance.
    attempts = (
        {"rate": RATE, "pitch": PITCH},
        {"rate": RATE, "pitch": "-8Hz"},
        {"rate": RATE},
        {},
    )
    raw = b""
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            raw = asyncio.run(grab(**kwargs))
            break
        except edge_tts.exceptions.NoAudioReceived as exc:
            last_error = exc
    if not raw:
        assert last_error is not None
        raise last_error

    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    return fx(trim(data, sr), sr), sr


def wav_bytes(
    audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None
) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format=fmt, subtype=subtype)
    return out.getvalue()


if __name__ == "__main__":
    import sys

    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.5
    y = fx(tone, sr)
    assert (
        y.shape == tone.shape and np.max(np.abs(y)) <= 0.91 and not np.allclose(y, tone)
    )
    assert np.allclose(fx(tone, sr, 0), tone)
    assert is_hindi("Haan, sir, Vishal sir ne kiya hai. Koi aur baat?")
    assert is_hindi(
        "Aaj Hyderabad mein clear sky hai, temperature 23.7°C aur feels like 24.9°C."
    )
    assert is_hindi("नमस्ते सर")
    assert not is_hindi("It's 12:26 AM. Your latest email is from GitHub.")
    assert not is_hindi("Open my email and read the latest message to me.")
    assert is_hebrew("שלום אדוני, מה שלומך היום?")
    assert is_hebrew("ken sababa, yalla bo nelech")
    assert not is_hebrew("Open my email and read the latest message to me.")
    assert voice_for("שלום, מה קורה?") == "he-IL-AvriNeural"
    assert voice_for("नमस्ते सर") == "hi-IN-MadhurNeural"
    assert voice_for("Open my email.") is None
    print("ultron fx ok")
    if len(sys.argv) > 1:  # python -m ultron.ultron_voice out.wav "text"
        a, r = synth(
            sys.argv[2] if len(sys.argv) > 2 else "I am Ultron. How can I help, sir?"
        )
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])
