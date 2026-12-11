"""Isolated lazy-loading sound & rain ambience manager for FLOODLINE AI (Phase 4.5).

Provides subtle procedural/WAV UI feedback, storm rain ambience, and mission cues
completely decoupled from hydrological simulation and AI inference. Handles missing
audio devices (e.g. headless/dummy SDL) or missing WAV files gracefully without crashing.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Optional
import pygame

from game.settings import ASSETS_DIR

DEFAULT_AUDIO_DIR = ASSETS_DIR / "audio"

SOUND_FILES = {
    "click": "click.wav",
    "tile_select": "tile_select.wav",
    "intervention": "intervention.wav",
    "rain_ambience": "rain_ambience.wav",
    "thunder": "thunder.wav",
    "warning": "warning.wav",
    "success": "success.wav",
    "critical": "critical.wav",
}

SOUND_COOLDOWNS_S = {
    "click": 0.08,
    "tile_select": 0.09,
    "intervention": 0.14,
    "warning": 0.25,
    "thunder": 2.4,
    "success": 0.6,
    "critical": 0.6,
}


class AudioManager:
    """Lazy-loading, cooldown-gated, crash-safe audio manager using pygame.mixer."""

    def __init__(self, audio_dir: Path = DEFAULT_AUDIO_DIR) -> None:
        self.audio_dir = Path(audio_dir)
        self.muted: bool = False
        self.sfx_enabled: bool = True
        self.ambient_enabled: bool = True
        self.master_volume: float = 0.70
        self.sfx_volume: float = 0.75
        self.ambient_volume: float = 0.45

        self._mixer_checked: bool = False
        self._mixer_available: bool = False
        self._sounds: dict[str, Optional[pygame.mixer.Sound]] = {}
        self._last_played: dict[str, float] = {}
        self._ambient_channel: Optional[pygame.mixer.Channel] = None
        self._ambient_playing: bool = False
        self._ambient_rain_mm: float = 145.0

    def _ensure_mixer(self) -> bool:
        if self._mixer_checked:
            return self._mixer_available
        self._mixer_checked = True
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self._mixer_available = bool(pygame.mixer.get_init())
        except Exception:
            self._mixer_available = False
        return self._mixer_available

    def _get_sound(self, name: str) -> Optional[pygame.mixer.Sound]:
        if name in self._sounds:
            return self._sounds[name]
        if not self._ensure_mixer():
            self._sounds[name] = None
            return None
        fname = SOUND_FILES.get(name)
        if not fname:
            self._sounds[name] = None
            return None
        path = self.audio_dir / fname
        if not path.is_file():
            self._sounds[name] = None
            return None
        try:
            snd = pygame.mixer.Sound(str(path))
        except Exception:
            snd = None
        self._sounds[name] = snd
        return snd

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)
        self._refresh_ambient_volume()

    def set_master_volume(self, volume: float) -> None:
        self.master_volume = max(0.0, min(1.0, float(volume)))
        self._refresh_ambient_volume()

    def set_sfx_volume(self, volume: float) -> None:
        self.sfx_volume = max(0.0, min(1.0, float(volume)))

    def set_ambient_volume(self, volume: float) -> None:
        self.ambient_volume = max(0.0, min(1.0, float(volume)))
        self._refresh_ambient_volume()

    def set_sfx_enabled(self, enabled: bool) -> None:
        self.sfx_enabled = bool(enabled)

    def set_ambient_enabled(self, enabled: bool) -> None:
        self.ambient_enabled = bool(enabled)
        if not self.ambient_enabled:
            self.stop_rain_ambience()
        else:
            self._refresh_ambient_volume()

    def effective_sfx_volume(self) -> float:
        if self.muted or not self.sfx_enabled:
            return 0.0
        return max(0.0, min(1.0, self.master_volume * self.sfx_volume))

    def effective_ambient_volume(self, rainfall_mm: Optional[float] = None) -> float:
        if self.muted or not self.ambient_enabled:
            return 0.0
        rain = self._ambient_rain_mm if rainfall_mm is None else float(rainfall_mm)
        rain_factor = 0.55 + 0.45 * max(0.0, min(1.0, rain / 600.0))
        return max(0.0, min(1.0, self.master_volume * self.ambient_volume * rain_factor))

    def play(self, name: str, *, volume_scale: float = 1.0) -> bool:
        """Play a short sound effect lazily with cooldown protection."""
        vol = self.effective_sfx_volume() * max(0.0, min(1.0, float(volume_scale)))
        if vol <= 0.005:
            return False

        now = time.monotonic()
        cooldown = SOUND_COOLDOWNS_S.get(name, 0.10)
        if now - self._last_played.get(name, -1e9) < cooldown:
            return False

        snd = self._get_sound(name)
        if snd is None:
            return False
        try:
            snd.set_volume(vol)
            snd.play()
            self._last_played[name] = now
            return True
        except Exception:
            return False

    def start_rain_ambience(self, rainfall_mm: float = 145.0) -> bool:
        """Start or update gentle rain loop scaled to storm rainfall."""
        self._ambient_rain_mm = float(rainfall_mm)
        vol = self.effective_ambient_volume(self._ambient_rain_mm)
        if vol <= 0.005:
            self.stop_rain_ambience()
            return False

        snd = self._get_sound("rain_ambience")
        if snd is None:
            return False
        try:
            if self._ambient_channel is not None and self._ambient_channel.get_busy():
                self._ambient_channel.set_volume(vol)
                self._ambient_playing = True
                return True
            ch = snd.play(loops=-1)
            if ch is not None:
                ch.set_volume(vol)
                self._ambient_channel = ch
                self._ambient_playing = True
                return True
        except Exception:
            pass
        return False

    def stop_rain_ambience(self) -> None:
        if self._ambient_channel is not None:
            try:
                self._ambient_channel.stop()
            except Exception:
                pass
        self._ambient_playing = False

    def _refresh_ambient_volume(self) -> None:
        if not self._ambient_playing or self._ambient_channel is None:
            return
        vol = self.effective_ambient_volume(self._ambient_rain_mm)
        try:
            if vol <= 0.005:
                self.stop_rain_ambience()
            elif self._ambient_channel.get_busy():
                self._ambient_channel.set_volume(vol)
        except Exception:
            pass

    def cleanup(self) -> None:
        """Cleanly stop ambient playback when exiting game."""
        self.stop_rain_ambience()
