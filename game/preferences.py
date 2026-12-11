"""Isolated user presentation preferences for FLOODLINE AI (Phase 4.5).

Stores audio, ambient animation, and map renderer preferences separately from
saved mission state (`data/saved_mission.json`) so switching audio or visual
preferences never alters simulation mechanics, scores, or mission saves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from game.settings import DATA_DIR

PREFERENCES_FILE = DATA_DIR / "user_preferences.json"

VALID_RENDERER_MODES = ("isometric", "orthographic")
DEFAULT_RENDERER_MODE = "isometric"


def _clamp_unit(value: Any, fallback: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(1.0, round(numeric, 3)))


def _coerce_bool(value: Any, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off"):
            return False
    return fallback


@dataclass
class UserPreferences:
    """Presentation-only user preferences persisted independently of mission saves."""

    master_volume: float = 0.70
    ambient_volume: float = 0.45
    sfx_volume: float = 0.75
    muted: bool = False
    sfx_enabled: bool = True
    ambient_enabled: bool = True
    traffic_enabled: bool = True
    env_animation_enabled: bool = True
    weather_enabled: bool = True
    guided_mode_enabled: bool = True
    map_renderer: str = DEFAULT_RENDERER_MODE

    def sanitized(self) -> "UserPreferences":
        renderer = str(self.map_renderer or DEFAULT_RENDERER_MODE).strip().lower()
        if renderer not in VALID_RENDERER_MODES:
            renderer = DEFAULT_RENDERER_MODE
        return UserPreferences(
            master_volume=_clamp_unit(self.master_volume, 0.70),
            ambient_volume=_clamp_unit(self.ambient_volume, 0.45),
            sfx_volume=_clamp_unit(self.sfx_volume, 0.75),
            muted=_coerce_bool(self.muted, False),
            sfx_enabled=_coerce_bool(self.sfx_enabled, True),
            ambient_enabled=_coerce_bool(self.ambient_enabled, True),
            traffic_enabled=_coerce_bool(self.traffic_enabled, True),
            env_animation_enabled=_coerce_bool(self.env_animation_enabled, True),
            weather_enabled=_coerce_bool(self.weather_enabled, True),
            guided_mode_enabled=_coerce_bool(self.guided_mode_enabled, True),
            map_renderer=renderer,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.sanitized())

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "UserPreferences":
        defaults = cls()
        if not isinstance(payload, dict):
            return defaults
        return cls(
            master_volume=_clamp_unit(payload.get("master_volume"), defaults.master_volume),
            ambient_volume=_clamp_unit(payload.get("ambient_volume"), defaults.ambient_volume),
            sfx_volume=_clamp_unit(payload.get("sfx_volume"), defaults.sfx_volume),
            muted=_coerce_bool(payload.get("muted"), defaults.muted),
            sfx_enabled=_coerce_bool(payload.get("sfx_enabled"), defaults.sfx_enabled),
            ambient_enabled=_coerce_bool(payload.get("ambient_enabled"), defaults.ambient_enabled),
            traffic_enabled=_coerce_bool(payload.get("traffic_enabled"), defaults.traffic_enabled),
            env_animation_enabled=_coerce_bool(
                payload.get("env_animation_enabled"),
                defaults.env_animation_enabled,
            ),
            weather_enabled=_coerce_bool(payload.get("weather_enabled"), defaults.weather_enabled),
            guided_mode_enabled=_coerce_bool(
                payload.get("guided_mode_enabled"),
                defaults.guided_mode_enabled,
            ),
            map_renderer=str(payload.get("map_renderer", defaults.map_renderer)),
        ).sanitized()

    @classmethod
    def load(cls, path: Path | None = None) -> "UserPreferences":
        target = path if path is not None else PREFERENCES_FILE
        if not target.exists():
            return cls()
        try:
            with open(target, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            return cls.from_dict(raw)
        except Exception:
            return cls()

    def save(self, path: Path | None = None) -> bool:
        target = path if path is not None else PREFERENCES_FILE
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=2)
            return True
        except Exception:
            return False

    def reset_defaults(self) -> "UserPreferences":
        fresh = UserPreferences()
        self.master_volume = fresh.master_volume
        self.ambient_volume = fresh.ambient_volume
        self.sfx_volume = fresh.sfx_volume
        self.muted = fresh.muted
        self.sfx_enabled = fresh.sfx_enabled
        self.ambient_enabled = fresh.ambient_enabled
        self.traffic_enabled = fresh.traffic_enabled
        self.env_animation_enabled = fresh.env_animation_enabled
        self.weather_enabled = fresh.weather_enabled
        self.guided_mode_enabled = fresh.guided_mode_enabled
        self.map_renderer = fresh.map_renderer
        return self
