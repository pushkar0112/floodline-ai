"""Budget management for Intel Safe Bengaluru.

Keeps track of the player's money, total expenditure and the number of
interventions purchased.  All mutations go through this class so that the
tests in ``tests/test_budget.py`` can exercise them in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import settings


@dataclass
class Budget:
    """Player budget state."""

    current: int = settings.STARTING_BUDGET
    total_spent: int = 0
    intervention_count: int = 0
    _history: list[tuple[str, int]] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def can_afford(self, amount: int) -> bool:
        return self.current >= amount

    def remaining(self) -> int:
        return self.current

    # ------------------------------------------------------------------ #
    # Mutations
    # ------------------------------------------------------------------ #
    def deduct(self, amount: int, label: str = "") -> bool:
        """Deduct ``amount`` if affordable.  Returns True on success."""
        if amount < 0:
            raise ValueError("Amount must be non-negative.")
        if not self.can_afford(amount):
            return False
        self.current -= amount
        self.total_spent += amount
        self._history.append((label, amount))
        return True

    def record_intervention(self) -> None:
        self.intervention_count += 1

    def reset(self) -> None:
        self.current = settings.STARTING_BUDGET
        self.total_spent = 0
        self.intervention_count = 0
        self._history.clear()

    # ------------------------------------------------------------------ #
    # Serialisation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        return {
            "current": self.current,
            "total_spent": self.total_spent,
            "intervention_count": self.intervention_count,
        }