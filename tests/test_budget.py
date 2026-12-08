"""Unit tests for the Budget class."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.budget import Budget
from game import settings


def test_starting_budget():
    b = Budget()
    assert b.current == settings.STARTING_BUDGET
    assert b.total_spent == 0
    assert b.intervention_count == 0


def test_can_afford():
    b = Budget()
    assert b.can_afford(1000) is True
    assert b.can_afford(settings.STARTING_BUDGET) is True
    assert b.can_afford(settings.STARTING_BUDGET + 1) is False


def test_deduct_success():
    b = Budget()
    ok = b.deduct(2000, "test")
    assert ok is True
    assert b.current == settings.STARTING_BUDGET - 2000
    assert b.total_spent == 2000


def test_deduct_insufficient():
    b = Budget()
    b.current = 1000
    ok = b.deduct(2000, "test")
    assert ok is False
    assert b.current == 1000  # unchanged
    assert b.total_spent == 0


def test_deduct_negative_raises():
    b = Budget()
    try:
        b.deduct(-5, "test")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_record_intervention():
    b = Budget()
    b.record_intervention()
    b.record_intervention()
    assert b.intervention_count == 2


def test_reset():
    b = Budget()
    b.deduct(5000)
    b.record_intervention()
    b.reset()
    assert b.current == settings.STARTING_BUDGET
    assert b.total_spent == 0
    assert b.intervention_count == 0


def test_to_dict():
    b = Budget()
    d = b.to_dict()
    assert "current" in d
    assert "total_spent" in d
    assert "intervention_count" in d