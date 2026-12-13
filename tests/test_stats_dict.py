"""Tests for the game-stat to season-stat lookup table."""

from stats_dict import STATS_TABLE


def test_stats_table_covers_direct_derived_and_excluded_stats():
    assert STATS_TABLE["passingTDs"] == "passingTDs"
    assert STATS_TABLE["yardsPerRushAttempt"] == [
        "rushingYards",
        "rushingAttempts",
        "div",
    ]
    assert STATS_TABLE["completionAttempts"] == [
        "passCompletions",
        "passAttempts",
        "stat",
    ]
    assert STATS_TABLE["totalFumbles"] is None
