import pytest

from src.translator import cli
from src.translator.timing import PhaseTimes


def test_timings_accumulate_repeated_phases(monkeypatch):
    times = iter([1.0, 2.0, 3.0, 5.0])
    monkeypatch.setattr("src.translator.timing.perf_counter", lambda: next(times))
    timings = PhaseTimes()
    with timings.measure("lookup"):
        pass
    with timings.measure("lookup"):
        pass
    assert timings.seconds["lookup"] == 3.0


def test_phase_callbacks_report_start_finish_and_failure(monkeypatch):
    times = iter([1.0, 2.5, 4.0, 6.0])
    monkeypatch.setattr("src.translator.timing.perf_counter", lambda: next(times))
    events = []
    timings = PhaseTimes(on_phase=lambda *event: events.append(event))
    with timings.measure("success"):
        pass
    with pytest.raises(ValueError), timings.measure("failure"):
        raise ValueError("failure")
    assert events == [
        ("success", "start", None),
        ("success", "finished", 1.5),
        ("failure", "start", None),
        ("failure", "failed", 2.0),
    ]


def test_summary_is_printed_on_error(monkeypatch, capsys):
    def fail(
        sentence,
        model_name,
        semantic_json,
        max_new_tokens,
        gloss_model,
        timings,
        past_aspect,
    ):
        with timings.measure("Failed stage"):
            raise ValueError("failure")

    monkeypatch.setattr(cli, "_translate", fail)
    with pytest.raises(ValueError, match="failure"):
        cli.translate("example", "model")
    output = capsys.readouterr().out
    assert "Timing summary (wall clock):" in output
    assert "Failed stage:" in output
    assert "Total:" in output
