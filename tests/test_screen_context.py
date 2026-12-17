"""Keyword picking and its path from the screen to the transcription queue."""
import queue
import time

import numpy as np
import pytest

import state
from models.cohere_context import is_repetition_loop
from utils import screen_context
from utils.audio import AudioManager
from utils.keywords import MAX_KEYWORDS, KeywordList, extract
from utils.screen_context import ScreenContext
from utils.screen_text import ScreenText

MAIL = ScreenText(
    title="Re: Grafana and ClickHouse migration - Mail",
    window=["Inbox (4)", "Compose", "Mark as unread", "Unsubscribe", "Yesterday", "View Details", "Thursday",
            "Can you loop in Siobhan O'Callaghan at Datadog? Kweku's fix_retry_backoff branch broke the dashboards. "
            "See https://example.com/Zyxwv or mail priya@example.com.",
            "Priya Raghunathan commented on your file"],
)


def picked(*screens):
    words = KeywordList()
    for screen in screens:
        words.add(screen)
    return words.best()


def test_picks_names_and_leaves_out_interface_words():
    words = picked(MAIL)
    for name in ("Grafana", "ClickHouse", "Siobhan O'Callaghan", "Priya Raghunathan", "Kweku", "Datadog"):
        assert name in words
    for other in ("Inbox", "Compose", "Mark", "Unsubscribe", "Yesterday", "Thursday", "fix_retry_backoff"):
        assert other not in words
    assert not any("example" in word or "Zyxwv" in word for word in words)


def test_plain_text_gives_no_keywords():
    assert picked(ScreenText(window=["Please send the report before lunch. The numbers look better this week."])) == []


def test_ordinary_words_around_a_name_are_dropped_but_first_names_stay():
    assert picked(ScreenText(window=["Ask Anneliese about it"])) == ["Anneliese"]
    assert "Mark Raghunathan" in extract("Mark Raghunathan commented on your file")


def test_emoji_before_a_name_does_not_shift_it():
    assert "Priya Raghunathan" in extract("\U0001F680\U0001F389 Please ask Priya Raghunathan about it")


def test_selected_text_ranks_first_and_list_is_capped():
    crowd = ["Met Qazolp%s today" % chr(97 + i) for i in range(26)]
    words = picked(ScreenText(selected="Wierzbicki", window=crowd))
    assert words[0] == "Wierzbicki"
    assert len(words) == MAX_KEYWORDS


def test_new_window_outranks_the_previous_one():
    words = picked(ScreenText(window=["Ask Kweku about it"]), ScreenText(window=["Ask Anneliese about it"]))
    assert words.index("Anneliese") < words.index("Kweku")


def test_names_that_left_the_screen_fade_even_if_the_new_window_does_not_change():
    after = ScreenText(window=["Ask Anneliese about it"])
    assert picked(ScreenText(selected="Wierzbicki"), *[after] * 10) == ["Anneliese"]


def test_private_app_clears_the_keywords(monkeypatch):
    monkeypatch.setattr(screen_context, "REFRESH_SECONDS", 0.001)
    seen = []

    def read():  # a normal window twice, then a password manager
        seen.append(context.keywords())
        return ScreenText(window=["Ask Kweku about it"]) if len(seen) < 3 else None

    context = ScreenContext(read=read)
    context.start()
    deadline = time.monotonic() + 2
    while len(seen) < 5 and time.monotonic() < deadline:
        time.sleep(0.005)
    context.stop()
    assert seen[1:3] == [("Kweku",), ("Kweku",)] and seen[4] == ()


def test_stopping_the_recording_stops_the_screen_reader(monkeypatch):
    context = ScreenContext(read=lambda: None)
    context.start()
    monkeypatch.setattr(state, "screen_context", context)
    manager = AudioManager.__new__(AudioManager)
    manager.is_collecting = False
    manager.stop_recording()
    assert state.screen_context is None and context._stop.is_set()


def test_full_name_replaces_its_parts():
    assert picked(ScreenText(title="Priya Raghunathan", window=["Raghunathan joined"])) == ["Priya Raghunathan"]
    words = picked(ScreenText(selected="Raghunathan", title="Grafana", window=["Met Priya Raghunathan today"]))
    assert words == ["Priya Raghunathan", "Grafana"]
    # "Priya" fits two people here, so neither gets its score
    words = picked(ScreenText(selected="Priya", title="Grafana", window=["Met Priya Raghunathan. Met Priya Wierzbicki."]))
    assert words[0] == "Grafana"


def test_audio_keeps_the_keywords_from_the_moment_it_was_queued(monkeypatch):
    screens = iter([ScreenText(window=["Ask Kweku about it"])])
    context = ScreenContext(read=lambda: next(screens, None))
    context.start()
    deadline = time.monotonic() + 2
    while not context.keywords() and time.monotonic() < deadline:
        time.sleep(0.005)
    monkeypatch.setattr(state, "screen_context", context)
    manager = AudioManager.__new__(AudioManager)
    manager.transcription_queue = queue.Queue()
    manager._queue_segment(np.zeros(4))
    context.stop()
    assert manager.transcription_queue.get()[1] == ("Kweku",)
    monkeypatch.setattr(state, "screen_context", None)
    manager._queue_segment(np.zeros(4))
    assert manager.transcription_queue.get()[1] == ()


def test_a_failing_reader_does_not_stop_the_recording():
    def broken():
        raise RuntimeError("app went away")

    context = ScreenContext(read=broken)
    context.start()
    time.sleep(0.05)
    assert context.keywords() == ()
    context.stop()


@pytest.mark.parametrize("text, seconds, looped", [
    ("we will ship it on Monday after the review", 4.0, False),
    ("no no no no no no no no", 6.0, True),
    ("ask Priya " * 8, 12.0, True),
    ("word " * 40, 5.0, True),
])
def test_repetition_guard(text, seconds, looped):
    assert is_repetition_loop(text, seconds) is looped
