"""Collects keywords from the front window while the user records. Lives for one recording, in memory only."""
import logging
import threading
import time
from typing import Tuple

import objc

from utils.keywords import KeywordList
from utils.screen_text import read_screen_text

logger = logging.getLogger("ctrlspeak.screen")

REFRESH_SECONDS = 1.0


class ScreenContext:
    def __init__(self, read=read_screen_text):
        self._read = read
        self._stop = threading.Event()
        self._keywords: Tuple[str, ...] = ()

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="ScreenContext").start()

    def stop(self):
        """Does not wait: a slow app must never delay the transcript."""
        self._stop.set()

    def keywords(self) -> Tuple[str, ...]:
        """The best keywords so far, strongest first. Never blocks."""
        return self._keywords

    def _run(self):
        found = KeywordList()
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                with objc.autorelease_pool():
                    screen = self._read()
                    if self._stop.is_set():
                        return
                    if screen is None:  # a private app or password field: use nothing from before either
                        found = KeywordList()
                    else:
                        found.add(screen)
                    self._keywords = tuple(found.best())
                    # Counts and times only. Never log what is on the screen.
                    logger.debug(f"{len(self._keywords)} keywords in {1e3 * (time.perf_counter() - started):.0f} ms")
            except Exception as e:
                logger.warning(f"Could not read the screen: {type(e).__name__}")
            self._stop.wait(REFRESH_SECONDS)
