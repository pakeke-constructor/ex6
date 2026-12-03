import re
import threading
import time

import ex6

# Text copied from the fixed-width TUI is padded with runs of spaces.
# While the TUI runs, poll the clipboard and collapse them (leading indentation kept).
# Opt out from a plugin: `from _ex6 import clipboard_clean; clipboard_clean.ENABLED = False`
ENABLED = True
POLL_SECONDS = 0.2


def clean(text: str) -> str:
    parts = re.split(r'(\r\n|\r|\n)', text)
    for i in range(0, len(parts), 2):
        line = parts[i]
        indent = len(line) - len(line.lstrip(' \t'))
        parts[i] = line[:indent] + re.sub(r' {2,}', ' ', line[indent:])
    return ''.join(parts)


def _poll(app: ex6.App):
    import copykitten
    last = ""
    while True:
        time.sleep(POLL_SECONDS)
        if not ENABLED or app.tui is None:
            continue
        try:
            raw = copykitten.paste()
        except Exception:
            continue
        if raw == last:
            continue
        last = clean(raw)
        if last != raw:
            try:
                copykitten.copy(last)
            except Exception as e:
                last = raw  # don't retry (and log) every poll
                app.debug_print(f"[clipboard_clean] copy failed: {e}")


def setup(app: ex6.App):
    threading.Thread(target=_poll, args=(app,), daemon=True, name="clipboard_clean").start()
