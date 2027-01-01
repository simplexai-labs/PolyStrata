"""Optional 16 kHz duplex unit boundaries, timed only by received PCM.

The session holds its work condition across clock and ring operations. Only
the TDM worker scans samples. The reader never waits for an inference call.
"""
from __future__ import annotations

import struct

from serve.server_parts.duplex_bridges import DEFAULT_UNIT_SAMPLES, PcmRingBuffer


_FRAME = struct.Struct("<320h")  # 20 ms of little-endian PCM16
_STEP = _FRAME.size // 2


class DuplexInputClock:
    """Scan at most the next second, once per frame, without a second audio queue."""

    def __init__(self, *, eager_voice: bool = False):
        self.eager_voice = eager_voice
        self.end_sample = 0
        self._dropped = 0
        self._flush_to = 0
        self._reset_detector()

    def _reset_detector(self) -> None:
        self._scanned = 0
        self._reason = ""
        self._floor = 0.001
        self._voiced = self._quiet = 0
        self.cancel_followup()

    def cancel_followup(self) -> None:
        self._follow = 0
        self._early = False
        if self._reason in ("follow", "continue"):
            self._reason = ""

    def first_speak(self) -> None:
        if self.eager_voice and self._follow:
            self._early = True

    def _sync(self, ring: PcmRingBuffer) -> None:
        # The ring discards the oldest PCM on overload. Never carry a
        # boundary or a speech estimate over that discontinuity.
        if ring.dropped_bytes != self._dropped:
            self.end_sample += (ring.dropped_bytes - self._dropped) // 2
            self._dropped = ring.dropped_bytes
            self._reset_detector()

    def clear(self, ring: PcmRingBuffer) -> None:
        self._sync(ring)
        self.end_sample += ring.available_samples()
        ring.clear()
        self._flush_to = 0
        self._reset_detector()

    def commit(self, ring: PcmRingBuffer) -> None:
        self._sync(ring)
        self._flush_to = self.end_sample + ring.available_samples()

    def _observe(self, frame: tuple[int, ...]) -> str:
        rms = (sum(x * x for x in frame) / _STEP) ** 0.5 / 32768
        if rms > max(0.008, min(0.022, 3 * self._floor)):
            self._voiced += 1
            self._quiet = 0
            self.cancel_followup()
            return ""

        self._floor += 0.05 * (rms - self._floor)
        self._quiet += 1
        if self._quiet >= 36:
            self._voiced = 0
        # 400 ms of activity followed by 160 ms of quiet. This only wakes
        # the decoder. The model still chooses between listen and speak.
        if self._quiet == 8 and self._voiced >= 20:
            self._voiced = 0
            self._follow = 68  # bound the faster cadence to 1.36 s
            if self._scanned >= 6 * _STEP:
                return "tail"
        if self._follow:
            self._follow -= 1
            if self._early and self._scanned >= 8 * _STEP:
                return "continue"
            if self._scanned >= 14 * _STEP:
                return "follow"
        return ""

    def ready(self, ring: PcmRingBuffer) -> bool:
        self._sync(ring)
        if self._reason:
            return True
        limit = min(DEFAULT_UNIT_SAMPLES, ring.available_samples())
        flush = self._flush_to - self.end_sample
        if flush > 0:
            limit = min(limit, flush)
        count = (limit - self._scanned) // _STEP * _STEP
        if count:
            data = ring.peek_samples(self._scanned, count)
            for frame in _FRAME.iter_unpack(data):
                self._scanned += _STEP
                self._reason = self._observe(frame)
                if self._reason:
                    return True
        if self._scanned == DEFAULT_UNIT_SAMPLES:
            self._reason = "normal"
        elif limit == flush and flush > 0:
            self._scanned = limit
            self._reason = "commit"
        return bool(self._reason)

    def pop(self, ring: PcmRingBuffer) -> tuple[bytes, str]:
        # Text and explicit force requests can also start a partial unit.
        size = self._scanned if self.ready(ring) else ring.available_samples()
        pcm = ring.pop_samples(size)
        self.end_sample += len(pcm) // 2
        reason = self._reason or "commit"
        self._scanned = 0
        self._reason = ""
        self._early = False
        return pcm, reason
