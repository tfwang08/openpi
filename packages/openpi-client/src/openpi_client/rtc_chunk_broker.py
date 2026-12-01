"""Execute one absolute robot command per tick while the next chunk is sampled."""
from concurrent.futures import ThreadPoolExecutor, wait
import copy

import numpy as np

from openpi_client.base_policy import BasePolicy


class RTCChunkBroker(BasePolicy):
    """Call infer once per control tick, on a single control thread."""

    def __init__(self, policy, *, execution_steps, delay_steps):
        if type(execution_steps) is not int or execution_steps < 1 or type(delay_steps) is not int or delay_steps < 0:
            raise ValueError("Expected a positive execution stride and a nonnegative delay in ticks.")
        get_metadata = getattr(policy, "get_server_metadata", None)
        metadata = get_metadata() if get_metadata else getattr(policy, "metadata", None)
        if metadata is not None:
            if not metadata.get("rtc_action_horizon"):
                raise ValueError("The policy server does not advertise RTC support.")
            if metadata.get("rtc_max_delay") and delay_steps > metadata["rtc_max_delay"]:
                raise ValueError("The requested delay exceeds the checkpoint training range.")
        self._explicit_start = bool(metadata and metadata.get("rtc_required"))
        self._policy = policy
        self._stride = execution_steps
        self._delay = delay_steps
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._chunk = None
        self._pending = None
        self._cursor = 0
        self._submitted_at = 0
        self._closed = False

    def _install(self, result, offset):
        actions = np.asarray(result["actions"])
        if actions.ndim != 2 or not np.isfinite(actions).all():
            raise ValueError("Expected a finite action chunk with shape (time, joints).")
        if self._stride >= len(actions) or self._stride + self._delay > len(actions):
            raise ValueError("The chunk must cover the execution stride and reserved delay.")
        if self._chunk is not None:
            if result.get("rtc_applied") is not True or actions.shape != self._chunk["actions"].shape:
                raise ValueError("The server did not return a compatible RTC continuation.")
        self._chunk = {**result, "actions": actions}
        self._cursor = offset

    def infer(self, obs):
        if self._closed:
            raise RuntimeError("This RTC broker has been closed.")
        if self._chunk is None:
            initial = {**obs, "rtc": {"start": True}} if self._explicit_start else obs
            self._install(self._policy.infer(initial), 0)
        if self._pending is not None:
            elapsed = self._cursor - self._submitted_at
            exhausted = self._cursor == len(self._chunk["actions"])
            if exhausted or (elapsed >= self._delay and self._pending.done()):
                # Drop actions whose control ticks have already been dispatched, including late replies.
                self._install(self._pending.result(), elapsed)
                self._pending = None
        if self._pending is None and self._cursor >= self._stride:
            remaining = self._chunk["actions"][self._cursor:].copy()
            # Snapshot image/state buffers before returning control to the simulator.
            request = copy.deepcopy(obs)
            request["rtc"] = {"actions": remaining, "delay": min(self._delay, len(remaining))}
            self._submitted_at = self._cursor
            self._pending = self._pool.submit(self._policy.infer, request)
        result = {**self._chunk, "actions": self._chunk["actions"][self._cursor].copy()}
        self._cursor += 1
        return result

    def reset(self):
        if self._pending is not None and not self._pending.cancel():
            # Never reuse the same socket for a different episode while it has an outstanding reply.
            wait([self._pending])
        self._pending = self._chunk = None
        self._cursor = 0
        self._policy.reset()

    def close(self):
        self._closed = True
        self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
