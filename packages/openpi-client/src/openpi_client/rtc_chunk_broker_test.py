import threading
import unittest

import numpy as np

from openpi_client.rtc_chunk_broker import RTCChunkBroker


class BrokerTest(unittest.TestCase):
    def test_late_reply_and_reset(self):
        started, release = threading.Event(), threading.Event()
        requests = []

        class Policy:
            metadata = {"rtc_action_horizon": 6, "rtc_max_delay": 2, "rtc_required": True}

            def infer(self, obs):
                t = int(obs["state"][0])
                requests.append(obs)
                continuation = "actions" in obs["rtc"]
                if continuation:
                    started.set()
                    assert release.wait(5)
                return {"actions": np.arange(t, t + 6)[:, None], "rtc_applied": continuation}

            def reset(self):
                pass

        with RTCChunkBroker(Policy(), execution_steps=2, delay_steps=2) as broker:
            def tick(t):
                return int(broker.infer({"state": np.array([t])})["actions"][0])

            try:
                self.assertEqual([tick(t) for t in range(3)], [0, 1, 2])
                self.assertTrue(started.wait(5))
                self.assertEqual([tick(t) for t in range(3, 6)], [3, 4, 5])
                np.testing.assert_array_equal(requests[1]["rtc"]["actions"][:, 0], [2, 3, 4, 5])
                self.assertEqual(requests[1]["rtc"]["delay"], 2)
            finally:
                release.set()
            self.assertEqual(tick(6), 6)
            broker.reset()
            self.assertEqual(tick(0), 0)
            self.assertEqual(requests[0]["rtc"], {"start": True})
            self.assertEqual(requests[-1]["rtc"], {"start": True})
