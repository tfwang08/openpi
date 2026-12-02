import numpy as np

from openpi.policies.xlerobot_cartesian import decode
from openpi.policies.xlerobot_cartesian import encode


def test_anchor_rotation_and_rtc_rebasing():
    anchor = np.array([0., 1.4, 2.2, -.6, -1.5, .4, .1, 1.6, 2.1, -.7, 1.5, 1.])
    targets = np.tile(anchor, (5, 1))
    targets[:, 0] += np.linspace(0, .16, 5)
    targets[:, 9] -= np.linspace(0, .24, 5)
    targets[:, 11] = .7
    actions = encode(anchor, targets)
    assert actions.shape == (5, 20)
    np.testing.assert_allclose(actions[0, :9], [0, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_array_equal(actions[:, 19], np.float32(.7))
    commands = decode(anchor, actions)
    np.testing.assert_allclose(commands, targets, atol=1e-4)
    new_anchor = targets[2]
    np.testing.assert_allclose(encode(new_anchor, commands[3:]), encode(new_anchor, targets[3:]), atol=1e-4)


def test_degenerate_rotation():
    with np.testing.assert_raises_regex(ValueError, "Degenerate"):
        decode(np.zeros(12), np.zeros((1, 20)))


def test_repeated_waypoint_keeps_displacement_from_first_observation():
    anchor = np.array([0., 1.4, 2.2, -.6, -1.5, .4, .1, 1.6, 2.1, -.7, 1.5, 1.])
    waypoint = anchor.copy()
    waypoint[[0, 6]] += [.2, -.18]
    actions = encode(anchor, np.stack([waypoint, waypoint, anchor])).reshape(3, 2, 10)
    identity = np.array([1, 0, 0, 0, 1, 0])
    for arm in range(2):
        assert np.linalg.norm(actions[0, arm, :3]) > .001
        assert np.linalg.norm(actions[0, arm, 3:9] - identity) > .1
        np.testing.assert_allclose(actions[1, arm], actions[0, arm])
        np.testing.assert_allclose(actions[2, arm, :3], 0, atol=1e-6)
        np.testing.assert_allclose(actions[2, arm, 3:9], identity, atol=1e-6)
