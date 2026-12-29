"""Gymnasium is optional. No native driving assets are needed for these checks."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium", minversion="1.0")
from gymnasium.utils.env_checker import check_env
from examples import gym_bev
from examples.offline_bev import encode_demo


def test_replay_contract_and_history():
    with gym.make("MiniCARLA-Replay-v0") as env:
        check_env(env.unwrapped, skip_render_check=True)
        start, info = env.reset(seed=0)
        assert info["frame"] == 0
        with pytest.raises(ValueError):
            env.step(np.array([0, -1, 0], np.float32))
        brake = np.array([0, 0, 1], np.float32)
        for i in range(1, 21):
            obs, reward, terminated, truncated, info = env.step(brake)
            assert env.observation_space.contains(obs)
            assert not np.shares_memory(obs, start)
            assert reward == 0 and not terminated and truncated == (i == 20)
            assert info["frame"] == i
        np.testing.assert_array_equal(obs, encode_demo())
        brake[:] = 0
        np.testing.assert_array_equal(info["requested_action"], [0, 0, 1])
        with pytest.raises(gym.error.ResetNeeded):
            env.step(brake)
        np.testing.assert_array_equal(env.reset()[0], start)


@pytest.mark.parametrize("collision,reason,timeout", [
    (True, None, False),
    (False, "ROUTE_COMPLETED", False),
    (False, "ROUTE_TIMEOUT", True),
    (True, "ROUTE_TIMEOUT", False),
])
def test_native_adapter(monkeypatch, collision, reason, timeout):
    # Stub only the batch interface so the test can run without a PhysX world.
    worlds = []
    buf = np.zeros((1, 88, 128, 128), np.uint8)

    class World:
        def __init__(self, routes, **kwargs):
            assert routes == ["24721"] and kwargs["channels"] == 88
            self.seed = kwargs["seeds"][0]
            self.closed = False
            worlds.append(self)

        def reset(self):
            return {"bev": buf}

        def step(self, actions):
            assert actions.dtype == np.float32
            np.testing.assert_array_equal(actions, [[-0.5, 0.25, 0]])
            buf.fill(255)
            status = dict(frame=[1], collision=[collision], control=actions)
            return {"bev": buf}, np.array([True]), status

        def details(self):
            return [{"reason": reason}]

        def close(self):
            self.closed = True

    monkeypatch.setattr(gym_bev, "make_mini", World)
    with gym.make("MiniCARLA-v0", route_id="24721") as env:
        start, _ = env.reset(seed=0)
        action = np.array([-0.5, 0.25, 0], np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        assert not start.any() and obs.all()
        assert (terminated, truncated) == (not timeout, timeout)
        assert info["collision"] == collision and info["reason"] == reason
        action[:] = 0
        np.testing.assert_array_equal(info["control"], [-0.5, 0.25, 0])
        env.reset(seed=42)
        assert worlds[0].closed and worlds[1].seed == 42
    assert worlds[1].closed
