"""Two single-world Gymnasium examples. Run with python -m examples.gym_bev."""

import argparse

import gymnasium as gym
import numpy as np

from carla_lite import make_mini
from carla_lite.decision import CHANNELS
from examples.offline_bev import make_demo_encoder, snapshot


class BevEnv(gym.Env):
    """Expose a single BEV without leaking the encoder's reusable batch buffer."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(0, 255, (88, 128, 128), np.uint8)
        self.action_space = gym.spaces.Box(
            np.array([-1, 0, 0], np.float32), np.ones(3, np.float32)
        )
        self.ready = False

    def step(self, action):
        if not self.ready:
            raise gym.error.ResetNeeded("Call reset() before stepping a new episode")
        action = np.asarray(action, np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Expected [steer, throttle, brake] within the action space")
        obs, terminated, truncated, info = self._advance(action)
        self.ready = not (terminated or truncated)
        # No task reward is defined by the decision API.
        return obs["bev"][0].copy(), 0.0, terminated, truncated, info


class ReplayEnv(BevEnv):
    """Dry run for a controller. Actions never change the scripted snapshots."""

    def __init__(self):
        super().__init__()
        self.encoder = make_demo_encoder()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.frame = 0
        obs = self.encoder.encode(snapshot(0))
        self.ready = True
        return obs["bev"][0].copy(), {"frame": 0}

    def _advance(self, action):
        obs = self.encoder.encode(snapshot(self.frame + 1))
        self.frame += 1
        info = {"frame": self.frame, "requested_action": action.copy()}
        return obs, False, self.frame == 20, info


class MiniEnv(BevEnv):
    """A prepared MiniCARLA route. Missing assets are errors, never a replay."""

    def __init__(self, route_id):
        super().__init__()
        self.route_id = str(route_id)
        self.sim = None
        self.world_seed = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.ready = False
        if seed is not None and seed != self.world_seed:
            self.close()
            self.world_seed = seed
        if self.sim is None:
            self.sim = make_mini(
                [self.route_id], seeds=[self.world_seed % 2**32], workers=1,
                device="cpu", channels=88, size=128,
            )
        obs = self.sim.reset()
        self.ready = True
        return obs["bev"][0].copy(), {"route_id": self.route_id}

    def _advance(self, action):
        obs, done, status = self.sim.step(action[None, :])
        collision = bool(status["collision"][0])
        reason = self.sim.details()[0]["reason"] if done[0] else None
        timeout = reason == "ROUTE_TIMEOUT" and not collision
        info = dict(route_id=self.route_id, frame=int(status["frame"][0]),
                    collision=collision, reason=reason, control=status["control"][0].copy())
        return obs, bool(done[0]) and not timeout, timeout, info

    def close(self):
        self.ready = False
        if self.sim is not None:
            self.sim.close()
            self.sim = None


gym.register("MiniCARLA-Replay-v0", entry_point=ReplayEnv)
gym.register("MiniCARLA-v0", entry_point=MiniEnv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", help="use a prepared PhysX route instead of replay")
    args = parser.parse_args()
    if args.route is None:
        env = gym.make("MiniCARLA-Replay-v0")
    else:
        env = gym.make("MiniCARLA-v0", route_id=args.route, max_episode_steps=20)
    with env:
        obs, info = env.reset(seed=0)
        red = CHANNELS.index("route_red")
        while True:
            action = [0, 0, 1] if obs[red].any() else [0, 0.25, 0]
            obs, reward, terminated, truncated, info = env.step(np.array(action, np.float32))
            if terminated or truncated:
                print(env.spec.id, obs.shape, obs.dtype, terminated, truncated, info)
                break
