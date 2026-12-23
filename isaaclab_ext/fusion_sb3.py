"""SB3 adapter for pre-reset joint avoidance timeout observations."""

from isaaclab_rl.sb3 import Sb3VecEnvWrapper


class JointFusionVecEnvWrapper(Sb3VecEnvWrapper):
    def step_wait(self):
        observations, rewards, dones, infos = super().step_wait()
        terminal = self.unwrapped.joint_terminal_observations
        for index, info in enumerate(infos):
            if info["TimeLimit.truncated"]:
                if index not in terminal:
                    raise RuntimeError(f"Missing joint terminal observation for environment {index}")
                info["terminal_observation"] = {
                    key: value.detach().cpu().numpy().copy()
                    for key, value in terminal[index].items()
                }
        return observations, rewards, dones, infos
