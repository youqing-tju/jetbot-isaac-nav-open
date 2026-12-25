# JetBot Autonomous Navigation Research

A simulation-first embodied robotics project exploring how a mobile robot can navigate cluttered indoor environments reliably using LiDAR, depth observations, and learning-based control. The code combines conventional ROS 2/Nav2 planning and mapping with reinforcement learning in NVIDIA Isaac Sim and Isaac Lab.

## Research focus

- **Navigation and obstacle interaction:** study static obstacles, low objects detectable by depth and moving obstacles in office-like environments.
- **Sensor fusion and policy design:** investigate LiDAR/depth preprocessing, temporal observations, action contracts, policy components and reward design.
- **Reliable evaluation:** compare conventional navigation, hybrid control and learned policies under consistent task contracts, including final pose, stopping and collision criteria.
- **Longer-term goal:** generalize beyond known routes toward autonomous exploration, mapping and instruction-driven object search in unfamiliar environments. This remains a research direction rather than a delivered capability.

This repository is an **initial source-only research release** of an ongoing development project. Its code, task specifications and tests provide a foundation for reproducible engineering work. The public release excludes the original private development history, internal handoffs, raw experimental data, prerecorded videos, third-party scene binaries, map images and trained model checkpoints.

## Project layout

| Directory | Purpose |
| --- | --- |
| `office_nav/fusion` | Observation, action and success contracts; LiDAR/depth preprocessing, rewards, task specifications, policy components and training orchestration |
| `isaaclab_ext` | Isaac Lab environment and training/evaluation source |
| `nav2_office`, `office_slam`, `ros2_ws` | ROS 2 navigation and mapping integration |
| `atomlib`, `rl2d` | Shared geometry, mapping and planar simulation helpers |
| `tests` | Software tests; some integration or experiment-reproduction tests require external assets or dependencies not included in this snapshot |

## Getting started

For the included CPU-only contract and preprocessing smoke checks, install Python 3.11 or 3.12 and NumPy in a local virtual environment. Run:

```sh
python -m unittest discover -s tests -p 'test_fusion_contract.py' -v
python -m unittest discover -s tests -p 'test_fusion_preprocess.py' -v
python -m unittest discover -s tests -p 'test_fusion_rewards.py' -v
python -m unittest discover -s tests -p 'test_fusion_ppo_history.py' -v
```

Full simulation and training code was developed with Isaac Sim 4.5, Isaac Lab, ROS 2 Humble, PyTorch, Gymnasium and Stable-Baselines3. See `office_nav/requirements_training.lock.txt` for the historical training dependency list; it is not a verified portable installation recipe. External simulator assets and scene/map configuration must be obtained or constructed under their own applicable terms. Several legacy scripts contain environment-specific path defaults; review the arguments and environment variables before running.

## Validation and limitations

The release is for research in simulation, not a production-ready navigation system. During initial public-release preparation, CPU-only software smoke checks passed 44 tests, with one conditional skip. This verifies parts of the software contract, not full integration or closed-loop performance. External-data reproduction and GPU integration were not exercised during public-release preparation.

No pretrained weights or third-party asset bundle are supplied. Closed-loop generalization, all historical experimental results and physical robot performance are not established by this source release.

## Roadmap

The intended next steps are to improve the reproducibility of the simulator setup, evaluate navigation robustness across diverse obstacle layouts and seed-controlled runs, isolate failure modes in sensor and controller behavior, and develop higher-level exploration and object-search tasks. Progress should be supported by documented experiment protocols and measured outcomes rather than claims based on a single successful trajectory.

## License and third-party dependencies

Project-owned source is available under the MIT License (see [LICENSE](LICENSE)). Third-party components retain their original licenses and notices.

The vendored `ros2_ws/src/pointcloud_to_laserscan` component retains its own BSD license and copyright notices. Isaac Sim / JetBot assets and GRScenes are not relicensed or redistributed by this repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
