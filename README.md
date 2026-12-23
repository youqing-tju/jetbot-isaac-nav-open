# JetBot autonomous navigation research — source snapshot

Research code for mobile-robot navigation in NVIDIA Isaac Sim and Isaac Lab, including ROS 2/Nav2 baselines and reinforcement learning with LiDAR and depth observations.

This is a **initial source-only release**. The public release excludes the original private development history, internal handoffs, raw experimental data, prerecorded videos, third-party scene binaries, map images, and trained model checkpoints. It does not claim to reproduce all historical results or to have been tested on physical hardware.

## Project layout

- `office_nav/fusion`: observation, action and success contracts; LiDAR/depth preprocessing, rewards, task specifications, policy components and training orchestration.
- `isaaclab_ext`: Isaac Lab environment and training/evaluation source.
- `nav2_office`, `office_slam`, `ros2_ws`: ROS 2 navigation and mapping integration.
- `atomlib`, `rl2d`: shared geometry, mapping and planar simulation helpers.
- `tests`: software tests; some integration or experiment-reproduction tests require external assets or dependencies not included in this snapshot.

## Getting started

For the included CPU-only contract and preprocessing smoke checks, install Python 3.11 or 3.12 and NumPy in a local virtual environment. Run:

```sh
python -m unittest discover -s tests -p 'test_fusion_contract.py' -v
python -m unittest discover -s tests -p 'test_fusion_preprocess.py' -v
python -m unittest discover -s tests -p 'test_fusion_rewards.py' -v
python -m unittest discover -s tests -p 'test_fusion_ppo_history.py' -v
```

Full simulation and training code was developed with Isaac Sim 4.5, Isaac Lab, ROS 2 Humble, PyTorch, Gymnasium and Stable-Baselines3. See `office_nav/requirements_training.lock.txt` for the historical training dependency list; it is not a verified portable installation recipe. External simulator assets and scene/map configuration must be obtained or constructed under their own applicable terms. Several legacy scripts contain environment-specific path defaults; review the arguments and environment variables before running.

## Scope and limitations

This code is for research in simulation. Closed-loop generalization and physical robot performance are not established by the source release. No pretrained weights or third-party asset bundle are supplied. External-data reproduction and GPU integration were not exercised during public-release preparation. CPU-only software smoke checks passed 44 tests, with one conditional skip, using the source snapshot. This is not a complete integration-test result.

## Third-party dependencies

The vendored `ros2_ws/src/pointcloud_to_laserscan` component retains its own BSD license and copyright notices. Isaac Sim / JetBot assets and GRScenes are not relicensed or redistributed by this repository. See THIRD_PARTY_NOTICES.md.

Project-owned source is available under the MIT License (see LICENSE). Third-party components retain their original licenses and notices.
