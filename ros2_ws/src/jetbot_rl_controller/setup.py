from setuptools import setup

package_name = "jetbot_rl_controller"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="youqing",
    maintainer_email="youqing@example.com",
    description="PPO local navigation policy node",
    license="MIT",
    entry_points={
        "console_scripts": [
            "rl_controller_node = jetbot_rl_controller.rl_controller_node:main",
        ],
    },
)
