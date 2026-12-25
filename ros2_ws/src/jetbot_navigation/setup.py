from glob import glob

from setuptools import setup

package_name = "jetbot_navigation"

setup(
    name=package_name,
    version="0.1.0",
    packages=[],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="youqing",
    maintainer_email="youqing@example.com",
    description="JetBot navigation parameter package",
    license="MIT",
)
