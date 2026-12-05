from glob import glob
import os

from setuptools import setup

package_name = "hoop_depth_tools"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "scripts"), glob("scripts/*.sh")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="hoop perception",
    maintainer_email="nobody@example.com",
    description="Depth probe and quality tools for Orbbec Astra S.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "depth_probe = hoop_depth_tools.depth_probe:main",
            "depth_quality = hoop_depth_tools.depth_quality:main",
        ],
    },
)
