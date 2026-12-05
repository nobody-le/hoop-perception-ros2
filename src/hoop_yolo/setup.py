from glob import glob
import os

from setuptools import setup

package_name = "hoop_yolo"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "train"), glob("train/*.py") + glob("train/*.yaml")),
        (os.path.join("share", package_name, "scripts"), glob("scripts/*.sh")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="hoop perception",
    maintainer_email="nobody@example.com",
    description="YOLO + RGB-D basketball hoop perception.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "hoop_yolo_node = hoop_yolo.hoop_node:main",
            "hoop_capture = hoop_yolo.dataset_capture:main",
        ],
    },
)
