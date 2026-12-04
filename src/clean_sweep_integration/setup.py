from setuptools import setup

package_name = "clean_sweep_integration"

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
    maintainer="Amy",
    description="Clean Sweep integration: mission state machine for Stretch",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mission = clean_sweep_integration.mission_node:main",
        ],
    },
)