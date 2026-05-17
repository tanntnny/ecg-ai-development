#!/usr/bin/env python

from setuptools import find_packages, setup

setup(
    name="src",
    version="0.0.1",
    description="Describe Your Cool Project",
    author="",
    author_email="",
    url="https://github.com/user/project",
    install_requires=[
        "hydra-core",
        "lightning",
        "numpy",
        "opencv-python-headless",
        "openpyxl",
        "pandas",
        "rich",
        "rootutils",
        "scikit-learn",
        "scipy",
        "tomli; python_version < '3.11'",
        "torch",
        "torchmetrics",
        "torchvision",
        "tqdm",
        "wfdb",
    ],
    packages=find_packages(),
    # use this to customize global commands available in the terminal after installing the package
    entry_points={
        "console_scripts": [
            "train_command = src.train:main",
            "eval_command = src.eval:main",
            "cv_command = src.cv:main",
            "pipeline_command = src.pipeline:main",
            "download_digitiser_data_command = src.download_ecg_digitiser_data:main",
            "train_digitiser_command = src.train_digitiser:main",
        ]
    },
)
