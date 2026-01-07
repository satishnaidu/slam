# setup.py
from setuptools import setup, find_packages

setup(
    name="slam",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        'numpy>=1.19.0',
        'opencv-python>=4.5.0',
        'PyYAML>=5.4.0',
    ],
    python_requires='>=3.7',
)
