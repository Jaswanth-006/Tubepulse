import os
from setuptools import find_packages, setup

def read_requirements():
    if not os.path.exists("requirements.txt"):
        return []
    with open("requirements.txt") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("-e")]

setup(
    name = 'Tubepulse',
    version= '0.0.0',
    author= 'Jaswanth',
    author_email= 'jaswanth.s006@gmail.com',
    packages= find_packages(),
    install_requires = read_requirements()
)
