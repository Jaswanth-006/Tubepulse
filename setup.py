from setuptools import find_packages, setup

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

# Filter out editable installs and comments
requirements = [r for r in requirements if r.strip() and not r.startswith("-e") and not r.startswith("#")]

setup(
    name = 'Tubepulse',
    version= '0.0.0',
    author= 'Jaswanth',
    author_email= 'jaswanth.s006@gmail.com',
    packages= find_packages(),
    install_requires = requirements
)