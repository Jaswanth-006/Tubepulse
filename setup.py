from setuptools import find_packages, setup

setup(
    name = 'Tubepulse',
    version= '0.0.0',
    author= 'Jaswanth',
    author_email= 'jaswanth.s006@gmail.com',
    packages= find_packages(),
    install_requires = [
        "Flask>=3.0.0",
        "Flask_Cors>=5.0.0",
        "scikit-learn>=1.5.0",
        "lightgbm>=4.5.0",
        "nltk>=3.9.0",
        "pandas>=2.2.0",
        "numpy>=2.1.0",
        "matplotlib>=3.9.0",
        "wordcloud>=1.9.0",
        "boto3>=1.35.0"
    ]

)