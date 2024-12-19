# pkg set up

from setuptools import setup, find_packages

setup(
    name="spatialrna",
    version="0.1.0",
    description="A package for spatial RNA graph data processing and analysis.",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://gitlab.svi.edu.au/biocellgen-private/spatialrna",
    author="Ruqian Lyu",
    author_email="rlyu@svi.edu.au",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "torch",
        "torch_geometric",
        "pandas",
        "numpy"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)