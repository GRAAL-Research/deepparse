import os
import subprocess

from setuptools import setup, find_packages

current_file_path = os.path.abspath(os.path.dirname(__file__))


def get_readme():
    readme_file_path = os.path.join(current_file_path, "README.md")
    with open(readme_file_path, "r", encoding="utf-8") as f:
        return f.read()


def get_version():
    version_file_path = os.path.join(current_file_path, "version.txt")
    with open(version_file_path, "r", encoding="utf-8") as f:
        version = f.read().strip()

    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
    except Exception:  # pylint: disable=broad-except
        sha = "Unknown"

    if os.getenv("DEEPPARSE_RELEASE_BUILD") != "1":
        version += ".dev1"
        if sha != "Unknown":
            version += "+" + sha[:7]
    return version


def write_version_python_file(version):
    version_python_file = os.path.join(current_file_path, "deepparse", "version.py")
    with open(version_python_file, "w", encoding="utf-8") as f:
        f.write(f"__version__ = {repr(version)}\n")


def main():
    readme = get_readme()

    version = get_version()
    print("Building version", version)
    write_version_python_file(version)

    packages = find_packages(include=["deepparse", "deepparse.*"])
    setup(
        name="deepparse",
        version=version,
        author="Marouane Yassine, David Beauchemin",
        author_email="marouane.yassine.1@ulaval.ca, david.beauchemin.5@ulaval.ca",
        url="https://deepparse.org/",
        download_url="https://github.com/GRAAL-Research/deepparse/archive/v" + version + ".zip",
        license="MIT",
        classifiers=[
            "Development Status :: 5 - Production/Stable",
            "Intended Audience :: Developers",
            "Intended Audience :: Education",
            "Intended Audience :: Science/Research",
            "License :: OSI Approved :: MIT License",
            "Programming Language :: Python :: 3",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
            "Programming Language :: Python :: 3.13",
            "Programming Language :: Python :: 3.14",
            "Topic :: Software Development :: Libraries",
            "Topic :: Software Development :: Libraries :: Python Modules",
            "Topic :: Scientific/Engineering",
            "Topic :: Scientific/Engineering :: Artificial Intelligence",
        ],
        packages=packages,
        install_requires=[
            "numpy",
            "torch",
            "sentencepiece",
            "scipy",
            "requests",
            "pymagnitude-light",
            "poutyne",
            "pandas",
            "urllib3",
            "cloudpathlib[s3, gs, azure]",
            "transformers",
            "huggingface_hub",
        ],
        python_requires=">=3.10",
        description="A library for parsing multinational street addresses using deep learning.",
        long_description=readme,
        long_description_content_type="text/markdown",
        extras_require={
            "colorama": "colorama",
            # Kept empty for backward compatibility: the FastText embeddings no longer need the fasttext package.
            "fasttext": [],
            "model2vec": ["model2vec"],
            "app": [
                "fastapi[all]>=0.109.1",
                "uvicorn>=0.22.0",
                "sentry-sdk[fastapi]>=2.0.0,<3",
                "python-decouple>=3.8",
                "model2vec",
            ],
            "all": [
                "colorama",  # colorama
                "pyarrow",  # worldwide-addresses dataset sample download (examples)
                "model2vec",  # model2vec embeddings
                "fastapi[all]>=0.109.1",  # app requirements
                "uvicorn>=0.22.0",
                "sentry-sdk[fastapi]>=2.0.0,<3",
                "python-decouple>=3.8",
                "black",  # code formatting requirements
                "pylint",
                "pylint-django[with_django]>=2.7.0",
                "pre-commit>=4.0.0",
                "pycountry>=22.3.5",  # tests requirements
                "archunitpython",  # architecture tests requirements
                "pytest",
                "pytest-asyncio",
                "pytest_cov",
                "pytest-env",
                "pytest-mock",
                "pytest-xdist[psutil]",
                "tensorboard>=2.14",
                "sphinx>=7.4.0",  # documentation requirements
                "furo>=2024.8.6",
                "sphinx-copybutton>=0.5.2",
                "myst-parser>=4.0.0",
            ],
        },
    )


if __name__ == "__main__":
    main()
