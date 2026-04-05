"""Setup configuration for ST-KEDA."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="st-keda",
    version="1.0.0",
    author="ST-KEDA Contributors",
    author_email="authors@example.com",
    description="Spectral-Temporal Kubernetes Event-Driven Autoscaler",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/st-keda",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Monitoring",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "prometheus-client>=0.17.0",
        "flask>=3.0.0",
        "pyyaml>=6.0",
        "matplotlib>=3.7.0",
        "requests>=2.31.0",
        "kubernetes>=28.0.0",
        "scipy>=1.10.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "docs": [
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "st-keda=src.scaler.keda_scaler:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
