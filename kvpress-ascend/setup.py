from setuptools import find_packages, setup

setup(
    name="kvpress-ascend",
    version="0.1.0",
    description=(
        "Monkeypatch adapter of NVIDIA kvpress KV-cache compression presses to "
        "vllm-ascend v0.23.0 (V1 block-table KV cache). Zero modification of "
        "vllm-ascend source."
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    packages=find_packages(include=["kvpress_ascend*"]),
    python_requires=">=3.10",
    install_requires=["numpy>=1.22"],
    entry_points={
        "vllm.general_plugins": [
            "kvpress_ascend = kvpress_ascend.plugin:register_kvpress_ascend_backend",
        ],
    },
)
