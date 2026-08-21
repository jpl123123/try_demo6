from setuptools import find_packages, setup

setup(
    name="squeezeattention-ascend",
    version="0.2.0",
    description=(
        "Monkeypatch adapter of SqueezeAttention (layer-wise KV budget + "
        "StreamingLLM-style drop) to vllm-ascend v0.23.0 (V1 block-table KV "
        "cache). Zero modification of vllm-ascend source."
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    license="Apache-2.0",
    packages=find_packages(include=["squeezeattention_ascend*"]),
    python_requires=">=3.10",
    install_requires=["numpy>=1.22", "kvpress-ascend>=0.2"],
    entry_points={
        "vllm.general_plugins": [
            "squeezeattention_ascend = squeezeattention_ascend.plugin:register_squeeze_ascend_backend",
        ],
    },
)
