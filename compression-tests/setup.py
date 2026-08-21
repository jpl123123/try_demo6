from setuptools import setup

setup(
    name="compression-ascend-tests",
    version="0.1.0",
    description=(
        "Systematic pytest plugin + suite for kvpress-ascend and "
        "SqueezeAttention-ascend on vllm-ascend v0.23.0: runtime-error "
        "degradation and overall scheduling coverage (CPU-only, no vllm "
        "package needed)."
    ),
    license="Apache-2.0",
    py_modules=["plugin"],
    python_requires=">=3.10",
    entry_points={"pytest11": ["compression_ascend = plugin"]},
)
