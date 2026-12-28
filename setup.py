from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

ext_modules = [
    Pybind11Extension(
        "aw_sim",
        ["cpp/src/bindings.cpp"],
        include_dirs=["cpp/include"],
        extra_compile_args=["-std=c++20", "-O3", "-march=native", "-fopenmp"],
        extra_link_args=["-fopenmp"],
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)