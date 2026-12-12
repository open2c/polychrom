import os

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

# Define Cython extensions
ext_modules = [
    Extension(
        "polychrom._polymer_math",
        ["polychrom/_polymer_math.pyx", "polychrom/__polymer_math.cpp"],
        include_dirs=[numpy.get_include()],
    ),
    Extension(
        "polychrom._contact_kernel",
        ["polychrom/_contact_kernel.pyx"],
        include_dirs=[numpy.get_include(), "polychrom"],
        depends=["polychrom/__contact_kernel.h"],
        extra_compile_args=["/O2", "/std:c++14"] if os.name == "nt" else ["-O3", "-std=c++11", "-pthread"],
        extra_link_args=[] if os.name == "nt" else ["-pthread"],
    ),
]

setup(
    ext_modules=cythonize(ext_modules, language_level="3"),
)
