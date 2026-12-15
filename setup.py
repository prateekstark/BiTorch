"""CMake-driven setuptools build script for BiTorch (supports CPU & optional CUDA)."""

import os
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def run(self):
        # Skip CMake rebuild if prebuilt _C extension already exists next to python/bitorch
        pkg_dir = Path(__file__).parent / "python" / "bitorch"
        if list(pkg_dir.glob("_C*.so")):
            return
        for ext in self.extensions:
            self.build_cmake(ext)

    def build_cmake(self, ext: Extension):
        root = Path(__file__).parent.resolve()
        build_dir = root / "build"
        build_dir.mkdir(exist_ok=True)
        cmake_args = [
            f"-DPython3_EXECUTABLE={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBITORCH_BUILD_TESTS=OFF",
            "-DBITORCH_BUILD_BENCHMARKS=OFF",
        ]
        subprocess.check_call(["cmake", str(root)] + cmake_args, cwd=build_dir)
        subprocess.check_call(
            ["cmake", "--build", ".", "--target", "bitorch_python", f"-j{os.cpu_count() or 2}"],
            cwd=build_dir,
        )


setup(
    ext_modules=[CMakeExtension("bitorch._C")],
    cmdclass={"build_ext": CMakeBuild},
)
