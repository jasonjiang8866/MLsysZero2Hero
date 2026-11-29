"""Exercise Triton's native extension builder without allocating a CUDA device."""

import shutil

# pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime, linux/amd64
IMAGE_DIGEST = "sha256:f0ca81b440e252399d9954a45b616ee2540959466aacf3dfc3f856691eee66e8"


def check():
    import torch
    import triton
    from triton.runtime.build import compile_module_from_src

    if torch.__version__.split("+")[0] != "2.9.0" or torch.version.cuda != "12.8":
        raise RuntimeError("e02_torch_image_mismatch")
    if triton.__version__ != "3.5.0":
        raise RuntimeError("e02_triton_image_mismatch")
    source = """
    #include <Python.h>
    static struct PyModuleDef probe = {PyModuleDef_HEAD_INIT, "e02_probe", NULL, -1, NULL};
    PyMODINIT_FUNC PyInit_e02_probe(void) { return PyModule_Create(&probe); }
    """
    module = compile_module_from_src(source, "e02_probe")
    assert module.__name__ == "e02_probe"
    print(
        "Compiled and loaded a native extension with Triton",
        triton.__version__,
        "gcc",
        shutil.which("gcc"),
        "clang",
        shutil.which("clang"),
    )


if __name__ == "__main__":
    check()
