#pragma once

#include <Python.h>

#define _CONCAT(A, B) A##B
#define CONCAT(A, B) _CONCAT(A, B)

#define _STRINGIFY(A) #A
#define STRINGIFY(A) _STRINGIFY(A)

// A version of the TORCH_LIBRARY macro that expands the NAME, i.e. so NAME
// could be a macro instead of a literal token.
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)

// A version of the TORCH_LIBRARY_IMPL macro that expands the NAME, i.e. so NAME
// could be a macro instead of a literal token.
#define TORCH_LIBRARY_IMPL_EXPAND(NAME, DEVICE, MODULE) \
  TORCH_LIBRARY_IMPL(NAME, DEVICE, MODULE)

// REGISTER_EXTENSION allows the shared library to be loaded and initialized
// via python's import statement.
#ifdef Py_GIL_DISABLED
  #define REGISTER_EXTENSION_GIL_NOT_USED(m) \
    PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED)
#else
  #define REGISTER_EXTENSION_GIL_NOT_USED(m) 0
#endif

#define REGISTER_EXTENSION(NAME)                                               \
  PyMODINIT_FUNC CONCAT(PyInit_, NAME)() {                                     \
    static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,                 \
                                        STRINGIFY(NAME), nullptr, 0, nullptr}; \
    PyObject* m = PyModule_Create(&module);                                    \
    if (m != nullptr && REGISTER_EXTENSION_GIL_NOT_USED(m) < 0) {              \
      Py_DECREF(m);                                                            \
      return nullptr;                                                          \
    }                                                                          \
    return m;                                                                  \
  }
