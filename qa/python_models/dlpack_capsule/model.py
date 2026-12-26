# Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import ctypes
import json

import numpy as np
import triton_python_backend_utils as pb_utils

# The capsule name each mode must produce. A mismatch means the producer did
# not export the format under test, so the test would not cover it.
_EXPECTED_CAPSULE_NAMES = {
    "cpu_legacy": b"dltensor",
    "cpu_versioned": b"dltensor_versioned",
    "cpu_readonly": b"dltensor_versioned",
    "gpu_default": b"dltensor_versioned",
    "gpu_legacy": b"dltensor",
    "gpu_versioned": b"dltensor_versioned",
}


class TritonPythonModel:
    """Returns INPUT0 as OUTPUT0 through pb_utils.Tensor.from_dlpack().

    The request parameter "mode" selects the DLPack producer and capsule
    format, so a test can cover legacy ("dltensor") and versioned
    ("dltensor_versioned") capsules on CPU and GPU, and capsules that
    Python backend must reject.
    """

    def initialize(self, args):
        # A capsule that is not a DLPack tensor. Both the name and the payload
        # must outlive the capsule, so they are kept on the model.
        self._foreign_capsule_name = b"not_a_dltensor"
        self._foreign_capsule_payload = ctypes.c_int64(0)
        self._capsule_new = ctypes.pythonapi.PyCapsule_New
        self._capsule_new.restype = ctypes.py_object
        self._capsule_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
        ]
        self._capsule_get_name = ctypes.pythonapi.PyCapsule_GetName
        self._capsule_get_name.restype = ctypes.c_char_p
        self._capsule_get_name.argtypes = [ctypes.py_object]

    def _check_capsule_name(self, mode, source):
        expected = _EXPECTED_CAPSULE_NAMES.get(mode)
        if expected is None:
            return
        actual = self._capsule_get_name(source)
        if actual != expected:
            raise pb_utils.TritonModelException(
                f"Mode '{mode}' produced capsule {actual!r}, expected {expected!r}"
            )

    def _dlpack_source(self, mode, values):
        if mode == "cpu_legacy":
            return values.__dlpack__()
        if mode == "cpu_versioned":
            return values.__dlpack__(max_version=(1, 0))
        if mode == "cpu_readonly":
            # NumPy exports a read-only array only as a versioned capsule,
            # with the read-only flag set.
            values.setflags(write=False)
            return values.__dlpack__(max_version=(1, 0))
        if mode == "consumed_capsule":
            capsule = values.__dlpack__()
            pb_utils.Tensor.from_dlpack("OUTPUT0", capsule)
            return capsule
        if mode == "foreign_capsule":
            return self._capsule_new(
                ctypes.addressof(self._foreign_capsule_payload),
                self._foreign_capsule_name,
                None,
            )

        import cupy as cp

        gpu_values = cp.asarray(values)
        if mode == "gpu_default":
            # CuPy 14 and later export a versioned capsule by default.
            return gpu_values.toDlpack()
        if mode == "gpu_legacy":
            return gpu_values.__dlpack__(max_version=(0, 8))
        if mode == "gpu_versioned":
            return gpu_values.__dlpack__(max_version=(1, 0))
        if mode == "gpu_array":
            return gpu_values
        raise pb_utils.TritonModelException(f"Unknown mode '{mode}'")

    def execute(self, requests):
        responses = []
        for request in requests:
            mode = json.loads(request.parameters()).get("mode", "")
            source = pb_utils.get_input_tensor_by_name(request, "INPUT0")
            values = np.array(source.as_numpy(), copy=True)
            dlpack_source = self._dlpack_source(mode, values)
            self._check_capsule_name(mode, dlpack_source)
            output = pb_utils.Tensor.from_dlpack("OUTPUT0", dlpack_source)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses
