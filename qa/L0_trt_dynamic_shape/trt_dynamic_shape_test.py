#!/usr/bin/env python3

# Copyright 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import asyncio
import json
import os
import re
import sys
import time
import unittest
from urllib.request import urlopen

import numpy as np
import tritonclient.http.aio as asynchttpclient
import tritonhttpclient
from tritonclientutils import InferenceServerException

sys.path.append("../common")

import infer_util as iu  # noqa: E402
import test_util as tu  # noqa: E402


class TrtDynamicShapeTest(tu.TestResultCollector):
    def setUp(self):
        self.dtype_ = np.float32
        self.model_name_ = "plan"

    def test_load_specific_optimization_profile(self):
        # Only OP 5 should be available, which only allow batch size 8
        tensor_shape = (1,)
        try:
            iu.infer_exact(
                self,
                self.model_name_,
                (1,) + tensor_shape,
                1,
                self.dtype_,
                self.dtype_,
                self.dtype_,
            )
        except InferenceServerException as ex:
            self.assertTrue(
                "model expected the shape of dimension 0 to be between 6 and 8 but received 1"
                in ex.message()
            )

        try:
            iu.infer_exact(
                self,
                self.model_name_,
                (8,) + tensor_shape,
                8,
                self.dtype_,
                self.dtype_,
                self.dtype_,
            )
        except InferenceServerException as ex:
            self.assertTrue(False, "unexpected error {}".format(ex))

    def test_load_default_optimization_profile(self):
        # Only default OP (OP 0) has max tensor shape 33
        tensor_shape = (33,)

        try:
            iu.infer_exact(
                self,
                self.model_name_,
                (8,) + tensor_shape,
                8,
                self.dtype_,
                self.dtype_,
                self.dtype_,
            )
        except InferenceServerException as ex:
            self.assertTrue(False, "unexpected error {}".format(ex))

        over_tensor_shape = (34,)
        try:
            iu.infer_exact(
                self,
                self.model_name_,
                (8,) + over_tensor_shape,
                8,
                self.dtype_,
                self.dtype_,
                self.dtype_,
            )
        except InferenceServerException as ex:
            self.assertTrue(
                "model expected the shape of dimension 1 to be between 1 and 33 but received 34"
                in ex.message()
            )

    def _check_pinned_bytes(self, expected):
        # The server polls this gauge every 100 ms. An immediate zero can
        # still be the sample from before inference.
        if expected == 0:
            time.sleep(0.2)
        deadline = time.monotonic() + 5
        while True:
            with urlopen("http://localhost:8002/metrics", timeout=5) as response:
                metrics = response.read().decode()
            match = re.search(r"^nv_pinned_memory_pool_used_bytes (\S+)", metrics, re.M)
            self.assertIsNotNone(match, "pinned memory usage metric is missing")
            observed = float(match.group(1))
            if observed == expected or time.monotonic() >= deadline:
                self.assertEqual(observed, expected, "idle pinned memory usage")
                return
            time.sleep(0.1)

    @unittest.skipIf(
        os.environ.get("TEST_JETSON") == "1", "requires host-to-device staging"
    )
    def test_pinned_input_buffer_profiles(self):
        model = "pinned_input_profiles"
        config = {
            "backend": "tensorrt",
            "max_batch_size": 0,
            "input": [
                {"name": f"INPUT{i}", "data_type": "TYPE_FP32", "dims": [-1]}
                for i in range(3)
            ],
            "parameters": {
                "instance_pinned_input_buffer_reuse": {"string_value": "auto"}
            },
        }
        with tritonhttpclient.InferenceServerClient("localhost:8000") as client:
            for profiles, expected_kib in ((["0", "1"], 120), (["0"], 110)):
                with self.subTest(profiles=profiles):
                    config["instance_group"] = [
                        {"kind": "KIND_GPU", "count": 1, "profile": profiles}
                    ]
                    client.load_model(model, config=json.dumps(config))
                    try:
                        for profile in profiles:
                            # Each request fits only the indicated profile.
                            sizes = (1, 20480, 1) if profile == "0" else (25344, 1, 1)
                            inputs = []
                            expected = []
                            for i, size in enumerate(sizes):
                                data = np.arange(size, dtype=np.float32) + i
                                tensor = tritonhttpclient.InferInput(
                                    f"INPUT{i}", data.shape, "FP32"
                                )
                                tensor.set_data_from_numpy(data)
                                inputs.append(tensor)
                                expected.append(data)
                            result = client.infer(model, inputs)
                            for i, data in enumerate(expected):
                                np.testing.assert_array_equal(
                                    result.as_numpy(f"OUTPUT{i}"), data
                                )
                        self._check_pinned_bytes(expected_kib * 1024)
                    finally:
                        client.unload_model(model)
                    self._check_pinned_bytes(0)

    @unittest.skipIf(
        os.environ.get("TEST_JETSON") == "1", "requires host-to-device staging"
    )
    def test_pinned_input_buffer_reuse(self):
        model = tu.get_model_name("plan", self.dtype_, self.dtype_, self.dtype_)
        with tritonhttpclient.InferenceServerClient("localhost:8000") as client:
            config = client.get_model_config(model)
            client.unload_model(model)
            config["version_policy"] = {"specific": {"versions": [1]}}
            config["instance_group"] = [
                {"kind": "KIND_GPU", "count": 1, "profile": ["0"]}
            ]
            config.setdefault("optimization", {})["eager_batching"] = True
            # Profile 0 has two FP32 inputs of at most [8, 33] each.
            # Each 1,056-byte input rounds up to 1,280 bytes for staging.
            for setting, expected in ((None, 0), ("512", 512), ("auto", 2560)):
                with self.subTest(setting=setting):
                    config["parameters"] = {}
                    if setting is not None:
                        config["parameters"]["instance_pinned_input_buffer_reuse"] = {
                            "string_value": setting
                        }
                    client.load_model(model, config=json.dumps(config))
                    try:
                        for shape in ((1, 8), (8, 33), (1, 16)):
                            iu.infer_exact(
                                self,
                                "plan",
                                shape,
                                shape[0],
                                self.dtype_,
                                self.dtype_,
                                self.dtype_,
                                model_version=1,
                                use_grpc=False,
                                use_streaming=False,
                                use_http_json_tensors=False,
                            )
                        asyncio.run(self._check_concurrent_inputs(model))
                        self._check_pinned_bytes(expected)
                    finally:
                        client.unload_model(model)
                    self._check_pinned_bytes(0)

            # A 1 MiB reservation cannot fit in the 512 KiB server pool.
            # Both requests must succeed. The launcher checks for a single
            # reservation warning from this instance across those requests.
            config["parameters"]["instance_pinned_input_buffer_reuse"] = {
                "string_value": "1048576"
            }
            client.load_model(model, config=json.dumps(config))
            try:
                asyncio.run(self._check_concurrent_inputs(model))
            finally:
                client.unload_model(model)

    async def _check_concurrent_inputs(self, model):
        async def check_request(client, tag):
            # Each request fills max_batch_size, so they require separate executions.
            a = np.arange(8 * 33, dtype=np.float32).reshape(8, 33) + 1000 * tag
            b = np.full_like(a, 3 * tag)
            inputs = []
            for name, data in (("INPUT0", a), ("INPUT1", b)):
                tensor = asynchttpclient.InferInput(name, data.shape, "FP32")
                tensor.set_data_from_numpy(data)
                inputs.append(tensor)
            result = await client.infer(model, inputs, model_version="1")
            np.testing.assert_array_equal(result.as_numpy("OUTPUT0"), a + b)
            np.testing.assert_array_equal(result.as_numpy("OUTPUT1"), a - b)

        async with asynchttpclient.InferenceServerClient("localhost:8000") as client:
            await asyncio.gather(check_request(client, 1), check_request(client, 2))

    def test_select_optimization_profile(self):
        # Different profile has different optimized input shape
        batch_size = 4
        tensor_shape = (16,)
        try:
            iu.infer_exact(
                self,
                self.model_name_,
                (batch_size,) + tensor_shape,
                batch_size,
                self.dtype_,
                self.dtype_,
                self.dtype_,
            )
        except InferenceServerException as ex:
            self.assertTrue(False, "unexpected error {}".format(ex))

    def test_load_wrong_optimization_profile(self):
        client = tritonhttpclient.InferenceServerClient("localhost:8000")
        model_name = tu.get_model_name(
            self.model_name_, self.dtype_, self.dtype_, self.dtype_
        )
        model_status = client.is_model_ready(model_name, "1")
        self.assertFalse(model_status, "expected model to be not ready")


if __name__ == "__main__":
    unittest.main()
