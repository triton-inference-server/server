# Copyright 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
import os
import time
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.name = args["model_name"]
        self.decoupled = pb_utils.using_decoupled_model_transaction_policy(
            json.loads(args["model_config"])
        )
        self.metrics = []
        self.families = []
        labels = {"model": self.name, "version": args["model_version"]}
        if self.name in ("python_single_instance", "python_decoupled"):
            value = int(args["model_version"])
            if self.decoupled:
                value += 10
            self.register("orca_test_shared_gauge", [(labels, value)])
        if self.name == "python_single_instance":
            self.register(
                "orca_test_gauge",
                [
                    ({**labels, "worker": 'worker}, "quoted"\\path\nnext'}, 1.25e-9),
                    ({**labels, "worker": "other"}, 7),
                ],
            )
            self.register(
                "orca_test_invalid",
                [
                    ({"kind": "negative"}, -1),
                    ({"kind": "infinite"}, float("inf")),
                    ({"kind": "zero"}, 0),
                ],
            )
            self.register(
                "orca_test_counter", [({}, 10)], pb_utils.MetricFamily.COUNTER
            )
            extra_series = int(os.environ.get("ORCA_TEST_EXTRA_SERIES", "0"))
            if extra_series:
                self.register(
                    "orca_test_bulk_gauge",
                    (({"index": str(index)}, index) for index in range(extra_series)),
                )
        elif self.name == "python_kv_cache_metrics":
            self.register(
                "nv_trt_llm_kv_cache_block_metrics",
                [
                    ({"kv_cache_block_type": name}, value)
                    for name, value in (("used", 2), ("max", 8), ("tokens_per", 4))
                ],
            )
            self.register(
                "nv_trt_llm_request_metrics",
                [
                    (
                        {
                            "model": self.name,
                            "version": args["model_version"],
                            "request_type": "waiting",
                        },
                        12,
                    )
                ],
            )

    def register(self, name, series, kind=None):
        if kind is None:
            kind = pb_utils.MetricFamily.GAUGE
        family = pb_utils.MetricFamily(name=name, description=name, kind=kind)
        self.families.append(family)
        for labels, value in series:
            metric = family.Metric(labels=labels)
            if kind == pb_utils.MetricFamily.COUNTER:
                metric.increment(value)
            else:
                metric.set(value)
            self.metrics.append(metric)

    @staticmethod
    def response():
        return pb_utils.InferenceResponse(
            output_tensors=[
                pb_utils.Tensor("text_output", np.array([b"response"], dtype=object))
            ]
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            text = (
                pb_utils.get_input_tensor_by_name(request, "text_input")
                .as_numpy()[0]
                .decode()
            )
            if self.decoupled:
                sender = request.get_response_sender()
                if text == "final_only":
                    sender.send(flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL)
                    continue
                sender.send(self.response())
                sender.send(
                    self.response(), flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
                )
                continue
            if text.startswith("hold:"):
                gate = Path(text.removeprefix("hold:"))
                gate.with_name("started").touch()
                deadline = time.monotonic() + 12
                while not gate.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
            responses.append(self.response())
        if not self.decoupled:
            return responses
        return None

    def finalize(self):
        self.metrics.clear()
        self.families.clear()
