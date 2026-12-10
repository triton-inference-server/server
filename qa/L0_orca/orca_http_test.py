#!/usr/bin/python3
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

"""Run the CPU ORCA suite, or pass a running model's /generate URL for the live check."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import requests

SERVER = os.environ.get("TRITONSERVER", "/opt/tritonserver/bin/tritonserver")
HTTP_PORT = os.environ.get("HTTP_PORT", "8000")
METRICS_PORT = os.environ.get("METRICS_PORT", "8002")
HTTP_URL = f"http://localhost:{HTTP_PORT}"
METRICS_URL = f"http://localhost:{METRICS_PORT}/metrics"
FORMAT = "endpoint-load-metrics-format"
HEADER = "endpoint-load-metrics"
SOURCE = "orca_test_gauge"
LABEL = 'worker}, "quoted"\\path\nnext'


# These names identify models in the test repository and in metric labels.
# The fixtures exercise Triton scheduling, decoupled responses, and KV gauges.
SINGLE_INSTANCE_MODEL = "python_single_instance"
DECOUPLED_MODEL = "python_decoupled"
KV_CACHE_METRICS_MODEL = "python_kv_cache_metrics"


def selector(source=SOURCE, *, scope=None, **labels):
    mapping = {"source": source, "labels": labels, "aggregation": "single"}
    if scope is not None:
        mapping["scope"] = scope
    return mapping


def post_generate(url, data, fmt, stream=False):
    response = requests.post(
        url,
        json=data,
        headers={FORMAT: fmt} if fmt is not None else {},
        stream=stream,
        timeout=15,
    )
    response.raise_for_status()
    return response


class OrcaTestCase(unittest.TestCase):
    def parse_report(self, response, fmt):
        prefix, payload = response.headers[HEADER].split(" ", 1)
        self.assertEqual(prefix, fmt.upper())
        if fmt == "json":
            return json.loads(payload)
        return {
            key: float(value)
            for key, value in (field.split("=") for field in payload.split(", "))
        }

    def assert_json_report(self, response, expected):
        self.assertEqual(
            self.parse_report(response, "json"), {"named_metrics": expected}
        )


class OrcaConfigTest(OrcaTestCase):
    @classmethod
    def setUpClass(cls):
        help_text = subprocess.run(
            [SERVER, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        ).stdout
        cls.grpc_args = ["--allow-grpc=false"] if "--allow-grpc" in help_text else []

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.repository = self.root / "models"
        self.config = self.root / "orca.json"
        for name in (SINGLE_INSTANCE_MODEL, DECOUPLED_MODEL, KV_CACHE_METRICS_MODEL):
            model = self.repository / name
            (model / "1").mkdir(parents=True)
            shutil.copyfile(
                Path(__file__).with_name("orca_test_model.py"), model / "1/model.py"
            )
            decoupled = "model_transaction_policy { decoupled: true }"
            (model / "config.pbtxt").write_text(
                f'name: "{name}"\nbackend: "python"\n'
                'input [{ name: "text_input", data_type: TYPE_STRING, dims: [1] }]\n'
                'output [{ name: "text_output", data_type: TYPE_STRING, dims: [1] }]\n'
                "instance_group [{ kind: KIND_CPU, count: 1 }]\n"
                + (decoupled if name == DECOUPLED_MODEL else "")
            )

    def server_args(self):
        return [
            SERVER,
            f"--model-repository={self.repository}",
            f"--http-port={HTTP_PORT}",
            f"--metrics-port={METRICS_PORT}",
            *self.grpc_args,
            "--exit-timeout-secs=2",
            "--allow-gpu-metrics=false",
            "--allow-cpu-metrics=false",
        ]

    @contextmanager
    def server(self, mappings=None, extra_args=()):
        args = self.server_args() + list(extra_args)
        if mappings is not None:
            self.config.write_text(
                json.dumps({"orca": {"schema_version": 1, "named_metrics": mappings}})
            )
            args += [f"--orca-metrics-config={self.config}"]
        # HTTP readiness can precede startup of the metrics listener.
        ready_urls = [HTTP_URL + "/v2/health/ready"]
        if "--allow-metrics=false" not in args:
            ready_urls.append(METRICS_URL)
        with tempfile.TemporaryFile(mode="w+") as log:
            process = subprocess.Popen(args, stdout=log, stderr=log)
            try:
                for _ in range(300):
                    if process.poll() is not None:
                        break
                    try:
                        if all(requests.get(url, timeout=1).ok for url in ready_urls):
                            break
                    except requests.ConnectionError:
                        # A listener may still be starting. Retry after the polling delay.
                        pass
                    time.sleep(0.1)
                else:
                    self.fail("Server did not become ready")
                if process.poll() is not None:
                    self.fail("Server exited during startup")
                yield process
            except BaseException:
                log.seek(0)
                print(log.read())
                raise
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    @staticmethod
    def generate(
        name=SINGLE_INSTANCE_MODEL,
        fmt="json",
        text="request",
        stream=False,
        version=None,
    ):
        endpoint = "generate_stream" if stream else "generate"
        model = f"{name}/versions/{version}" if version is not None else name
        return post_generate(
            f"{HTTP_URL}/v2/models/{model}/{endpoint}",
            {"text_input": text},
            fmt,
            stream,
        )

    def test_configured_reports(self):
        mappings = {
            "backend_gauge": selector(
                model=SINGLE_INSTANCE_MODEL, version="1", worker=LABEL
            ),
            "ambiguous": selector(model=SINGLE_INSTANCE_MODEL),
            "missing": selector(worker="absent"),
            "wrong_version": selector(
                model=SINGLE_INSTANCE_MODEL, version="2", worker=LABEL
            ),
            "engine_waiting": selector(
                "nv_trt_llm_request_metrics",
                model=KV_CACHE_METRICS_MODEL,
                version="1",
                request_type="waiting",
            ),
            "similar_name": selector(source="test_gauge"),
            "counter": selector(source="orca_test_counter"),
            "negative": selector(source="orca_test_invalid", kind="negative"),
            "nonfinite": selector(source="orca_test_invalid", kind="infinite"),
            "zero": selector(source="orca_test_invalid", kind="zero"),
        }
        with self.server(mappings):
            metrics = requests.get(METRICS_URL, timeout=5).text
            self.assertEqual(
                sum(line.startswith(SOURCE + "{") for line in metrics.splitlines()),
                2,
            )
            response = self.generate()
            self.assertEqual(response.json()["text_output"], "response")
            expected = {"backend_gauge": 1.25e-9, "engine_waiting": 12, "zero": 0}
            self.assert_json_report(response, expected)
            self.assertEqual(
                self.parse_report(self.generate(fmt="text"), "text"),
                {f"named_metrics.{key}": value for key, value in expected.items()},
            )
            for fmt in (None, "invalid"):
                self.assertNotIn(HEADER, self.generate(fmt=fmt).headers)

            with self.generate(name=DECOUPLED_MODEL, stream=True) as response:
                self.assert_json_report(response, expected)
                events = [
                    json.loads(line.removeprefix("data: "))
                    for line in response.iter_lines(decode_unicode=True)
                    if line.startswith("data: ")
                ]
                self.assertEqual(
                    [event["text_output"] for event in events], ["response"] * 2
                )

    def test_request_model_scope(self):
        model = self.repository / SINGLE_INSTANCE_MODEL
        shutil.copytree(model / "1", model / "2")
        with (model / "config.pbtxt").open("a") as config:
            config.write("version_policy { all {} }\n")

        shared_source = "orca_test_shared_gauge"
        scoped = "request_model"
        mappings = {
            "shared": {"source": shared_source, "scope": scoped},
            "python_gauge": selector(scope=scoped, worker=LABEL),
            "engine_waiting": selector(
                "nv_trt_llm_request_metrics", scope=scoped, request_type="waiting"
            ),
            "version_one": selector(shared_source, scope=scoped, version="1"),
            "only_single_instance": selector(
                shared_source, scope=scoped, model=SINGLE_INSTANCE_MODEL
            ),
            "ambiguous": selector(scope=scoped),
            "unlabeled": selector("orca_test_invalid", scope=scoped, kind="zero"),
            "fixed": selector("orca_test_invalid", scope="fixed", kind="zero"),
        }
        with self.server(mappings):
            cases = (
                (
                    SINGLE_INSTANCE_MODEL,
                    1,
                    False,
                    {
                        "shared": 1,
                        "python_gauge": 1.25e-9,
                        "version_one": 1,
                        "only_single_instance": 1,
                    },
                ),
                (
                    SINGLE_INSTANCE_MODEL,
                    None,
                    False,
                    {"shared": 2, "python_gauge": 1.25e-9, "only_single_instance": 2},
                ),
                (DECOUPLED_MODEL, None, True, {"shared": 11, "version_one": 11}),
                (KV_CACHE_METRICS_MODEL, None, False, {"engine_waiting": 12}),
            )
            for name, version, stream, expected in cases:
                expected = {**expected, "fixed": 0}
                for fmt in ("json", "text"):
                    with self.subTest(model=name, version=version, format=fmt):
                        with self.generate(
                            name=name, fmt=fmt, version=version, stream=stream
                        ) as response:
                            if fmt == "json":
                                self.assert_json_report(response, expected)
                            else:
                                self.assertEqual(
                                    self.parse_report(response, fmt),
                                    {
                                        f"named_metrics.{key}": value
                                        for key, value in expected.items()
                                    },
                                )
                            if stream:
                                self.assertTrue(response.content)

            with self.generate(
                name=DECOUPLED_MODEL, text="final_only", stream=True
            ) as response:
                self.assert_json_report(response, {"fixed": 0})
                self.assertEqual(response.content, b"")

    def test_request_model_scope_with_namespacing(self):
        mappings = {
            "scoped": selector(scope="request_model", worker=LABEL),
            "fixed": selector(worker=LABEL),
        }
        with self.server(mappings, ("--model-namespacing=true",)):
            self.assert_json_report(self.generate(), {"fixed": 1.25e-9})

    def test_legacy_and_no_fallback(self):
        extra_args = (
            "--model-control-mode=explicit",
            f"--load-model={KV_CACHE_METRICS_MODEL}",
        )
        with self.server(extra_args=extra_args):
            response = self.generate(name=KV_CACHE_METRICS_MODEL)
            self.assert_json_report(
                response, {"kv_cache_utilization": 0.25, "max_token_capacity": 32}
            )
            self.assertEqual(
                self.generate(name=KV_CACHE_METRICS_MODEL, fmt="text").headers[HEADER],
                "TEXT named_metrics.kv_cache_utilization=0.250000, named_metrics.max_token_capacity=32",
            )
            self.assertNotIn(
                HEADER, self.generate(name=KV_CACHE_METRICS_MODEL, fmt=None).headers
            )
        with self.server({"missing": selector()}, extra_args=extra_args):
            self.assertNotIn(HEADER, self.generate(name=KV_CACHE_METRICS_MODEL).headers)

    def test_pending_count(self):
        source = "nv_inference_pending_request_count"
        queued_sample = f'{source}{{model="{SINGLE_INSTANCE_MODEL}",version="1"}} 2'
        with self.server(
            {"pending": selector(source, model=SINGLE_INSTANCE_MODEL, version="1")},
            extra_args=(
                "--model-control-mode=explicit",
                f"--load-model={SINGLE_INSTANCE_MODEL}",
                f"--load-model={DECOUPLED_MODEL}",
            ),
        ), ThreadPoolExecutor(max_workers=3) as pool:
            gate = self.root / "release"
            started = self.root / "started"
            try:
                in_flight = pool.submit(self.generate, text=f"hold:{gate}")
                for _ in range(100):
                    if started.exists():
                        break
                    time.sleep(0.05)
                self.assertTrue(started.exists())
                queued = [
                    pool.submit(self.generate, text=f"hold:{gate}") for _ in range(2)
                ]
                for _ in range(100):
                    metrics = requests.get(METRICS_URL, timeout=5).text
                    self.assertNotIn("nv_trt_llm_kv_cache_block_metrics", metrics)
                    if queued_sample in metrics.splitlines():
                        break
                    time.sleep(0.05)
                else:
                    self.fail("Two requests did not enter the blocking model scheduler")
                # Probe through an idle model while requests queue on the source model.
                with self.generate(name=DECOUPLED_MODEL, stream=True) as response:
                    self.assert_json_report(response, {"pending": 2})
                    list(response.iter_lines())
            finally:
                gate.touch()
            in_flight.result()
            for request in queued:
                request.result()
            with self.generate(name=DECOUPLED_MODEL, stream=True) as response:
                self.assert_json_report(response, {"pending": 0})
                list(response.iter_lines())

    def test_model_lifecycle(self):
        mappings = {
            "gauge": selector(model=SINGLE_INSTANCE_MODEL, version="1", worker=LABEL)
        }
        extra_args = (
            "--model-control-mode=explicit",
            f"--load-model={DECOUPLED_MODEL}",
        )
        with self.server(mappings, extra_args):
            for action in ("initial", "load", "unload", "load"):
                if action != "initial":
                    response = requests.post(
                        f"{HTTP_URL}/v2/repository/models/{SINGLE_INSTANCE_MODEL}/{action}",
                        timeout=10,
                    )
                    response.raise_for_status()
                if action == "unload":
                    # The repository API acknowledges unload before model finalization.
                    for _ in range(100):
                        metrics = requests.get(METRICS_URL, timeout=5).text
                        if SOURCE + "{" not in metrics:
                            break
                        time.sleep(0.05)
                    else:
                        self.fail("Backend gauge remained registered after unload")
                with self.generate(name=DECOUPLED_MODEL, stream=True) as response:
                    if action == "load":
                        self.assert_json_report(response, {"gauge": 1.25e-9})
                    else:
                        self.assertNotIn(HEADER, response.headers)
                    list(response.iter_lines())

    def test_oversized_report(self):
        mappings = {
            f"gauge_{index:02}_" + "x" * 55: selector(worker=LABEL)
            for index in range(64)
        }
        with self.server(mappings):
            for fmt in ("json", "text"):
                self.assertNotIn(HEADER, self.generate(fmt=fmt).headers)

    def test_header_limit_applied_after_request_model_filter(self):
        mappings = {}
        for model in (SINGLE_INSTANCE_MODEL, KV_CACHE_METRICS_MODEL):
            for index in range(32):
                name = f"{model}_{index:02}".ljust(64, "x")
                mappings[name] = selector(
                    "orca_test_shared_gauge"
                    if model == SINGLE_INSTANCE_MODEL
                    else "nv_trt_llm_request_metrics",
                    scope="request_model",
                    model=model,
                )
        with self.server(mappings):
            for model, value in (
                (SINGLE_INSTANCE_MODEL, 1),
                (KV_CACHE_METRICS_MODEL, 12),
            ):
                expected = {
                    name: value for name in mappings if name.startswith(f"{model}_")
                }
                self.assert_json_report(self.generate(name=model), expected)
                self.assertEqual(
                    self.parse_report(self.generate(name=model, fmt="text"), "text"),
                    {f"named_metrics.{key}": value for key, value in expected.items()},
                )

    def test_metrics_disabled(self):
        with self.server({"gauge": selector(worker=LABEL)}, ("--allow-metrics=false",)):
            self.assertNotIn(HEADER, self.generate().headers)

    @unittest.skipUnless(os.environ.get("TORCHSCRIPT_MODEL"), "Set TORCHSCRIPT_MODEL")
    def test_pytorch_infer(self):
        model = self.repository / "pytorch_identity"
        (model / "1").mkdir(parents=True)
        shutil.copyfile(os.environ["TORCHSCRIPT_MODEL"], model / "1/model.pt")
        (model / "config.pbtxt").write_text(
            'platform: "pytorch_libtorch"\n'
            'input [{ name: "INPUT__0", data_type: TYPE_FP32, dims: [1] }]\n'
            'output [{ name: "OUTPUT__0", data_type: TYPE_FP32, dims: [1] }]\n'
            "instance_group [{ kind: KIND_CPU, count: 1 }]\n"
        )
        with self.server({"gauge": selector(worker=LABEL)}):
            response = requests.post(
                f"{HTTP_URL}/v2/models/pytorch_identity/infer",
                json={
                    "inputs": [
                        {
                            "name": "INPUT__0",
                            "datatype": "FP32",
                            "shape": [1],
                            "data": [42.5],
                        }
                    ]
                },
                headers={FORMAT: "json"},
                timeout=10,
            )
            response.raise_for_status()
            self.assertEqual(response.json()["outputs"][0]["data"], [42.5])
            self.assertNotIn(HEADER, response.headers)

    def test_invalid_config(self):
        valid = json.dumps(
            {"orca": {"schema_version": 1, "named_metrics": {"queue": selector()}}}
        )
        configs = [
            ("{bad", "JSON"),
            (
                valid.replace('"schema_version": 1', '"schema_version": 2'),
                "schema_version",
            ),
            (valid.replace('"single"', '"sum"'), "aggregation"),
            (valid.replace('"labels": {}', '"scope": "instance"'), "scope"),
            (valid.replace('"labels": {}', '"scope": true'), "scope"),
            (
                json.dumps(
                    {
                        "orca": {
                            "schema_version": 1,
                            "named_metrics": {
                                f"gauge_{index}": selector() for index in range(65)
                            },
                        }
                    }
                ),
                "1 to 64",
            ),
            (valid.replace('"queue"', '"a,b"'), "a,b"),
            (valid.replace('"queue"', '"' + "a" * 65 + '"'), "name"),
            (
                valid.replace(
                    '"queue":', f'"queue": {json.dumps(selector())}, "queue":'
                ),
                "duplicate",
            ),
            (valid.replace('"labels": {}', '"labels": {"version": 1}'), "version"),
            (valid.replace('"labels": {}', '"labels": {}, "extra": true'), "extra"),
        ]
        for config, diagnostic in configs:
            with self.subTest(diagnostic=diagnostic):
                self.config.write_text(config)
                result = subprocess.run(
                    self.server_args() + [f"--orca-metrics-config={self.config}"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=10,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout)
                error = result.stdout.strip().splitlines()[-1]
                self.assertIn("orca-metrics-config", error)
                self.assertIn(diagnostic, error)


class OrcaLiveTest(OrcaTestCase):
    url = None

    def test_legacy_report(self):
        if self.url is None:
            self.skipTest("Pass the running model's /generate URL")
        data = {
            "text_input": "hello world",
            "max_tokens": 20,
            "bad_words": "",
            "stop_words": "",
        }
        expected = {"kv_cache_utilization", "max_token_capacity"}
        for fmt in ("json", "text", None):
            with self.subTest(format=fmt):
                response = post_generate(self.url, data, fmt)
                if fmt is None:
                    self.assertNotIn(HEADER, response.headers)
                else:
                    report = self.parse_report(response, fmt)
                    if fmt == "json":
                        self.assertLessEqual(expected, report["named_metrics"].keys())
                    else:
                        self.assertLessEqual(
                            {f"named_metrics.{key}" for key in expected}, report.keys()
                        )


if __name__ == "__main__":
    # Preserve the URL-only invocation used by the TensorRT-LLM QA launcher.
    if len(sys.argv) > 1 and sys.argv[1].startswith(("http://", "https://")):
        OrcaLiveTest.url = sys.argv.pop(1)
        sys.argv.append("OrcaLiveTest")
    unittest.main()
