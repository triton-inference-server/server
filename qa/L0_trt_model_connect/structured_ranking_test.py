#!/usr/bin/env python3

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

import sys

sys.path.append("../common")

import functools  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
import urllib.request  # noqa: E402

import numpy as np  # noqa: E402
import test_util as tu  # noqa: E402
import tritonclient.http as httpclient  # noqa: E402
from tritonclient.utils import InferenceServerException  # noqa: E402
from tritonclient.utils import np_to_triton_dtype  # noqa: E402

METRICS_URL = "http://localhost:8002/metrics"
DEFAULT_MODEL = "model_connect_dlrmv3_float32"
NOBATCH_MODEL = "model_connect_nobatch_dlrmv3_float32"
KV_CACHE_SIZE_BYTES = 128 * tu.MIB
# The SDK's FP32 score tolerance for these profiles.
ATOL = 0.002
RTOL = 0.001
# The QA model repository. Each model's reference/ there holds the SDK's FP64
# reference code, the model's config.json and the converted weights.
DATADIR = os.environ["DATADIR"]
sys.path.append(os.path.join(DATADIR, DEFAULT_MODEL, "reference"))

from families.hstu.checkpoint import load_weights  # noqa: E402
from families.hstu.config import Config  # noqa: E402
from families.hstu.reference import Reference, example_inputs  # noqa: E402

# (case, batch size, seed, num_candidates per row or None for every candidate)
CASES = {
    DEFAULT_MODEL: [
        ("b1", 1, 42, None),
        ("b4", 4, 42, None),
        ("b4_padded", 4, 43, [128, 100, 50, 1]),
    ],
    NOBATCH_MODEL: [
        ("b4", 4, 42, None),
        ("b4_padded", 4, 43, [8, 5, 2, 1]),
    ],
}


@functools.lru_cache(maxsize=None)
def reference_cases(model):
    """Each case's inputs and the scores the SDK's FP64 reference computes for
    them."""
    path = os.path.join(DATADIR, model, "reference")
    config = Config.load(path)
    reference = Reference(config, load_weights(path, config))
    cases = {}
    for case, batch, seed, num_candidates in CASES[model]:
        inputs = example_inputs(config, batch, seed=seed)
        if num_candidates is not None:
            inputs["num_candidates"] = np.array(num_candidates, dtype=np.int32).reshape(
                batch, 1
            )
        cases[case] = (inputs, reference.score(inputs)["scores"])
    return cases


def load_case(model, case):
    """The inputs of one reference request and the scores expected for it."""
    inputs, scores = reference_cases(model)[case]
    return dict(inputs), scores


def kv_cache_metrics(model):
    with urllib.request.urlopen(METRICS_URL) as response:
        text = response.read().decode()
    label = 'model="{}"'.format(model)
    return {
        name: float(value)
        for name, labels, value in re.findall(
            r"^(hstu_kv_cache_\w+)\{([^}]*)\} (\S+)$", text, re.MULTILINE
        )
        if label in labels
    }


def executed_rows(stats):
    """The rows the model's reported executions cover."""
    return sum(
        b["batch_size"] * b["compute_infer"]["count"] for b in stats["batch_stats"]
    )


class ModelConnectRankingTest(tu.TestResultCollector):
    def setUp(self):
        self.client = httpclient.InferenceServerClient("localhost:8000", concurrency=4)
        self.loaded = []

    def tearDown(self):
        for model in self.loaded:
            self.client.unload_model(model)
        self.client.close()

    def _load(self, model):
        self.client.load_model(model)
        self.loaded.append(model)

    def _request(self, inputs):
        tensors = []
        for name, value in inputs.items():
            tensor = httpclient.InferInput(
                name, list(value.shape), np_to_triton_dtype(value.dtype)
            )
            tensor.set_data_from_numpy(value)
            tensors.append(tensor)
        return tensors

    def _infer(self, model, inputs):
        return self.client.infer(model, self._request(inputs)).as_numpy("scores")

    def _assert_scores(self, scores, expected, num_candidates):
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(scores.shape, expected.shape)
        np.testing.assert_allclose(scores, expected, atol=ATOL, rtol=RTOL)
        for row, count in enumerate(num_candidates.reshape(-1)):
            self.assertTrue(
                np.all(scores[row, count:] == 0),
                "padded candidates of row {} are not zero".format(row),
            )

    def _assert_cases(self, model, reference_model, cases):
        scores = {}
        for case in cases:
            with self.subTest(model=model, case=case):
                inputs, expected = load_case(reference_model, case)
                scores[case] = self._infer(model, inputs)
                self._assert_scores(scores[case], expected, inputs["num_candidates"])
        return scores

    def _wait_for_metrics(self, model, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        metrics = kv_cache_metrics(model)
        while not predicate(metrics) and time.monotonic() < deadline:
            time.sleep(0.1)
            metrics = kv_cache_metrics(model)
        return metrics

    def _assert_load_errors(self, cases):
        for model, message in cases:
            with self.subTest(model=model):
                with self.assertRaises(InferenceServerException) as error:
                    self.client.load_model(model)
                    # Reached only if the load wrongly succeeds.
                    self.loaded.append(model)
                self.assertIn(message, error.exception.message())

    def _assert_infer_error(self, model, inputs, message, status="400"):
        with self.assertRaises(InferenceServerException) as error:
            self._infer(model, inputs)
        self.assertEqual(error.exception.status(), status)
        self.assertIn(message, error.exception.message())

    def _wait_for_stats(self, model, predicate, timeout=10):
        deadline = time.monotonic() + timeout
        stats = self.client.get_inference_statistics(model)["model_stats"][0]
        while not predicate(stats) and time.monotonic() < deadline:
            time.sleep(0.1)
            stats = self.client.get_inference_statistics(model)["model_stats"][0]
        return stats

    def test_default_profile(self):
        self._load(DEFAULT_MODEL)
        scores = self._assert_cases(
            DEFAULT_MODEL, DEFAULT_MODEL, ["b1", "b4", "b4_padded"]
        )
        # The same request must give bit-identical scores every time.
        inputs, _ = load_case(DEFAULT_MODEL, "b4_padded")
        for _ in range(3):
            np.testing.assert_array_equal(
                self._infer(DEFAULT_MODEL, inputs), scores["b4_padded"]
            )

    def test_nobatch_profile(self):
        self._load(NOBATCH_MODEL)
        self._assert_cases(NOBATCH_MODEL, NOBATCH_MODEL, ["b4", "b4_padded"])

    def test_dynamic_batching(self):
        model = DEFAULT_MODEL + "_dynamic_batching"
        self._load(model)
        inputs, expected = load_case(DEFAULT_MODEL, "b4_padded")
        rows = range(expected.shape[0])
        pending = [
            self.client.async_infer(
                model,
                self._request({k: v[row : row + 1] for k, v in inputs.items()}),
            )
            for row in rows
        ]
        for row, request in zip(rows, pending):
            with self.subTest(row=row):
                self._assert_scores(
                    request.get_result().as_numpy("scores"),
                    expected[row : row + 1],
                    inputs["num_candidates"][row : row + 1],
                )
        # The backend reports statistics after sending the responses.
        stats = self._wait_for_stats(model, lambda s: executed_rows(s) >= len(rows))
        self.assertEqual(stats["inference_count"], len(rows), stats)
        # Fewer executions than requests means the batcher merged requests.
        self.assertLess(stats["execution_count"], len(rows), stats)

    def test_dynamic_batching_failure(self):
        model = DEFAULT_MODEL + "_dynamic_batching"
        self._load(model)
        inputs, expected = load_case(DEFAULT_MODEL, "b4_padded")
        rows = [
            {k: v[row : row + 1].copy() for k, v in inputs.items()}
            for row in range(expected.shape[0])
        ]
        rows[2]["num_candidates"][...] = 129
        pending = [self.client.async_infer(model, self._request(row)) for row in rows]
        errors = []
        for request in pending:
            try:
                request.get_result()
                errors.append(None)
            except InferenceServerException as error:
                errors.append(error.message())
        stats = self._wait_for_stats(model, lambda s: executed_rows(s) >= len(rows))
        # A failure is shared only within one execution, so all four requests
        # must have run in one.
        self.assertEqual(stats["execution_count"], 1, stats)
        self.assertEqual(stats["inference_stats"]["fail"]["count"], len(rows), stats)
        # One out-of-range row fails every request in its batch.
        self.assertEqual(
            errors, ["integer feature out of range: num_candidates"] * len(rows)
        )
        self._assert_cases(model, DEFAULT_MODEL, ["b4"])

    def test_kv_cache_size_bytes(self):
        model = DEFAULT_MODEL + "_kv_cache_size_bytes"
        self._load(model)
        self._assert_cases(model, DEFAULT_MODEL, ["b4"])
        metrics = self._wait_for_metrics(
            model,
            lambda m: m.get("hstu_kv_cache_budget_bytes") == KV_CACHE_SIZE_BYTES,
        )
        self.assertEqual(metrics.get("hstu_kv_cache_supported"), 1, metrics)
        self.assertEqual(
            metrics.get("hstu_kv_cache_budget_bytes"), KV_CACHE_SIZE_BYTES, metrics
        )
        self.assertLessEqual(
            metrics["hstu_kv_cache_reserved_bytes"], KV_CACHE_SIZE_BYTES, metrics
        )
        self.assertLessEqual(
            metrics["hstu_kv_cache_peak_bytes"], KV_CACHE_SIZE_BYTES, metrics
        )
        self.assertEqual(metrics["hstu_kv_cache_allocation_failures"], 0, metrics)

        self.client.unload_model(model)
        self.loaded.remove(model)
        self.assertEqual(self._wait_for_metrics(model, lambda m: not m), {})

    def test_kv_cache_memory_ratio(self):
        model = DEFAULT_MODEL + "_kv_cache_memory_ratio"
        self._load(model)
        self._assert_cases(model, DEFAULT_MODEL, ["b1"])
        metrics = self._wait_for_metrics(
            model, lambda m: m.get("hstu_kv_cache_budget_bytes", 0) > 0
        )
        self.assertEqual(metrics.get("hstu_kv_cache_supported"), 1, metrics)
        self.assertGreater(metrics.get("hstu_kv_cache_budget_bytes", 0), 0, metrics)

    def test_invalid_kv_cache_parameters(self):
        self._assert_load_errors(
            [
                (
                    "bad_kv_cache_memory_ratio_range",
                    "Invalid value for 'kv_cache_memory_ratio': '1.500000'",
                ),
                (
                    "bad_kv_cache_size_bytes_text",
                    "failed to convert 'abc' to unsigned long long integral number",
                ),
                (
                    "bad_kv_cache_size_bytes_small",
                    "KV cache budget is smaller than the complete engine profile "
                    "allocation",
                ),
                (
                    "bad_kv_cache_both",
                    "specify positive KV bytes or a ratio in (0, 1], exclusively",
                ),
            ]
        )

    def test_invalid_configurations(self):
        self._assert_load_errors(
            [
                (
                    "bad_ragged_batch",
                    "model_connect does not support allow_ragged_batch for input "
                    "'num_candidates'",
                ),
                (
                    "bad_input_type",
                    "model_connect input 'candidate_category_embeddings' must be "
                    "TYPE_FP32, TYPE_INT32, or TYPE_INT64",
                ),
                (
                    "bad_output_type",
                    "model_connect output 'scores' must be TYPE_FP32, TYPE_INT32, "
                    "or TYPE_INT64",
                ),
                (
                    "bad_no_inputs",
                    "model_connect structured_ranking requires an input",
                ),
                (
                    "bad_nobatch_no_inputs",
                    "model_connect structured_ranking requires an input",
                ),
                (
                    "bad_no_outputs",
                    "model_connect structured_ranking requires an output",
                ),
                (
                    "bad_missing_bundle",
                    "missing.bundle' was not found for model 'bad_missing_bundle'",
                ),
                ("bad_kind_cpu", "model_connect backend supports only GPU device"),
                ("bad_truncated_bundle", "extends outside file"),
                ("bad_not_a_bundle", "Invalid bundle magic"),
            ]
        )

    def test_invalid_requests(self):
        self._load(DEFAULT_MODEL)
        self._load(NOBATCH_MODEL)
        inputs, _ = load_case(DEFAULT_MODEL, "b1")
        nobatch_inputs, _ = load_case(NOBATCH_MODEL, "b4")
        for case, model, request, message in [
            (
                "missing input",
                DEFAULT_MODEL,
                {k: v for k, v in inputs.items() if k != "num_candidates"},
                "missing required input(s) ['num_candidates']",
            ),
            (
                "wrong type",
                DEFAULT_MODEL,
                dict(inputs, num_candidates=inputs["num_candidates"].astype(np.int64)),
                "inference input 'num_candidates' data-type is 'INT64', but model "
                "'model_connect_dlrmv3_float32' expects 'INT32'",
            ),
            (
                "wrong shape",
                DEFAULT_MODEL,
                dict(
                    inputs,
                    candidate_item_embeddings=inputs["candidate_item_embeddings"][
                        :, :64
                    ],
                ),
                "unexpected shape for input 'candidate_item_embeddings'",
            ),
            (
                "too many rows",
                DEFAULT_MODEL,
                {k: np.concatenate([v] * 5) for k, v in inputs.items()},
                "inference request batch-size must be <= 4",
            ),
            (
                "fewer rows than the fixed batch",
                NOBATCH_MODEL,
                {k: v[:1] for k, v in nobatch_inputs.items()},
                "for model 'model_connect_nobatch_dlrmv3_float32'. Expected [4,",
            ),
        ]:
            with self.subTest(case=case):
                self._assert_infer_error(model, request, message)

    def test_mismatched_outputs(self):
        # Each configuration names an output the bundle does not return as
        # configured, which only a result shows.
        inputs, _ = load_case(DEFAULT_MODEL, "b1")
        for model, message in [
            (
                "mismatched_output_name",
                "model_connect bundle did not return output 'logits'",
            ),
            (
                "mismatched_output_type",
                "model_connect output 'scores' is TYPE_FP32, expected TYPE_INT32",
            ),
            (
                "mismatched_output_dims",
                "model_connect output 'scores' has shape [1,128], expected "
                "[1,128,1]",
            ),
        ]:
            with self.subTest(model=model):
                self._load(model)
                self._assert_infer_error(model, inputs, message, status="500")

    def test_out_of_range_values(self):
        self._load(DEFAULT_MODEL)
        self._load(NOBATCH_MODEL)
        # One past each bound the SDK checks: history lengths up to the history
        # capacity, candidate counts up to the candidate capacity, actions up to
        # 31, timestamps up to 2**40, and finite floats.
        for model, case, name, value in [
            (DEFAULT_MODEL, "b1", "history_lengths", 513),
            (DEFAULT_MODEL, "b1", "history_lengths", -1),
            (DEFAULT_MODEL, "b1", "history_timestamps", 2**40 + 1),
            (DEFAULT_MODEL, "b1", "history_timestamps", -1),
            (DEFAULT_MODEL, "b1", "history_actions", 32),
            (DEFAULT_MODEL, "b1", "history_actions", -1),
            (DEFAULT_MODEL, "b1", "query_timestamp", 2**40 + 1),
            (DEFAULT_MODEL, "b1", "query_timestamp", -1),
            (DEFAULT_MODEL, "b1", "num_candidates", 129),
            (DEFAULT_MODEL, "b1", "num_candidates", -1),
            (NOBATCH_MODEL, "b4", "num_candidates", 9),
            (DEFAULT_MODEL, "b1", "candidate_item_embeddings", np.nan),
            (DEFAULT_MODEL, "b1", "user_embeddings", np.inf),
        ]:
            with self.subTest(model=model, input=name, value=value):
                inputs, _ = load_case(model, case)
                inputs = {k: v.copy() for k, v in inputs.items()}
                inputs[name].flat[0] = value
                kind = (
                    "feature value"
                    if inputs[name].dtype == np.float32
                    else "integer feature"
                )
                self._assert_infer_error(
                    model, inputs, "{} out of range: {}".format(kind, name)
                )
        # Rejected requests leave the model serving correct scores.
        self._assert_cases(DEFAULT_MODEL, DEFAULT_MODEL, ["b1"])


if __name__ == "__main__":
    unittest.main()
