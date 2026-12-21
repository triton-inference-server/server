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

import unittest  # noqa: E402

import numpy as np  # noqa: E402
import test_util as tu  # noqa: E402
import text_test_util as text  # noqa: E402
import tritonclient.http as httpclient  # noqa: E402
from tritonclient.utils import InferenceServerException  # noqa: E402

MODEL = "model_connect_nobatch_gpt2_float32"
PROMPT = "What is the capital of France? Answer in one word."
# PROMPT and the answer token, " Paris", in GPT-2's vocabulary.
PROMPT_TOKEN_IDS = [2061, 318, 262, 3139, 286, 4881, 30, 23998, 287, 530, 1573, 13]
PARIS_TOKEN_ID = 6342


class TextContinuationTest(tu.TestResultCollector):
    def setUp(self):
        self.client = httpclient.InferenceServerClient("localhost:8000")
        self.loaded = []

    def tearDown(self):
        for model in self.loaded:
            self.client.unload_model(model)
        self.client.close()

    def _load(self, model):
        self.client.load_model(model)
        self.loaded.append(model)

    def _infer(self, model, tensor):
        return self.client.infer(model, [tensor]).as_numpy("text_output")

    def test_text_output(self):
        self._load(MODEL)
        output = self._infer(MODEL, text.text_input(PROMPT))
        continuation = output[0].decode().strip()
        self.assertIn("paris", continuation.casefold())
        self.assertFalse(continuation.casefold().startswith(PROMPT.casefold()))
        np.testing.assert_array_equal(
            self._infer(MODEL, text.text_input(PROMPT)), output
        )

    def test_token_ids_output(self):
        model = MODEL + "_token_ids_output"
        self._load(model)
        token_ids = self._infer(model, text.text_input(PROMPT))
        self.assertEqual(token_ids.dtype, np.int32)
        self.assertLessEqual(len(token_ids), text.MAX_NEW_TOKENS)
        self.assertIn(PARIS_TOKEN_ID, token_ids.tolist())

    def test_token_ids_input(self):
        model = MODEL + "_token_ids_input"
        self._load(MODEL)
        self._load(model)
        np.testing.assert_array_equal(
            self._infer(model, text.token_ids_input(PROMPT_TOKEN_IDS)),
            self._infer(MODEL, text.text_input(PROMPT)),
        )

    def test_invalid_configurations(self):
        for model, message in [
            (
                "bad_text_continuation_batching",
                "model_connect text_continuation with max_batch_size greater "
                "than 0 requires a bundle that provides batch_text_continuation",
            ),
            (
                "bad_text_continuation_kv_cache_size_bytes",
                "model_connect task 'text_continuation' does not accept "
                "'kv_cache_size_bytes' or 'kv_cache_memory_ratio'",
            ),
            (
                "bad_text_input_type",
                "model_connect text task input 'text_input' must be TYPE_STRING "
                "or TYPE_INT32",
            ),
            (
                "bad_text_two_inputs",
                "model_connect text task requires one input and one output",
            ),
        ]:
            with self.subTest(model=model):
                with self.assertRaises(InferenceServerException) as error:
                    self.client.load_model(model)
                    # Reached only if the load wrongly succeeds.
                    self.loaded.append(model)
                self.assertIn(message, error.exception.message())

    def test_invalid_requests(self):
        token_ids_model = MODEL + "_token_ids_input"
        self._load(MODEL)
        self._load(token_ids_model)
        for case, model, tensor, message in [
            (
                "two strings",
                MODEL,
                text.text_input(PROMPT, PROMPT),
                "unexpected shape for input 'text_input'",
            ),
            (
                "token IDs for text",
                MODEL,
                text.token_ids_input(PROMPT_TOKEN_IDS),
                "inference input 'text_input' data-type is 'INT32', but model "
                "'model_connect_nobatch_gpt2_float32' expects 'BYTES'",
            ),
            ("empty prompt", MODEL, text.text_input(""), "gpt2 prompt cannot be empty"),
            (
                "no token IDs",
                token_ids_model,
                text.token_ids_input([]),
                "gpt2 prefix length is outside the prefill profile",
            ),
        ]:
            with self.subTest(case=case):
                with self.assertRaises(InferenceServerException) as error:
                    self._infer(model, tensor)
                self.assertEqual(error.exception.status(), "400")
                self.assertIn(message, error.exception.message())


if __name__ == "__main__":
    unittest.main()
