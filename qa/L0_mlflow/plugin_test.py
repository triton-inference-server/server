#!/usr/bin/python

# Copyright 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

import mlflow.onnx  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import test_util as tu  # noqa: E402
from mlflow.deployments import get_deploy_client  # noqa: E402


class PluginTest(tu.TestResultCollector):
    def setUp(self):
        self.client_ = get_deploy_client("triton")

    def tearDown(self):
        # mlflow 2 log_model() starts a run when none is active and leaves it
        # open; end it so the next test can start its own run.
        mlflow.end_run()

    def _validate_deployment(self, model_name):
        # create
        self.client_.create_deployment(
            model_name, f"models:/{model_name}/1", flavor="onnx"
        )

        # list
        deployment_list = self.client_.list_deployments()
        self.assertEqual(len(deployment_list), 1)
        self.assertEqual(deployment_list[0]["name"], model_name)

        # get
        deployment = self.client_.get_deployment(model_name)
        self.assertEqual(deployment["name"], model_name)

        # predict
        inputs = {}
        with open("./mlflow-triton-plugin/examples/input.json", "r") as f:
            input_json = json.load(f)
            for key, value in input_json["inputs"].items():
                inputs[key] = np.array(value, dtype=np.float32)

        output = self.client_.predict(model_name, inputs)
        with open("./mlflow-triton-plugin/examples/expected_output.json", "r") as f:
            output_json = json.load(f)
            for key, value in output_json["outputs"].items():
                np.testing.assert_allclose(
                    output["outputs"][key],
                    np.array(value, dtype=np.int32),
                    err_msg="Inference result is not correct",
                )

        # delete
        self.client_.delete_deployment(model_name)

    def test_onnx_flavor(self):
        # Log the ONNX model to MLFlow

        model = onnx.load(
            "./mlflow-triton-plugin/examples/onnx_float32_int32_int32/1/model.onnx"
        )
        # Use a different name to ensure the plugin operates on correct model
        mlflow.onnx.log_model(model, "triton", registered_model_name="onnx_model")

        self._validate_deployment("onnx_model")

    def test_onnx_flavor_with_files(self):
        # Log the ONNX model and additional Triton config file to MLFlow

        model = onnx.load(
            "./mlflow-triton-plugin/examples/onnx_float32_int32_int32/1/model.onnx"
        )
        config_path = (
            "./mlflow-triton-plugin/examples/onnx_float32_int32_int32/config.pbtxt"
        )
        # Save the model and the extra file into one directory, log it as run
        # artifacts and register it. Since mlflow 3, log_model() stores the model
        # apart from the run's artifacts, so a later log_artifact() call would
        # not be part of the registered model.
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_dir = os.path.join(tmp_dir, "triton")
            mlflow.onnx.save_model(model, model_dir)
            shutil.copy(config_path, model_dir)
            with mlflow.start_run() as run:
                mlflow.log_artifacts(model_dir, "triton")
        # Use a different name to ensure the plugin operates on correct model
        mlflow.register_model(
            f"runs:/{run.info.run_id}/triton", "onnx_model_with_files"
        )

        self._validate_deployment("onnx_model_with_files")

        # Check if the additional files are properly copied
        import filecmp

        self.assertTrue(
            filecmp.cmp(config_path, "./models/onnx_model_with_files/config.pbtxt")
        )

    def test_model_name(self):
        EMPTY_MODEL_NAMES = [
            "",
            "     ",
            " ",
            "\n",
            "\t",
            "\r",
            "\v",
            "\f",
        ]
        INVALID_PATH_TRAVERSAL_NAMES = [
            "/opt/sys/",
            "../../etc/passwd",
            "../outside/repo",
            "test_models/../identity_py",
            "..",
        ]
        VALID_MODEL_NAMES = [
            "model123",
            # "model  OAI",   TRI-769: Fix this test case
            "model.version1",
            # "..." and "..my_model" are rejected by mlflow's own model registry
            # since mlflow 3, so they cannot be registered for deployment.
            "model..1",
            "model....1",
        ]

        for model_name in EMPTY_MODEL_NAMES:
            model_uri = f"models:/{model_name}/1"
            with self.assertRaises(Exception) as e:
                self.client_.create_deployment(model_name, model_uri, flavor="onnx")
            self.assertIn(
                "Model name cannot be empty. Please enter a valid name to deploy.",
                str(e.exception),
            )

        for model_name in INVALID_PATH_TRAVERSAL_NAMES:
            model_uri = f"models:/{model_name}/1"
            with self.assertRaises(Exception) as e:
                self.client_.create_deployment(model_name, model_uri, flavor="onnx")
            self.assertIn(
                f"Path traversal is not allowed in model's name: {model_name}",
                str(e.exception),
            )

        for model_name in VALID_MODEL_NAMES:
            model = onnx.load(
                "./mlflow-triton-plugin/examples/onnx_float32_int32_int32/1/model.onnx"
            )

            # Use a different name to ensure the plugin operates on correct model
            mlflow.onnx.log_model(
                model, "triton", registered_model_name=f"{model_name}"
            )

            # Validate deployment functionalities - create, list, get, predict, delete
            self._validate_deployment(model_name)


if __name__ == "__main__":
    unittest.main()
