#!/usr/bin/env python3

# Copyright 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import os
import sys

import gen_manifest
import torch
import torchvision
from check_tensorrt_target import compute_capability, unsupported_target_reason, warn

try:
    import torch_tensorrt
except ImportError:
    warn(
        "torch_tensorrt is not available in this environment. "
        "Skipping Torch-TensorRT model generation."
    )
    sys.exit(0)


def create_resnet50_torchtrt(models_dir, max_batch):
    # The dynamo frontend traces with inputs on the GPU, so the weights and the
    # example input used for the TorchScript export must be there too.
    model = torchvision.models.resnet50(pretrained=True).eval().cuda()
    example_input = torch.rand(1, 3, 224, 224, dtype=torch.float).cuda()

    # torch.export traces with the opt shape and specializes any size-1
    # dimension to a constant, so the opt batch must be at least 2 or it would
    # contradict the dynamic min..max batch range.
    if max_batch < 2:
        raise ValueError(
            "max_batch must be at least 2 for a dynamic batch, got {}".format(max_batch)
        )
    opt_batch = max(2, max_batch // 2)

    # Compile the eager module through the dynamo frontend. Handing it a
    # torch.jit.trace ScriptModule makes Torch-TensorRT call
    # inspect.signature() on a pybind11 builtin, which Python 3.14 rejects.
    trt_gm = torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=[
            torch_tensorrt.Input(
                min_shape=[1, 3, 224, 224],
                opt_shape=[opt_batch, 3, 224, 224],
                max_shape=[max_batch, 3, 224, 224],
                dtype=torch.float,
            )
        ],
        enabled_precisions={torch.float},
        # The C++ runtime puts the engines behind torch.ops.tensorrt ops, which
        # TorchScript can trace and the PyTorch backend can load. Set it
        # explicitly so a missing C++ runtime fails here instead of falling
        # back to the untraceable Python runtime.
        use_python_runtime=False,
    )

    model_name = "resnet50_libtorch"

    model_version = 1
    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    # The PyTorch backend loads TorchScript, but torch_tensorrt.save() no longer
    # offers output_format="torchscript". Trace and save it directly, which is
    # what that option did.
    model_path = model_version_dir + "/model.pt"
    trt_ts = torch.jit.trace(trt_gm, example_input)
    torch.jit.save(trt_ts, model_path)

    # Free the eager model and the in-memory engines first: the reload builds its
    # own engine, and running it at max_batch on top of them can run a smaller
    # GPU out of memory.
    del trt_ts, trt_gm, model, example_input
    torch.cuda.empty_cache()

    # The trace ran at batch 1. Reload the saved model and run it at both ends of
    # the batch range, so a model that lost its dynamic batch dimension fails
    # this job. This process has torch_tensorrt loaded, so it does not show that
    # the PyTorch backend can load the model; the test jobs cover that.
    loaded = torch.jit.load(model_path)
    with torch.no_grad():
        for batch in (1, max_batch):
            output = loaded(torch.rand(batch, 3, 224, 224, device="cuda"))
            if isinstance(output, (list, tuple)):
                output = output[0]
            if tuple(output.shape) != (batch, 1000):
                raise RuntimeError(
                    "{} returned shape {} for batch {}, expected ({}, 1000)".format(
                        model_path, tuple(output.shape), batch, batch
                    )
                )


def create_resnet50_torchtrt_modelconfig(models_dir, max_batch):
    model_name = "resnet50_libtorch"
    config_dir = models_dir + "/" + model_name
    config = """
name: "{}"
backend: "pytorch"
max_batch_size: {}
input [
  {{
    name: "INPUT__0"
    data_type: TYPE_FP32
    format: FORMAT_NCHW
    dims: [ 3, 224, 224 ]
  }}
]
output [
  {{
    name: "OUTPUT__0"
    data_type: TYPE_FP32
    dims: [ 1000 ]
    label_filename: "resnet50_labels.txt"
  }}
]
""".format(
        model_name, max_batch
    )

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    with open(config_dir + "/config.pbtxt", "w") as cfile:
        cfile.write(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models_dir", type=str, required=True, help="Top-level model directory"
    )
    FLAGS, unparsed = parser.parse_known_args()

    # Asked before the weights download and the trace: on a GPU this TensorRT
    # has no kernels for, every one of those is wasted and the compile ends the
    # whole PyTorch stage, which runs under `set -e`.
    reason = unsupported_target_reason()
    if reason:
        capability = compute_capability()
        warn(
            "Skipping Torch-TensorRT model generation on compute capability"
            " {}: {}".format(capability or "unknown", reason)
        )
        sys.exit(0)

    # Fingerprint the tree first, so emit_manifests() below stamps only the
    # models this script creates rather than relabelling every other stage's.
    manifest_baseline = gen_manifest.snapshot_model_dirs(FLAGS.models_dir)

    create_resnet50_torchtrt(FLAGS.models_dir, 128)
    create_resnet50_torchtrt_modelconfig(FLAGS.models_dir, 128)

    # Record what produced these models, beside each config.pbtxt.
    gen_manifest.emit_manifests(FLAGS.models_dir, manifest_baseline)
