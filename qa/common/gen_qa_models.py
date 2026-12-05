#!/usr/bin/env python3

# Copyright 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from builtins import range
from typing import List, Tuple

import gen_ensemble_model_utils as emu
import gen_manifest
import numpy as np
from gen_common import (
    create_general_modelconfig,
    np_dtype_bfloat16,
    np_to_model_dtype,
    np_to_onnx_dtype,
    np_to_torch_dtype,
    np_to_trt_dtype,
    openvino_save_model,
    trt_cast_tensor,
    trt_set_dynamic_range,
)

FLAGS = None
np_dtype_string = np.dtype(object)

_color_blue = "\033[94m"
_color_cyan = "\033[36m"
_color_green = "\033[32m"
_color_magenta = "\033[35m"
_color_red = "\033[31m"
_color_reset = "\033[0m"
_color_yellow = "\033[33m"


def create_plan_dynamic_rf_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap,
    min_dim,
    max_dim,
):
    trt_input_dtype = np_to_trt_dtype(input_dtype)
    trt_output0_dtype = np_to_trt_dtype(output0_dtype)
    trt_output1_dtype = np_to_trt_dtype(output1_dtype)
    trt_memory_format = trt.TensorFormat.LINEAR

    # Create the model
    TRT_LOGGER = (
        trt.Logger(trt.Logger.INFO)
        if os.environ.get("TRT_VERBOSE") != "1"
        else trt.Logger(trt.Logger.VERBOSE)
    )
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    if max_batch == 0:
        input_with_batchsize = [i for i in input_shape]
    else:
        input_with_batchsize = [-1] + [i for i in input_shape]

    in0 = network.add_input("INPUT0", trt_input_dtype, input_with_batchsize)
    in1 = network.add_input("INPUT1", trt_input_dtype, input_with_batchsize)

    # TRT uint8 cannot be used to represent quantized floating-point value yet
    # uint8 must be converted to float16 or float32 before any operation
    # FIXME: Remove support check when jetson supports TRT 8.5 (DLIS-4256)
    if tu.support_trt_uint8():
        if trt_input_dtype == trt.uint8:
            # TensorRT 11 removed set_output_type on identity layers; the
            # equivalent on TRT 8.5+ is add_cast.
            in0_cast = trt_cast_tensor(network, in0, trt.float32)
            in0 = in0_cast.get_output(0)
            in1_cast = trt_cast_tensor(network, in1, trt.float32)
            in1 = in1_cast.get_output(0)

    add = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUM)
    sub = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUB)
    out0 = add if not swap else sub
    out1 = sub if not swap else add

    # TRT 11 strongly-typed networks: ITensor.dtype setter no longer coerces
    # output dtype, so insert an explicit cast whenever the elementwise op's
    # natural output dtype differs from the declared output dtype. Covers
    # both float<->float and uint8 cases.
    if out0.get_output(0).dtype != trt_output0_dtype:
        out0 = trt_cast_tensor(network, out0.get_output(0), trt_output0_dtype)
    if out1.get_output(0).dtype != trt_output1_dtype:
        out1 = trt_cast_tensor(network, out1.get_output(0), trt_output1_dtype)

    out0.get_output(0).name = "OUTPUT0"
    out1.get_output(0).name = "OUTPUT1"
    network.mark_output(out0.get_output(0))
    network.mark_output(out1.get_output(0))

    in0.allowed_formats = 1 << int(trt_memory_format)
    in1.allowed_formats = 1 << int(trt_memory_format)
    out0.get_output(0).allowed_formats = 1 << int(trt_memory_format)
    out1.get_output(0).allowed_formats = 1 << int(trt_memory_format)

    if trt_input_dtype == trt.int8:
        trt_set_dynamic_range(in0, -128.0, 127.0)
        trt_set_dynamic_range(in1, -128.0, 127.0)
    if trt_output0_dtype == trt.int8:
        trt_set_dynamic_range(out0.get_output(0), -128.0, 127.0)
    if trt_output1_dtype == trt.int8:
        trt_set_dynamic_range(out1.get_output(0), -128.0, 127.0)
    min_shape = []
    opt_shape = []
    max_shape = []
    if max_batch != 0:
        min_shape = min_shape + [1]
        opt_shape = opt_shape + [max(1, max_batch)]
        max_shape = max_shape + [max(1, max_batch)]
    for i in input_shape:
        if i == -1:
            min_shape = min_shape + [min_dim]
            opt_shape = opt_shape + [int((max_dim + min_dim) / 2)]
            max_shape = max_shape + [max_dim]
        else:
            min_shape = min_shape + [i]
            opt_shape = opt_shape + [i]
            max_shape = max_shape + [i]

    profile = builder.create_optimization_profile()
    profile.set_shape("INPUT0", min_shape, opt_shape, max_shape)
    profile.set_shape("INPUT1", min_shape, opt_shape, max_shape)

    # TensorRT 11 removed PREFER_PRECISION_CONSTRAINTS / INT8 / FP16
    # BuilderFlags (strongly-typed networks). Older TRT still has them.
    flags = 0
    if hasattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
        flags |= 1 << int(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    if hasattr(trt.BuilderFlag, "REJECT_EMPTY_ALGORITHMS"):
        flags |= 1 << int(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)

    datatype_set = set([trt_input_dtype, trt_output0_dtype, trt_output1_dtype])
    for dt in datatype_set:
        if dt == trt.int8 and hasattr(trt.BuilderFlag, "INT8"):
            flags |= 1 << int(trt.BuilderFlag.INT8)
        elif dt == trt.float16 and hasattr(trt.BuilderFlag, "FP16"):
            flags |= 1 << int(trt.BuilderFlag.FP16)
    config = builder.create_builder_config()
    config.flags = flags
    config.add_optimization_profile(profile)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)
    try:
        engine_bytes = builder.build_serialized_network(network, config)
    except AttributeError:
        engine = builder.build_engine(network, config)
        engine_bytes = engine.serialize()
        del engine

    # Use a different model name for different kinds of models
    model_name = tu.get_model_name(
        "plan_nobatch" if max_batch == 0 else "plan",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    if min_dim != 1 or max_dim != 32:
        model_name = "{}-{}-{}".format(model_name, min_dim, max_dim)

    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    with open(model_version_dir + "/model.plan", "wb") as f:
        f.write(engine_bytes)


def create_plan_dynamic_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap,
    min_dim,
    max_dim,
):
    trt_input_dtype = np_to_trt_dtype(input_dtype)

    # Create the model
    TRT_LOGGER = (
        trt.Logger(trt.Logger.INFO)
        if os.environ.get("TRT_VERBOSE") != "1"
        else trt.Logger(trt.Logger.VERBOSE)
    )
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    if max_batch == 0:
        input_with_batchsize = [i for i in input_shape]
    else:
        input_with_batchsize = [-1] + [i for i in input_shape]

    in0 = network.add_input("INPUT0", trt_input_dtype, input_with_batchsize)
    in1 = network.add_input("INPUT1", trt_input_dtype, input_with_batchsize)
    add = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUM)
    sub = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUB)

    out0 = add if not swap else sub
    out1 = sub if not swap else add

    out0.get_output(0).name = "OUTPUT0"
    out1.get_output(0).name = "OUTPUT1"
    network.mark_output(out0.get_output(0))
    network.mark_output(out1.get_output(0))

    min_shape = []
    opt_shape = []
    max_shape = []
    for i in input_shape:
        if i == -1:
            min_shape = min_shape + [min_dim]
            opt_shape = opt_shape + [int((max_dim + min_dim) / 2)]
            max_shape = max_shape + [max_dim]
        else:
            min_shape = min_shape + [i]
            opt_shape = opt_shape + [i]
            max_shape = max_shape + [i]

    config = builder.create_builder_config()
    # create multiple profiles with same shape for testing
    # with decreasing batch sizes
    profile = []
    for i in range(4):
        profile.append(builder.create_optimization_profile())
        if max_batch == 0:
            profile[i].set_shape("INPUT0", min_shape, opt_shape, max_shape)
            profile[i].set_shape("INPUT1", min_shape, opt_shape, max_shape)
        else:
            bs = [max_batch - i if max_batch > i else 1]
            opt_bs = [1 + i if 1 + i < max_batch - 1 else max_batch - 1]
            # Hardcoded 'max_shape[0] += 1' in default profile for
            # L0_trt_dynamic_shape, to differentiate whether default profile
            # is used if no profile is specified
            max_shape_override = max_shape
            if i == 0 and (min_dim == 1 and max_dim == 32):
                max_shape_override[0] += 1

            profile[i].set_shape(
                "INPUT0", [1] + min_shape, opt_bs + opt_shape, bs + max_shape_override
            )
            profile[i].set_shape(
                "INPUT1", [1] + min_shape, opt_bs + opt_shape, bs + max_shape_override
            )
        config.add_optimization_profile(profile[i])
    # some profiles with non-one min shape for first dim to test autofiller
    for i in range(2):
        profile.append(builder.create_optimization_profile())
        if max_batch == 0:
            profile[i + 4].set_shape("INPUT0", min_shape, opt_shape, max_shape)
            profile[i + 4].set_shape("INPUT1", min_shape, opt_shape, max_shape)
        else:
            profile[i + 4].set_shape(
                "INPUT0", [5 + i] + min_shape, [6] + opt_shape, [max_batch] + max_shape
            )
            profile[i + 4].set_shape(
                "INPUT1", [5 + i] + min_shape, [6] + opt_shape, [max_batch] + max_shape
            )
        config.add_optimization_profile(profile[i + 4])
    # Will repeat another profile with same min and max shapes as the first profile to test non-zero profile
    # for infer_variable test.
    profile.append(builder.create_optimization_profile())
    if max_batch == 0:
        profile[6].set_shape("INPUT0", min_shape, opt_shape, max_shape)
        profile[6].set_shape("INPUT1", min_shape, opt_shape, max_shape)
    else:
        profile[6].set_shape(
            "INPUT0", [1] + min_shape, [1] + opt_shape, [max_batch] + max_shape
        )
        profile[6].set_shape(
            "INPUT1", [1] + min_shape, [1] + opt_shape, [max_batch] + max_shape
        )
    config.add_optimization_profile(profile[6])

    # Will add some profiles with static shapes to test the cases where min_shape=opt_shape=max_shape
    for i in range(3):
        profile.append(builder.create_optimization_profile())
        if max_batch == 0:
            static_shape = max_shape
            profile[7 + i].set_shape("INPUT0", static_shape, static_shape, static_shape)
            profile[7 + i].set_shape("INPUT1", static_shape, static_shape, static_shape)
        else:
            # Skipping alternate batch sizes for testing unsupported batches in L0_trt_dynamic_shape.
            full_static_shape = [1 + (2 * i)] + max_shape
            profile[7 + i].set_shape(
                "INPUT0", full_static_shape, full_static_shape, full_static_shape
            )
            profile[7 + i].set_shape(
                "INPUT1", full_static_shape, full_static_shape, full_static_shape
            )
        config.add_optimization_profile(profile[7 + i])

    # Add profiles where each profile supports a specific batch size
    if max_batch != 0:
        for i in range(max_batch):
            profile.append(builder.create_optimization_profile())
            profile[10 + i].set_shape(
                "INPUT0", [1 + i] + min_shape, [1 + i] + opt_shape, [1 + i] + max_shape
            )
            profile[10 + i].set_shape(
                "INPUT1", [1 + i] + min_shape, [1 + i] + opt_shape, [1 + i] + max_shape
            )
            config.add_optimization_profile(profile[10 + i])

    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)
    try:
        engine_bytes = builder.build_serialized_network(network, config)
    except AttributeError:
        engine = builder.build_engine(network, config)
        engine_bytes = engine.serialize()
        del engine

    # Use a different model name for different kinds of models
    model_name = tu.get_model_name(
        "plan_nobatch" if max_batch == 0 else "plan",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating model {model_name}{_color_reset}")
    if min_dim != 1 or max_dim != 32:
        model_name = "{}-{}-{}".format(model_name, min_dim, max_dim)

    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    with open(model_version_dir + "/model.plan", "wb") as f:
        f.write(engine_bytes)


def create_plan_fixed_rf_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap,
):
    trt_input_dtype = np_to_trt_dtype(input_dtype)
    trt_output0_dtype = np_to_trt_dtype(output0_dtype)
    trt_output1_dtype = np_to_trt_dtype(output1_dtype)
    trt_memory_format = trt.TensorFormat.LINEAR

    # Create the model
    TRT_LOGGER = (
        trt.Logger(trt.Logger.INFO)
        if os.environ.get("TRT_VERBOSE") != "1"
        else trt.Logger(trt.Logger.VERBOSE)
    )
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    if max_batch == 0:
        input_with_batchsize = [i for i in input_shape]
    else:
        input_with_batchsize = [-1] + [i for i in input_shape]

    in0 = network.add_input("INPUT0", trt_input_dtype, input_with_batchsize)
    in1 = network.add_input("INPUT1", trt_input_dtype, input_with_batchsize)
    add = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUM)
    sub = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUB)

    out0 = add if not swap else sub
    out1 = sub if not swap else add

    # TRT 11 strongly-typed networks: ITensor.dtype setter no longer coerces
    # output dtype, so insert an explicit cast whenever the elementwise op's
    # natural output dtype differs from the declared output dtype.
    if out0.get_output(0).dtype != trt_output0_dtype:
        out0 = trt_cast_tensor(network, out0.get_output(0), trt_output0_dtype)
    if out1.get_output(0).dtype != trt_output1_dtype:
        out1 = trt_cast_tensor(network, out1.get_output(0), trt_output1_dtype)

    out0.get_output(0).name = "OUTPUT0"
    out1.get_output(0).name = "OUTPUT1"
    network.mark_output(out0.get_output(0))
    network.mark_output(out1.get_output(0))

    in0.allowed_formats = 1 << int(trt_memory_format)
    in1.allowed_formats = 1 << int(trt_memory_format)
    out0.get_output(0).allowed_formats = 1 << int(trt_memory_format)
    out1.get_output(0).allowed_formats = 1 << int(trt_memory_format)

    if trt_input_dtype == trt.int8:
        trt_set_dynamic_range(in0, -128.0, 127.0)
        trt_set_dynamic_range(in1, -128.0, 127.0)
    if trt_output0_dtype == trt.int8:
        trt_set_dynamic_range(out0.get_output(0), -128.0, 127.0)
    if trt_output1_dtype == trt.int8:
        trt_set_dynamic_range(out1.get_output(0), -128.0, 127.0)
    config = builder.create_builder_config()

    min_shape = []
    opt_shape = []
    max_shape = []
    if max_batch != 0:
        min_shape = min_shape + [1]
        opt_shape = opt_shape + [max(1, max_batch)]
        max_shape = max_shape + [max(1, max_batch)]
    for i in input_shape:
        min_shape = min_shape + [i]
        opt_shape = opt_shape + [i]
        max_shape = max_shape + [i]

    profile = builder.create_optimization_profile()
    profile.set_shape("INPUT0", min_shape, opt_shape, max_shape)
    profile.set_shape("INPUT1", min_shape, opt_shape, max_shape)

    # TensorRT 11 removed PREFER_PRECISION_CONSTRAINTS / INT8 / FP16
    # BuilderFlags (strongly-typed networks). Older TRT still has them.
    flags = 0
    if hasattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
        flags |= 1 << int(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    if hasattr(trt.BuilderFlag, "REJECT_EMPTY_ALGORITHMS"):
        flags |= 1 << int(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)

    datatype_set = set([trt_input_dtype, trt_output0_dtype, trt_output1_dtype])
    for dt in datatype_set:
        if dt == trt.int8 and hasattr(trt.BuilderFlag, "INT8"):
            flags |= 1 << int(trt.BuilderFlag.INT8)
        elif dt == trt.float16 and hasattr(trt.BuilderFlag, "FP16"):
            flags |= 1 << int(trt.BuilderFlag.FP16)

    config = builder.create_builder_config()
    config.flags = flags
    config.add_optimization_profile(profile)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)

    try:
        engine_bytes = builder.build_serialized_network(network, config)
    except AttributeError:
        engine = builder.build_engine(network, config)
        engine_bytes = engine.serialize()
        del engine

    model_name = tu.get_model_name(
        "plan_nobatch" if max_batch == 0 else "plan",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating model {model_name}{_color_reset}")
    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    with open(model_version_dir + "/model.plan", "wb") as f:
        f.write(engine_bytes)


def create_plan_fixed_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap,
):
    trt_input_dtype = np_to_trt_dtype(input_dtype)

    # Create the model
    TRT_LOGGER = (
        trt.Logger(trt.Logger.INFO)
        if os.environ.get("TRT_VERBOSE") != "1"
        else trt.Logger(trt.Logger.VERBOSE)
    )
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network()
    if max_batch == 0:
        input_with_batchsize = [i for i in input_shape]
    else:
        input_with_batchsize = [-1] + [i for i in input_shape]

    in0 = network.add_input("INPUT0", trt_input_dtype, input_with_batchsize)
    in1 = network.add_input("INPUT1", trt_input_dtype, input_with_batchsize)
    add = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUM)
    sub = network.add_elementwise(in0, in1, trt.ElementWiseOperation.SUB)

    out0 = add if not swap else sub
    out1 = sub if not swap else add

    out0.get_output(0).name = "OUTPUT0"
    out1.get_output(0).name = "OUTPUT1"
    network.mark_output(out0.get_output(0))
    network.mark_output(out1.get_output(0))

    config = builder.create_builder_config()

    min_shape = []
    opt_shape = []
    max_shape = []
    if max_batch != 0:
        min_shape = min_shape + [1]
        opt_shape = opt_shape + [max(1, max_batch)]
        max_shape = max_shape + [max(1, max_batch)]
    for i in input_shape:
        min_shape = min_shape + [i]
        opt_shape = opt_shape + [i]
        max_shape = max_shape + [i]

    profile = builder.create_optimization_profile()
    profile.set_shape("INPUT0", min_shape, opt_shape, max_shape)
    profile.set_shape("INPUT1", min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)
    try:
        engine_bytes = builder.build_serialized_network(network, config)
    except AttributeError:
        engine = builder.build_engine(network, config)
        engine_bytes = engine.serialize()
        del engine
    del network

    model_name = tu.get_model_name(
        "plan_nobatch" if max_batch == 0 else "plan",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating model {model_name}{_color_reset}")
    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    with open(model_version_dir + "/model.plan", "wb") as f:
        f.write(engine_bytes)


def create_plan_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap=False,
    min_dim=1,
    max_dim=32,
):
    if not tu.validate_for_trt_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
    ):
        return

    if (
        input_dtype == np.uint8
        or output0_dtype == np.uint8
        or output1_dtype == np.uint8
    ):
        # TRT uint8 cannot be used to represent quantized floating-point value yet
        create_plan_dynamic_rf_modelfile(
            models_dir,
            max_batch,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            swap,
            min_dim,
            max_dim,
        )

    elif (
        input_dtype != np.float32
        or output0_dtype != np.float32
        or output1_dtype != np.float32
    ):
        if (
            not tu.shape_is_fixed(input_shape)
            or not tu.shape_is_fixed(output0_shape)
            or not tu.shape_is_fixed(output1_shape)
        ):
            create_plan_dynamic_rf_modelfile(
                models_dir,
                max_batch,
                model_version,
                input_shape,
                output0_shape,
                output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
                swap,
                min_dim,
                max_dim,
            )
        else:
            create_plan_fixed_rf_modelfile(
                models_dir,
                max_batch,
                model_version,
                input_shape,
                output0_shape,
                output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
                swap,
            )

    else:
        if (
            not tu.shape_is_fixed(input_shape)
            or not tu.shape_is_fixed(output0_shape)
            or not tu.shape_is_fixed(output1_shape)
        ):
            create_plan_dynamic_modelfile(
                models_dir,
                max_batch,
                model_version,
                input_shape,
                output0_shape,
                output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
                swap,
                min_dim,
                max_dim,
            )
        else:
            create_plan_fixed_modelfile(
                models_dir,
                max_batch,
                model_version,
                input_shape,
                output0_shape,
                output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
                swap,
            )


def create_plan_modelconfig(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    output0_label_cnt,
    version_policy,
    min_dim=1,
    max_dim=32,
):
    if not tu.validate_for_trt_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
    ):
        return

    # Unpack version policy
    version_policy_str = "{ latest { num_versions: 1 }}"
    if version_policy is not None:
        type, val = version_policy
        if type == "latest":
            version_policy_str = "{{ latest {{ num_versions: {} }}}}".format(val)
        elif type == "specific":
            version_policy_str = "{{ specific {{ versions: {} }}}}".format(val)
        else:
            version_policy_str = "{ all { }}"

    # Use a different model name for different kinds of models
    model_name = tu.get_model_name(
        "plan_nobatch" if max_batch == 0 else "plan",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating config for {model_name}{_color_reset}")
    if min_dim != 1 or max_dim != 32:
        model_name = "{}-{}-{}".format(model_name, min_dim, max_dim)

    config_dir = models_dir + "/" + model_name
    if -1 in input_shape:
        # Selects the sixth profile for FP32 datatype
        # Note the min and max shapes of first and sixth
        # profile are identical.
        profile_index = 6 if input_dtype == np.float32 else 0
        config = """
name: "{}"
platform: "tensorrt_plan"
max_batch_size: {}
version_policy: {}
input [
  {{
    name: "INPUT0"
    data_type: {}
    dims: [ {} ]
  }},
  {{
    name: "INPUT1"
    data_type: {}
    dims: [ {} ]
  }}
]
output [
  {{
    name: "OUTPUT0"
    data_type: {}
    dims: [ {} ]
    label_filename: "output0_labels.txt"
   }},
  {{
    name: "OUTPUT1"
    data_type: {}
    dims: [ {} ]
  }}
]
instance_group [
  {{
      profile:"{}"
  }}
]
""".format(
            model_name,
            max_batch,
            version_policy_str,
            np_to_model_dtype(input_dtype),
            tu.shape_to_dims_str(input_shape),
            np_to_model_dtype(input_dtype),
            tu.shape_to_dims_str(input_shape),
            np_to_model_dtype(output0_dtype),
            tu.shape_to_dims_str(output0_shape),
            np_to_model_dtype(output1_dtype),
            tu.shape_to_dims_str(output1_shape),
            profile_index,
        )
    else:
        config = """
name: "{}"
platform: "tensorrt_plan"
max_batch_size: {}
version_policy: {}
input [
  {{
    name: "INPUT0"
    data_type: {}
    dims: [ {} ]
  }},
  {{
    name: "INPUT1"
    data_type: {}
    dims: [ {} ]
  }}
]
output [
  {{
    name: "OUTPUT0"
    data_type: {}
    dims: [ {} ]
    label_filename: "output0_labels.txt"
   }},
  {{
    name: "OUTPUT1"
    data_type: {}
    dims: [ {} ]
  }}
]
""".format(
            model_name,
            max_batch,
            version_policy_str,
            np_to_model_dtype(input_dtype),
            tu.shape_to_dims_str(input_shape),
            np_to_model_dtype(input_dtype),
            tu.shape_to_dims_str(input_shape),
            np_to_model_dtype(output0_dtype),
            tu.shape_to_dims_str(output0_shape),
            np_to_model_dtype(output1_dtype),
            tu.shape_to_dims_str(output1_shape),
        )

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    with open(config_dir + "/config.pbtxt", "w") as cfile:
        cfile.write(config)

    with open(config_dir + "/output0_labels.txt", "w") as lfile:
        for label_idx in range(output0_label_cnt):
            lfile.write("label" + str(label_idx) + "\n")


def create_onnx_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap=False,
):
    if not tu.validate_for_onnx_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
    ):
        return

    onnx_input_dtype = np_to_onnx_dtype(input_dtype)
    onnx_output0_dtype = np_to_onnx_dtype(output0_dtype)
    onnx_output1_dtype = np_to_onnx_dtype(output1_dtype)

    onnx_input_shape, idx = tu.shape_to_onnx_shape(input_shape, 0)
    onnx_output0_shape, idx = tu.shape_to_onnx_shape(input_shape, idx)
    onnx_output1_shape, idx = tu.shape_to_onnx_shape(input_shape, idx)

    # Create the model
    model_name = tu.get_model_name(
        "onnx_nobatch" if max_batch == 0 else "onnx",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating model {model_name}{_color_reset}")
    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    batch_dim = [] if max_batch == 0 else [None]

    in0 = onnx.helper.make_tensor_value_info(
        "INPUT0", onnx_input_dtype, batch_dim + onnx_input_shape
    )
    in1 = onnx.helper.make_tensor_value_info(
        "INPUT1", onnx_input_dtype, batch_dim + onnx_input_shape
    )

    out0 = onnx.helper.make_tensor_value_info(
        "OUTPUT0", onnx_output0_dtype, batch_dim + onnx_output0_shape
    )
    out1 = onnx.helper.make_tensor_value_info(
        "OUTPUT1", onnx_output1_dtype, batch_dim + onnx_output1_shape
    )

    internal_in0 = onnx.helper.make_node("Identity", ["INPUT0"], ["_INPUT0"])
    internal_in1 = onnx.helper.make_node("Identity", ["INPUT1"], ["_INPUT1"])

    # cast int8, int16 input to higher precision int as Onnx Add/Sub operator doesn't support those type
    # Also casting String data type to int32
    if (
        (onnx_input_dtype == onnx.TensorProto.INT8)
        or (onnx_input_dtype == onnx.TensorProto.INT16)
        or (onnx_input_dtype == onnx.TensorProto.STRING)
    ):
        internal_in0 = onnx.helper.make_node(
            "Cast", ["INPUT0"], ["_INPUT0"], to=onnx.TensorProto.INT32
        )
        internal_in1 = onnx.helper.make_node(
            "Cast", ["INPUT1"], ["_INPUT1"], to=onnx.TensorProto.INT32
        )

    add = onnx.helper.make_node(
        "Add", ["_INPUT0", "_INPUT1"], ["CAST0" if not swap else "CAST1"]
    )
    sub = onnx.helper.make_node(
        "Sub", ["_INPUT0", "_INPUT1"], ["CAST1" if not swap else "CAST0"]
    )
    cast0 = onnx.helper.make_node("Cast", ["CAST0"], ["OUTPUT0"], to=onnx_output0_dtype)
    cast1 = onnx.helper.make_node("Cast", ["CAST1"], ["OUTPUT1"], to=onnx_output1_dtype)

    # Avoid cast from float16 to float16
    # (bug in Onnx Runtime, cast from float16 to float16 will become cast from float16 to float32)
    if onnx_input_dtype == onnx.TensorProto.FLOAT16:
        if onnx_output0_dtype == onnx_input_dtype:
            cast0 = onnx.helper.make_node("Identity", ["CAST0"], ["OUTPUT0"])
        if onnx_output1_dtype == onnx_input_dtype:
            cast1 = onnx.helper.make_node("Identity", ["CAST1"], ["OUTPUT1"])

    onnx_nodes = [internal_in0, internal_in1, add, sub, cast0, cast1]
    onnx_inputs = [in0, in1]
    onnx_outputs = [out0, out1]

    graph_proto = onnx.helper.make_graph(
        onnx_nodes, model_name, onnx_inputs, onnx_outputs
    )
    if FLAGS.onnx_opset > 0:
        model_opset = onnx.helper.make_operatorsetid("", FLAGS.onnx_opset)
        model_def = onnx.helper.make_model(
            graph_proto, producer_name="triton", opset_imports=[model_opset]
        )
    else:
        model_def = onnx.helper.make_model(graph_proto, producer_name="triton")

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    onnx.save(model_def, model_version_dir + "/model.onnx")


def create_onnx_modelconfig(
    models_dir,
    max_batch,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    output0_label_cnt,
    version_policy,
):
    if not tu.validate_for_onnx_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
    ):
        return

    # Use a different model name for the non-batching variant
    model_name = tu.get_model_name(
        "onnx_nobatch" if max_batch == 0 else "onnx",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )

    print(f"{_color_green}Creating config for {model_name}{_color_reset}")

    config_dir = models_dir + "/" + model_name

    # enough for all backends to use
    config = create_general_modelconfig(
        model_name,
        "onnxruntime_onnx",
        max_batch,
        emu.repeat(input_dtype, 2),
        emu.repeat(input_shape, 2),
        emu.repeat(None, 2),
        [output0_dtype, output1_dtype],
        [output0_shape, output1_shape],
        emu.repeat(None, 2),
        ["output0_labels.txt", None],
        version_policy=version_policy,
        force_tensor_number_suffix=True,
    )

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    with open(config_dir + "/config.pbtxt", "w") as file:
        file.write(config)

    with open(config_dir + "/output0_labels.txt", "w") as file:
        for label_idx in range(output0_label_cnt):
            file.write("label" + str(label_idx) + "\n")


def create_libtorch_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap=False,
):
    if not tu.validate_for_libtorch_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
        input_shape,
        output0_shape,
        output1_shape,
        max_batch,
    ):
        return

    torch_output0_dtype = np_to_torch_dtype(output0_dtype)
    torch_output1_dtype = np_to_torch_dtype(output1_dtype)

    model_name = tu.get_model_name(
        "libtorch_nobatch" if max_batch == 0 else "libtorch",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )

    print(f"{_color_green}Creating model {model_name}{_color_reset}")

    # handle for -1 (when variable) since can't create tensor with shape of [-1]
    input_shape = [abs(ips) for ips in input_shape]

    # Create the model
    if (
        (input_dtype == np_dtype_string)
        and (output0_dtype != np_dtype_string)
        and (output1_dtype != np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(self, INPUT0: List[str], INPUT1: List[str]):
                input0_int = torch.tensor([int(i) for i in INPUT0])
                input1_int = torch.tensor([int(i) for i in INPUT1])
                op0 = (
                    input0_int + input1_int
                    if not self.swap
                    else input0_int - input1_int
                )
                op1 = (
                    input0_int - input1_int
                    if not self.swap
                    else input0_int + input1_int
                )
                return op0.to(self.output0_dtype), op1.to(self.output1_dtype)

    elif (
        (input_dtype == np_dtype_string)
        and (output0_dtype == np_dtype_string)
        and (output1_dtype == np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(
                self, INPUT0: List[str], INPUT1: List[str]
            ) -> Tuple[List[str], List[str]]:
                input0_int = torch.tensor([int(i) for i in INPUT0])
                input1_int = torch.tensor([int(i) for i in INPUT1])
                op0 = [
                    str(i.item())
                    for i in (
                        input0_int + input1_int
                        if not self.swap
                        else input0_int - input1_int
                    )
                ]
                op1 = [
                    str(i.item())
                    for i in (
                        input0_int - input1_int
                        if not self.swap
                        else input0_int + input1_int
                    )
                ]
                return op0, op1

    elif (
        (input_dtype == np_dtype_string)
        and (output0_dtype == np_dtype_string)
        and (output1_dtype != np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(
                self, INPUT0: List[str], INPUT1: List[str]
            ) -> Tuple[List[str], torch.Tensor]:
                input0_int = torch.tensor([int(i) for i in INPUT0])
                input1_int = torch.tensor([int(i) for i in INPUT1])
                op0 = [
                    str(i.item())
                    for i in (
                        input0_int + input1_int
                        if not self.swap
                        else input0_int - input1_int
                    )
                ]
                op1 = (
                    input0_int - input1_int
                    if not self.swap
                    else input0_int + input1_int
                ).to(self.output1_dtype)
                return op0, op1

    elif (
        (input_dtype == np_dtype_string)
        and (output0_dtype != np_dtype_string)
        and (output1_dtype == np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(
                self, INPUT0: List[str], INPUT1: List[str]
            ) -> Tuple[torch.Tensor, List[str]]:
                input0_int = torch.tensor([int(i) for i in INPUT0])
                input1_int = torch.tensor([int(i) for i in INPUT1])
                op0 = (
                    input0_int + input1_int
                    if not self.swap
                    else input0_int - input1_int
                ).to(self.output0_dtype)
                op1 = [
                    str(i.item())
                    for i in (
                        input0_int - input1_int
                        if not self.swap
                        else input0_int + input1_int
                    )
                ]
                return op0, op1

    elif (
        (input_dtype != np_dtype_string)
        and (output0_dtype == np_dtype_string)
        and (output1_dtype == np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(self, INPUT0, INPUT1) -> Tuple[List[str], List[str]]:
                op0 = [
                    str(i.item())
                    for i in (INPUT0 + INPUT1 if not self.swap else INPUT0 - INPUT1)
                ]
                op1 = [
                    str(i.item())
                    for i in (INPUT0 - INPUT1 if not self.swap else INPUT0 + INPUT1)
                ]
                return op0, op1

    elif (
        (input_dtype != np_dtype_string)
        and (output0_dtype != np_dtype_string)
        and (output1_dtype == np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(self, INPUT0, INPUT1) -> Tuple[torch.Tensor, List[str]]:
                op0 = (INPUT0 + INPUT1 if not self.swap else INPUT0 - INPUT1).to(
                    self.output0_dtype
                )
                op1 = [
                    str(i.item())
                    for i in (INPUT0 - INPUT1 if not self.swap else INPUT0 + INPUT1)
                ]
                return op0, op1

    elif (
        (input_dtype != np_dtype_string)
        and (output0_dtype == np_dtype_string)
        and (output1_dtype != np_dtype_string)
    ):

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(self, INPUT0, INPUT1) -> Tuple[List[str], torch.Tensor]:
                op0 = [
                    str(i.item())
                    for i in (INPUT0 + INPUT1 if not self.swap else INPUT0 - INPUT1)
                ]
                op1 = (INPUT0 - INPUT1 if not self.swap else INPUT0 + INPUT1).to(
                    self.output1_dtype
                )
                return op0, op1

    else:

        class AddSubNet(nn.Module):
            def __init__(self, *args):
                self.output0_dtype = args[0][0]
                self.output1_dtype = args[0][1]
                self.swap = args[0][2]
                super(AddSubNet, self).__init__()

            def forward(self, INPUT0, INPUT1):
                op0 = (INPUT0 + INPUT1 if not self.swap else INPUT0 - INPUT1).to(
                    self.output0_dtype
                )
                op1 = (INPUT0 - INPUT1 if not self.swap else INPUT0 + INPUT1).to(
                    self.output1_dtype
                )
                return op0, op1

    addSubModel = AddSubNet((torch_output0_dtype, torch_output1_dtype, swap))
    traced = torch.jit.script(addSubModel)

    model_version_dir = f"{models_dir}/{model_name}/{model_version}"

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    traced.save(f"{model_version_dir}/model.pt")


def generate_torch_aoti_sample_inputs(
    input_shape,
    input_dtype,
    device,
):
    # handle for -1 (when variable) since can't create tensor with shape of [-1]
    input_shape = [abs(ips) for ips in input_shape]

    np_to_torch_dtype = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np_dtype_bfloat16: torch.bfloat16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.uint8: torch.uint8,
        np.uint16: torch.uint16,
        np.uint32: torch.uint32,
        np.uint64: torch.uint64,
    }

    if input_dtype not in np_to_torch_dtype:
        print(
            f"{_color_yellow}warning: dtype {input_dtype} is unsupported; falling back to torch.int32{_color_reset}"
        )
        input_dtype = np.int32

    input0 = torch.zeros(
        input_shape, dtype=np_to_torch_dtype[input_dtype], device=device
    )
    input1 = torch.zeros(
        input_shape, dtype=np_to_torch_dtype[input_dtype], device=device
    )

    return (input0, input1)


def np_to_dtype(np_dtype):
    if np_dtype == np.int8:
        return torch.int8
    elif np_dtype == np.int16:
        return torch.int16
    elif np_dtype == np.int32:
        return torch.int32
    elif np_dtype == np.int64:
        return torch.int64
    elif np_dtype == np.float16:
        return torch.float16
    elif np_dtype == np_dtype_bfloat16:
        return torch.bfloat16
    elif np_dtype == np.float32:
        return torch.float32
    elif np_dtype == np.float64:
        return torch.float64
    elif np_dtype == np.uint8:
        return torch.uint8
    elif np_dtype == np.uint16:
        return torch.uint16
    elif np_dtype == np.uint32:
        return torch.uint32
    elif np_dtype == np.uint64:
        return torch.uint64
    else:
        print(
            f"{_color_yellow}warning: dtype {np_dtype} is unsupported; falling back to torch.int32{_color_reset}"
        )
        return torch.int32


def create_torch_aoti_model_file(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    input_dtype,
    output_dtype,
    swap=False,
):
    model_name = tu.get_model_name(
        "torch_aoti",
        input_dtype,
        output_dtype,
        None,
    )

    # AOTI compiles tensor operations and does not support string (object) dtype
    if input_dtype == np_dtype_string or output_dtype == np_dtype_string:
        print(
            f"{_color_yellow}warning: Skipping AOTI model {model_name}: "
            f"string/object dtype is not supported for AOTI compilation{_color_reset}"
        )
        return False

    model_version_dir = os.path.join(models_dir, model_name, str(model_version))

    print(f"{_color_green}Creating model {model_name}{_color_reset}")

    torch_input_dtype: torch.dtype = np_to_dtype(input_dtype)
    torch_output_dtype: torch.dtype = np_to_dtype(output_dtype)

    print(f"{model_name}({torch_input_dtype}) -> {torch_output_dtype}")

    # handle for -1 (when variable) since can't create tensor with shape of [-1]
    input_shape = [abs(ips) for ips in input_shape]

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    class AddSubNet(nn.Module):
        def __init__(
            self,
            swap: bool,
            input_dtype: torch.dtype,
            output_dtype: torch.dtype,
        ) -> None:
            self.swap = swap
            self.input_dtype = input_dtype
            self.output_dtype = output_dtype
            super(AddSubNet, self).__init__()

        def forward(self, INPUT0: torch.Tensor, INPUT1: torch.Tensor) -> torch.Tensor:
            if INPUT0.dtype != self.input_dtype:
                raise TypeError(
                    f"INPUT0 expected {self.input_dtype} vs. actual {INPUT0.dtype} type."
                )
            if INPUT1.dtype != self.input_dtype:
                raise TypeError(
                    f"INPUT1 expected {self.input_dtype} vs. actual {INPUT1.dtype} type."
                )
            return (INPUT0 - INPUT1 if self.swap else INPUT0 + INPUT1).to(
                self.output_dtype,
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AddSubNet(swap, torch_input_dtype, torch_output_dtype)
    model.to(device)
    model = model.eval()

    # When batching is enabled, the AOTI artifact must be compiled with a
    # dynamic first (batch) dimension. Otherwise the compiled model specializes
    # to a static shape and rejects any batch size other than the one used at
    # export time. We export with a representative batch > 1 and declare dim 0
    # of each input as dynamic over [1, max_batch].
    if max_batch > 0:
        export_input_shape = [2] + list(input_shape)
    else:
        export_input_shape = list(input_shape)

    sample_inputs = generate_torch_aoti_sample_inputs(
        export_input_shape, input_dtype, device
    )

    dynamic_shapes = None
    if max_batch > 0:
        batch_dim = torch.export.Dim("batch", min=1, max=max_batch)
        # One spec per positional argument of AddSubNet.forward(INPUT0, INPUT1).
        dynamic_shapes = ({0: batch_dim}, {0: batch_dim})

    package_path = os.path.join(model_version_dir, "model.pt2")

    try:
        exported_model = torch.export.export(
            model, sample_inputs, dynamic_shapes=dynamic_shapes
        )
        torch._inductor.aoti_compile_and_package(
            exported_model,
            package_path=package_path,
        )
        # Load the package back to verify it was generated correctly and
        # targets a valid device.
        torch._inductor.aoti_load_package(package_path)
    except Exception as e:
        print(
            f"{_color_red}error: Failed to create model {model_name}{_color_reset}",
            file=sys.stderr,
        )
        print(f"\n{_color_red}{e}{_color_reset}\n", file=sys.stderr)
        return False

    return True


def create_torch_aoti_complex_model_file(
    models_dir: str,
):
    base_name = "torch_aoti_complex"
    model_names = [
        f"{base_name}_named",
        f"{base_name}_index",
    ]
    model_version_dirs = [
        os.path.join(models_dir, model_names[0], "1"),
        os.path.join(models_dir, model_names[1], "1"),
    ]

    for model_version_dir in model_version_dirs:
        try:
            os.makedirs(model_version_dir)
        except OSError:
            pass  # ignore existing dir

    print(f"{_color_green}Creating model {base_name}{_color_reset}")

    class TorchAotiComplex(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(
            self,
            hdata: torch.Tensor,
            vdata: torch.Tensor,
            options: dict[str, torch.Tensor],
        ) -> dict[
            str,
            torch.Tensor | tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor],
        ]:
            out = {
                "AAA": hdata + vdata,
                "ZZZ": hdata - vdata,
                "BBB": (
                    hdata,
                    vdata,
                ),
                "CCC": options,
            }

            return out

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TorchAotiComplex()
    model.to(device)
    model = model.eval()

    SHAPE = (1, 16)

    sample_args = (
        torch.zeros(SHAPE, dtype=torch.int8, device=device),
        torch.zeros(SHAPE, dtype=torch.int8, device=device),
        {
            "option1": torch.zeros(SHAPE, dtype=torch.int8, device=device),
            "option2": torch.zeros(SHAPE, dtype=torch.int8, device=device),
        },
    )

    # Export and package the model
    print(f"{_color_green}Exporting and packaging the model...{_color_reset}")

    model_file_name = "model.pt2"
    package_paths = [
        os.path.join(model_version_dirs[0], model_file_name),
        os.path.join(model_version_dirs[1], model_file_name),
    ]

    try:
        exported_model = torch.export.export(model, sample_args)
        torch._inductor.aoti_compile_and_package(
            exported_model,
            package_path=package_paths[0],
        )
    except Exception as e:
        print(
            f"{_color_red}error: Failed to create model {base_name}{_color_reset}",
            file=sys.stderr,
        )
        print(f"\n{_color_red}{e}{_color_reset}\n", file=sys.stderr)
        return False

    try:
        # Now load and run the packaged model
        print(f"{_color_cyan}Loading and running the packaged model...{_color_reset}")

        compiled_model = torch._inductor.aoti_load_package(package_paths[0])

        print(f"{_color_cyan}Compiled model call spec:{_color_reset}")

        for elem in compiled_model.loader.get_call_spec():
            print(elem)

        print(f"{_color_cyan}Running the compiled model...{_color_reset}")

        with torch.inference_mode():
            hdata = torch.randint(
                low=0,
                high=127,
                size=SHAPE,
                dtype=torch.int8,
                device=device,
            )
            vdata = torch.randint(
                low=0,
                high=127,
                size=SHAPE,
                dtype=torch.int8,
                device=device,
            )
            options = {
                "option1": torch.randint(
                    low=0,
                    high=127,
                    size=SHAPE,
                    dtype=torch.int8,
                    device=device,
                ),
                "option2": torch.randint(
                    low=0,
                    high=127,
                    size=SHAPE,
                    dtype=torch.int8,
                    device=device,
                ),
            }

            _ = compiled_model(hdata, vdata, options)

            print(
                f'{_color_green}Model "{base_name}" successfully executed.{_color_reset}'
            )
    except Exception as e:
        print(
            f"{_color_red}error: Failed to validate model {base_name}{_color_reset}",
            file=sys.stderr,
        )
        print(f"\n{_color_red}{e}{_color_reset}\n", file=sys.stderr)
        return False

    # Copy the compiled model package to the alternate model folder.
    # Both the named and ordinal addressing versions of the model (from Triton's point-of-view) use the same compiled model.
    shutil.copy(package_paths[0], package_paths[1])

    return True


def create_torchvision_aoti_model_file(
    models_dir: str,
    max_batch: int,
):
    model_name = "torchvision_aoti"
    model_version_dir = os.path.join(models_dir, model_name, "1")

    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    print(f"{_color_green}Creating model {model_name}{_color_reset}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model = model.to(device)
    model = model.eval()

    # When batching is enabled, export with a dynamic first (batch) dimension so
    # the AOTI artifact accepts any batch size in [1, max_batch]. A batch>=2
    # sample is used to avoid 0/1 specialization.
    if max_batch > 0:
        SHAPE = (2, 3, 224, 224)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=1, max=max_batch)},)
    else:
        SHAPE = (1, 3, 224, 224)
        dynamic_shapes = None

    sample_inputs = (torch.zeros(SHAPE, dtype=torch.float32, device=device),)

    package_path = os.path.join(model_version_dir, "model.pt2")

    try:
        ep = torch.export.export(model, sample_inputs, dynamic_shapes=dynamic_shapes)
        torch._inductor.aoti_compile_and_package(ep, package_path=package_path)
    except Exception as e:
        print(
            f"{_color_red}error: Failed to create model {model_name}{_color_reset}",
            file=sys.stderr,
        )
        print(f"\n{_color_red}{e}{_color_reset}\n", file=sys.stderr)
        return False

    return True


def create_libtorch_modelconfig(
    models_dir,
    max_batch,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    output0_label_cnt,
    version_policy,
):
    if not tu.validate_for_libtorch_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
        input_shape,
        output0_shape,
        output1_shape,
        max_batch,
    ):
        return

    # Unpack version policy
    version_policy_str = "{ latest { num_versions: 1 }}"
    if version_policy is not None:
        type, val = version_policy
        if type == "latest":
            version_policy_str = f"{{ latest {{ num_versions: {val} }} }}"
        elif type == "specific":
            version_policy_str = f"{{ specific {{ versions: {val} }} }}"
        else:
            version_policy_str = "{ all { }}"

    # Use a different model name for the non-batching variant
    model_name = tu.get_model_name(
        "libtorch_nobatch" if max_batch == 0 else "libtorch",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )

    print(f"{_color_green}Creating config for {model_name}{_color_reset}")

    label_filename = "output0_labels.txt"
    config_dir = f"{models_dir}/{model_name}"
    config = f"""
backend: "pytorch"
name: "{model_name}"
platform: "pytorch_libtorch"
max_batch_size: {max_batch}
version_policy: {version_policy_str}
input [
  {{
    name: "INPUT0"
    data_type: {np_to_model_dtype(input_dtype)}
    dims: [ {tu.shape_to_dims_str(input_shape)} ]
  }},
  {{
    name: "INPUT1"
    data_type: {np_to_model_dtype(input_dtype)}
    dims: [ {tu.shape_to_dims_str(input_shape)} ]
  }}
]
output [
  {{
    name: "OUTPUT__0"
    data_type: {np_to_model_dtype(output0_dtype)}
    dims: [ {tu.shape_to_dims_str(output0_shape)} ]
    label_filename: "{label_filename}"
  }},
  {{
    name: "OUTPUT__1"
    data_type: {np_to_model_dtype(output1_dtype)}
    dims: [ {tu.shape_to_dims_str(output1_shape)} ]
  }}
]
"""

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    config_path = os.path.join(config_dir, "config.pbtxt")

    with open(config_path, "w") as file:
        file.write(config)
        print(f"Created {config_path}")

    with open(f"{config_dir}/{label_filename}", "w") as file:
        for label_idx in range(output0_label_cnt):
            file.write("label" + str(label_idx) + "\n")
        print(f"Created {config_dir}/{label_filename}")


def create_torch_aoti_model_config(
    models_dir,
    max_batch,
    input_shape,
    output_shape,
    input_dtype,
    output_dtype,
    output_label_cnt,
    version_policy,
):
    # Unpack version policy
    version_policy_str = "{ latest { num_versions: 1 }}"
    if version_policy is not None:
        type, val = version_policy
        if type == "latest":
            version_policy_str = f"{{ latest {{ num_versions: {val} }} }}"
        elif type == "specific":
            version_policy_str = f"{{ specific {{ versions: {val} }} }}"
        else:
            version_policy_str = "{ all { }}"

    model_name = tu.get_model_name(
        "torch_aoti",
        input_dtype,
        output_dtype,
        None,
    )

    print(f"{_color_green}Creating config for {model_name}{_color_reset}")

    label_filename = "output_labels.txt"
    config_dir = os.path.join(models_dir, model_name)
    config = f"""
backend: "pytorch"
name: "{model_name}"
platform: "torch_aoti"
max_batch_size: {max_batch}
version_policy: {version_policy_str}
dynamic_batching {{
  preferred_batch_size: [ 4, 8 ]
  max_queue_delay_microseconds: 1000
}}
input [
  {{
    name: "ARGS[0]"
    data_type: {np_to_model_dtype(input_dtype)}
    dims: [ {tu.shape_to_dims_str(input_shape)} ]
  }},
  {{
    name: "ARGS[1]"
    data_type: {np_to_model_dtype(input_dtype)}
    dims: [ {tu.shape_to_dims_str(input_shape)} ]
  }}
]
output [
  {{
    name: "RESULT"
    data_type: {np_to_model_dtype(output_dtype)}
    dims: [ {tu.shape_to_dims_str(output_shape)} ]
    label_filename: "{label_filename}"
  }}
]
instance_group [{{ kind: {"KIND_GPU" if torch.cuda.is_available() else "KIND_CPU"} }}]
"""

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    config_path = os.path.join(config_dir, "config.pbtxt")

    with open(config_path, "w") as file:
        file.write(config)
        print(f"Created {config_path}")

    label_path = os.path.join(config_dir, label_filename)

    with open(label_path, "w") as file:
        for label_idx in range(output_label_cnt):
            file.write(f"label{label_idx}\n")
        print(f"Created {label_path}")


def create_torch_aoti_variable_model(models_dir, max_batch=8):
    # AOTI add model exported with two dynamic dimensions (batch + feature) so
    # batching can be exercised on a model whose non-batch shape is variable
    # (dims: [-1]). Float32 only.
    model_name = "torch_aoti_variable_float32"
    model_version_dir = os.path.join(models_dir, model_name, "1")
    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir

    print(f"{_color_green}Creating model {model_name}{_color_reset}")

    class AddNet(nn.Module):
        def forward(self, INPUT0, INPUT1):
            return INPUT0 + INPUT1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AddNet().to(device).eval()

    # Sample uses batch>=2 and feature>=2 to avoid 0/1 specialization.
    sample = (
        torch.zeros(2, 4, dtype=torch.float32, device=device),
        torch.zeros(2, 4, dtype=torch.float32, device=device),
    )
    batch = torch.export.Dim("batch", min=1, max=max_batch)
    feature = torch.export.Dim("feature", min=1, max=512)
    dynamic_shapes = (
        {0: batch, 1: feature},
        {0: batch, 1: feature},
    )
    try:
        ep = torch.export.export(model, sample, dynamic_shapes=dynamic_shapes)
        torch._inductor.aoti_compile_and_package(
            ep, package_path=os.path.join(model_version_dir, "model.pt2")
        )
    except Exception as e:
        print(
            f"{_color_red}error: Failed to create model {model_name}: {e}{_color_reset}",
            file=sys.stderr,
        )
        return

    config = f"""
backend: "pytorch"
name: "{model_name}"
platform: "torch_aoti"
max_batch_size: {max_batch}
dynamic_batching {{ max_queue_delay_microseconds: 1000 }}
input [
  {{ name: "ARGS[0]" data_type: TYPE_FP32 dims: [ -1 ] }},
  {{ name: "ARGS[1]" data_type: TYPE_FP32 dims: [ -1 ] }}
]
output [
  {{ name: "RESULT" data_type: TYPE_FP32 dims: [ -1 ] }}
]
instance_group [{{ kind: {"KIND_GPU" if torch.cuda.is_available() else "KIND_CPU"} }}]
"""
    with open(os.path.join(models_dir, model_name, "config.pbtxt"), "w") as f:
        f.write(config)
    print(f"Created config for {model_name}")


def create_torch_aoti_multi_instance_model(models_dir, max_batch=8):
    # Config-only variant that reuses the float32 add model artifact but runs
    # with two instances, to exercise batching across multiple model instances.
    import shutil

    src_name = tu.get_model_name("torch_aoti", np.float32, np.float32, None)
    src_pt2 = os.path.join(models_dir, src_name, "1", "model.pt2")
    if not os.path.exists(src_pt2):
        print(
            f"{_color_yellow}warning: {src_pt2} not found; skipping multi-instance "
            f"model{_color_reset}"
        )
        return

    model_name = "torch_aoti_multi_instance_float32"
    model_version_dir = os.path.join(models_dir, model_name, "1")
    try:
        os.makedirs(model_version_dir)
    except OSError:
        pass  # ignore existing dir
    shutil.copy(src_pt2, os.path.join(model_version_dir, "model.pt2"))

    print(f"{_color_green}Creating model {model_name}{_color_reset}")
    config = f"""
backend: "pytorch"
name: "{model_name}"
platform: "torch_aoti"
max_batch_size: {max_batch}
dynamic_batching {{ max_queue_delay_microseconds: 1000 }}
input [
  {{ name: "ARGS[0]" data_type: TYPE_FP32 dims: [ 16 ] }},
  {{ name: "ARGS[1]" data_type: TYPE_FP32 dims: [ 16 ] }}
]
output [
  {{ name: "RESULT" data_type: TYPE_FP32 dims: [ 16 ] }}
]
instance_group [{{ count: 2 kind: {"KIND_GPU" if torch.cuda.is_available() else "KIND_CPU"} }}]
"""
    with open(os.path.join(models_dir, model_name, "config.pbtxt"), "w") as f:
        f.write(config)
    print(f"Created config for {model_name}")


def create_torch_aoti_complex_model_config(
    models_dir,
):
    base_name = "torch_aoti_complex"
    model_names = [
        f"{base_name}_named",
        f"{base_name}_index",
    ]

    print(f"{_color_green}Creating config for {base_name}{_color_reset}")

    config_dirs = [
        os.path.join(models_dir, model_names[0]),
        os.path.join(models_dir, model_names[1]),
    ]
    configs = [
        f"""
backend: "pytorch"
platform: "torch_aoti"
name: "{model_names[0]}"
input: [
  {{
    name: "ARGS[0]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "ARGS[1]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "ARGS[2][option1]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "ARGS[2][option2]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }}
]
output: [
  {{
    name: "RESULT[AAA]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "RESULT[BBB][0]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "RESULT[BBB][1]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "RESULT[CCC][option1]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "RESULT[CCC][option2]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "RESULT[ZZZ]"
    data_type: TYPE_INT8
    dims: [1, 16]
  }}
]
instance_group [{{ kind: {"KIND_GPU" if torch.cuda.is_available() else "KIND_CPU"} }}]
""",
        f"""
backend: "pytorch"
name: "{model_names[1]}"
platform: "torch_aoti"
input: [
  {{
    name: "INPUT__0"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "INPUT__1"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "INPUT__2"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "INPUT__3"
    data_type: TYPE_INT8
    dims: [1, 16]
  }}
]
output: [
  {{
    name: "OUTPUT__0"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "OUTPUT__1"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "OUTPUT__2"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "OUTPUT__3"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "OUTPUT__4"
    data_type: TYPE_INT8
    dims: [1, 16]
  }},
  {{
    name: "OUTPUT__5"
    data_type: TYPE_INT8
    dims: [1, 16]
  }}
]
instance_group [{{ kind: {"KIND_GPU" if torch.cuda.is_available() else "KIND_CPU"} }}]
""",
    ]

    for i in range(2):
        config_dir = config_dirs[i]
        try:
            os.makedirs(config_dir)
        except OSError:
            pass  # ignore existing dir

        config_path = os.path.join(config_dir, "config.pbtxt")

        with open(config_path, "w") as file:
            file.write(configs[i])
            print(f"Created {config_path}")


def create_torchvision_aoti_model_config(
    models_dir: str,
    max_batch: int,
):
    model_name = "torchvision_aoti"
    label_filename = "resnet50_labels.txt"

    print(f"{_color_green}Creating config for {model_name}{_color_reset}")

    config_dir = os.path.join(models_dir, model_name)
    config = f"""
backend: "pytorch"
name: "{model_name}"
platform: "torch_aoti"
max_batch_size: {max_batch}
input  [
  {{
    name: "ARGS[0]"
    data_type: TYPE_FP32
    dims: [ 3, 224, 224 ]
  }}]
output [
  {{
    name: "RESULT"
    data_type: TYPE_FP32
    dims: [ 1000 ]
    label_filename: "{label_filename}"
  }}
]
instance_group [{{ kind: {"KIND_GPU" if torch.cuda.is_available() else "KIND_CPU"} }}]
"""

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    config_path = os.path.join(config_dir, "config.pbtxt")

    with open(config_path, "w") as file:
        file.write(config)
        print(f"Created {config_path}")

    source_path = os.environ.get("TRITON_GENSRCDIR", default="gen_srcdir")
    source_filename = os.path.join(source_path, RESNET50_LABEL_FILE)

    target_path = os.path.join(config_dir, label_filename)

    shutil.copyfile(source_filename, target_path)
    print(f"Created {target_path}")


def create_openvino_modelfile(
    models_dir,
    max_batch,
    model_version,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    swap=False,
):
    batch_dim = () if max_batch == 0 else (max_batch,)
    if not tu.validate_for_openvino_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
        batch_dim + input_shape,
    ):
        return

    # Create the model
    model_name = tu.get_model_name(
        "openvino_nobatch" if max_batch == 0 else "openvino",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating model {model_name}{_color_reset}")
    model_version_dir = models_dir + "/" + model_name + "/" + str(model_version)

    in0 = ov.opset1.parameter(
        shape=batch_dim + input_shape, dtype=input_dtype, name="INPUT0"
    )
    in1 = ov.opset1.parameter(
        shape=batch_dim + input_shape, dtype=input_dtype, name="INPUT1"
    )

    r0 = ov.opset1.add(in0, in1) if not swap else ov.opset1.subtract(in0, in1)
    r1 = ov.opset1.subtract(in0, in1) if not swap else ov.opset1.add(in0, in1)

    result0 = ov.opset1.reshape(r0, batch_dim + output0_shape, special_zero=False)
    result1 = ov.opset1.reshape(r1, batch_dim + output1_shape, special_zero=False)

    op0 = ov.opset1.convert(result0, destination_type=output0_dtype, name="OUTPUT0")
    op1 = ov.opset1.convert(result1, destination_type=output1_dtype, name="OUTPUT1")

    model = ov.Model([op0, op1], [in0, in1], model_name)
    openvino_save_model(model_version_dir, model)


def create_openvino_modelconfig(
    models_dir,
    max_batch,
    input_shape,
    output0_shape,
    output1_shape,
    input_dtype,
    output0_dtype,
    output1_dtype,
    output0_label_cnt,
    version_policy,
):
    batch_dim = () if max_batch == 0 else (max_batch,)
    if not tu.validate_for_openvino_model(
        input_dtype,
        output0_dtype,
        output1_dtype,
        batch_dim + input_shape,
    ):
        return

    # Unpack version policy
    version_policy_str = "{ latest { num_versions: 1 }}"
    if version_policy is not None:
        type, val = version_policy
        if type == "latest":
            version_policy_str = "{{ latest {{ num_versions: {} }}}}".format(val)
        elif type == "specific":
            version_policy_str = "{{ specific {{ versions: {} }}}}".format(val)
        else:
            version_policy_str = "{ all { }}"

    # Use a different model name for the non-batching variant
    model_name = tu.get_model_name(
        "openvino_nobatch" if max_batch == 0 else "openvino",
        input_dtype,
        output0_dtype,
        output1_dtype,
    )
    print(f"{_color_green}Creating config for {model_name}{_color_reset}")
    config_dir = models_dir + "/" + model_name

    # platform is empty and backend is 'openvino' for openvino model
    config = """
name: "{}"
backend: "openvino"
max_batch_size: {}
version_policy: {}
input [
  {{
    name: "INPUT0"
    data_type: {}
    dims: [ {} ]
  }},
  {{
    name: "INPUT1"
    data_type: {}
    dims: [ {} ]
  }}
]
output [
  {{
    name: "OUTPUT0"
    data_type: {}
    dims: [ {} ]
    label_filename: "output0_labels.txt"
   }},
  {{
    name: "OUTPUT1"
    data_type: {}
    dims: [ {} ]
  }}
]
""".format(
        model_name,
        max_batch,
        version_policy_str,
        np_to_model_dtype(input_dtype),
        tu.shape_to_dims_str(input_shape),
        np_to_model_dtype(input_dtype),
        tu.shape_to_dims_str(input_shape),
        np_to_model_dtype(output0_dtype),
        tu.shape_to_dims_str(output0_shape),
        np_to_model_dtype(output1_dtype),
        tu.shape_to_dims_str(output1_shape),
    )

    try:
        os.makedirs(config_dir)
    except OSError:
        pass  # ignore existing dir

    with open(config_dir + "/config.pbtxt", "w") as cfile:
        cfile.write(config)

    with open(config_dir + "/output0_labels.txt", "w") as lfile:
        for label_idx in range(output0_label_cnt):
            lfile.write("label" + str(label_idx) + "\n")


def create_models(
    models_dir,
    input_dtype,
    output0_dtype,
    output1_dtype,
    input_shape,
    output0_shape,
    output1_shape,
    output0_label_cnt,
    version_policy=None,
):
    print(f"{_color_blue}Creating models in {models_dir}{_color_reset}")
    model_version = 1
    if FLAGS.tensorrt:
        print(f"{_color_magenta}TensorRT model generation requested{_color_reset}")
        # max-batch 8
        suffix = ()
        if (
            input_dtype == np.int8
            or output0_dtype == np.int8
            or output1_dtype == np.int8
        ):
            suffix = (1, 1)
        create_plan_modelconfig(
            models_dir,
            8,
            model_version,
            input_shape + suffix,
            output0_shape + suffix,
            output1_shape + suffix,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_plan_modelfile(
            models_dir,
            8,
            model_version,
            input_shape + suffix,
            output0_shape + suffix,
            output1_shape + suffix,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )
        # max-batch 0
        create_plan_modelconfig(
            models_dir,
            0,
            model_version,
            input_shape + suffix,
            output0_shape + suffix,
            output1_shape + suffix,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_plan_modelfile(
            models_dir,
            0,
            model_version,
            input_shape + suffix,
            output0_shape + suffix,
            output1_shape + suffix,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )

        if -1 in input_shape:
            # models for testing optimization profiles
            create_plan_modelconfig(
                models_dir,
                8,
                model_version,
                input_shape + suffix,
                output0_shape + suffix,
                output1_shape + suffix,
                input_dtype,
                output0_dtype,
                output1_dtype,
                output0_label_cnt,
                version_policy,
                min_dim=4,
                max_dim=32,
            )
            create_plan_modelfile(
                models_dir,
                8,
                model_version,
                input_shape + suffix,
                output0_shape + suffix,
                output1_shape + suffix,
                input_dtype,
                output0_dtype,
                output1_dtype,
                min_dim=4,
                max_dim=32,
            )

    if FLAGS.onnx:
        print(f"{_color_magenta}ONNX model generation requested{_color_reset}")
        # max-batch 8
        create_onnx_modelconfig(
            models_dir,
            8,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_onnx_modelfile(
            models_dir,
            8,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )
        # max-batch 0
        create_onnx_modelconfig(
            models_dir,
            0,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_onnx_modelfile(
            models_dir,
            0,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )

    if FLAGS.libtorch:
        print(f"{_color_magenta}PyTorch: PT model generation requested{_color_reset}")
        # max-batch 8
        create_libtorch_modelconfig(
            models_dir,
            8,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_libtorch_modelfile(
            models_dir,
            8,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )
        # max-batch 0
        create_libtorch_modelconfig(
            models_dir,
            0,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_libtorch_modelfile(
            models_dir,
            0,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )

    if FLAGS.torch_aoti:
        if output0_dtype == output1_dtype:
            print(
                f"{_color_magenta}PyTorch: AOTI model generation requested{_color_reset}"
            )
            # max-batch 8
            if create_torch_aoti_model_file(
                models_dir,
                8,
                model_version,
                input_shape,
                input_dtype,
                output0_dtype,
            ):
                create_torch_aoti_model_config(
                    models_dir,
                    8,
                    input_shape,
                    output0_shape,
                    input_dtype,
                    output0_dtype,
                    output0_label_cnt,
                    version_policy,
                )

    if FLAGS.openvino:
        print(f"{_color_magenta}OpenVINO model generation requested{_color_reset}")
        # max-batch 8
        create_openvino_modelconfig(
            models_dir,
            8,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_openvino_modelfile(
            models_dir,
            8,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )
        # max-batch 0
        create_openvino_modelconfig(
            models_dir,
            0,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
            output0_label_cnt,
            version_policy,
        )
        create_openvino_modelfile(
            models_dir,
            0,
            model_version,
            input_shape,
            output0_shape,
            output1_shape,
            input_dtype,
            output0_dtype,
            output1_dtype,
        )

    if FLAGS.ensemble:
        print(f"{_color_magenta}Ensemble model generation requested{_color_reset}")
        for pair in emu.platform_types_and_validation():
            if not pair[1](
                input_dtype,
                output0_dtype,
                output1_dtype,
                input_shape,
                output0_shape,
                output1_shape,
            ):
                continue

            config_input_shape = input_shape
            config_output0_shape = output0_shape
            config_output1_shape = output1_shape
            if pair[0] == "plan":
                if len(input_shape) == 1 and input_dtype == np.int8:
                    config_input_shape = (input_shape[0], 1, 1)
                if len(output0_shape) == 1 and output0_dtype == np.int8:
                    config_output0_shape = (output0_shape[0], 1, 1)
                if len(output1_shape) == 1 and output1_dtype == np.int8:
                    config_output1_shape = (output1_shape[0], 1, 1)

            # max-batch 0
            emu.create_ensemble_modelconfig(
                pair[0],
                models_dir,
                0,
                model_version,
                config_input_shape,
                config_output0_shape,
                config_output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
                output0_label_cnt,
                version_policy,
            )
            emu.create_ensemble_modelfile(
                pair[0],
                models_dir,
                0,
                model_version,
                config_input_shape,
                config_output0_shape,
                config_output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
            )

            # max-batch 8 (Skip for PyTorch models with String I/O)
            if (pair[0] == "libtorch") and not pair[1](
                input_dtype,
                output0_dtype,
                output1_dtype,
                input_shape,
                output0_shape,
                output1_shape,
                8,
            ):
                continue

            emu.create_ensemble_modelconfig(
                pair[0],
                models_dir,
                8,
                model_version,
                config_input_shape,
                config_output0_shape,
                config_output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
                output0_label_cnt,
                version_policy,
            )
            emu.create_ensemble_modelfile(
                pair[0],
                models_dir,
                8,
                model_version,
                config_input_shape,
                config_output0_shape,
                config_output1_shape,
                input_dtype,
                output0_dtype,
                output1_dtype,
            )


def create_fixed_models(
    models_dir, input_dtype, output0_dtype, output1_dtype, version_policy=None
):
    input_size = 16
    create_models(
        models_dir,
        input_dtype,
        output0_dtype,
        output1_dtype,
        (input_size,),
        (input_size,),
        (input_size,),
        input_size,
        version_policy,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models_dir", type=str, required=True, help="Top-level model directory"
    )
    parser.add_argument(
        "--tensorrt",
        required=False,
        action="store_true",
        help="Generate TensorRT PLAN models",
    )
    parser.add_argument(
        "--onnx",
        required=False,
        action="store_true",
        help="Generate Onnx Runtime Onnx models",
    )
    parser.add_argument(
        "--onnx_opset",
        type=int,
        required=False,
        default=0,
        help="Opset used for Onnx models. Default is to use ONNXRT default",
    )
    parser.add_argument(
        "--libtorch",
        required=False,
        action="store_true",
        help="Generate Pytorch LibTorch models",
    )
    parser.add_argument(
        "--torch-aoti",
        required=False,
        action="store_true",
        help="Generate Pytorch LibTorch models using PT2",
    )
    parser.add_argument(
        "--torchvision-aoti",
        required=False,
        action="store_true",
        help="Generate Pytorch Torchvision models using PT2",
    )
    parser.add_argument(
        "--openvino",
        required=False,
        action="store_true",
        help="Generate Openvino models",
    )
    parser.add_argument(
        "--variable",
        required=False,
        action="store_true",
        help="Used variable-shape tensors for input/output",
    )
    parser.add_argument(
        "--ensemble",
        required=False,
        action="store_true",
        help="Generate ensemble models against the models"
        + " in all platforms. Note that the models generated"
        + " are not completed.",
    )
    FLAGS, unparsed = parser.parse_known_args()

    # Fingerprint the tree first, so emit_manifests() below stamps only the
    # models this script creates rather than relabelling every other stage's.
    manifest_baseline = gen_manifest.snapshot_model_dirs(FLAGS.models_dir)

    if FLAGS.tensorrt:
        import tensorrt as trt
    if FLAGS.onnx:
        import onnx
    if FLAGS.libtorch or FLAGS.torch_aoti:
        import shutil

        import torch
        from torch import nn
    if FLAGS.torchvision_aoti:
        import shutil  # noqa: F811  (this branch is reachable on its own)

        import torch  # noqa: F811  (this branch is reachable on its own)
        import torchvision.models as models

        RESNET50_LABEL_FILE = "resnet50_labels.txt"
    if FLAGS.openvino:
        # openvino.runtime is gone in OpenVINO 2026; ov.opset1 needs the
        # submodule imported explicitly.
        import openvino as ov
        import openvino.opset1  # noqa: F401

    import test_util as tu

    # Tests with models that accept fixed-shape input/output tensors
    if not FLAGS.variable:
        create_fixed_models(
            FLAGS.models_dir, np.uint8, np.uint8, np.uint8, ("latest", 3)
        )
        create_fixed_models(FLAGS.models_dir, np.int8, np.int8, np.int8, ("latest", 1))
        create_fixed_models(
            FLAGS.models_dir, np.int16, np.int16, np.int16, ("latest", 2)
        )
        create_fixed_models(
            FLAGS.models_dir, np.int32, np.int32, np.int32, ("all", None)
        )
        create_fixed_models(FLAGS.models_dir, np.int64, np.int64, np.int64)
        create_fixed_models(
            FLAGS.models_dir,
            np.float16,
            np.float16,
            np.float16,
            (
                "specific",
                [
                    1,
                ],
            ),
        )
        create_fixed_models(
            FLAGS.models_dir, np.float32, np.float32, np.float32, ("specific", [1, 3])
        )
        create_fixed_models(FLAGS.models_dir, np.float16, np.float32, np.float32)
        create_fixed_models(FLAGS.models_dir, np.int32, np.int8, np.int8)
        create_fixed_models(FLAGS.models_dir, np.int8, np.int32, np.int32)
        create_fixed_models(FLAGS.models_dir, np.int32, np.int8, np.int16)
        create_fixed_models(FLAGS.models_dir, np.float32, np.uint8, np.uint8)
        create_fixed_models(FLAGS.models_dir, np.uint8, np.float32, np.float32)
        create_fixed_models(FLAGS.models_dir, np.float32, np.uint8, np.float16)
        create_fixed_models(FLAGS.models_dir, np.int32, np.float32, np.float32)
        create_fixed_models(FLAGS.models_dir, np.float32, np.int32, np.int32)
        create_fixed_models(FLAGS.models_dir, np.int32, np.float16, np.int16)

        create_fixed_models(FLAGS.models_dir, np_dtype_string, np.int32, np.int32)
        create_fixed_models(
            FLAGS.models_dir, np_dtype_string, np_dtype_string, np_dtype_string
        )
        create_fixed_models(
            FLAGS.models_dir, np_dtype_string, np.int32, np_dtype_string
        )
        create_fixed_models(
            FLAGS.models_dir, np_dtype_string, np_dtype_string, np.int32
        )
        create_fixed_models(
            FLAGS.models_dir, np.int32, np_dtype_string, np_dtype_string
        )
        create_fixed_models(FLAGS.models_dir, np.int32, np.int32, np_dtype_string)
        create_fixed_models(FLAGS.models_dir, np.int32, np_dtype_string, np.int32)

        # Make multiple versions of some models for version testing
        # (they use different version policies when created above)
        # BF16 generation: TensorRT requires SM>=8.0; ONNX and torch_aoti have
        # no such requirement (model generation runs on CPU; the backend decides
        # at runtime).
        bf16_for_trt = FLAGS.tensorrt and tu.check_gpus_compute_capability(
            min_capability=8.0
        )
        if FLAGS.tensorrt and not bf16_for_trt:
            print(
                "Skipping the generation of TensorRT PLAN models for the BF16 datatype!"
            )
        if bf16_for_trt or FLAGS.onnx or FLAGS.torch_aoti:
            create_fixed_models(
                FLAGS.models_dir,
                np_dtype_bfloat16,
                np_dtype_bfloat16,
                np_dtype_bfloat16,
            )

        if FLAGS.tensorrt:
            for vt in [np.float32, np.float16, np.int32, np.uint8]:
                create_plan_modelfile(
                    FLAGS.models_dir, 8, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_plan_modelfile(
                    FLAGS.models_dir, 8, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_plan_modelfile(
                    FLAGS.models_dir, 0, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_plan_modelfile(
                    FLAGS.models_dir, 0, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )

            vt = np.int8
            # handle INT8 separately as it doesn't allow 1d tensors
            create_plan_modelfile(
                FLAGS.models_dir,
                8,
                2,
                (16, 1, 1),
                (16, 1, 1),
                (16, 1, 1),
                vt,
                vt,
                vt,
                swap=True,
            )
            create_plan_modelfile(
                FLAGS.models_dir,
                8,
                3,
                (16, 1, 1),
                (16, 1, 1),
                (16, 1, 1),
                vt,
                vt,
                vt,
                swap=True,
            )
            create_plan_modelfile(
                FLAGS.models_dir,
                0,
                2,
                (16, 1, 1),
                (16, 1, 1),
                (16, 1, 1),
                vt,
                vt,
                vt,
                swap=True,
            )
            create_plan_modelfile(
                FLAGS.models_dir,
                0,
                3,
                (16, 1, 1),
                (16, 1, 1),
                (16, 1, 1),
                vt,
                vt,
                vt,
                swap=True,
            )

        if FLAGS.onnx:
            for vt in [np.float16, np.float32, np.int8, np.int16, np.int32]:
                create_onnx_modelfile(
                    FLAGS.models_dir, 8, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_onnx_modelfile(
                    FLAGS.models_dir, 8, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_onnx_modelfile(
                    FLAGS.models_dir, 0, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_onnx_modelfile(
                    FLAGS.models_dir, 0, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )

        if FLAGS.libtorch:
            for vt in [np.float32, np.int32, np.int16, np.int8]:
                create_libtorch_modelfile(
                    FLAGS.models_dir, 8, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_libtorch_modelfile(
                    FLAGS.models_dir, 8, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_libtorch_modelfile(
                    FLAGS.models_dir, 0, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_libtorch_modelfile(
                    FLAGS.models_dir, 0, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )

        if FLAGS.openvino:
            for vt in [np.float16, np.float32, np.int8, np.int16, np.int32]:
                create_openvino_modelfile(
                    FLAGS.models_dir, 8, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_openvino_modelfile(
                    FLAGS.models_dir, 8, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_openvino_modelfile(
                    FLAGS.models_dir, 0, 2, (16,), (16,), (16,), vt, vt, vt, swap=True
                )
                create_openvino_modelfile(
                    FLAGS.models_dir, 0, 3, (16,), (16,), (16,), vt, vt, vt, swap=True
                )

        if FLAGS.ensemble:
            for pair in emu.platform_types_and_validation():
                for vt in [np.float16, np.float32, np.int8, np.int16, np.int32]:
                    shape = (
                        (16, 1, 1) if (pair[0] == "plan" and vt == np.int8) else (16,)
                    )
                    if not pair[1](vt, vt, vt, shape, shape, shape):
                        continue
                    emu.create_ensemble_modelfile(
                        pair[0],
                        FLAGS.models_dir,
                        8,
                        2,
                        shape,
                        shape,
                        shape,
                        vt,
                        vt,
                        vt,
                        swap=True,
                    )
                    emu.create_ensemble_modelfile(
                        pair[0],
                        FLAGS.models_dir,
                        8,
                        3,
                        shape,
                        shape,
                        shape,
                        vt,
                        vt,
                        vt,
                        swap=True,
                    )
                    emu.create_ensemble_modelfile(
                        pair[0],
                        FLAGS.models_dir,
                        0,
                        2,
                        shape,
                        shape,
                        shape,
                        vt,
                        vt,
                        vt,
                        swap=True,
                    )
                    emu.create_ensemble_modelfile(
                        pair[0],
                        FLAGS.models_dir,
                        0,
                        3,
                        shape,
                        shape,
                        shape,
                        vt,
                        vt,
                        vt,
                        swap=True,
                    )

    # Tests with models that accept variable-shape input/output tensors
    if FLAGS.variable:
        create_models(
            FLAGS.models_dir,
            np.float32,
            np.float32,
            np.float32,
            (-1,),
            (-1,),
            (-1,),
            16,
        )
        create_models(
            FLAGS.models_dir,
            np.float32,
            np.int32,
            np.int32,
            (-1, -1),
            (-1, -1),
            (-1, -1),
            16,
        )
        create_models(
            FLAGS.models_dir,
            np.float32,
            np.int64,
            np.int64,
            (8, -1),
            (8, -1),
            (8, -1),
            32,
        )
        create_models(
            FLAGS.models_dir,
            np.float32,
            np.int32,
            np.int64,
            (-1, 8, -1),
            (-1, 8, -1),
            (-1, 8, -1),
            32,
        )
        create_models(
            FLAGS.models_dir, np.float32, np.float32, np.int32, (-1,), (-1,), (-1,), 16
        )
        create_models(
            FLAGS.models_dir,
            np.int32,
            np.int32,
            np.int32,
            (-1, -1),
            (-1, -1),
            (-1, -1),
            16,
        )
        create_models(
            FLAGS.models_dir,
            np.int32,
            np.int32,
            np.float32,
            (-1, 8, -1),
            (-1, 8, -1),
            (-1, 8, -1),
            32,
        )

        create_models(
            FLAGS.models_dir,
            np_dtype_string,
            np_dtype_string,
            np_dtype_string,
            (-1,),
            (-1,),
            (-1,),
            16,
        )
        create_models(
            FLAGS.models_dir,
            np_dtype_string,
            np.int32,
            np.int32,
            (-1, -1),
            (-1, -1),
            (-1, -1),
            16,
        )
        create_models(
            FLAGS.models_dir,
            np_dtype_string,
            np_dtype_string,
            np.int32,
            (8, -1),
            (8, -1),
            (8, -1),
            32,
        )
        create_models(
            FLAGS.models_dir,
            np_dtype_string,
            np.int32,
            np_dtype_string,
            (-1, 8, -1),
            (-1, 8, -1),
            (-1, 8, -1),
            32,
        )

        # BF16 generation: TensorRT requires SM>=8.0; ONNX and torch_aoti have
        # no such requirement (model generation runs on CPU; the backend decides
        # at runtime).
        bf16_for_trt = FLAGS.tensorrt and tu.check_gpus_compute_capability(
            min_capability=8.0
        )
        if FLAGS.tensorrt and not bf16_for_trt:
            print(
                "Skipping the generation of TensorRT PLAN models for the BF16 datatype!"
            )
        if bf16_for_trt or FLAGS.onnx or FLAGS.torch_aoti:
            create_models(
                FLAGS.models_dir,
                np_dtype_bfloat16,
                np_dtype_bfloat16,
                np_dtype_bfloat16,
                (-1, -1),
                (-1, -1),
                (-1, -1),
                0,
            )

    if FLAGS.ensemble:
        # Create utility models used in ensemble
        # nop (only creates model config, should add model file before use)
        model_dtypes = ["TYPE_BOOL", "TYPE_STRING"]
        for s in [8, 16, 32, 64]:
            for t in ["INT", "UINT", "FP"]:
                if t == "FP" and s == 8:
                    continue
                model_dtypes.append("TYPE_{}{}".format(t, s))

        for model_dtype in model_dtypes:
            # Use variable size to handle all shape. Note: piping variable size output
            # to fixed size model is not safe but doable
            for model_shape in [(-1,), (-1, -1), (-1, -1, -1)]:
                emu.create_nop_modelconfig(FLAGS.models_dir, model_shape, model_dtype)

    if FLAGS.torch_aoti:
        print(
            f"{_color_magenta}PyTorch: Complex AOTI model generation requested{_color_reset}"
        )
        if create_torch_aoti_complex_model_file(FLAGS.models_dir):
            create_torch_aoti_complex_model_config(FLAGS.models_dir)
        # Batching coverage models: variable non-batch dim, and a multi-instance
        # variant that reuses the float32 add model artifact.
        create_torch_aoti_variable_model(FLAGS.models_dir)
        create_torch_aoti_multi_instance_model(FLAGS.models_dir)

    if FLAGS.torchvision_aoti:
        print(f"{_color_blue}TorchVision AOTI model generation requested{_color_reset}")
        # Export with a dynamic batch dimension (max_batch_size 8) to exercise
        # batching of a real, higher-rank ([N,3,224,224]) model.
        if create_torchvision_aoti_model_file(FLAGS.models_dir, 8):
            create_torchvision_aoti_model_config(FLAGS.models_dir, 8)

    # Record what produced these models, beside each config.pbtxt.
    gen_manifest.emit_manifests(FLAGS.models_dir, manifest_baseline)
