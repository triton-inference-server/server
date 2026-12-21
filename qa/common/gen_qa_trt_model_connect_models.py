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

"""TensorRT Model Connect models served by the TensorRT backend.

Ranking: the official DLRMv3 checkpoint, built into hstu bundles. Conversion
needs PyTorch and the bundle build needs TensorRT, so --convert runs in the
PyTorch stage and --build in the TensorRT stage. Both stages see the same
--work-dir; without a prior --convert, --build skips the ranking models with a
warning.

Text: one SDK-qualified checkpoint for each backend text path. Their builds need
PyTorch, Transformers and TensorRT together, so --text runs in the PyTorch
stage.

Each ranking model directory holds reference/, from which qa/L0_trt_model_connect
computes the expected outputs for its own inputs: the SDK's FP64 reference code,
the profile's config.json and the converted weights. It sits inside the model
directory because only model directories are archived.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path

import gen_manifest

CHECKPOINT_URL = (
    "https://inference.mlcommons-storage.org/dlrmv3_trained_checkpoint/non_sparse.ckpt"
)
CHECKPOINT_SHA256 = "cdb249443cdd9277418962317639204567967b5af3bb41db1fbe5fdbd8f57949"

# MIN_BATCH_SIZE and OPT_BATCH_SIZE are set, like PROFILES, so that a change to
# the converter's defaults cannot change the models.
MIN_BATCH_SIZE = 1
OPT_BATCH_SIZE = 1
MAX_BATCH_SIZE = 4
PRECISION = "fp32"

# The SDK's two qualified serving profiles, given in full so that a change to
# the converter's defaults cannot change the models. "default" batches
# dynamically up to MAX_BATCH_SIZE; "nobatch" always runs MAX_BATCH_SIZE rows.
PROFILES = {
    "default": {"history_length": 512, "candidates": 128, "batching": "dynamic"},
    "nobatch": {"history_length": 32, "candidates": 8, "batching": "fixed"},
}

# The SDK files the test's FP64 reference needs, relative to the SDK root.
REFERENCE_CODE = [
    "families/__init__.py",
    "families/hstu/__init__.py",
    "families/hstu/config.py",
    "families/hstu/checkpoint.py",
    "families/hstu/reference.py",
]

DATA_TYPES = {"float32": "TYPE_FP32", "int32": "TYPE_INT32", "int64": "TYPE_INT64"}

# The SDK-qualified text profiles (families/<family>/tests/manifests), one for
# each backend text path. Family and task are given so that an SDK change to
# either fails the build instead of moving the model to the other path.
TEXT_MODELS = {
    "model_connect_nobatch_gpt2_float32": {
        "checkpoint": "openai-community/gpt2",
        "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        "family": "gpt2",
        "task": "text_continuation",
        "precision": "fp32",
    },
    "model_connect_nobatch_qwen3_5_float16": {
        "checkpoint": "Qwen/Qwen3.5-0.8B",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "family": "qwen3_5",
        "task": "text_generation",
        "precision": "fp16",
    },
}
TEXT_MAX_SEQUENCE_LENGTH = 256
# The checkpoint files a text build reads: configuration, tokenizer and weights.
CHECKPOINT_FILES = ["*.json", "*.txt", "*.jinja", "*.safetensors"]


def model_connect_paths(work_dir):
    """Where the SDK clone in <work_dir>/sdk keeps its packages:
    tensorrt_model_connect under core/builder and families at the root."""
    sdk_dir = Path(work_dir) / "sdk"
    return [str(sdk_dir / "core" / "builder"), str(sdk_dir)]


def import_model_connect_modules(work_dir):
    """Makes the SDK clone importable. It goes first on sys.path, so it wins
    over any installed copy."""
    sys.path[:0] = model_connect_paths(work_dir)


def run_model_connect(work_dir, args):
    """Runs `python -m <args>` against the SDK clone. The child process does not
    inherit sys.path, so the clone goes first on its PYTHONPATH instead."""
    paths = model_connect_paths(work_dir) + [os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
    subprocess.run([sys.executable, "-m", *map(str, args)], env=env, check=True)


def clone_sdk(work_dir, sdk_repo, sdk_tag):
    sdk_dir = Path(work_dir) / "sdk"
    shutil.rmtree(sdk_dir, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", sdk_tag, sdk_repo, str(sdk_dir)],
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", sdk_dir, "rev-parse", "HEAD"], text=True
    )
    print(f"TensorRT Model Connect {sdk_tag} at {commit.strip()}", flush=True)


def convert(work_dir, sdk_repo, sdk_tag):
    work_dir = Path(work_dir)
    clone_sdk(work_dir, sdk_repo, sdk_tag)

    # A checkpoint already in the work directory is reused.
    ckpt_path = work_dir / "non_sparse.ckpt"
    if not ckpt_path.exists():
        # The storage host rejects urllib's default user agent.
        request = urllib.request.Request(
            CHECKPOINT_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=300) as source:
            with open(ckpt_path, "wb") as target:
                shutil.copyfileobj(source, target)
    with open(ckpt_path, "rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise RuntimeError(
            f"{ckpt_path} has SHA-256 {digest}, expected {CHECKPOINT_SHA256}"
        )

    import_model_connect_modules(work_dir)
    from families.hstu.config import Config

    for profile, serving in PROFILES.items():
        model_path = work_dir / profile
        shutil.rmtree(model_path, ignore_errors=True)
        run_model_connect(
            work_dir,
            ["families.hstu.checkpoint", model_path, "--source", ckpt_path]
            + ["--history-length", serving["history_length"]]
            + ["--candidates", serving["candidates"]],
        )
        # The converter has no options for batching or batch sizes.
        config = Config.load(model_path)
        batching = replace(
            config.serving,
            batching=serving["batching"],
            min_batch_size=MIN_BATCH_SIZE,
            opt_batch_size=OPT_BATCH_SIZE,
        )
        replace(config, serving=batching).save(model_path)


def write_config_pbtxt(model_dir, max_batch_size, inputs, outputs):
    """inputs and outputs are (name, Triton data type, dims) tuples."""

    def tensors(specs):
        return ",\n".join(
            '  {{ name: "{}" data_type: {} dims: [ {} ] }}'.format(
                name, data_type, ", ".join(map(str, dims))
            )
            for name, data_type, dims in specs
        )

    (model_dir / "config.pbtxt").write_text(
        f"""name: "{model_dir.name}"
backend: "tensorrt"
platform: "model_connect"
default_model_filename: "model.bundle"
max_batch_size: {max_batch_size}
input [
{tensors(inputs)}
]
output [
{tensors(outputs)}
]
instance_group [ {{ kind: KIND_GPU count: 1 }} ]
"""
    )


def build(work_dir, models_dir):
    work_dir = Path(work_dir)
    converted = [work_dir / "sdk"] + [work_dir / p / "config.json" for p in PROFILES]
    missing = [str(path) for path in converted if not path.exists()]
    if missing:
        print(
            f"[WARNING] {', '.join(missing)} not found. --convert, which the "
            "PyTorch stage runs, writes them; skipping the Model Connect ranking "
            "models. L0_trt_model_connect coverage will be missing.",
            flush=True,
        )
        return

    import_model_connect_modules(work_dir)
    from families.hstu.config import Config

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_baseline = gen_manifest.snapshot_model_dirs(str(models_dir))

    owner = None
    for profile, serving in PROFILES.items():
        model_path = Path(work_dir) / profile
        # Fixed batching is served with max_batch_size 0, which QA names mark
        # _nobatch.
        nobatch = "_nobatch" if serving["batching"] == "fixed" else ""
        model_dir = models_dir / f"model_connect{nobatch}_dlrmv3_float32"
        shutil.rmtree(model_dir, ignore_errors=True)
        (model_dir / "1").mkdir(parents=True)
        run_model_connect(
            work_dir,
            ["tensorrt_model_connect", "build", model_path]
            + ["--family", "hstu", "--task", "structured_ranking"]
            + ["--precision", PRECISION, "--max-batch-size", MAX_BATCH_SIZE]
            + ["-o", model_dir / "1" / "model.bundle"],
        )
        runtime = Config.load(model_path).runtime(MAX_BATCH_SIZE, PRECISION)
        fixed = runtime["batching"] == "fixed"
        batch = runtime["max_batch_size"]
        # Fixed batching puts the batch dimension in the tensor shapes.
        tensors = {
            group: [
                (
                    spec["name"],
                    DATA_TYPES[spec["dtype"]],
                    ([batch] if fixed else []) + spec["shape"][1:],
                )
                for spec in runtime[group]
            ]
            for group in ("inputs", "outputs")
        }
        write_config_pbtxt(
            model_dir, 0 if fixed else batch, tensors["inputs"], tensors["outputs"]
        )

        reference_dir = model_dir / "reference"
        reference_dir.mkdir()
        shutil.copyfile(model_path / "config.json", reference_dir / "config.json")
        # Every profile shares the reference code and the weights, so the first
        # model holds them and the others link to them.
        if owner is None:
            owner = model_dir.name
            for name in REFERENCE_CODE:
                (reference_dir / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(work_dir) / "sdk" / name, reference_dir / name)
            shutil.copyfile(
                model_path / "dlrmv3_weights.npz", reference_dir / "dlrmv3_weights.npz"
            )
        else:
            for name in ["families", "dlrmv3_weights.npz"]:
                (reference_dir / name).symlink_to(
                    Path("..", "..", owner, "reference", name)
                )

    gen_manifest.emit_manifests(str(models_dir), manifest_baseline)


def text(work_dir, models_dir, sdk_repo, sdk_tag):
    from huggingface_hub import snapshot_download

    work_dir = Path(work_dir)
    clone_sdk(work_dir, sdk_repo, sdk_tag)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_baseline = gen_manifest.snapshot_model_dirs(str(models_dir))

    for name, model in TEXT_MODELS.items():
        checkpoint = snapshot_download(
            model["checkpoint"],
            revision=model["revision"],
            cache_dir=work_dir / "hf",
            allow_patterns=CHECKPOINT_FILES,
        )
        model_dir = models_dir / name
        shutil.rmtree(model_dir, ignore_errors=True)
        (model_dir / "1").mkdir(parents=True)
        run_model_connect(
            work_dir,
            ["tensorrt_model_connect", "build", checkpoint]
            + ["--family", model["family"], "--task", model["task"]]
            + ["--precision", model["precision"]]
            + ["--max-sequence-length", TEXT_MAX_SEQUENCE_LENGTH]
            + ["-o", model_dir / "1" / "model.bundle"],
        )
        write_config_pbtxt(
            model_dir,
            0,
            [("text_input", "TYPE_STRING", [1])],
            [("text_output", "TYPE_STRING", [1])],
        )

    gen_manifest.emit_manifests(str(models_dir), manifest_baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--convert",
        action="store_true",
        help="Fetch the SDK and the checkpoint, and convert the checkpoint.",
    )
    mode.add_argument(
        "--build",
        action="store_true",
        help="Build the bundles and write the model repository.",
    )
    mode.add_argument(
        "--text",
        action="store_true",
        help="Fetch the SDK and the text checkpoints, and build the text models.",
    )
    parser.add_argument("--models_dir", required=True, help="Top-level model directory")
    parser.add_argument(
        "--work-dir", required=True, help="Scratch directory shared by the steps"
    )
    parser.add_argument(
        "--sdk-repo",
        default="https://github.com/NVIDIA/TensorRT-Model-Connect.git",
        help="TensorRT Model Connect repository",
    )
    parser.add_argument(
        "--sdk-tag",
        help="TensorRT Model Connect branch or tag, build.py's "
        "trt_model_connect_repo_tag. --convert and --text need it.",
    )
    FLAGS = parser.parse_args()
    if (FLAGS.convert or FLAGS.text) and not FLAGS.sdk_tag:
        parser.error("--convert and --text need --sdk-tag")

    if FLAGS.convert:
        convert(FLAGS.work_dir, FLAGS.sdk_repo, FLAGS.sdk_tag)
    elif FLAGS.text:
        text(FLAGS.work_dir, FLAGS.models_dir, FLAGS.sdk_repo, FLAGS.sdk_tag)
    else:
        build(FLAGS.work_dir, FLAGS.models_dir)
