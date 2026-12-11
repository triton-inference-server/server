<!--
# Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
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
-->
# Warm up stateless ensembles before model readiness

**Status**: Draft

**Authors**: [Ievgen Bondarenko](https://github.com/ibondarenko1)

**Category**: Architecture

**Replaces**: N/A

**Replaced By**: N/A

**Sponsor**: Requested

**Required Reviewers**: To be identified with the sponsor

**Review Date**: To be agreed with the sponsor

**Pull Request**: [server#9097](https://github.com/triton-inference-server/server/pull/9097)

**Implementation PR / Tracking Issue**: [server#6877](https://github.com/triton-inference-server/server/issues/6877)

## Summary

Allow a stateless ensemble to use the existing `model_warmup` field. The operator
supplies a sample at the ensemble input. Triton runs the steps needed for its
declared outputs before making the newly loaded ensemble ready.

## Motivation

In [#6877](https://github.com/triton-inference-server/server/issues/6877), a user
describes preprocessing followed by TorchScript. A representative raw input is
easy to supply. Preparing the tensors that the TorchScript model receives
requires reproducing the preprocessor's work. An external warmup request can
exercise both models, but a deployment then needs its own traffic gate between
Triton's readiness signal and the completion of that request.

In that deployment, a Kubernetes readiness probe uses a marker written by the
application after warmup. The operator reported that the cumulative duration
metric can meet their threshold even when request latency is still changing,
and that their script does not verify every response. They have seen no case
where all representative requests succeeded and further warmup was necessary.
This proposal uses successful completion of the configured samples as the
readiness condition. [Deployment details from the operator](https://github.com/triton-inference-server/server/issues/6877#issuecomment-7339836814).

## Proposal

During model creation, after configuring the ensemble scheduler, resolve and
retain the composing model versions through the model lifecycle. Submit each
active warmup sample to the scheduler with those handles. This permits startup
warmup before the public inference endpoint is available. It also pins the
selected versions through completion. The existing path for client requests
continues to resolve and dispatch models as it does today.

Request all declared outputs at the root. A nested ensemble runs the branches
needed for the outputs requested by its parent. Each step receives the tensors
its predecessors actually produced. Wait for the final response and request
release, including in-flight sibling branches after an error. A successful
load can then publish the new ensemble as ready. A failed initial load leaves
it unavailable. If a replacement fails warmup, the previously ready generation
can continue serving. Report the failing sample and composing model.

The proposed first version covers stateless, non-decoupled graphs. It bypasses
ensemble response caches during warmup and rejects active warmup on graphs
with a cached leaf or a sequence-batched or decoupled descendant. Shape-tensor
warmup inputs are outside this scope. Per-instance warmup on composing models
remains available for deployments that need to exercise each instance.

### Prototype and validation

A prototype with preprocessing and native TorchScript exercised two input
shapes and checked both intermediate tensors on an H200. A separate ResNet
pipeline on that GPU ran five fresh server processes per configuration. Median
first client latency after readiness was 28.05 ms with warmup disabled, 3.47 ms
with ensemble warmup, 3.76 ms with per-model warmup and 3.26 ms with an
external warmup request before admitting traffic. Warmup moves work into model
loading. These figures measure the first admitted request.

Integration coverage for review includes rejecting a bad sample on initial
load, preserving the serving generation after a failed replacement, checking
which generation HTTP and gRPC clients reach, and verifying actual execution
with nested ensembles and prepopulated response caches.

### Questions for review

1. Is ensemble creation in `core` the right place to pin dependency versions
   and gate publication on both final response and request release?
2. Is the initial scope acceptable, including rejecting cached leaves when
   warmup must exercise their execution?

## Alternate Solutions

Per-model warmup can target every configured backend instance. It requires
samples for each model's input contract and does not exercise the tensor
handoff between stages as a single request.

An external request exercises the entire graph through the public API and works
with existing deployments. The deployer supplies and maintains the traffic
gate, including its behavior during model replacement.
