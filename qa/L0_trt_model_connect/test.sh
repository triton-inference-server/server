#!/bin/bash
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

# The QA model repository version: the first argument, else the container's
# Triton version, with TEST_REPO_ARCH appended when it is set.
REPO_VERSION=${NVIDIA_TRITON_SERVER_VERSION}
if [ "$#" -ge 1 ]; then
    REPO_VERSION=$1
fi
if [ -z "$REPO_VERSION" ]; then
    echo -e "Repository version must be specified"
    echo -e "\n***\n*** Test Failed\n***"
    exit 1
fi
if [ ! -z "$TEST_REPO_ARCH" ]; then
    REPO_VERSION=${REPO_VERSION}_${TEST_REPO_ARCH}
fi

# Each test file writes its results here for check_test_results. Every model
# runs on the first GPU.
TEST_RESULT_FILE='test_results.txt'
export CUDA_VISIBLE_DEVICES=0

# The generated QA models: DLRMv3 ranking with and without batching, GPT-2
# text continuation, and Qwen3.5 text generation.
DATADIR=/data/inferenceserver/${REPO_VERSION}/qa_trt_model_connect_model_repository
RANKING_MODEL=model_connect_dlrmv3_float32
NOBATCH_RANKING_MODEL=model_connect_nobatch_dlrmv3_float32
CONTINUATION_MODEL=model_connect_nobatch_gpt2_float32
GENERATION_MODEL=model_connect_nobatch_qwen3_5_float16

# Starts <test>_models, the model repository of <test>_test.py, at MODELDIR
# with copies of the given models. variant and edited_variant add to it.
function repository () {
    MODELDIR=`pwd`/$1_models
    shift
    rm -rf ${MODELDIR}
    mkdir -p ${MODELDIR}
    for model in "$@"; do
        cp -r ${DATADIR}/${model} ${MODELDIR}/
    done
    # The tests read reference/ from DATADIR, where its links resolve. Served,
    # it would draw a warning as a non-numeric version directory.
    rm -rf ${MODELDIR}/*/reference
}

# <base> under another name, sharing its bundle, with the given lines appended
# to its configuration.
function variant () {
    local base=$1 name=$2
    shift 2
    mkdir -p ${MODELDIR}/${name}/1
    ln -s ${MODELDIR}/${base}/1/model.bundle ${MODELDIR}/${name}/1/model.bundle
    sed "s/^name: .*/name: \"${name}\"/" ${MODELDIR}/${base}/config.pbtxt \
        > ${MODELDIR}/${name}/config.pbtxt
    printf '%s\n' "$@" >> ${MODELDIR}/${name}/config.pbtxt
}

# variant, with the sed expression applied to its configuration.
function edited_variant () {
    local base=$1 name=$2 expression=$3
    shift 3
    variant ${base} ${name} "$@"
    sed -i "${expression}" ${MODELDIR}/${name}/config.pbtxt
}

# A configuration parameter with a string value.
function parameter () {
    echo "parameters { key: \"$1\" value { string_value: \"$2\" } }"
}

# The structured ranking models: DLRMv3 with and without batching.
repository structured_ranking ${RANKING_MODEL} ${NOBATCH_RANKING_MODEL}
# Ranking variants that load: dynamic batching and each KV cache budget. A full
# batch of four runs without waiting out the queue delay, which only keeps a
# slow client from splitting the tests' four concurrent requests.
variant ${RANKING_MODEL} ${RANKING_MODEL}_dynamic_batching \
    "dynamic_batching { max_queue_delay_microseconds: 1000000 }"
variant ${RANKING_MODEL} ${RANKING_MODEL}_kv_cache_size_bytes \
    "$(parameter kv_cache_size_bytes 134217728)"
variant ${RANKING_MODEL} ${RANKING_MODEL}_kv_cache_memory_ratio \
    "$(parameter kv_cache_memory_ratio 0.05)"
# KV cache parameters that fail the load.
variant ${RANKING_MODEL} bad_kv_cache_memory_ratio_range \
    "$(parameter kv_cache_memory_ratio 1.5)"
variant ${RANKING_MODEL} bad_kv_cache_size_bytes_text \
    "$(parameter kv_cache_size_bytes abc)"
variant ${RANKING_MODEL} bad_kv_cache_size_bytes_small \
    "$(parameter kv_cache_size_bytes 1)"
variant ${RANKING_MODEL} bad_kv_cache_both \
    "$(parameter kv_cache_size_bytes 134217728)" \
    "$(parameter kv_cache_memory_ratio 0.05)"
# Tensor configurations that fail the load.
edited_variant ${RANKING_MODEL} bad_ragged_batch \
    's/\(name: "num_candidates" .*\) }/\1 allow_ragged_batch: true }/'
edited_variant ${RANKING_MODEL} bad_input_type \
    's/\(name: "candidate_category_embeddings" data_type: \)TYPE_FP32/\1TYPE_FP16/'
edited_variant ${RANKING_MODEL} bad_output_type \
    's/\(name: "scores" data_type: \)TYPE_FP32/\1TYPE_FP16/'
edited_variant ${RANKING_MODEL} bad_no_inputs '/^input \[/,/^\]/d'
edited_variant ${NOBATCH_RANKING_MODEL} bad_nobatch_no_inputs '/^input \[/,/^\]/d'
edited_variant ${RANKING_MODEL} bad_no_outputs '/^output \[/,/^\]/d'
# These load, and every request fails: the outputs the bundle returns are
# known only from a result.
edited_variant ${RANKING_MODEL} mismatched_output_name \
    's/name: "scores"/name: "logits"/'
edited_variant ${RANKING_MODEL} mismatched_output_type \
    's/\(name: "scores" data_type: \)TYPE_FP32/\1TYPE_INT32/'
edited_variant ${RANKING_MODEL} mismatched_output_dims \
    's/\(name: "scores" .*dims: \)\[ 128 \]/\1[ 128, 1 ]/'
# A missing bundle, a CPU instance, a truncated bundle, and a file that is not
# a bundle each fail the load.
edited_variant ${RANKING_MODEL} bad_missing_bundle \
    's/^default_model_filename: .*/default_model_filename: "missing.bundle"/'
edited_variant ${RANKING_MODEL} bad_kind_cpu 's/KIND_GPU/KIND_CPU/'
variant ${RANKING_MODEL} bad_truncated_bundle
rm ${MODELDIR}/bad_truncated_bundle/1/model.bundle
head -c 1048576 ${MODELDIR}/${RANKING_MODEL}/1/model.bundle \
    > ${MODELDIR}/bad_truncated_bundle/1/model.bundle
variant ${RANKING_MODEL} bad_not_a_bundle
rm ${MODELDIR}/bad_not_a_bundle/1/model.bundle
echo "not a bundle" > ${MODELDIR}/bad_not_a_bundle/1/model.bundle

# sed expressions that make the text input or output token IDs, TYPE_INT32
# [ -1 ], in place of text, TYPE_STRING [ 1 ].
TOKEN_IDS_INPUT='s/\(name: "text_input" data_type: \)TYPE_STRING dims: \[ 1 \]/\1TYPE_INT32 dims: [ -1 ]/'
TOKEN_IDS_OUTPUT='s/\(name: "text_output" data_type: \)TYPE_STRING dims: \[ 1 \]/\1TYPE_INT32 dims: [ -1 ]/'

# The text continuation models: GPT-2, and variants that take or return token
# IDs.
repository text_continuation ${CONTINUATION_MODEL}
edited_variant ${CONTINUATION_MODEL} ${CONTINUATION_MODEL}_token_ids_input \
    "${TOKEN_IDS_INPUT}"
edited_variant ${CONTINUATION_MODEL} ${CONTINUATION_MODEL}_token_ids_output \
    "${TOKEN_IDS_OUTPUT}"
# Text continuation configurations that fail the load: batching, a KV cache
# parameter, and unsupported inputs.
edited_variant ${CONTINUATION_MODEL} bad_text_continuation_batching \
    's/^max_batch_size: .*/max_batch_size: 4/'
variant ${CONTINUATION_MODEL} bad_text_continuation_kv_cache_size_bytes \
    "$(parameter kv_cache_size_bytes 134217728)"
edited_variant ${CONTINUATION_MODEL} bad_text_input_type \
    's/\(name: "text_input" data_type: \)TYPE_STRING/\1TYPE_FP32/'
edited_variant ${CONTINUATION_MODEL} bad_text_two_inputs \
    's/\({ name: "text_input" .* }\)/\1, { name: "text_input_2" data_type: TYPE_STRING dims: [ 1 ] }/'

# The text generation models: Qwen3.5, and a variant that returns token IDs.
repository text_generation ${GENERATION_MODEL}
edited_variant ${GENERATION_MODEL} ${GENERATION_MODEL}_token_ids_output \
    "${TOKEN_IDS_OUTPUT}"
# Text generation configurations that fail the load: batching, KV cache
# parameters, and a token-ID input.
edited_variant ${GENERATION_MODEL} bad_text_generation_batching \
    's/^max_batch_size: .*/max_batch_size: 4/'
variant ${GENERATION_MODEL} bad_text_generation_kv_cache_memory_ratio \
    "$(parameter kv_cache_memory_ratio 0.05)"
variant ${GENERATION_MODEL} bad_text_generation_kv_cache_size_bytes \
    "$(parameter kv_cache_size_bytes 134217728)"
edited_variant ${GENERATION_MODEL} bad_text_generation_token_ids_input \
    "${TOKEN_IDS_INPUT}"

# util.sh provides run_server and check_test_results.
source ../common/util.sh

rm -f *.log*

RET=0
SERVER=/opt/tritonserver/bin/tritonserver

# Starts a server for <test>_models, runs <test>_test.py against it, checks how
# many tests it ran, and stops the server. In explicit model control mode, the
# server loads only the models the test loads.
function run_test () {
    local test=$1 expected_num_tests=$2
    CLIENT_LOG="./${test}_client.log"
    SERVER_LOG="./${test}_inference_server.log"
    SERVER_ARGS="--model-repository=`pwd`/${test}_models --model-control-mode=explicit"
    run_server
    if [ "$SERVER_PID" == "0" ]; then
        echo -e "\n***\n*** Failed to start $SERVER\n***"
        cat $SERVER_LOG
        exit 1
    fi

    set +e
    DATADIR=${DATADIR} python3 ${test}_test.py >>$CLIENT_LOG 2>&1
    if [ $? -ne 0 ]; then
        echo -e "\n***\n*** ${test}_test.py Failed\n***"
        cat $CLIENT_LOG
        RET=1
    else
        check_test_results $TEST_RESULT_FILE ${expected_num_tests}
        if [ $? -ne 0 ]; then
            cat $CLIENT_LOG
            echo -e "\n***\n*** ${test}_test.py Result Verification Failed\n***"
            RET=1
        fi
    fi
    set -e

    kill $SERVER_PID
    wait $SERVER_PID
}

# Each test file, with the number of tests check_test_results expects from it.
run_test structured_ranking 11
run_test text_continuation 5
run_test text_generation 4

# Report whether every test file passed.
if [ $RET -eq 0 ]; then
  echo -e "\n***\n*** Test Passed\n***"
else
  echo -e "\n***\n*** Test Failed\n***"
fi

exit $RET
