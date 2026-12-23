#!/bin/bash
# Copyright 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

export CUDA_VISIBLE_DEVICES=0

CLIENT_LOG="./client.log"
TEST_RESULT_FILE='test_results.txt'
INFER_TEST="../common/infer_test.py"
EXPECTED_NUM_TESTS="3"

DATADIR="/data/inferenceserver/${REPO_VERSION}/qa_model_repository"
# Used to control which backends are run in infer_test.py
BACKENDS=${BACKENDS:="onnx libtorch plan"}

function run_unit_tests() {
    echo "Running unit tests: ${INFER_TEST}"
    python $INFER_TEST >$CLIENT_LOG 2>&1
    if [ $? -ne 0 ]; then
        cat $CLIENT_LOG
        echo -e "\n***\n*** Test Failed\n***"
        RET=1
    else
        check_test_results $TEST_RESULT_FILE $EXPECTED_NUM_TESTS
        if [ $? -ne 0 ]; then
            cat $CLIENT_LOG
            echo -e "\n***\n*** Test Result Verification Failed\n***"
            RET=1
        fi
    fi
}

function setup_model_repo() {
    model_repo=${1:-"models"}
    backends=${2:-${BACKENDS}}
    types=${3:-"float32_float32_float32 object_object_object"}
    echo "[setup_model_repo] model_repo: ${model_repo}, backends: ${backends}"
    rm -rf ${model_repo} && mkdir ${model_repo}
    for BACKEND in ${backends}; do
        for TYPE in ${types}; do
            model="${BACKEND}_${TYPE}"
	    echo "Copying ${DATADIR}/${model} to ${model_repo}."
            cp -r "${DATADIR}/${model}" "${model_repo}/"
            # Remove version policy from config.pbtxt
            sed -i '/^version_policy/d' ${model_repo}/${model}/config.pbtxt
        done
    done
}

function load_models() {
    model_repo=${1:-"models"}
    for model in `ls ${model_repo}`; do
	echo "Loading model: ${model}"
	code=`curl -s -w %{http_code} -X POST localhost:8000/v2/repository/models/${model}/load`
	if [ "$code" != "200" ]; then
	    echo -e "\n***\n*** Test Failed. Failed to load model: ${model}\n***"
	    RET=1
	fi
    done
}

set +e
setup_model_repo
set -e

# Create model with name that has all types of allowed characters
DUMMY_MODEL="Model_repo-1.0"
cp -r models/libtorch_float32_float32_float32 models/$DUMMY_MODEL
sed -i 's/libtorch_float32_float32_float32/Model_repo-1.0/g' models/$DUMMY_MODEL/config.pbtxt

SERVER=/opt/tritonserver/bin/tritonserver
source ../common/util.sh

rm -f *.log*

## Setup local MINIO server
# dl.min.io no longer serves community binaries (HTTP 410); pin the last
# GitHub release that publishes them and verify its checksum.
MINIO_RELEASE="RELEASE.2025-09-07T16-13-09Z"
case "$(uname -m)" in
    x86_64)
        MINIO_ARCH="amd64"
        MINIO_SHA256="7c5bd8512c6e966455b1d198209358b2d191c77a83ab377c4073281065fb855f"
        ;;
    aarch64)
        MINIO_ARCH="arm64"
        MINIO_SHA256="5c83cd2cf151717ba0243f73e1c7802ff36e272b67144bdd7f1f7d684fd6f03d"
        ;;
    *)
        echo "Unsupported architecture $(uname -m) for MinIO"
        exit 1
        ;;
esac
(wget -O minio "https://github.com/minio/minio/releases/download/${MINIO_RELEASE}/minio.linux-${MINIO_ARCH}.${MINIO_RELEASE}" && \
    echo "${MINIO_SHA256}  minio" | sha256sum -c - && \
    chmod +x minio && \
    mv minio /usr/local/bin && \
    mkdir /usr/local/share/minio && \
    mkdir /etc/minio)

export MINIO_ACCESS_KEY="minio"
# Specify MINIO CI env to allow using root disk
# https://github.com/minio/minio/issues/15030
export MINIO_CI_CD=true
MINIO_VOLUMES="/usr/local/share/minio/"
MINIO_OPTS="-C /etc/minio --address 127.0.0.1:4572"
export MINIO_SECRET_KEY="miniostorage"

(curl -O https://raw.githubusercontent.com/minio/minio-service/master/linux-systemd/minio.service && \
    mv minio.service /etc/systemd/system)

# Start minio server
/usr/local/bin/minio server $MINIO_OPTS $MINIO_VOLUMES &
MINIO_PID=$!

export AWS_ACCESS_KEY_ID=minio && \
    export AWS_SECRET_ACCESS_KEY=miniostorage

# Force version to 0.07 to prevent failures due to version changes
python -m pip install awscli-local==0.07

# Needed to set correct port for awscli-local
ENDPOINT_FLAG="--endpoint-url=http://localhost:4572"

# Cleanup bucket if exists
awslocal $ENDPOINT_FLAG s3 rm s3://demo-bucket1.0 --recursive --include "*" && \
    awslocal $ENDPOINT_FLAG s3 rb s3://demo-bucket1.0 || true

# Create and add data to bucket
awslocal $ENDPOINT_FLAG s3 mb s3://demo-bucket1.0 && \
    awslocal $ENDPOINT_FLAG s3 sync models s3://demo-bucket1.0

RET=0

# Test with hostname and IP address
echo "=== Running hostname/IP tests ==="
for HOST in "127.0.0.1" "localhost"; do
    SERVER_ARGS="--model-repository=s3://$HOST:4572/demo-bucket1.0 --model-control-mode=explicit"
    if [ "$HOST" = "127.0.0.1" ]; then
        SERVER_LOG="./inference_server_hostname.log"
    else
        SERVER_LOG="./inference_server_ip.log"
    fi

    run_server
    if [ "$SERVER_PID" == "0" ]; then
        echo -e "\n***\n*** Failed to start $SERVER\n***"
        cat $SERVER_LOG
        # Kill minio server
        kill $MINIO_PID
        wait $MINIO_PID
        exit 1
    fi

    set +e
    load_models
    run_unit_tests

    # Try to load model with name that checks for all types of allowed characters
    code=`curl -s -w %{http_code} -X POST localhost:8000/v2/repository/models/${DUMMY_MODEL}/load`
    if [ "$code" != "200" ]; then
        echo -e "\n***\n*** Test Failed\n***"
        RET=1
    fi
    set -e

    kill $SERVER_PID
    wait $SERVER_PID
done

# Test with Polling
echo "=== Running polling tests ==="
SERVER_ARGS="--model-repository=s3://localhost:4572/demo-bucket1.0 --model-control-mode=poll"
SERVER_LOG="./inference_server_poll.log"

run_server
if [ "$SERVER_PID" == "0" ]; then
    echo -e "\n***\n*** Failed to start $SERVER\n***"
    cat $SERVER_LOG
    # Kill minio server
    kill $MINIO_PID
    wait $MINIO_PID
    exit 1
fi

cp -r models/libtorch_float32_float32_float32/1 models/libtorch_float32_float32_float32/4
awslocal $ENDPOINT_FLAG s3 sync models s3://demo-bucket1.0

sleep 20

set +e
CURL_LOG=$(curl -X POST localhost:8000/v2/repository/index)
if [[ "$CURL_LOG" != *"{\"name\":\"libtorch_float32_float32_float32\",\"version\":\"3\",\"state\":\"UNAVAILABLE\",\"reason\":\"unloaded\"}"* ]]; then
    echo -e "\n***\n*** Failed. Server did not unload libtorch_float32_float32_float32 version 3\n***"
    RET=1
fi

if [[ "$CURL_LOG" != *"{\"name\":\"libtorch_float32_float32_float32\",\"version\":\"4\",\"state\":\"READY\"}"* ]]; then
    echo -e "\n***\n*** Failed. Server did not load libtorch_float32_float32_float32 version 4\n***"
    RET=1
fi
set -e

kill $SERVER_PID
wait $SERVER_PID

# Destroy bucket
awslocal $ENDPOINT_FLAG s3 rm s3://demo-bucket1.0 --recursive --include "*" && \
    awslocal $ENDPOINT_FLAG s3 rb s3://demo-bucket1.0

# Test with Polling, no model configuration file - with strict model config disabled
echo "=== Running autocomplete tests ==="
AUTOCOMPLETE_BACKENDS="onnx"
export BACKENDS=${AUTOCOMPLETE_BACKENDS}

set +e
setup_model_repo

TYPES="float32_float32_float32 object_object_object"
for BACKEND in ${AUTOCOMPLETE_BACKENDS}; do
    for TYPE in ${TYPES}; do
        model="${BACKEND}_${TYPE}"
        # Config files specify things expected by unit test like label_filename
        # and max_batch_size for comparing results, so remove some key fields
        # for autocomplete to fill that won't break the unit test.
        sed -i '/^input {/,/^}/d' models/${model}/config.pbtxt
        sed -i '/^output {/,/^}/d' models/${model}/config.pbtxt
    done
done
set -e

awslocal $ENDPOINT_FLAG s3 mb s3://demo-bucket1.0 && \
    awslocal $ENDPOINT_FLAG s3 sync models s3://demo-bucket1.0

SERVER_ARGS="--model-repository=s3://localhost:4572/demo-bucket1.0 --model-control-mode=poll --strict-model-config=false"
SERVER_LOG="./inference_server_noconfig.log"

run_server
if [ "$SERVER_PID" == "0" ]; then
    echo -e "\n***\n*** Failed to start $SERVER\n***"
    cat $SERVER_LOG
    # Kill minio server
    kill $MINIO_PID
    wait $MINIO_PID
    exit 1
fi

run_unit_tests

kill $SERVER_PID
wait $SERVER_PID

# Destroy bucket
awslocal $ENDPOINT_FLAG s3 rm s3://demo-bucket1.0 --recursive --include "*" && \
    awslocal $ENDPOINT_FLAG s3 rb s3://demo-bucket1.0

# Test for multiple model repositories using S3 cloud storage
echo "=== Running multiple-model-repository tests ==="
BACKENDS1="libtorch"
BACKENDS2="onnx plan"
export BACKENDS="$BACKENDS1 $BACKENDS2"

set +e
setup_model_repo "models1" "${BACKENDS1}"
setup_model_repo "models2" "${BACKENDS2}"
set -e

BUCKET_NAME="demo-bucket"
MODEL_REPO_ARGS=""
for BUCKET_SUFFIX in 1 2; do
    # Cleanup bucket if exists
    awslocal $ENDPOINT_FLAG s3 rm s3://$BUCKET_NAME$BUCKET_SUFFIX --recursive --include "*" && \
        awslocal $ENDPOINT_FLAG s3 rb s3://$BUCKET_NAME$BUCKET_SUFFIX || true

    # Create and add data to bucket
    awslocal $ENDPOINT_FLAG s3 mb s3://$BUCKET_NAME$BUCKET_SUFFIX && \
        awslocal $ENDPOINT_FLAG s3 sync models$BUCKET_SUFFIX s3://$BUCKET_NAME$BUCKET_SUFFIX

    MODEL_REPO_ARGS="$MODEL_REPO_ARGS --model-repository=s3://localhost:4572/$BUCKET_NAME$BUCKET_SUFFIX"
done

SERVER_ARGS="$MODEL_REPO_ARGS --model-control-mode=explicit"
SERVER_LOG="./inference_server.multi.log"

run_server
if [ "$SERVER_PID" == "0" ]; then
    echo -e "\n***\n*** Failed to start $SERVER\n***"
    cat $SERVER_LOG
    # Kill minio server
    kill $MINIO_PID
    wait $MINIO_PID
    exit 1
fi

set +e
load_models "models1"
load_models "models2"
run_unit_tests
set -e

kill $SERVER_PID
wait $SERVER_PID

# Test access decline
AWS_SECRET_ACCESS_KEY_BACKUP=$AWS_SECRET_ACCESS_KEY
export AWS_SECRET_ACCESS_KEY="[Invalid]"
SERVER_ARGS="--model-repository=s3://localhost:4572/${BUCKET_NAME}1 --exit-timeout-secs=120"
SERVER_LOG="./inference_server.access_decline.log"
run_server
if [ "$SERVER_PID" != "0" ]; then
    echo -e "\n***\n*** Unexpected server start $SERVER\n***"
    cat $SERVER_LOG
    kill $SERVER_PID
    wait $SERVER_PID
    RET=1
else
  # MinIO does not appear to reply on access decline, but other implementations
  # might provide extra messages, so make sure Triton will print the messages.
  EXPECTED_MSG="Unable to create S3 filesystem client. Check account credentials. Exception: '' Message: 'No response body.'"
  if ! grep "$EXPECTED_MSG" $SERVER_LOG; then
    echo -e "\n***\n*** Expected error message not found\n***"
    cat $SERVER_LOG
    RET=1
  fi
fi
# Restore keys for destroying buckets
export AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY_BACKUP

# Destroy buckets
for BUCKET_SUFFIX in 1 2; do
    awslocal $ENDPOINT_FLAG s3 rm s3://$BUCKET_NAME$BUCKET_SUFFIX --recursive --include "*" && \
        awslocal $ENDPOINT_FLAG s3 rb s3://$BUCKET_NAME$BUCKET_SUFFIX || true
done

# Kill minio server
kill $MINIO_PID
wait $MINIO_PID

# Test the S3 client will not advertise HTTP/2
TEST_LOG="./http2_advertise_test.log"
python3 mock_s3_service.py > $TEST_LOG 2>&1 &
sleep 2  # make sure the mock service has started
SERVER_LOG="./http2_advertise_test.server.log"
SERVER_ARGS="--model-repository=s3://localhost:8080/dummy-bucket --exit-timeout-secs=120"
run_server
if [ "$SERVER_PID" != "0" ]; then
    echo -e "\n***\n*** Unexpected server start $SERVER\n***"
    cat $SERVER_LOG
    kill $SERVER_PID
    wait $SERVER_PID
    RET=1
else
    sleep 2  # make sure the mock service has stopped
    PASSED_MSG="TEST PASSED"
    if ! grep "$PASSED_MSG" $TEST_LOG; then
        echo -e "\n***\n*** S3 client HTTP/2 advertise test failed\n***"
        cat $TEST_LOG
        RET=1
    fi
fi

# Test S3 addressing style (path-style vs virtual-hosted-style).
#
# Verifies the S3_USE_VIRTUAL_ADDRESSING env var and the use_virtual_addressing
# credential-file field control how the S3 client addresses the bucket. The mock
# service records whether requests arrive path-style (Host: <endpoint>) or
# virtual-hosted-style (Host: <bucket>.<endpoint>). The server is expected to
# fail to start (the mock does not serve a real model repository); the assertion
# is purely on the observed addressing style.
ADDR_BUCKET="dummy-bucket"
ADDR_PORT=8080
# Virtual-hosted-style addressing makes the S3 client connect to
# "<bucket>.localhost". Whether "*.localhost" resolves to loopback is
# platform/resolver dependent (not all runners special-case it beyond the bare
# "localhost"), so map the bucket-prefixed hostname to loopback explicitly to
# guarantee the request reaches the mock. Without this the virtual-hosted cases
# could time out on name resolution and fail regardless of the addressing style
# the client actually chose.
ADDR_VHOST="${ADDR_BUCKET}.localhost"
ADDR_HOSTS_LINE="127.0.0.1 ${ADDR_VHOST}"
ADDR_HOSTS_ADDED=0
if ! grep -qE "[[:space:]]${ADDR_VHOST}(\$|[[:space:]])" /etc/hosts; then
    if echo "${ADDR_HOSTS_LINE}" >> /etc/hosts 2>/dev/null; then
        ADDR_HOSTS_ADDED=1
    else
        echo "*** Warning: could not add ${ADDR_VHOST} to /etc/hosts;"
        echo "*** virtual-hosted-style cases rely on it resolving to loopback."
    fi
fi

run_addressing_case() {
    # $1: distinct label for log filenames
    # $2: expected style ("path" or "virtual")
    local label=$1
    local expect=$2
    local test_log="./addressing_${label}_$$.log"
    local server_log="./addressing_${label}_$$.server.log"
    python3 mock_s3_addressing_service.py --port ${ADDR_PORT} --bucket ${ADDR_BUCKET} \
        --expect ${expect} --timeout 15 > ${test_log} 2>&1 &
    local mock_pid=$!
    sleep 2  # make sure the mock service has started

    SERVER_LOG="${server_log}"
    SERVER_ARGS="--model-repository=s3://localhost:${ADDR_PORT}/${ADDR_BUCKET} --exit-timeout-secs=120"
    run_server
    if [ "$SERVER_PID" != "0" ]; then
        echo -e "\n***\n*** Unexpected server start $SERVER (addressing ${label})\n***"
        cat $SERVER_LOG
        kill $SERVER_PID
        wait $SERVER_PID
        RET=1
    fi

    # Capture the mock's exit status without letting `set -e` abort the script
    # on a failing case, so the failure is reported and later cleanup still runs.
    set +e
    wait ${mock_pid}
    local mock_status=$?
    set -e
    if [ ${mock_status} -ne 0 ]; then
        echo -e "\n***\n*** S3 addressing test failed: expected ${expect}-style requests (${label})\n***"
        cat ${test_log}
        RET=1
    fi
}

echo "=== Running S3 addressing style tests ==="

# Ensure the /etc/hosts mapping and any generated credential files are removed
# even if a case fails and `set -e` aborts the script mid-way.
ADDR_CRED_FILES=""
cleanup_addressing() {
    if [ "${ADDR_HOSTS_ADDED}" = "1" ]; then
        grep -vE "^127\.0\.0\.1[[:space:]]+${ADDR_VHOST}\$" /etc/hosts > /etc/hosts.addr_tmp 2>/dev/null \
            && cat /etc/hosts.addr_tmp > /etc/hosts
        rm -f /etc/hosts.addr_tmp
        ADDR_HOSTS_ADDED=0
    fi
    if [ -n "${ADDR_CRED_FILES}" ]; then
        rm -f ${ADDR_CRED_FILES}
    fi
}
trap cleanup_addressing EXIT

# 1. Default: no setting -> path-style (preserves existing behavior).
unset S3_USE_VIRTUAL_ADDRESSING
unset TRITON_CLOUD_CREDENTIAL_PATH
run_addressing_case "default_path" "path"

# 2. Env var S3_USE_VIRTUAL_ADDRESSING=true -> virtual-hosted-style.
export S3_USE_VIRTUAL_ADDRESSING=true
run_addressing_case "envvar_virtual" "virtual"
unset S3_USE_VIRTUAL_ADDRESSING

# 3. Credential-file field use_virtual_addressing=true -> virtual-hosted-style.
CRED_FILE="./addressing_cred_$$.json"
ADDR_CRED_FILES="${ADDR_CRED_FILES} ${CRED_FILE}"
cat > ${CRED_FILE} <<EOF
{
  "s3": {
    "": {
      "key_id": "${AWS_ACCESS_KEY_ID}",
      "secret_key": "${AWS_SECRET_ACCESS_KEY}",
      "use_virtual_addressing": true
    }
  }
}
EOF
export TRITON_CLOUD_CREDENTIAL_PATH=${CRED_FILE}
run_addressing_case "credfile_virtual" "virtual"
unset TRITON_CLOUD_CREDENTIAL_PATH
rm -f ${CRED_FILE}

# 4. Credential file present but WITHOUT the use_virtual_addressing field, with
#    the S3_USE_VIRTUAL_ADDRESSING env var set -> virtual-hosted-style. This
#    guards against the credential-file path ignoring the environment variable
#    (the env-var constructor is not invoked when TRITON_CLOUD_CREDENTIAL_PATH
#    is set, so the JSON path must fall back to the env var).
CRED_FILE_NOFLAG="./addressing_cred_noflag_$$.json"
ADDR_CRED_FILES="${ADDR_CRED_FILES} ${CRED_FILE_NOFLAG}"
cat > ${CRED_FILE_NOFLAG} <<EOF
{
  "s3": {
    "": {
      "key_id": "${AWS_ACCESS_KEY_ID}",
      "secret_key": "${AWS_SECRET_ACCESS_KEY}"
    }
  }
}
EOF
export TRITON_CLOUD_CREDENTIAL_PATH=${CRED_FILE_NOFLAG}
export S3_USE_VIRTUAL_ADDRESSING=true
run_addressing_case "credfile_envvar_virtual" "virtual"
unset S3_USE_VIRTUAL_ADDRESSING
unset TRITON_CLOUD_CREDENTIAL_PATH
rm -f ${CRED_FILE_NOFLAG}

# Best-effort cleanup here as well; the EXIT trap guarantees it on failure.
cleanup_addressing
trap - EXIT

# Print and return test result
if [ $RET -eq 0 ]; then
    echo -e "\n***\n*** Test Passed\n***"
else
    echo -e "\n***\n*** Test Failed\n***"
fi
exit $RET
