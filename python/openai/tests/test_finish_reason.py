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

import ctypes
import json
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import List, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

_FRONTEND_DIR = str(Path(__file__).resolve().parent.parent / "openai_frontend")
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

try:
    import tritonserver
except ModuleNotFoundError:
    tritonserver = ModuleType("tritonserver")
    tritonserver.DataType = SimpleNamespace(UINT32="uint32", INT32="int32")
    tritonserver.Tensor = SimpleNamespace
    tritonserver.InferenceResponse = SimpleNamespace
    tritonserver.Model = SimpleNamespace
    tritonserver.Server = SimpleNamespace
    tritonserver._api = SimpleNamespace(
        _response=SimpleNamespace(InferenceResponse=SimpleNamespace)
    )
    sys.modules["tritonserver"] = tritonserver

from engine.triton_engine import TritonLLMEngine  # noqa: E402
from frontend.fastapi_frontend import FastApiFrontend  # noqa: E402
from schemas.openai import (  # noqa: E402
    ChatCompletionMessageToolCall,
    ChatCompletionResponseMessage,
    Function1,
)


class _SyntheticTensor:
    def __init__(self, buf, data_type):
        self._buf = buf
        self.size = ctypes.sizeof(buf)
        self.shape = (1,)
        self.data_type = data_type
        self.data_ptr = ctypes.addressof(buf)

    @classmethod
    def from_string(cls, value: str):
        raw = value.encode("utf-8")
        packed = struct.pack("<I", len(raw)) + raw
        return cls(ctypes.create_string_buffer(packed, len(packed)), "bytes")

    @classmethod
    def from_uint32(cls, value: int):
        return cls(ctypes.c_uint32(value), tritonserver.DataType.UINT32)


class _SyntheticModel:
    version = 1

    def __init__(
        self,
        finish_reason: Optional[str],
        *,
        backend: str = "vllm",
        supports_return_finish_reason: bool = True,
        always_emit_finish_reason: bool = False,
        decoupled_empty_final: bool = False,
        output_chunks: Optional[List[str]] = None,
        completion_tokens: int = 5,
    ):
        self.finish_reason = finish_reason
        self.backend = backend
        self.supports_return_finish_reason = supports_return_finish_reason
        self.always_emit_finish_reason = always_emit_finish_reason
        self.decoupled_empty_final = decoupled_empty_final
        self.output_chunks = output_chunks or ["hello ", "world"]
        self.completion_tokens = completion_tokens
        self.last_inputs = None

    def config(self):
        inputs = [{"name": "exclude_input_in_output"}]
        if self.supports_return_finish_reason:
            inputs.append({"name": "return_finish_reason"})
        return {
            "backend": self.backend,
            "input": inputs,
            "output": [{"name": "text_output"}, {"name": "finish_reason"}],
        }

    def create_request(self, inputs):
        self.last_inputs = inputs
        return inputs

    def _should_emit_finish_reason(self, req) -> bool:
        if self.always_emit_finish_reason:
            return self.finish_reason is not None
        if "return_finish_reason" not in req:
            return False
        flag = bool(np.asarray(req["return_finish_reason"]).flat[0])
        return flag and self.finish_reason is not None

    async def async_infer(self, req):
        is_stream = bool(np.asarray(req["stream"]).flat[0])
        emit_reason = self._should_emit_finish_reason(req)

        if is_stream:
            for idx, chunk in enumerate(self.output_chunks):
                is_last = idx == len(self.output_chunks) - 1
                outputs = {
                    "text_output": _SyntheticTensor.from_string(chunk),
                    "num_input_tokens": _SyntheticTensor.from_uint32(3),
                    "num_output_tokens": _SyntheticTensor.from_uint32(1),
                }
                if emit_reason:
                    # Mimic vllm_backend: intermediate chunks send str(None) == "None".
                    reason_str = self.finish_reason if is_last else "None"
                    outputs["finish_reason"] = _SyntheticTensor.from_string(reason_str)
                final_flag = is_last and not self.decoupled_empty_final
                yield SimpleNamespace(outputs=outputs, final=final_flag)
            if self.decoupled_empty_final:
                yield SimpleNamespace(outputs={}, final=True)
        else:
            outputs = {
                "text_output": _SyntheticTensor.from_string(
                    "".join(self.output_chunks)
                ),
                "num_input_tokens": _SyntheticTensor.from_uint32(3),
                "num_output_tokens": _SyntheticTensor.from_uint32(
                    self.completion_tokens
                ),
            }
            if emit_reason:
                outputs["finish_reason"] = _SyntheticTensor.from_string(
                    self.finish_reason
                )
            yield SimpleNamespace(
                outputs=outputs,
                final=not self.decoupled_empty_final,
            )
            if self.decoupled_empty_final:
                yield SimpleNamespace(outputs={}, final=True)


def _build_client(models, tool_call_parser=None):
    server = SimpleNamespace(
        model=models.__getitem__,
        models=lambda **kwargs: {(name, 1): model for name, model in models.items()},
        options=SimpleNamespace(model_repository=[]),
    )
    engine = TritonLLMEngine(
        server=server,
        tokenizer=None,
        default_max_tokens=8,
    )
    if tool_call_parser is not None:
        engine.tool_call_parser = tool_call_parser
    for metadata in engine.model_metadata.values():
        metadata.tokenizer = SimpleNamespace(apply_chat_template=lambda **kw: "prompt")
    return TestClient(FastApiFrontend(engine).app)


def _parse_sse(raw_text: str) -> List[dict]:
    events = []
    for line in raw_text.splitlines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            if payload == "[DONE]":
                break
            events.append(json.loads(payload))
    return events


@pytest.mark.parametrize(
    "route, extra_payload",
    [
        ("/v1/completions", {"prompt": "test", "max_tokens": 5}),
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 6,
                "max_completion_tokens": 5,
            },
        ),
    ],
)
def test_non_streaming_finish_reason_propagation(route, extra_payload):
    models = {
        "budget": _SyntheticModel("length", completion_tokens=5),
        "natural-stop": _SyntheticModel("stop", completion_tokens=5),
        "filtered": _SyntheticModel("content_filter", completion_tokens=5),
        "unknown-abort": _SyntheticModel("abort", completion_tokens=5),
        "older-model": _SyntheticModel(
            "length", supports_return_finish_reason=False, completion_tokens=5
        ),
        "explicit-output": _SyntheticModel(
            "length",
            supports_return_finish_reason=False,
            always_emit_finish_reason=True,
            completion_tokens=5,
        ),
        "decoupled-two-resp": _SyntheticModel(
            "length", decoupled_empty_final=True, completion_tokens=5
        ),
        "trtllm-with-input": _SyntheticModel(
            "length",
            backend="tensorrtllm",
            supports_return_finish_reason=True,
            completion_tokens=5,
        ),
    }

    expected = {
        "budget": "length",
        "natural-stop": "stop",
        "filtered": "content_filter",
        "unknown-abort": "stop",
        "older-model": "stop",
        "explicit-output": "length",
        "decoupled-two-resp": "length",
        "trtllm-with-input": "length",
    }

    with _build_client(models) as client:
        for name, expected_reason in expected.items():
            resp = client.post(route, json={"model": name, **extra_payload})
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["usage"]["completion_tokens"] == 5
            assert body["choices"][0]["finish_reason"] == expected_reason

            if models[name].supports_return_finish_reason:
                assert "return_finish_reason" in models[name].last_inputs
                expected_shape = (1, 1) if models[name].backend != "vllm" else (1,)
                assert (
                    models[name].last_inputs["return_finish_reason"].shape
                    == expected_shape
                )
                assert bool(
                    np.asarray(models[name].last_inputs["return_finish_reason"]).flat[0]
                )
            else:
                assert "return_finish_reason" not in models[name].last_inputs


@pytest.mark.parametrize(
    "route, extra_payload",
    [
        ("/v1/completions", {"prompt": "test", "max_tokens": 5, "stream": True}),
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "test"}],
                "max_completion_tokens": 5,
                "stream": True,
            },
        ),
    ],
)
def test_streaming_finish_reason_propagation(route, extra_payload):
    models = {
        "budget": _SyntheticModel("length"),
        "natural-stop": _SyntheticModel("stop"),
        "decoupled-two-resp": _SyntheticModel("length", decoupled_empty_final=True),
        "older-model": _SyntheticModel("length", supports_return_finish_reason=False),
    }
    expected = {
        "budget": "length",
        "natural-stop": "stop",
        "decoupled-two-resp": "length",
        "older-model": "stop",
    }

    with _build_client(models) as client:
        for name, expected_reason in expected.items():
            resp = client.post(route, json={"model": name, **extra_payload})
            assert resp.status_code == 200, resp.text
            events = _parse_sse(resp.text)
            finish_reasons = [
                e["choices"][0].get("finish_reason")
                for e in events
                if e.get("choices") and e["choices"][0].get("finish_reason") is not None
            ]
            assert finish_reasons == [expected_reason]


def test_chat_tool_calls_vs_length_precedence():
    class _StubToolParser:
        def __init__(self, _tokenizer):
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

        def parse_tool_calls(self, text, role, backend):
            return ChatCompletionResponseMessage(
                content="",
                role=role,
                tool_calls=[
                    ChatCompletionMessageToolCall(
                        id="call_1",
                        type="function",
                        function=Function1(name="get_weather", arguments=text),
                    )
                ],
            )

        def parse_tool_calls_streaming(self, current_text, delta_text, backend):
            if not self.prev_tool_call_arr:
                self.prev_tool_call_arr.append(
                    {"name": "get_weather", "arguments": {"city": "Paris"}}
                )
                self.streamed_args_for_tool.append(current_text)
            else:
                self.streamed_args_for_tool[0] = current_text
            return None

    models = {
        "tool-stop": _SyntheticModel("stop", output_chunks=['{"city":"Paris"}']),
        "tool-length": _SyntheticModel("length", output_chunks=['{"city":"Par']),
    }
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    with _build_client(models, tool_call_parser=_StubToolParser) as client:
        resp_stop = client.post(
            "/v1/chat/completions",
            json={
                "model": "tool-stop",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
            },
        )
        assert resp_stop.status_code == 200, resp_stop.text
        assert resp_stop.json()["choices"][0]["finish_reason"] == "tool_calls"

        resp_length = client.post(
            "/v1/chat/completions",
            json={
                "model": "tool-length",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "max_completion_tokens": 5,
            },
        )
        assert resp_length.status_code == 200, resp_length.text
        assert resp_length.json()["choices"][0]["finish_reason"] == "length"

        stream_stop = client.post(
            "/v1/chat/completions",
            json={
                "model": "tool-stop",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "stream": True,
            },
        )
        assert stream_stop.status_code == 200, stream_stop.text
        stop_reasons = [
            e["choices"][0]["finish_reason"]
            for e in _parse_sse(stream_stop.text)
            if e.get("choices") and e["choices"][0].get("finish_reason") is not None
        ]
        assert stop_reasons == ["tool_calls"]

        stream_length = client.post(
            "/v1/chat/completions",
            json={
                "model": "tool-length",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "max_completion_tokens": 5,
                "stream": True,
            },
        )
        assert stream_length.status_code == 200, stream_length.text
        length_reasons = [
            e["choices"][0]["finish_reason"]
            for e in _parse_sse(stream_length.text)
            if e.get("choices") and e["choices"][0].get("finish_reason") is not None
        ]
        assert length_reasons == ["length"]
