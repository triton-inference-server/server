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

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from tests.utils import setup_fastapi_app, setup_server


@pytest.fixture(scope="module")
def app():
    model_repository = str(Path(__file__).parent / "vllm_batching_models")
    server = setup_server(model_repository)
    try:
        yield setup_fastapi_app(tokenizer="", server=server, backend="vllm")
    finally:
        server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, input_name, stream",
    [
        ("completions", "prompt", False),
        ("completions", "prompt", True),
        ("embeddings", "input", False),
    ],
)
async def test_batches_vllm_format_requests_on_python_backend(
    app, route, input_name, stream
):
    options = {"model": "batched_python"}
    if stream:
        options["stream"] = True
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        responses = await asyncio.gather(
            *(
                client.post(f"/v1/{route}", json={**options, input_name: text})
                for text in ("one", "second")
            )
        )

    for response in responses:
        assert response.status_code == 200, response.text

    # Each output includes the size of the batch received by execute().
    if stream:
        chunks = []
        for response in responses:
            assert response.headers["content-type"].startswith("text/event-stream")
            chunk, done = response.text.strip().split("\n\n")
            assert done == "data: [DONE]"
            chunks.append(json.loads(chunk.removeprefix("data: ")))
        assert [chunk["choices"][0]["text"] for chunk in chunks] == [
            "2:one",
            "2:second",
        ]
    elif route == "completions":
        assert [r.json()["choices"][0]["text"] for r in responses] == [
            "2:one",
            "2:second",
        ]
    else:
        assert [r.json()["data"][0]["embedding"] for r in responses] == [
            [2.0, 3.0],
            [2.0, 6.0],
        ]
