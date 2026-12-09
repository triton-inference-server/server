<!--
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
-->

# Metrics

Triton provides [Prometheus](https://prometheus.io/) metrics
indicating GPU and request statistics. By default, these metrics are
available at http://localhost:8002/metrics. The metrics are only
available by accessing the endpoint, and are not pushed or published
to any remote server. The metric format is plain text so you can view
them directly, for example:

```
$ curl localhost:8002/metrics
```

The `tritonserver --allow-metrics=false` option can be used to disable
all metric reporting, while the `--allow-gpu-metrics=false` and
`--allow-cpu-metrics=false` can be used to disable just the GPU and CPU
metrics respectively.

The `--metrics-port` option can be used to select a different port. By default,
Triton reuses the `--http-address` option for the metrics endpoint and binds the
http and metrics endpoints to the same specific address when http service is
enabled. If http service is not enabled, the metric address will bind to `0.0.0.0`
by default. To uniquely specify the metric endpoint, `--metrics-address` option
can be used. See the `tritonserver --help` output for more info on these CLI options.

To change the interval at which metrics are polled/updated, see the `--metrics-interval-ms` flag. Metrics that are updated "Per Request" are unaffected by this interval setting. This interval only applies to metrics that are designated as "Per Interval" in the tables of each section below:

- [Inference Request Metrics](#inference-request-metrics)
- [GPU Metrics](#gpu-metrics)
- [CPU Metrics](#cpu-metrics)
- [Pinned Memory Metrics](#pinned-memory-metrics)
- [Response Cache Metrics](#response-cache-metrics)
- [Custom Metrics](#custom-metrics)

## Inference Request Metrics

### Counts

For models that do not support batching, *Request Count*, *Inference
Count* and *Execution Count* will be equal, indicating that each
inference request is executed separately.

For models that support batching, the count metrics can be interpreted
to determine average batch size as *Inference Count* / *Execution
Count*. The count metrics are illustrated by the following examples:

* Client sends a single batch-1 inference request. *Request Count* =
  1, *Inference Count* = 1, *Execution Count* = 1.

* Client sends a single batch-8 inference request. *Request Count* =
  1, *Inference Count* = 8, *Execution Count* = 1.

* Client sends 2 requests: batch-1 and batch-8. Dynamic batcher is not
  enabled for the model. *Request Count* = 2, *Inference Count* = 9,
  *Execution Count* = 2.

* Client sends 2 requests: batch-1 and batch-1. Dynamic batcher is
  enabled for the model and the 2 requests are dynamically batched by
  the server. *Request Count* = 2, *Inference Count* = 2, *Execution
  Count* = 1.

* Client sends 2 requests: batch-1 and batch-8. Dynamic batcher is
  enabled for the model and the 2 requests are dynamically batched by
  the server. *Request Count* = 2, *Inference Count* = 9, *Execution
  Count* = 1.

|Category      |Metric          |Metric Name |Description                            |Granularity|Frequency    |
|--------------|----------------|------------|---------------------------|-----------|-------------|
|Count         |Success Count   |`nv_inference_request_success` |Number of successful inference requests received by Triton (each request is counted as 1, even if the request contains a batch) |Per model  |Per request  |
|              |Failure Count   |`nv_inference_request_failure` |Number of failed inference requests received by Triton (each request is counted as 1, even if the request contains a batch) |Per model  |Per request  |
|              |Inference Count |`nv_inference_count` |Number of inferences performed (a batch of "n" is counted as "n" inferences, does not include cached requests)|Per model|Per request|
|              |Execution Count |`nv_inference_exec_count` |Number of inference batch executions (see [Inference Request Metrics](#inference-request-metrics), does not include cached requests)|Per model|Per request|
|              |Pending Request Count |`nv_inference_pending_request_count` |Number of inference requests awaiting execution by a backend. This number is incremented when a request is enqueued to the server (`TRITONSERVER_ServerInferAsync`) and is decremented when a backend is about to start executing the request. More details can be found below. |Per model|Per request|

#### Failure Count Categories

| Failed Request Reason |Description |
|------------|------------|
| REJECTED  | Number of inference failures due to request timeout in the scheduler. |
| CANCELED  |  Number of inference failures due to request cancellation in the core. |
| BACKEND |  Number of inference failures during execution of requests in the backend/model. |
| OTHER  | Number of inference failures due to other uncategorized reasons in the core. |

> **Note**
>
> Ensemble failure metrics will reflect the failure counts of their composing models as well as the parent model, but currently do not capture the same granularity for the "reason" label and will default to the "OTHER" reason.
>
> For example, if EnsembleA contains ModelA, and ModelA experiences a failed request due to a queue/backlog timeout in the scheduler, ModelA will have a failed request metric reflecting `reason=REJECTED` and `count=1`.
> Additionally, EnsembleA will have a failed request metric reflecting `reason=OTHER` and `count=2`.
> The `count=2` reflects 1 from the internally failed request captured by ModelA, as well as 1 from the failed top-level request sent to EnsembleA by the user/client.
> The `reason=OTHER` reflects that fact that the ensemble doesn't currently capture the specific reason why
> ModelA's request failed at this time.

#### Pending Request Count (Queue Size) Per-Model

The *Pending Request Count* reflects the number of requests that have been
received by Triton core via `TRITONSERVER_InferAsync`, but have not yet
started execution by a backend model instance
(`TRITONBACKEND_ModelInstanceExecute`).

For all intents and purposes, the
"pending request count" and "queue size" per-model can be used
interchangeably, and the number reflected in the metric should
intuitively represent the number of requests that are not currently
being executed by any model instances. In simple terms, if you send a 100
requests to a model that can only handle 5 requests concurrently, then you
should see a pending count of 95 for that model in most cases.

For those interested in more technical details, the term "pending request count"
is a bit more accurate than "queue size" because Triton is highly configurable,
and there are many places in Triton that a request be considered pending rather
than a single queue. Some of the most common will be called out below:
- Default Scheduler backlogs any requests not currently executing.
  - Assuming 1 available model instance with the default scheduler settings,
    and 10 requests are sent in rapid succession.
  - The 1st request should be picked up for
    execution immediately, and the remaining 9 requests should be considered
    pending for this model, until the 1st request is finished. Afterwards, the
    next request should be picked up and the pending count should be decremented
    to 8, and so on until all requests are finished and the pending count is 0.
- Dynamic Batcher queue for dynamically creating batches from requests.
  - Assuming 1 available model instance with the dynamic batch scheduler
    configured with `max_batch_size: 4` and a sufficiently large
    `max_queue_delay_microseconds` (or queue of requests),
    and 10 requests are sent in rapid succession.
  - The first 4 requests, or as large of a batch the scheduler could form,
    should be picked up for execution immediately, and the remaining 6 requests
    should be considered pending. After the batch finishes, the next batch
    should be picked up, decrementing the pending count again to 2 pending.
    Then finally since only 2 requests remain, the final 2 requests will be
    batched and picked up by the backend, decrementing the pending count to 0.
- Sequence Batcher queues and backlogs for ongoing sequence requests, some may
  be assigned sequence slots, some may not.
  - Sequence Batchers of both strategies (direct and oldest) will have pending
    counts that generally follow the same trend as the dynamic batching
    description above. The sequence batchers will immediately execute as many
    requests in a batch as it can based on the model/scheduler config settings,
    and any further requests will be considered pending until the previous batch
    finishes and the next batch can start.
- Rate Limiter queues for prepared batches of requests.
  - When rate limiting is enabled, requests can be held back from execution
    to satisfy the rate limit constraints that were configured.

There are some places where a request would not be considered pending:
- Ensemble Scheduler
  - The Ensemble Scheduler almost immediately enqueues any requests it receives
    into the composing model schedulers at the first step in the ensemble.
    Therefore, the requests could be considered pending by the composing model
    scheduler's, however from the ensemble's perspective, these requests have been
    scheduled.
- Frontends (HTTP/GRPC Servers)
  - Any requests sent from a client to a frontend server in-front of Triton
    may spend some time in the corresponding server's code mapping
    protocol-specific metadata to Triton metadata. Though this time is
    generally brief, it will not be considered pending from Triton's
    perspective until Triton core has received the request from the frontend.

### Latencies

Starting in 23.04, Triton exposes the ability to choose the types of metrics
that are published through the `--metrics-config` CLI options.

#### Counters

By default, the following
[Counter](https://prometheus.io/docs/concepts/metric_types/#counter)
metrics are used for latencies:

|Category      |Metric          |Metric Name |Description                            |Granularity|Frequency    |
|--------------|----------------|------------|---------------------------|-----------|-------------|
|Latency       |Request Time    |`nv_inference_request_duration_us` |Cumulative end-to-end inference request handling time (includes cached requests) |Per model  |Per request  |
|              |Queue Time      |`nv_inference_queue_duration_us` |Cumulative time requests spend waiting in the scheduling queue (includes cached requests) |Per model  |Per request  |
|              |Compute Input Time|`nv_inference_compute_input_duration_us` |Cumulative time requests spend processing inference inputs (in the framework backend, does not include cached requests)     |Per model  |Per request  |
|              |Compute Time    |`nv_inference_compute_infer_duration_us` |Cumulative time requests spend executing the inference model (in the framework backend, does not include cached requests)     |Per model  |Per request  |
|              |Compute Output Time|`nv_inference_compute_output_duration_us` |Cumulative time requests spend processing inference outputs (in the framework backend, does not include cached requests)     |Per model  |Per request  |

To disable these metrics specifically, you can set `--metrics-config counter_latencies=false`

#### Histograms

> **Note**
>
> The following Histogram feature is experimental for the time being and may be
> subject to change based on user feedback.

By default, the following
[Histogram](https://prometheus.io/docs/concepts/metric_types/#histogram)
metrics are used for latencies:

|Category      |Metric          |Metric Name |Description                |Granularity|Frequency    |
|--------------|----------------|------------|---------------------------|-----------|-------------|
|Latency       |Request to First Response Time    |`nv_inference_first_response_histogram_ms` |Histogram of end-to-end inference request to the first response time |Per model  |Per request  |
|Latency       |Request Time    |`nv_inference_request_histogram_us` |Histogram of end-to-end inference request handling time (includes cached requests) |Per model  |Per request  |
|              |Queue Time      |`nv_inference_queue_histogram_us` |Histogram of time requests spend waiting in the scheduling queue (includes cached requests) |Per model  |Per request  |
|              |Compute Input Time|`nv_inference_compute_input_histogram_us` |Histogram of time requests spend processing inference inputs (does not include cached requests) |Per model  |Per request  |
|              |Compute Time    |`nv_inference_compute_infer_histogram_us` |Histogram of time requests spend executing the inference model (does not include cached requests) |Per model  |Per request  |
|              |Compute Output Time|`nv_inference_compute_output_histogram_us` |Histogram of time requests spend processing inference outputs (does not include cached requests) |Per model  |Per request  |

Request, queue, and compute histograms are enabled by
`--metrics-config summary_latencies=simplified`. The first-response histogram
is enabled only by `histogram_latencies=true`. `summary_latencies=true` does
not publish these histograms; it keeps the Prometheus summary series described
below.

These duration histograms are cumulative. Every completed request is recorded,
and the update does not take the per-model statistics lock. Percentiles are
computed in PromQL, for example the 99th percentile of request latency over
the last five minutes:

```
histogram_quantile(0.99, sum by (le, model) (rate(nv_inference_request_histogram_us_bucket[5m])))
```

Default bucket boundaries run from 1 microsecond to 60 seconds in a geometric
sequence with ratio 1.2. `histogram_quantile` places the estimate inside the
bucket that contains the rank. If the observations sit on one edge of that
bucket and the estimate lands on the other, the relative error can be as large
as the bucket width, about 20%. Observations spread through the bucket are
closer. Override the boundaries per family with `model_metrics`, using the
metric names in the table above.

Each histogram above is composed of several sub-metrics. For each histogram
metric, there is a set of `le` (less than or equal to) thresholds tracking
the counter for each bucket. Additionally, there are `_count` and `_sum`
metrics that aggregate the count and observed values for each. For example,
see the following information exposed by the "Time to First Response" histogram
metrics:
```
# HELP nv_first_response_histogram_ms Duration from request to first response in milliseconds
# TYPE nv_first_response_histogram_ms histogram
nv_inference_first_response_histogram_ms_count{model="my_model",version="1"} 37
nv_inference_first_response_histogram_ms_sum{model="my_model",version="1"} 10771
nv_inference_first_response_histogram_ms{model="my_model",version="1", le="100"} 8
nv_inference_first_response_histogram_ms{model="my_model",version="1", le="500"} 30
nv_inference_first_response_histogram_ms{model="my_model",version="1", le="2000"} 36
nv_inference_first_response_histogram_ms{model="my_model",version="1", le="5000"} 37
nv_inference_first_response_histogram_ms{model="my_model",version="1", le="+Inf"} 37
```

Triton initializes histograms with default buckets for each, as shown above.
Buckets can be overridden per family by specifying `model_metrics` in the
model configuration. For example:
```
// config.pbtxt
model_metrics {
  metric_control: [
    {
      metric_identifier: {
        family: "nv_inference_first_response_histogram_ms"
      }
      histogram_options: {
        buckets: [ 1, 2, 4, 8 ]
      }
    }
  ]
}
```

> **Note**
>
> To apply changes to metric options dynamically, the model must be completely
> unloaded and then reloaded for the updates to take effect.

Currently, the following histogram families support custom buckets.
```
nv_inference_first_response_histogram_ms
nv_inference_request_histogram_us
nv_inference_queue_histogram_us
nv_inference_compute_input_histogram_us
nv_inference_compute_infer_histogram_us
nv_inference_compute_output_histogram_us
nv_cache_hit_histogram_us
nv_cache_miss_histogram_us
```

#### Latency detail (`summary_latencies`)

`summary_latencies` chooses how much of the request-latency distribution to
publish. Existing `true` and `false` values keep their previous meaning.
`false` is the same as `none`, and `true` is the same as `verbose`.

| Value | Also accepted as | What is published | How each request is recorded | Cost |
| --- | --- | --- | --- | --- |
| `none` | `false` (default) | Latency counters only, when `counter_latencies` is left at its default. No summary and no duration histogram. | Counters are incremented under the per-model statistics lock. | Same as a default server. |
| `simplified` |  | The duration histograms in the table above: `nv_inference_{request,queue,compute_input,compute_infer,compute_output}_histogram_us`. With the response cache enabled, `nv_cache_hit_histogram_us` and `nv_cache_miss_histogram_us` are added and the request histogram is omitted. | Every completion adds one sample to a lock-free histogram after the statistics lock is released. Buckets run from 1 microsecond to 60 seconds with ratio 1.2. Read P99 with `histogram_quantile`, as shown above. The estimate can miss the true value by up to one bucket, about 20% relative, when samples sit on the opposite edge of the bucket. | Distribution updates are off the statistics lock, so throughput stays close to `none`. |
| `verbose` | `true` | Prometheus summaries `nv_inference_*_summary_us`, with a `quantile` label. Cache hit and miss summaries are included when the response cache is enabled. The request summary is omitted when the cache is enabled. `summary_quantiles` overrides the default quantile/error pairs (`0.5:0.05`, `0.9:0.01`, `0.95:0.001`, `0.99:0.001`, `0.999:0.001`). | Every completion updates a CKMS quantile estimator while holding the per-model statistics lock. Each model has its own summary. | This is the historical `summary_latencies=true` behavior. The quantile update under that lock can drop throughput sharply on a small model. Issue [9003](https://github.com/triton-inference-server/server/issues/9003) saw identity HTTP traffic fall from about 85 thousand requests/s to about 5 thousand. Use `simplified` when an approximate P99 is enough. |

`histogram_latencies=true` is unchanged. It publishes only
`nv_inference_first_response_histogram_ms` and does not select a
`summary_latencies` level. An unrecognized `summary_latencies` value is
ignored and logged. `summary_quantiles` has no effect unless the level is
`true` or `verbose`.

See [histograms and summaries](https://prometheus.io/docs/practices/histograms/#histograms-and-summaries).


## GPU Metrics

GPU metrics are collected through the use of [DCGM](https://developer.nvidia.com/dcgm).
Collection of GPU metrics can be toggled with the `--allow-gpu-metrics` CLI flag.
If building Triton locally, the `TRITON_ENABLE_METRICS_GPU` CMake build flag can be used to toggle building the relevant code entirely.

|Category        |Metric            |Metric Name                 |Description                                            |Granularity|Frequency    |
|----------------|------------------|----------------------------|-------------------------------------------------------|-----------|-------------|
|GPU Utilization |Power Usage       |`nv_gpu_power_usage`        |GPU instantaneous power, in watts                      |Per GPU    |Per interval |
|                |Power Limit       |`nv_gpu_power_limit`        |Maximum GPU power limit, in watts                      |Per GPU    |Per interval |
|                |Energy Consumption|`nv_energy_consumption`     |GPU energy consumption since Triton started, in joules |Per GPU    |Per interval |
|                |GPU Utilization   |`nv_gpu_utilization`        |GPU utilization rate (0.0 - 1.0)                       |Per GPU    |Per interval |
|GPU Memory      |GPU Total Memory  |`nv_gpu_memory_total_bytes` |Total GPU memory, in bytes                             |Per GPU    |Per interval |
|                |GPU Used Memory   |`nv_gpu_memory_used_bytes`  |Used GPU memory, in bytes                              |Per GPU    |Per interval |


## CPU Metrics

Collection of CPU metrics can be toggled with the `--allow-cpu-metrics` CLI flag.
If building Triton locally, the `TRITON_ENABLE_METRICS_CPU` CMake build flag can be used to toggle building the relevant code entirely.

> **Note**
>
> CPU Metrics are currently only supported on Linux.
> They collect information from the [/proc filesystem](https://www.kernel.org/doc/html/latest/filesystems/proc.html) such as `/proc/stat` and `/proc/meminfo`.

|Category      |Metric          |Metric Name |Description                            |Granularity|Frequency    |
|--------------|----------------|------------|---------------------------|-----------|-------------|
|CPU Utilization | CPU Utilization | `nv_cpu_utilization` | Total CPU utilization rate [0.0 - 1.0] | Aggregated across all cores since last interval | Per interval |
|CPU Memory      | CPU Total Memory | `nv_cpu_memory_total_bytes` | Total CPU memory (RAM), in bytes | System-wide | Per interval |
|                | CPU Used Memory | `nv_cpu_memory_used_bytes` | Used CPU memory (RAM), in bytes | System-wide | Per interval |

## Pinned Memory Metrics

Starting in 24.01, Triton offers Pinned Memory metrics to monitor the utilization of the Pinned Memory pool.

|Category        |Metric            |Metric Name                 |Description                                            |Granularity|Frequency    |
|----------------|------------------|----------------------------|-------------------------------------------------------|-----------|-------------|
|Pinned Memory   |Total Pinned memory |`nv_pinned_memory_pool_total_bytes`        |Total Pinned memory, in bytes                      |All models    |Per interval |
|                |Used Pinned memory |`nv_pinned_memory_pool_used_bytes`        |Used Pinned memory, in bytes                      |All models    |Per interval |

## Response Cache Metrics

Cache metrics can be reported in two ways:

1. A base set of cache metrics will be reported
by Triton directly, such as the cache hit/miss counts and durations described
below.

2. As of 23.03, additional cache metrics may be reported depending on the
[cache implementation](response_cache.md#cache-implementations)
being used through Triton's [Metrics API](#custom-metrics).

### Triton-reported Response Cache Metrics

Compute latency metrics in the
[Inference Request Metrics table](#inference-request-metrics) above are
calculated for the time spent in model inference backends. If the response
cache is enabled for a given model (see [Response Cache](response_cache.md)
docs for more info), total inference times may be affected by response cache
lookup times.

On cache hits, "Cache Hit Time" indicates the time spent looking up the
response, and "Compute Input Time" /  "Compute Time" / "Compute Output Time"
are not recorded.

On cache misses, "Cache Miss Time" indicates the time spent looking up
the request hash and inserting the computed output tensor data into the cache.
Otherwise, "Compute Input Time" /  "Compute Time" / "Compute Output Time" will
be recorded as usual.

|Category      |Metric          |Metric Name |Description                            |Granularity|Frequency    |
|--------------|----------------|------------|---------------------------|-----------|-------------|
|Count         |Cache Hit Count |`nv_cache_num_hits_per_model` |Number of response cache hits per model |Per model |Per request |
|              |Cache Miss Count |`nv_cache_num_misses_per_model` |Number of response cache misses per model |Per model |Per request |
|Latency       |Cache Hit Time |`nv_cache_hit_duration_per_model` |Cumulative time requests spend retrieving a cached response per model on cache hits (microseconds) |Per model |Per request |
|              |Cache Miss Time |`nv_cache_miss_duration_per_model` |Cumulative time requests spend looking up and inserting responses into the cache on a cache miss (microseconds) |Per model |Per request |

When `summary_latencies=simplified`, cache hit and miss latency are also
published as `nv_cache_hit_histogram_us` and `nv_cache_miss_histogram_us`.
When `summary_latencies=true` (or `verbose`), the same intervals are published
as the existing `nv_cache_hit_summary_per_model` and
`nv_cache_miss_summary_per_model` summaries.

> **Note**
>
> For models with response caching enabled, the inference request histogram
> (`nv_inference_request_histogram_us`) is not published. A cache miss is
> reported by the backend and again after cache insertion, which would insert
> two samples for one request. Queue, compute, and cache hit/miss histograms
> are unaffected.

## Custom Metrics

Triton exposes a C API to allow users and backends to register and collect
custom metrics with the existing Triton metrics endpoint. The user takes the
ownership of the custom metrics created through the APIs and must manage their
lifetime following the API documentation.

The
[identity_backend](https://github.com/triton-inference-server/identity_backend/blob/main/README.md#custom-metric-example)
demonstrates a practical example of adding a custom metric to a backend.

Further documentation can be found in the `TRITONSERVER_MetricFamily*` and
`TRITONSERVER_Metric*` API annotations in
[tritonserver.h](https://github.com/triton-inference-server/core/blob/main/include/triton/core/tritonserver.h).

### TensorRT-LLM Backend Metrics

The TRT-LLM backend uses the custom metrics API to track and expose specific metrics about
LLMs, KV Cache, and Inflight Batching to Triton:
https://github.com/triton-inference-server/tensorrtllm_backend?tab=readme-ov-file#triton-metrics

### vLLM Backend Metrics

The vLLM backend uses the custom metrics API to track and expose specific metrics about
LLMs to Triton:
https://github.com/triton-inference-server/vllm_backend?tab=readme-ov-file#triton-metrics

## ORCA load metrics on HTTP generation endpoints

Start Triton with `--orca-metrics-config=/path/to/orca.json` to map
Prometheus gauges to ORCA named metrics for `/generate` and
`/generate_stream`. Triton reads and validates this JSON file at startup.

```json
{
  "orca": {
    "schema_version": 1,
    "named_metrics": {
      "triton_pending_requests": {
        "source": "nv_inference_pending_request_count",
        "scope": "request_model",
        "aggregation": "single"
      }
    }
  }
}
```

Send `endpoint-load-metrics-format: json` or
`endpoint-load-metrics-format: text` to opt in.

```text
endpoint-load-metrics: JSON {"named_metrics":{"triton_pending_requests":2}}
endpoint-load-metrics: TEXT named_metrics.triton_pending_requests=2
```

`source` is the exact Prometheus metric name. Optional `labels` match
case-sensitive string values and allow additional labels on the sample.
`scope` controls which metrics Triton includes in the ORCA report.

- `request_model` returns only matching metrics for the model and version
  that served the request.
- `fixed` (default) returns all metrics that match their configured mappings,
  regardless of which model served the request. Use it for server-wide gauges
  or metrics from a specific ensemble component.

Triton omits `request_model` mappings when the model identity is unavailable
or model namespacing is enabled.

`single` is the default and only supported aggregation. It requires exactly
one matching gauge sample with a finite, nonnegative value. Duplicate names,
unknown fields, and unsupported scope or aggregation values cause startup to
fail. Triton omits missing, ambiguous, or invalid samples. It also omits the header
when metrics are disabled, all mappings are omitted, or the filtered header
value exceeds 4096 bytes. Inference continues in each case. Starting without
the config flag uses the legacy KV-cache report.

For a blocking model such as native PyTorch, `nv_inference_pending_request_count`
measures requests still waiting in Triton's scheduler. Asynchronous LLM backends
can have a separate queue after Triton hands off the request. When an engine
publishes a waiting gauge to Triton, give the engine and scheduler gauges
separate output names. For example, TensorRT-LLM C++ inflight backend versions
that export `nv_trt_llm_request_metrics` report active minus scheduled requests
for the `request_type: waiting` series. Use the `model` and `version` labels
observed in `/metrics`.

Configured ORCA metrics are currently supported on Triton’s native HTTP `/generate` and `/generate_stream` endpoints. SageMaker `/invocations` and Triton `/infer` endpoints are still a WIP.
