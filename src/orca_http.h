// Copyright 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#pragma once

#include <evhtp/evhtp.h>

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "triton/core/tritonserver.h"

namespace triton { namespace server {

constexpr char ENDPOINT_LOAD_METRICS_TYPE[] = "endpoint-load-metrics-format";

struct OrcaModelIdentity {
  std::string name;
  std::string version;
};

class OrcaMetricsConfig {
 public:
  static TRITONSERVER_Error* Load(
      const std::string& path,
      std::shared_ptr<const OrcaMetricsConfig>* config);

  std::string Report(
      std::string_view snapshot, std::string_view format,
      const OrcaModelIdentity* model) const;
  bool HasRequestScopedSelectors() const
  {
    return has_request_scoped_selectors_;
  }

 private:
  struct Selector {
    std::string output_name;
    std::map<std::string, std::string> labels;
    size_t index;
    bool request_scoped;
  };

  std::map<std::string, std::vector<Selector>, std::less<>> selectors_;
  size_t count_{0};
  bool has_request_scoped_selectors_{false};
};

struct OrcaMetricsOptions {
  std::shared_ptr<const OrcaMetricsConfig> config;
  bool enabled{true};
  bool model_namespacing{false};
};

void SetEndpointLoadMetricsHeader(
    evhtp_request_t* req, std::string_view format, TRITONSERVER_Server* server,
    const OrcaMetricsOptions& options, const OrcaModelIdentity* model);

}}  // namespace triton::server
