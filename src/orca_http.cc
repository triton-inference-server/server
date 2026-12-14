// Copyright 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "orca_http.h"

#include <re2/re2.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <unordered_set>

#include "common.h"
#include "triton/common/logging.h"

#define TRITONJSON_STATUSTYPE TRITONSERVER_Error*
#define TRITONJSON_STATUSRETURN(M) \
  return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, (M).c_str())
#define TRITONJSON_STATUSSUCCESS nullptr
#include "triton/common/triton_json.h"

namespace triton { namespace server {

namespace {

constexpr char ENDPOINT_LOAD_METRICS_NAME[] = "endpoint-load-metrics";
constexpr std::string_view KV_CACHE_BLOCK_METRICS =
    "nv_trt_llm_kv_cache_block_metrics";
constexpr size_t MAX_ORCA_CONFIG_SIZE = 64 * 1024;
constexpr size_t MAX_ORCA_MAPPINGS = 64;
constexpr size_t MAX_ORCA_NAME_SIZE = 64;
constexpr size_t MAX_ORCA_HEADER_SIZE = 4096;

using JsonValue = triton::common::TritonJson::Value;
using Labels = std::vector<std::pair<std::string_view, std::string>>;

Labels::const_iterator
FindLabel(const Labels& labels, std::string_view name)
{
  return std::find_if(labels.begin(), labels.end(), [name](const auto& label) {
    return label.first == name;
  });
}

bool
MatchesLabel(
    const Labels& labels, std::string_view name, std::string_view value)
{
  const auto label = FindLabel(labels, name);
  return label != labels.end() && label->second == value;
}

TRITONSERVER_Error*
ConfigError(const std::string& message)
{
  return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, message.c_str());
}

TRITONSERVER_Error*
CheckFields(JsonValue& object, std::initializer_list<std::string_view> allowed)
{
  std::vector<std::string> members;
  RETURN_IF_ERR(object.Members(&members));
  std::unordered_set<std::string> seen;
  for (const auto& key : members) {
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      return ConfigError("unknown field '" + key + "'");
    }
    if (!seen.insert(key).second) {
      return ConfigError("duplicate field '" + key + "'");
    }
  }
  return nullptr;
}

void
WarnOrca(const std::string& message)
{
  using namespace std::chrono;
  static std::atomic<int64_t> next_log{std::numeric_limits<int64_t>::min()};
  const auto now =
      duration_cast<seconds>(steady_clock::now().time_since_epoch()).count();
  auto next = next_log.load(std::memory_order_relaxed);
  if ((now >= next) && next_log.compare_exchange_strong(
                           next, now + 60, std::memory_order_relaxed)) {
    LOG_WARNING << "ORCA metrics: " << message;
  }
}

std::string_view
TakeLine(std::string_view* snapshot)
{
  const auto end = snapshot->find('\n');
  auto line = snapshot->substr(0, end);
  snapshot->remove_prefix(
      end == std::string_view::npos ? line.size() : end + 1);
  return line;
}

std::string_view
TakeName(std::string_view* sample)
{
  const auto name = sample->substr(0, sample->find_first_of("{ \t"));
  sample->remove_prefix(name.size());
  return name;
}

// The internal snapshot uses Prometheus text escaping for quoted label values.
bool
ParseLabels(std::string_view* sample, Labels* labels)
{
  labels->clear();
  if (!sample->starts_with('{')) {
    return true;
  }

  static const re2::RE2 label_pattern(
      R"re([ \t]*([a-zA-Z_][a-zA-Z0-9_]*)[ \t]*=[ \t]*"((?:[^"\\]|\\[\\"n])*)"[ \t]*([,}]))re");
  re2::StringPiece input(sample->data() + 1, sample->size() - 1);
  re2::StringPiece key, escaped, separator;
  while (re2::RE2::Consume(&input, label_pattern, &key, &escaped, &separator)) {
    const std::string_view name(key.data(), key.size());
    if (FindLabel(*labels, name) != labels->end()) {
      return false;
    }
    std::string value;
    value.reserve(escaped.size());
    for (size_t i = 0; i < escaped.size(); ++i) {
      char c = escaped[i];
      if (c == '\\') {
        c = escaped[++i];
        if (c == 'n') {
          c = '\n';
        }
      }
      value += c;
    }
    labels->emplace_back(name, std::move(value));
    if (separator == "}") {
      *sample = std::string_view(input.data(), input.size());
      return true;
    }
  }

  // Accept an empty label set or a trailing comma.
  static const re2::RE2 closing_brace(R"([ \t]*})");
  if (!re2::RE2::Consume(&input, closing_brace)) {
    return false;
  }
  *sample = std::string_view(input.data(), input.size());
  return true;
}

bool
ParseValue(std::string_view sample, double* value)
{
  if (sample.empty() || (sample.front() != ' ' && sample.front() != '\t')) {
    return false;
  }
  const auto start = sample.find_first_not_of(" \t");
  if (start == std::string_view::npos) {
    return false;
  }
  sample.remove_prefix(start);
  auto number = sample.substr(0, sample.find_first_of(" \t"));
  if (number.starts_with('+')) {
    number.remove_prefix(1);
    if (number.starts_with('-')) {
      return false;
    }
  }

  const auto end = number.data() + number.size();
  const auto result = std::from_chars(number.data(), end, *value);
  return (result.ec == std::errc{}) && (result.ptr == end) &&
         std::isfinite(*value) && (*value >= 0);
}

std::string
LegacyReport(std::string_view snapshot, std::string_view format)
{
  double tokens_per_block = -1;
  double used_blocks = -1;
  double max_blocks = -1;
  Labels labels;
  while (!snapshot.empty()) {
    auto sample = TakeLine(&snapshot);
    if (TakeName(&sample) != KV_CACHE_BLOCK_METRICS) {
      continue;
    }
    double value;
    if (!ParseLabels(&sample, &labels) || !ParseValue(sample, &value)) {
      continue;
    }
    auto type = FindLabel(labels, "kv_cache_block_type");
    if (type == labels.end()) {
      continue;
    }
    if (type->second == "tokens_per") {
      tokens_per_block = value;
    } else if (type->second == "used") {
      used_blocks = value;
    } else if (type->second == "max") {
      max_blocks = value;
    }
  }

  if (tokens_per_block < 0 || used_blocks < 0 || max_blocks < 0) {
    WarnOrca("legacy KV cache samples are missing or invalid");
    return {};
  }
  const double utilization = max_blocks > 0 ? used_blocks / max_blocks : 0;
  const double capacity = max_blocks * tokens_per_block;
  if (!std::isfinite(utilization) || (capacity >= std::ldexp(1.0, 64))) {
    WarnOrca("legacy KV cache report is out of range");
    return {};
  }
  const auto token_capacity = static_cast<uint64_t>(capacity);

  if (format == "text") {
    return "TEXT named_metrics.kv_cache_utilization=" +
           std::to_string(utilization) + ", named_metrics.max_token_capacity=" +
           std::to_string(token_capacity);
  }

  JsonValue report(triton::common::TritonJson::ValueType::OBJECT);
  JsonValue named_metrics(
      report, triton::common::TritonJson::ValueType::OBJECT);
  named_metrics.AddDouble("kv_cache_utilization", utilization);
  named_metrics.AddUInt("max_token_capacity", token_capacity);
  report.Add("named_metrics", std::move(named_metrics));
  triton::common::TritonJson::WriteBuffer buffer;
  report.Write(&buffer);
  return std::string("JSON ") + buffer.Contents();
}

}  // namespace

TRITONSERVER_Error*
OrcaMetricsConfig::Load(
    const std::string& path, std::shared_ptr<const OrcaMetricsConfig>* config)
{
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return ConfigError("cannot open file");
  }
  std::string contents(MAX_ORCA_CONFIG_SIZE + 1, '\0');
  file.read(contents.data(), contents.size());
  if (file.bad() || !file.eof()) {
    return ConfigError("cannot read file or file exceeds 64 KiB");
  }
  contents.resize(file.gcount());
  if (contents.find('\0') != std::string::npos) {
    return ConfigError("JSON contains a NUL byte");
  }

  JsonValue root, orca, named_metrics;
  RETURN_MSG_IF_ERR(
      root.Parse(contents.data(), contents.size()), "invalid JSON");
  RETURN_IF_ERR(CheckFields(root, {"orca"}));
  RETURN_IF_ERR(root.MemberAsObject("orca", &orca));
  RETURN_IF_ERR(CheckFields(orca, {"schema_version", "named_metrics"}));
  uint64_t version;
  RETURN_MSG_IF_ERR(
      orca.MemberAsUInt("schema_version", &version), "schema_version");
  if (version != 1) {
    return ConfigError("schema_version must be 1");
  }
  RETURN_IF_ERR(orca.MemberAsObject("named_metrics", &named_metrics));
  std::vector<std::string> names;
  RETURN_IF_ERR(named_metrics.Members(&names));
  if (names.empty() || names.size() > MAX_ORCA_MAPPINGS) {
    return ConfigError("named_metrics must contain 1 to 64 mappings");
  }

  static const re2::RE2 output_pattern("[a-zA-Z_][a-zA-Z0-9_]*");
  static const re2::RE2 source_pattern("[a-zA-Z_:][a-zA-Z0-9_:]*");
  auto result = std::make_shared<OrcaMetricsConfig>();
  std::unordered_set<std::string> seen;
  for (const auto& name : names) {
    if (name.size() > MAX_ORCA_NAME_SIZE ||
        !re2::RE2::FullMatch(name, output_pattern)) {
      return ConfigError(
          "invalid output name '" + name +
          "' (use up to 64 identifier characters)");
    }
    if (!seen.insert(name).second) {
      return ConfigError("duplicate output name '" + name + "'");
    }
    JsonValue mapping;
    std::string source;
    RETURN_IF_ERR(named_metrics.MemberAsObject(name.c_str(), &mapping));
    RETURN_IF_ERR(
        CheckFields(mapping, {"source", "labels", "aggregation", "scope"}));
    RETURN_MSG_IF_ERR(
        mapping.MemberAsString("source", &source), "source for '" + name + "'");
    if (!re2::RE2::FullMatch(source, source_pattern)) {
      return ConfigError("invalid source for '" + name + "'");
    }
    if (mapping.Find("aggregation")) {
      std::string aggregation;
      RETURN_MSG_IF_ERR(
          mapping.MemberAsString("aggregation", &aggregation),
          "aggregation for '" + name + "'");
      if (aggregation != "single") {
        return ConfigError("aggregation for '" + name + "' must be single");
      }
    }
    std::string scope = "fixed";
    if (mapping.Find("scope")) {
      RETURN_MSG_IF_ERR(
          mapping.MemberAsString("scope", &scope), "scope for '" + name + "'");
      if (scope != "fixed" && scope != "request_model") {
        return ConfigError(
            "scope for '" + name + "' must be fixed or request_model");
      }
    }
    Selector selector{name, {}, result->count_++, scope == "request_model"};
    result->has_request_scoped_selectors_ |= selector.request_scoped;
    if (mapping.Find("labels")) {
      JsonValue labels;
      std::vector<std::string> keys;
      RETURN_IF_ERR(mapping.MemberAsObject("labels", &labels));
      RETURN_IF_ERR(labels.Members(&keys));
      for (const auto& key : keys) {
        if (!re2::RE2::FullMatch(key, output_pattern)) {
          return ConfigError(
              "invalid label name '" + key + "' for '" + name + "'");
        }
        std::string value;
        RETURN_MSG_IF_ERR(
            labels.MemberAsString(key.c_str(), &value),
            "label '" + key + "' for '" + name + "'");
        if (!selector.labels.emplace(key, std::move(value)).second) {
          return ConfigError(
              "duplicate label '" + key + "' for '" + name + "'");
        }
      }
    }
    result->selectors_[source].push_back(std::move(selector));
  }
  *config = std::move(result);
  return nullptr;
}

std::string
OrcaMetricsConfig::Report(
    std::string_view snapshot, std::string_view format,
    const OrcaModelIdentity* model) const
{
  struct Match {
    size_t count{0};
    double value{0};
    bool valid{false};
  };
  std::vector<Match> matches(count_);

  // Prometheus writes each # TYPE line before the samples of its family.
  // Scan the snapshot once and parse labels only for configured gauge families.
  auto family = selectors_.end();
  Labels labels;
  while (!snapshot.empty()) {
    auto line = TakeLine(&snapshot);
    if (line.starts_with("# TYPE ")) {
      line.remove_prefix(7);
      const auto name = TakeName(&line);
      family = (line == " gauge") ? selectors_.find(name) : selectors_.end();
    } else if (family != selectors_.end() && TakeName(&line) == family->first) {
      if (!ParseLabels(&line, &labels)) {
        continue;
      }
      double value = 0;
      const bool valid = ParseValue(line, &value);
      const bool matches_request_model =
          model != nullptr && MatchesLabel(labels, "model", model->name) &&
          MatchesLabel(labels, "version", model->version);
      for (const auto& selector : family->second) {
        if (selector.request_scoped && !matches_request_model) {
          continue;
        }
        if (std::all_of(
                selector.labels.begin(), selector.labels.end(),
                [&labels](const auto& filter) {
                  return MatchesLabel(labels, filter.first, filter.second);
                })) {
          auto& match = matches[selector.index];
          ++match.count;
          match.value = value;
          match.valid = valid;
        }
      }
    }
  }

  const bool json = format == "json";
  std::string report = json ? "JSON {\"named_metrics\":{" : "TEXT ";
  bool has_output = false;
  const Selector* omitted = nullptr;
  size_t omitted_count = 0;
  for (const auto& [source, selectors] : selectors_) {
    for (const auto& selector : selectors) {
      const auto& match = matches[selector.index];
      if (selector.request_scoped && match.count == 0) {
        continue;
      }
      if (match.count != 1 || !match.valid) {
        omitted = &selector;
        ++omitted_count;
        continue;
      }
      if (has_output) {
        report += json ? "," : ", ";
      }
      report += json ? "\"" : "named_metrics.";
      report += selector.output_name;
      report += json ? "\":" : "=";
      char number[32];
      const auto result =
          std::to_chars(number, number + sizeof(number), match.value);
      if (result.ec != std::errc{}) {
        WarnOrca("failed to serialize a gauge value");
        return {};
      }
      report.append(number, result.ptr);
      has_output = true;
    }
  }
  if (json) {
    report += "}}";
  }
  if (report.size() > MAX_ORCA_HEADER_SIZE) {
    WarnOrca("report exceeds the 4096-byte response header limit");
    return {};
  }
  if (omitted != nullptr) {
    WarnOrca(
        std::to_string(omitted_count) +
        " mapping(s) lack a unique, valid gauge sample, including '" +
        omitted->output_name + "'");
  }
  return has_output ? report : std::string{};
}

void
SetEndpointLoadMetricsHeader(
    evhtp_request_t* req, std::string_view format, TRITONSERVER_Server* server,
    const OrcaMetricsOptions& options, const OrcaModelIdentity* model)
{
  if (format != "text" && format != "json") {
    return;
  }

  if (!options.enabled) {
    WarnOrca("Triton metrics are disabled");
    return;
  }

  TRITONSERVER_Metrics* raw_metrics = nullptr;
  auto* err = TRITONSERVER_ServerMetrics(server, &raw_metrics);
  std::unique_ptr<TRITONSERVER_Metrics, decltype(&TRITONSERVER_MetricsDelete)>
      metrics(raw_metrics, TRITONSERVER_MetricsDelete);
  const char* base;
  size_t size;
  if (err == nullptr) {
    err = TRITONSERVER_MetricsFormatted(
        metrics.get(), TRITONSERVER_METRIC_PROMETHEUS, &base, &size);
  }
  if (err != nullptr) {
    WarnOrca(TRITONSERVER_ErrorMessage(err));
    TRITONSERVER_ErrorDelete(err);
    return;
  }

  const std::string_view snapshot(base, size);
  const auto report = options.config
                          ? options.config->Report(snapshot, format, model)
                          : LegacyReport(snapshot, format);
  if (!report.empty()) {
    evhtp_headers_add_header(
        req->headers_out,
        evhtp_header_new(ENDPOINT_LOAD_METRICS_NAME, report.c_str(), 1, 1));
  }
}

}}  // namespace triton::server
