// Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION & AFFILIATES nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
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

#include "gtest/gtest.h"

// Undefine the FAIL() macro inside Triton code to avoid redefine error
// from gtest.
#ifdef FAIL
#undef FAIL
#endif

#include <cstdint>
#include <initializer_list>
#include <string>
#include <tuple>
#include <vector>

#include "command_line_parser.h"
#include "common.h"

#ifdef _WIN32
extern int optind;
#endif

namespace {

struct TritonServerError {
  TritonServerError(TRITONSERVER_Error_Code code, const char* message)
      : code_(code), message_(message)
  {
  }
  TRITONSERVER_Error_Code code_;
  std::string message_;
};

}  // namespace

extern "C" {

TRITONSERVER_Error*
TRITONSERVER_ErrorNew(TRITONSERVER_Error_Code code, const char* msg)
{
  return reinterpret_cast<TRITONSERVER_Error*>(
      new TritonServerError(code, msg));
}

void
TRITONSERVER_ErrorDelete(TRITONSERVER_Error* err)
{
  delete reinterpret_cast<TritonServerError*>(err);
}

TRITONSERVER_Error_Code
TRITONSERVER_ErrorCode(TRITONSERVER_Error* err)
{
  return reinterpret_cast<TritonServerError*>(err)->code_;
}

const char*
TRITONSERVER_ErrorMessage(TRITONSERVER_Error* err)
{
  return reinterpret_cast<TritonServerError*>(err)->message_.c_str();
}

}  // extern "C"

namespace {

using triton::server::ParseException;
using triton::server::TritonParser;
using triton::server::TritonServerParameters;

TritonServerParameters
ParseOptions(const std::initializer_list<std::string>& options)
{
  std::vector<std::string> args{"tritonserver"};
  args.insert(args.end(), options.begin(), options.end());
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (auto& arg : args) {
    argv.push_back(arg.data());
  }

  optind = 1;
  TritonParser parser;
  return parser.Parse(static_cast<int>(argv.size()), argv.data()).first;
}

void
ExpectParseFailure(
    const std::string& option, const std::string& expected_message)
{
  try {
    (void)ParseOptions({option});
    ADD_FAILURE() << "Expected parsing to fail for " << option;
  }
  catch (const ParseException& ex) {
    EXPECT_NE(std::string(ex.what()).find(expected_message), std::string::npos)
        << "Unexpected error for " << option << ": " << ex.what();
  }
}

void
ExpectValidModelVersion(const std::string& value, int64_t expected)
{
  int64_t version = -99;
  TRITONSERVER_Error* err =
      triton::server::GetModelVersionFromString(value, &version);
  ASSERT_EQ(err, nullptr) << value << ": " << TRITONSERVER_ErrorMessage(err);
  EXPECT_EQ(version, expected);
}

void
ExpectInvalidModelVersion(
    const std::string& value, const std::string& expected_message)
{
  int64_t version = -99;
  TRITONSERVER_Error* err =
      triton::server::GetModelVersionFromString(value, &version);
  ASSERT_NE(err, nullptr) << "Expected model version to fail: " << value;
  EXPECT_EQ(TRITONSERVER_ErrorCode(err), TRITONSERVER_ERROR_INVALID_ARG);
  EXPECT_NE(
      std::string(TRITONSERVER_ErrorMessage(err)).find(expected_message),
      std::string::npos);
  TRITONSERVER_ErrorDelete(err);
}

TEST(CommandLineParserTest, AcceptsValidNumericOptions)
{
  const auto params = ParseOptions({
      "--exit-timeout-secs=42",
      "--model-load-thread-count=8",
      "--model-load-retry-count=3",
      "--cuda-memory-pool-byte-size=0:1073741824",
      "--pinned-memory-pool-byte-size=268435456",
      "--min-supported-compute-capability=7.5",
  });

  EXPECT_EQ(params.exit_timeout_secs_, 42);
  EXPECT_EQ(params.model_load_thread_count_, 8u);
  EXPECT_EQ(params.model_load_retry_count_, 3u);
  EXPECT_EQ(params.pinned_memory_pool_byte_size_, 268435456);
  ASSERT_EQ(params.cuda_pools_.size(), 1u);
  EXPECT_EQ(std::get<0>(params.cuda_pools_.front()), 0);
  EXPECT_EQ(std::get<1>(params.cuda_pools_.front()), 1073741824ULL);
  EXPECT_DOUBLE_EQ(params.min_supported_compute_capability_, 7.5);
}

TEST(CommandLineParserTest, RejectsTrailingGarbage)
{
  for (const auto& value : {"42abc", "1.4", "42 ", "0x10"}) {
    ExpectParseFailure(
        std::string("--exit-timeout-secs=") + value, "Invalid option value");
  }

  for (const auto& value : {"8abc", "1.4", "-1"}) {
    ExpectParseFailure(
        std::string("--model-load-thread-count=") + value,
        "Invalid option value");
  }
  ExpectParseFailure("--model-load-thread-count=4294967296", "out of bound");

  ExpectParseFailure(
      "--cuda-memory-pool-byte-size=0:1073741824x", "Invalid option value");
  ExpectParseFailure(
      "--cuda-memory-pool-byte-size=0:-1", "Invalid option value");
  ExpectParseFailure(
      "--pinned-memory-pool-byte-size=268435456x", "Invalid option value");
  ExpectParseFailure(
      "--min-supported-compute-capability=7.5x", "Invalid option value");
}

TEST(CommandLineParserTest, RejectsNegativeUnsignedValues)
{
  ExpectParseFailure("--model-load-retry-count=-1", "Invalid option value");
  ExpectParseFailure(
      "--cuda-memory-pool-byte-size=0: -1", "Invalid option value");
}

#ifdef TRITON_ENABLE_HTTP
TEST(CommandLineParserTest, RejectsTrailingGarbageInHTTPOptions)
{
  const auto params =
      ParseOptions({"--http-port=8000", "--http-thread-count=8"});
  EXPECT_EQ(params.http_port_, 8000);
  EXPECT_EQ(params.http_thread_cnt_, 8);

  for (const auto& value : {"8000abc", "8000.5", "8000 "}) {
    ExpectParseFailure(
        std::string("--http-port=") + value, "Invalid option value");
  }
  ExpectParseFailure("--http-thread-count=8x", "Invalid option value");
  ExpectParseFailure(
      "--http-max-input-size=67108864junk", "Invalid option value");
}
#endif  // TRITON_ENABLE_HTTP

#ifdef TRITON_ENABLE_METRICS
TEST(CommandLineParserTest, AcceptsFloatingPointMetricsInterval)
{
  const auto params =
      ParseOptions({"--metrics-interval-ms=2000.0", "--metrics-port=8002"});
  EXPECT_FLOAT_EQ(params.metrics_interval_ms_, 2000.0f);
  EXPECT_EQ(params.metrics_port_, 8002);

  const auto fractional = ParseOptions({"--metrics-interval-ms=2500.5"});
  EXPECT_FLOAT_EQ(fractional.metrics_interval_ms_, 2500.5f);

  ExpectParseFailure("--metrics-interval-ms=2000.0abc", "Invalid option value");
}
#endif  // TRITON_ENABLE_METRICS

TEST(ModelVersionTest, AcceptsPositiveAndEmptyVersions)
{
  ExpectValidModelVersion("", -1);
  ExpectValidModelVersion("1", 1);
  ExpectValidModelVersion("42", 42);
}

TEST(ModelVersionTest, RejectsTrailingGarbage)
{
  for (const auto& value : {"1.4", "12abc", "42 ", "0x10", "1e3"}) {
    ExpectInvalidModelVersion(value, "failed to get model version");
  }
}

TEST(ModelVersionTest, RejectsNonPositiveVersions)
{
  ExpectInvalidModelVersion("0", "invalid model version");
  ExpectInvalidModelVersion("-1", "invalid model version");
}

}  // namespace
