#include <cstddef>
#include <type_traits>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace uchen {
namespace {

using ModelParameters = std::vector<float>;

template <size_t Len, size_t Offset>
struct Vector {
  static constexpr size_t kLen = Len;
  static constexpr size_t kOffset = Offset;
};

template <typename V1, typename V2>
  requires(V1::kLen == V2::kLen)
struct Mul {
  static float Solve(const ModelParameters& params) {
    float result = 0;
    for (size_t i = 0; i < V1::kLen; ++i) {
      result += params[V1::kOffset + i] * params[V2::kOffset + i];
    }
    return result;
  }
};

TEST(Mul, MultiplyVectors) {
  using Model = Mul<Vector<100000000, 0>, Vector<100000000, 100000000>>;
  ModelParameters params;
  for (size_t i = 0; i < 200000000; ++i) {
    params.emplace_back(i / 77.f);
  }
  EXPECT_FLOAT_EQ(Model::Solve(params), 7.37869763e+19);
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}