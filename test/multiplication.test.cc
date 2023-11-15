#include "uchen/multiplication.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <type_traits>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "test/uchen_test_lib.h"
#include "uchen/extras.h"
#include "uchen/index.h"
#include "uchen/operations.h"
#include "uchen/tensor.h"

namespace uchen::testing {
namespace {

TEST(MultiplyTest, VectorTimesVector) {
  Tensor<float, 5> t1 = MakeTensor<float, 5>({1, 2, 3, 4, 5});
  Tensor<float, 5> t2 = MakeTensor<float, 5>({1, 2, 3, 4, 5});
  EXPECT_EQ(t1 * t2, 55);
}

TEST(MultiplyTest, MatrixMultiply) {
  Tensor<float, 4, 3> t1 =
      MakeTensor<float, 4, 3>({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}, {1, 2, 3}});
  Tensor<float, 3, 2> t2 = MakeTensor<float, 3, 2>({{1, 2}, {1, 2}, {1, 2}});
  Tensor<float, 4, 2> expected =
      MakeTensor<float, 4, 2>({{6, 12}, {15, 30}, {24, 48}, {6, 12}});
  static_assert(std::is_same_v<decltype(t1 * t2), Tensor<float, 4, 2>>,
                "Should be same type");
  EXPECT_THAT(t1 * t2, EqualsTensor(expected));
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}