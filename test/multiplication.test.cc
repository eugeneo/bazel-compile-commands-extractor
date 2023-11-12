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
#include "uchen/extras.h"
#include "uchen/index.h"
#include "uchen/operations.h"
#include "uchen/tensor.h"

namespace uchen {
namespace {

// TEST(MultiplyTest, VectorTimesVector) {
//   Tensor<float, 5> t1 = MakeTensor<float, 5>({1, 2, 3, 4, 5});
//   Tensor<float, 5> t2 = MakeTensor<float, 5>({1, 2, 3, 4, 5});
//   EXPECT_EQ(DotProduct(t1, t2), 55);
// }

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}