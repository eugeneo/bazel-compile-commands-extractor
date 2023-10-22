#include "uchen/tensor.h"

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gtest/gtest.h"

namespace uchen {
namespace {

TEST(Tensor, Basic1D) {
  Tensor<float, 3> tensor{1.f, 2.f};
  EXPECT_EQ(tensor[0], 1);
  EXPECT_EQ(tensor[1], 2);
  EXPECT_EQ(tensor[2], 0.f);
  EXPECT_EQ(tensor.size(), 3);
  EXPECT_EQ(absl::StrFormat("%v", tensor), "Tensor(3){1.0000, 2.0000, 0.0000}");
  Tensor<float, 3> other{1.f, 2.f, 0.f};
  EXPECT_EQ(tensor, other);
}

TEST(Tensor, Basic3D) {
  Tensor<float, 4, 3, 2> tensor({{{1.f, 2.f}, {3.f, 4.f}}, {{5.f}, {6.f}}});
  EXPECT_EQ(tensor[0][0][1], 2.f);
  Tensor<float, 3, 2> expected{{5.f}, {6.f, 0.f}};
  EXPECT_EQ(tensor[1], expected) << absl::StrFormat("%v", tensor[1]);
  EXPECT_EQ(absl::StrFormat("%v", tensor),
            "Tensor(4, 3, 2){"
            "{{1.0000, 2.0000}, {3.0000, 4.0000}, {0.0000, 0.0000}}, "
            "{{5.0000, 0.0000}, {6.0000, 0.0000}, {0.0000, 0.0000}}, "
            "{{0.0000, 0.0000}, {0.0000, 0.0000}, {0.0000, 0.0000}}, "
            "{{0.0000, 0.0000}, {0.0000, 0.0000}, {0.0000, 0.0000}}}");
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}