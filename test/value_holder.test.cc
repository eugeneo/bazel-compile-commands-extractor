#include "uchen/value_holder.h"

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace uchen {
namespace {
TEST(ValueHolder, Holder1D) {
  internal::ValueHolder<float, 4> holder{1.f, 2.f, 3.f};
  using Ops = internal::Ops<float, 4>;
  EXPECT_EQ(holder.size(), 4);
  EXPECT_EQ(Ops::Item(holder.store(), 2), 3.f);
  EXPECT_EQ(Ops::Item(holder.store(), 3), 0.f);
  Ops::Item(holder.store(), 3) = 42;
  EXPECT_EQ(holder.store()[3], 42.f);
}

TEST(ValueHolder, Holder2D) {
  internal::ValueHolder<float, 2, 3> holder{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  using Ops = internal::Ops<float, 2, 3>;
  EXPECT_EQ(holder.size(), 2);
  EXPECT_EQ(Ops::Item(holder.store(), 0).size(), 3);
  float v =
      internal::Ops<float, 3>::Item(Ops::Item(holder.store(), 1).store(), 1);
  EXPECT_EQ(v, 5.f);
  internal::Ops<float, 3>::Item(Ops::Item(holder.store(), 1).store(), 1) = 42;
  EXPECT_THAT(holder.store(),
              ::testing::ElementsAre(1.f, 2.f, 3.f, 4.f, 42.f, 6.f));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}