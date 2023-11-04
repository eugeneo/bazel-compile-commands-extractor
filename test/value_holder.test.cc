#include "uchen/value_holder.h"

#include <array>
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

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
int TestProvider(std::array<size_t, sizeof...(Dims)> index) {
  int accum = 0;
  auto it = index.begin();
  for (size_t dim : {Dims...}) {
    accum = accum * dim + *(it++);
  }
  LOG(INFO) << accum;
  return accum + 42;
}

TEST(ValueHolderTest, SingleDimension) {
  auto tensor = MakeTensor<int, 5>({1, 2, 3, 4, 5});
  EXPECT_EQ(tensor[0], 1);
  EXPECT_EQ(tensor[1], 2);
  EXPECT_EQ(tensor[2], 3);
  EXPECT_EQ(tensor[3], 4);
  EXPECT_EQ(tensor[4], 5);
}

TEST(ValueHolderTest, DISABLED_Transpose2d) {
  auto tensor = MakeTensor<int, 2, 3>({{1, 2, 3}, {4, 5, 6}});
  auto t = Transpose2d(tensor);
  for (size_t i = 0; i < 2; i++) {
    for (size_t j = 0; j < 3; j++) {
      EXPECT_EQ(tensor[i][j], t[j][i]);
    }
  }
  t[1][0] = 24;
  EXPECT_EQ(tensor[0][1], 24);
}

TEST(ValueHolderTest, Construct4d) {
  auto provider = TestProvider<2, 3, 4, 5>;
  auto tensor = MakeTensor<int, 2, 3, 4, 5>(provider);
  tensor[1][1][1][1] = 88;
  for (size_t i = 0; i < tensor.size(); i++) {
    auto s1 = tensor[i];
    for (size_t j = 0; j < s1.size(); j++) {
      auto s2 = s1[j];
      for (size_t k = 0; k < s2.size(); k++) {
        auto s3 = s2[k];
        for (size_t l = 0; l < s3.size(); l++) {
          size_t expected = provider({i, j, k, l});
          if (i == 1 && j == 1 && k == 1 && l == 1) {
            expected = 88;
          }
          EXPECT_EQ(s3[l], expected)
              << "(" << i << ", " << j << ", " << k << ", " << l << ")";
        }
      }
    }
  }
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}