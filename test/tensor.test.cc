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
#include "uchen/tensor.h"

namespace uchen {
namespace {

template <size_t... Dims>
  requires(sizeof...(Dims) > 1 && ((Dims > 0) && ...))
int TestProvider(const Index<Dims...>& index) {
  return index.absolute_index() + 42;
}

TEST(TensorTest, SingleDimension) {
  auto tensor = MakeTensor<int, 5>({1, 2, 3, 4, 5});
  EXPECT_EQ(tensor[0], 1);
  EXPECT_EQ(tensor[1], 2);
  EXPECT_EQ(tensor[2], 3);
  EXPECT_EQ(tensor[3], 4);
  EXPECT_EQ(tensor[4], 5);
}

TEST(TensorTest, Construct4d) {
  std::function<int(const Index<2, 3, 4, 5>&)> provider =
      TestProvider<2, 3, 4, 5>;
  auto tensor = Generate<int, 2, 3, 4, 5>(provider);
  for (Index<2, 3, 4, 5> ind; !ind.is_end(); ++ind) {
    int expected = provider(ind);
    EXPECT_EQ(tensor[ind], expected) << absl::StrFormat("%v", ind);
  }
}

TEST(TensorTest, IndexAccessor) {
  auto tensor = MakeTensor<int, 2, 3>({{1, 2, 3}, {4, 5, 6}});
  using Index = Index<2, 3>;
  EXPECT_EQ(tensor[Index(1, 2)], 6);
  tensor[Index(1, 0)] = 42;
  EXPECT_EQ(tensor[Index(1, 0)], 42);
}

TEST(TensorTest, Tensor3) {
  auto tensor = MakeTensor<int, 2, 3, 4>(
      {{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}},
       {{13, 14, 15, 16}, {17, 18, 19, 20}, {21, 22, 23, 24}}});
  using Ind = Index<2, 3>;
  EXPECT_EQ(tensor[Ind(0, 2)][2], 11);
  tensor[Ind(0, 2)][2] = 42;
  EXPECT_EQ(tensor[Ind(0, 2)][2], 42);
}

TEST(TensorTest, Assignment) {
  Tensor<int, 2, 3> t;
  for (auto i = t.begin_index(); !i.is_end(); ++i) {
    EXPECT_EQ(t[i], 0);
  }
  t = Generate<int, 2, 3>(Generator<int, 2, 3>(
      [](const auto& i) -> int { return i.absolute_index(); }));
  for (auto i = t.begin_index(); !i.is_end(); ++i) {
    EXPECT_EQ(t[i], i.absolute_index());
  }
  Index<2, 3> index(1, 2);
  t[index] = 42;
  EXPECT_EQ(t[index], 42);
}

TEST(TensorTest, Vector) { Tensor<int, 5> t; }

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}