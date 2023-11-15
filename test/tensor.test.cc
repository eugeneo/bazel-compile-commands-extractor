#include "uchen/tensor.h"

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

namespace uchen::testing {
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
  auto tensor = extras::Generate<int, 2, 3, 4, 5>(TestProvider<2, 3, 4, 5>);
  for (Index<2, 3, 4, 5> ind; !ind.is_end(); ++ind) {
    int expected = TestProvider<2, 3, 4, 5>(ind);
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
  for (auto i : t) {
    EXPECT_EQ(i, 0);
  }
  t = extras::Generate<int, 2, 3>(
      [](const auto& i) -> int { return i.absolute_index(); });
  int j = 0;
  for (auto i : t) {
    EXPECT_EQ(i, j++);
  }
  Index<2, 3> index(1, 2);
  t[index] = 42;
  EXPECT_EQ(t[index], 42);
}

TEST(TensorTest, AssignmentsAreNotTangled) {
  Tensor<int, 2, 3> t1 = extras::Generate<int, 2, 3>(
      [](const auto& i) -> int { return i.absolute_index(); });
  size_t j = 0;
  for (auto i : t1) {
    EXPECT_EQ(i, j++);
  }
  Tensor<int, 2, 3> t2 = t1;
  EXPECT_NE(&t1[0][0], &t2[0][0]);
  j = 0;
  for (auto i : t2) {
    EXPECT_EQ(i, j++);
  }
  t2[1][2] = 42;
  EXPECT_EQ(t2[1][2], 42);
  EXPECT_EQ(t1[1][2], 5);
}

TEST(TensorTest, AssignToTransposed) {
  Tensor<int, 2, 2> t1 = extras::Generate<int, 2, 2>(
      [](const auto& i) { return i.absolute_index() + 10; });
  Tensor<int, 2, 2> t2;
  Transpose(t2) = Transpose(t1);
  t2[1][0] = 42;
  size_t j = 10;
  for (auto i : t1) {
    EXPECT_EQ(i, j++);
  }
  j = 10;
  for (auto i : t2) {
    if (j == 12) {
      EXPECT_EQ(i, 42);
    } else {
      EXPECT_EQ(i, j);
    }
    j += 1;
  }
}

TEST(TensorTest, Assign4d) {
  Tensor<float, 2, 3, 4, 5> t =
      extras::Generate<float, 2, 3, 4, 5>(TestProvider<2, 3, 4, 5>);
  size_t j = 42;
  for (auto i : t) {
    EXPECT_EQ(i, j++);
  }
  t[1][2][3][4] = 42;
  EXPECT_EQ(t[1][2][3][4], 42);
  t[1][2] = extras::Generate<float, 4, 5>([](auto i) { return 0.1f; });
  for (decltype(t)::Ind i; !i.is_end(); ++i) {
    if (i[0] == 1 && i[1] == 2) {
      EXPECT_EQ(t[i], 0.1f);
    } else {
      EXPECT_EQ(t[i], i.absolute_index() + 42);
    }
  }
}

TEST(TensorTest, IterableStore) {
  auto t = MakeTensor<int, 2, 2, 2, 2>(
      {{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}},
       {{{9, 10}, {11, 12}}, {{13, 14}, {15, 16}}}});
  auto b = t[1].begin();
  EXPECT_EQ(*b, 9);
  EXPECT_EQ(*(++b), 10);
  EXPECT_EQ(*(b++), 10);
  EXPECT_EQ(*b, 11);
  auto e = t[1].end();
  EXPECT_EQ(*(--e), 16);
  EXPECT_EQ(*(e--), 16);
  EXPECT_EQ(*e, 15);
  EXPECT_EQ(t[1].begin() + 8, t[1].end());
  auto t2 = MakeTensor<int, 2, 2, 2, 2>(
      {{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}},
       {{{9, 10}, {11, 12}}, {{13, 14}, {15, 16}}}});
  EXPECT_NE(t[1].begin(), t2[1].begin());
  EXPECT_THAT(std::vector<int>(t[1].begin(), t[1].end()),
              ::testing::ElementsAre(9, 10, 11, 12, 13, 14, 15, 16));
}

TEST(TensorTest, Vector) {
  Tensor<float, 5> v = extras::Generate<float, 5>(
      [](auto ind) { return (ind.absolute_index() + 10) / 10.f; });
  EXPECT_THAT(std::vector<float>(v.begin(), v.end()),
              ::testing::ElementsAre(1, 1.1, 1.2, 1.3, 1.4));
  Tensor<float, 5, 5> t;
  t[1] = v;
  t[2] = MakeTensor<float, 5>({8, 9, 10, 11, 12});
  v = t[2];
  v[2] = 42;
  EXPECT_THAT(std::vector<float>(v.begin(), v.end()),
              ::testing::ElementsAre(8, 9, 42, 11, 12));
  EXPECT_THAT(std::vector<float>(t.begin(), t.end()),
              ::testing::ElementsAre(0, 0, 0, 0, 0, 1, 1.1, 1.2, 1.3, 1.4, 8, 9,
                                     10, 11, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
}

TEST(TensorTest, Init2d) {
  Tensor<float, 4, 3> t1 = MakeTensor<float, 4, 3>(
      {{1.1, 1.2, 1.3}, {2.1, 2.2, 2.3}, {3.1, 3.2, 3.3}, {4.1, 4.2, 4.3}});
  EXPECT_THAT(t1, MatchesPredicate([](const Index<4, 3>& ind) {
                return 1 + ind[0] + ((ind[1] + 1) / 10.f);
              }));
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}