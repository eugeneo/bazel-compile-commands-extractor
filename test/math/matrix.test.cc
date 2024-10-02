#include "uchen/math/matrix.h"

#include <array>
#include <cstdio>
#include <iterator>
#include <memory>
#include <type_traits>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/strings/str_cat.h"

#include "gmock/gmock.h"
#include "uchen/math/matrix_iterator.h"

namespace uchen::math::testing {
namespace {

template <size_t R, size_t C, bool Dir = true,
          typename L =
              std::conditional_t<Dir, MatrixLayout::Row, MatrixLayout::Column>>
std::unique_ptr<Matrix<R, C, L, impl::InlineData<R * C>>> numbers(int start = 0,
                                                                  int inc = 1) {
  auto matrix = std::make_unique<Matrix<R, C, L, impl::InlineData<R * C>>>();
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      matrix->data(r, c) = (r * C + c) * inc + start;
    }
  }
  return matrix;
}

template <size_t D, bool Dir,
          typename L =
              std::conditional_t<Dir, MatrixLayout::Row, MatrixLayout::Column>>
std::unique_ptr<Matrix<D, D, L, impl::InlineData<D * D>>> identity() {
  auto matrix = std::make_unique<Matrix<D, D, L, impl::InlineData<D * D>>>();
  for (size_t i = 0; i < D; ++i) {
    matrix->data(i, i) = 1;
  }
  return matrix;
}

template <size_t Rows, size_t Cols>
std::array<float, Rows * Cols> Pack(
    std::initializer_list<std::array<float, Cols>> weights) {
  std::array<float, Rows * Cols> packed;
  auto it = packed.begin();
  for (const auto& row : weights) {
    std::copy(row.begin(), row.end(), it);
    it += Cols;
  }
  return packed;
}

template <size_t Rows, size_t Cols>
std::array<float, Rows*(Cols + 1)> Pack(
    std::array<float, Rows> biases,
    std::initializer_list<std::array<float, Cols>> weights) {
  std::array<float, Rows*(Cols + 1)> packed;
  std::copy(biases.begin(), biases.end(), packed.begin());
  auto packed_weights = Pack<Rows, Cols>(weights);
  std::copy(packed_weights.begin(), packed_weights.end(),
            packed.begin() + Rows);
  return packed;
}

template <size_t Rows, size_t Cols>
std::array<float, Rows*(Cols)> PackT(
    std::initializer_list<std::array<float, Cols>> weights) {
  std::array<float, Rows*(Cols)> packed;
  size_t col = 0;
  for (const auto& weights_row : weights) {
    for (size_t j = 0; j < weights_row.size(); j++) {
      packed[j * Cols + col] = weights_row[j];
    }
    col += 1;
  }
  return packed;
}

template <typename... Args>
auto JoinArrays(Args... args) {
  std::array<float, (std::tuple_size_v<Args> + ...)> result;
  auto it = result.begin();
  for (const auto& a : {args...}) {
    std::copy(a.begin(), a.end(), it);
    it += a.size();
  }
  return result;
}

TEST(MatrixTest, Transpose) {
  RowMatrix<3, 2> m({1, 2, 3, 4, 5, 6});
  EXPECT_THAT(m, ::testing::ElementsAre(1, 2, 3, 4, 5, 6));
  EXPECT_THAT(m.transposed(), ::testing::ElementsAre(1, 3, 5, 2, 4, 6));
}

TEST(MatrixTest, AbslStrCat) {
  std::array k = {.0001f, 2.f, 3.f, 4.f};
  EXPECT_EQ(absl::StrCat(RowMatrix<2, 2>(k)), "[2, 2]{ {0.0001, 2} {3, 4} }");
  EXPECT_EQ(absl::StrCat(ColumnMatrix<2, 2>(k)),
            "[2, 2]{ {0.0001, 3} {2, 4} }");
  EXPECT_EQ(absl::StrCat(AsRowMatrixView<2, 2>(k)),
            "[2, 2]{ {0.0001, 2} {3, 4} }");
  EXPECT_EQ(absl::StrCat(AsColumnMatrixView<2, 2>(k)),
            "[2, 2]{ {0.0001, 3} {2, 4} }");
}

TEST(MatrixMulTest, Simple) {
  auto inputs = Pack<3, 2>({{1, 2}, {3, 4}, {5, 6}});
  auto weights = PackT<2, 2>({{1, 2}, {3, 4}});
  math::RowMatrix<3, 2> result =
      math::AsRowMatrixView<3, 2>(inputs) * AsColumnMatrixView<2, 2>(weights);
  EXPECT_THAT(result, ::testing::ElementsAre(7, 10, 15, 22, 23, 34));
}

TEST(MatrixMulTest, ColumnByColumnIdentity) {
  constexpr size_t Size = 200;
  auto matrix = numbers<Size, Size, false>();
  auto id = identity<Size, false>();
  ColumnMatrix<Size, Size> result = *matrix * *id;
  // Check if the result is the same as the original matrix
  EXPECT_EQ(result, *matrix);
}

TEST(MatrixMulTest, RowByRowIdentity) {
  constexpr size_t Size = 200;
  auto matrix = numbers<Size, Size, true>();
  auto id = identity<Size, true>();
  RowMatrix<Size, Size> result = *matrix * *id;
  // Check if the result is the same as the original matrix
  EXPECT_EQ(result, *matrix);
}

TEST(MatrixMulTest, FromAttentionTest) {
  static_assert(std::random_access_iterator<details::StridedIterator>, "Error");
  RowMatrix<3, 2> keys({1, 2, 3, 4, 5, 6});
  RowMatrix<3, 2> queries({7, 8, 9, 10, 11, 12});
  RowMatrix<2, 2> attention = keys.transposed() * queries;
  EXPECT_THAT(attention, ::testing::ElementsAre(
                             1 * 7 + 3 * 9 + 5 * 11, 1 * 8 + 3 * 10 + 5 * 12,
                             2 * 7 + 4 * 9 + 6 * 11, 2 * 8 + 4 * 10 + 6 * 12))
      << keys.transposed() << " * " << queries;
}

TEST(MatrixMulTest, FromAttentionTestAcross) {
  ColumnMatrix<3, 2> keys({1, 3, 5, 2, 4, 6});
  ColumnMatrix<3, 2> queries({7, 9, 11, 8, 10, 12});
  ColumnMatrix<2, 2> attention = keys.transposed() * queries;
  EXPECT_THAT(attention, ::testing::ElementsAre(
                             1 * 7 + 3 * 9 + 5 * 11, 1 * 8 + 3 * 10 + 5 * 12,
                             2 * 7 + 4 * 9 + 6 * 11, 2 * 8 + 4 * 10 + 6 * 12))
      << keys.transposed() << " * " << queries;
}

TEST(MatrixMulTest, IterateRowMatrix) {
  RowMatrix<2, 3> m({1, 2, 3, 4, 5, 6});
  EXPECT_EQ(m.data(0, 0), 1);
  EXPECT_EQ(m.data(0, 1), 2);
  EXPECT_EQ(m.data(0, 2), 3);
  EXPECT_EQ(m.data(1, 0), 4);
  EXPECT_EQ(m.data(1, 1), 5);
  EXPECT_EQ(m.data(1, 2), 6);
  auto it = m.Row(0);
  EXPECT_EQ(*it++, 1);
  EXPECT_EQ(*it++, 2);
  EXPECT_EQ(*it++, 3);
  it = m.Row(1);
  EXPECT_EQ(*it++, 4);
  EXPECT_EQ(*it++, 5);
  EXPECT_EQ(*it++, 6);
  auto it2 = m.Column(0);
  EXPECT_EQ(*it2++, 1);
  EXPECT_EQ(*it2++, 4);
  it2 = m.Column(1);
  EXPECT_EQ(*it2++, 2);
  EXPECT_EQ(*it2++, 5);
  it2 = m.Column(2);
  EXPECT_EQ(*it2++, 3);
  EXPECT_EQ(*it2++, 6);
}

TEST(MatrixMulTest, IterateColMatrix) {
  ColumnMatrix<2, 3> m({1, 4, 2, 5, 3, 6});
  EXPECT_EQ(m.data(0, 0), 1);
  EXPECT_EQ(m.data(0, 1), 2);
  EXPECT_EQ(m.data(0, 2), 3);
  EXPECT_EQ(m.data(1, 0), 4);
  EXPECT_EQ(m.data(1, 1), 5);
  EXPECT_EQ(m.data(1, 2), 6);
  auto it = m.Row(0);
  EXPECT_EQ(*it++, 1);
  EXPECT_EQ(*it++, 2);
  EXPECT_EQ(*it++, 3);
  it = m.Row(1);
  EXPECT_EQ(*it++, 4);
  EXPECT_EQ(*it++, 5);
  EXPECT_EQ(*it++, 6);
  auto it2 = m.Column(0);
  EXPECT_EQ(*it2++, 1);
  EXPECT_EQ(*it2++, 4);
  it2 = m.Column(1);
  EXPECT_EQ(*it2++, 2);
  EXPECT_EQ(*it2++, 5);
  it2 = m.Column(2);
  EXPECT_EQ(*it2++, 3);
  EXPECT_EQ(*it2++, 6);
}

TEST(MatrixMulTest, IterateTransposedRowMatrix) {
  RowMatrix<2, 3> mp({1, 2, 3, 4, 5, 6});
  auto m = mp.transposed();
  EXPECT_EQ(m.data(0, 0), 1);
  EXPECT_EQ(m.data(0, 1), 4);
  EXPECT_EQ(m.data(1, 0), 2);
  EXPECT_EQ(m.data(1, 1), 5);
  EXPECT_EQ(m.data(2, 0), 3);
  EXPECT_EQ(m.data(2, 1), 6);
  auto it = m.Row(0);
  EXPECT_EQ(*it++, 1);
  EXPECT_EQ(*it++, 4);
  it = m.Row(1);
  EXPECT_EQ(*it++, 2);
  EXPECT_EQ(*it++, 5);
  it = m.Row(2);
  EXPECT_EQ(*it++, 3);
  EXPECT_EQ(*it++, 6);
  auto it2 = m.Column(0);
  EXPECT_EQ(*it2++, 1);
  EXPECT_EQ(*it2++, 2);
  EXPECT_EQ(*it2++, 3);
  it2 = m.Column(1);
  EXPECT_EQ(*it2++, 4);
  EXPECT_EQ(*it2++, 5);
  EXPECT_EQ(*it2++, 6);
}

TEST(MatrixMulTest, IterateTransposedColMatrix) {
  ColumnMatrix<2, 3> mp({1, 4, 2, 5, 3, 6});
  auto m = mp.transposed();
  EXPECT_EQ(m.data(0, 0), 1);
  EXPECT_EQ(m.data(0, 1), 4);
  EXPECT_EQ(m.data(1, 0), 2);
  EXPECT_EQ(m.data(1, 1), 5);
  EXPECT_EQ(m.data(2, 0), 3);
  EXPECT_EQ(m.data(2, 1), 6);
  auto it = m.Row(0);
  EXPECT_EQ(*it++, 1);
  EXPECT_EQ(*it++, 4);
  it = m.Row(1);
  EXPECT_EQ(*it++, 2);
  EXPECT_EQ(*it++, 5);
  it = m.Row(2);
  EXPECT_EQ(*it++, 3);
  EXPECT_EQ(*it++, 6);
  auto it2 = m.Column(0);
  EXPECT_EQ(*it2++, 1);
  EXPECT_EQ(*it2++, 2);
  EXPECT_EQ(*it2++, 3);
  it2 = m.Column(1);
  EXPECT_EQ(*it2++, 4);
  EXPECT_EQ(*it2++, 5);
  EXPECT_EQ(*it2++, 6);
  m.data(2, 0) = 42;
  EXPECT_EQ(mp.data(0, 2), 42);
}

TEST(MatrixAddTest, Add) {
  ColumnMatrix<10, 2> m1(
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20});
  ColumnMatrix<10, 2> m2(
      {20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1});
  m1 += m2;
  EXPECT_THAT(m1, ::testing::Each(21));
}

TEST(MatrixAddTest, AddTransposed) {
  ColumnMatrix<10, 2> m1 = *numbers<10, 2>(0);
  RowMatrix<10, 2> m2 = *numbers<10, 2>(20, -1);
  m1 += m2;
  EXPECT_THAT(m1, ::testing::Each(20));
}

TEST(MatrixAddTest, AddToTransposed) {
  RowMatrix<10, 2> m1 = *numbers<10, 2>(0);
  ColumnMatrix<10, 2> m2 = *numbers<10, 2>(20, -1);
  m1 += m2;
  EXPECT_THAT(m1, ::testing::Each(20));
}

TEST(MatrixTest, AssignTransposed) {
  RowMatrix<4, 4> m1 = numbers<4, 4, true>()->transposed();
  ColumnMatrix<4, 4> m2 = m1;
  EXPECT_THAT(m2, ::testing::ElementsAre(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14,
                                         3, 7, 11, 15));
}

TEST(MatrixTest, InitializerListRow) {
  RowMatrix<3, 3> m = {{1, 2, 3}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 2, 3, 0, 0, 0, 0, 0, 0));
  RowMatrix<2, 2> m2 = {{1, 2}, {3, 4}, {5, 6}};
  EXPECT_THAT(m2, ::testing::ElementsAre(1, 2, 3, 4));
}

TEST(MatrixTest, InitializerListColumn) {
  ColumnMatrix<3, 3> m = {{1, 2, 3}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 0, 0, 2, 0, 0, 3, 0, 0));
  ColumnMatrix<2, 2> m2 = {{1, 2}, {3, 4}, {5, 6}};
  EXPECT_THAT(m2, ::testing::ElementsAre(1, 3, 2, 4));
}

TEST(MatrixTest, WrapInRowView) {
  std::array<float, 4> arr = {1, 2, 3, 4};
  Matrix view = AsRowMatrixView<2, 2>(arr);
  view.data(0, 1) = 20;
  view.data(1, 1) = 30;
  EXPECT_THAT(arr, ::testing::ElementsAre(1, 20, 3, 30));
}

TEST(MatrixTest, WrapInColumnView) {
  std::array<float, 4> arr = {1, 2, 3, 4};
  Matrix view = AsColumnMatrixView<2, 2>(arr);
  view.data(0, 1) = 20;
  view.data(1, 1) = 30;
  EXPECT_THAT(arr, ::testing::ElementsAre(1, 2, 20, 30));
}

TEST(MatrixTest, InitRowMatrix) {
  RowMatrix<3, 2> m = {{1, 2}, {3, 4}, {5, 6}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 2, 3, 4, 5, 6));
  m = {{1, 2}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 2, 0, 0, 0, 0));
  m = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 2, 3, 4, 5, 6));
}

TEST(MatrixTest, InitColumnMatrix) {
  ColumnMatrix<3, 2> m = {{1, 2}, {3, 4}, {5, 6}};
  m = {{1, 2}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 0, 2, 0, 0, 0));
  m = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
  EXPECT_THAT(m, ::testing::ElementsAre(1, 4, 2, 5, 3, 6));
}

TEST(MatrixTest, AssignToView) {
  std::array<float, 6> data;
  AsRowMatrixView<3, 2>(data) = ColumnMatrix<3, 2>({{1, 2}, {3, 4}, {5, 6}});
  EXPECT_THAT(data, ::testing::ElementsAre(1, 4, 2, 5, 3, 6));
}

TEST(MatrixTest, AssignToAlignedView) {
  std::array<float, 6> data;
  AsColumnMatrixView<3, 2>(data) = ColumnMatrix<3, 2>({{1, 2}, {3, 4}, {5, 6}});
  EXPECT_THAT(data, ::testing::ElementsAre(1, 2, 3, 4, 5, 6));
}

TEST(MatrixTest, AssignProductToView) {
  std::array<float, 3> data = {1, 2, 3};
  RowMatrix<1, 2> m = {{1, 2}};
  AsRowMatrixView<1, 1>(data) = m * m.transposed();
  EXPECT_THAT(data, ::testing::ElementsAre(5, 2, 3));
}

}  // namespace
}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}