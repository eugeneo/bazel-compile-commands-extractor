#include "uchen/static_utils.h"

#include <bits/types/stack_t.h>

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/v2.h"

namespace uchen {
namespace {
TEST(ExtractTest, ExtractLast) {
  using V = utils::Extract<3, int, float, double, char>::type;
  static_assert(std::is_same_v<V, char>);
}

TEST(ExtractTest, ExtractFirst) {
  using V = utils::Extract<0, int, float, double, char>::type;
  static_assert(std::is_same_v<int, V>);
}

TEST(ExtractTest, ExtractThird) {
  using V = utils::Extract<2, int, float, double, char>::type;
  static_assert(std::is_same_v<double, V>);
}

TEST(ExtractTest, ExtractOnly) {
  using V = utils::Extract<0, int>::type;
  static_assert(std::is_same_v<int, V>);
}

template <size_t K>
struct Base {
  constexpr static size_t paramater_count = K;
};

template <size_t K>
struct CombinableClass {
  template <typename T>
  using with_t = Base<T::paramater_count * K>;
};

TEST(CombineTest, CombineTwo) {
  using V = utils::Combine<Base<3>, CombinableClass<4>>::type;
  EXPECT_EQ(V::paramater_count, 12);
}

TEST(CombineTest, CombineFour) {
  using V = utils::Combine<Base<3>, CombinableClass<4>, CombinableClass<2>,
                           CombinableClass<2>>::type;
  EXPECT_EQ(V::paramater_count, 48);
}

class TestInputLayer {
 public:
  using input_t = int;
  using output_t = float;
  constexpr static size_t parameter_count = 0;

  static float Fn(int input, const v2::Parameters& parameters) {
    return input * 2.0f;
  }
};

template <size_t ParCount>
class TestLayer {
 public:
  constexpr static size_t parameter_count = ParCount;
  using input_t = float;
  using output_t = float;

  static float Fn(float input, const v2::Parameters& parameters) {
    return input + parameters.sum();
  }
};

template <size_t ParCount>
class TestLayerDesc {
 public:
  template <v2::concepts::InputLayer IL>
  using stack_t = TestLayer<IL::parameter_count + ParCount>;
};

constexpr v2::Model<TestInputLayer> kTestModel;
template <size_t ParCount>
constexpr v2::Layer<TestLayerDesc<ParCount>> kTestLayer;

TEST(ModelTest, SingleLayer) {
  v2::Model<TestInputLayer> model;
  static_assert(model.kLayers == 1);
  auto m2 = get<0>(model);
  static_assert(std::is_same_v<decltype(model), decltype(m2)>);
  EXPECT_EQ(model(5, {}), 10.f);
}

TEST(ModelTest, TwoLayers) {
  v2::Model<TestInputLayer, TestLayerDesc<3>> model;
  static_assert(model.kLayers == 2);
  auto m2 = get<1>(model);
  EXPECT_EQ(decltype(m2)::input_layer_t::parameter_count, 3);
}

TEST(ModelTest, FourLayers) {
  v2::Model<TestInputLayer, TestLayerDesc<3>, TestLayerDesc<2>,
            TestLayerDesc<4>>
      model;
  static_assert(model.kLayers == 4);
  auto m2 = get<1>(model);
  EXPECT_EQ(decltype(m2)::input_layer_t::parameter_count, 3);
  auto m3 = get<3>(model);
  EXPECT_EQ(decltype(m3)::input_layer_t::parameter_count, 9);
}

TEST(ModelTest, Piping) {
  auto model = kTestModel | kTestLayer<3> | kTestLayer<2> | kTestLayer<4>;
  EXPECT_EQ(model.kLayers, 4);
  EXPECT_EQ(model.all_parameters_count(), 17);
  EXPECT_EQ(
      model(5, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}),
      163);
}

TEST(ModelTest, PipingLayers) {
  auto layers = kTestLayer<1> | kTestLayer<2>;
  auto model = kTestModel | layers | layers;
  EXPECT_EQ(model.kLayers, 5);
  EXPECT_EQ(model.all_parameters_count(), 14);
  EXPECT_EQ(model(5, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}), 115);
}

TEST(ModelTest, Linear) {
  std::valarray<float> r = v2::layers::SimpleInput<float, 2>({1, 2}, {});
  EXPECT_THAT(std::vector(std::begin(r), std::end(r)),
              testing::ElementsAre(1, 2));
  r = (v2::layers::SimpleInput<float, 2> |
       v2::layers::Linear<2>)({1, 2}, {1, 2, 3, 4, 5, 6});
  EXPECT_THAT(std::vector(std::begin(r), std::end(r)),
              testing::ElementsAre(8, 20));
  r = (v2::layers::SimpleInput<float, 2> | v2::layers::Linear<2> |
       v2::layers::Relu)({1, 2}, {-1, -2, -3, 4, 5, 6});
  EXPECT_THAT(std::vector(std::begin(r), std::end(r)),
              testing::ElementsAre(0, 20));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}