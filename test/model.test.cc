#include "uchen/model.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/core.h"
#include "uchen/linear.h"

namespace uchen {
namespace {

class TestInputLayer {
 public:
  using input_t = int;
  using output_t = float;
  constexpr static size_t parameter_count = 0;

  float operator()(int input, const Parameters& parameters) const {
    return input * 2.0f;
  }
};

template <size_t ParCount>
class TestLayer {
 public:
  constexpr static size_t parameter_count = ParCount;
  using input_t = float;
  using output_t = float;

  float operator()(float input, const Parameters& parameters) const {
    return input + parameters.sum();
  }
};

template <size_t ParCount>
class TestLayerDesc {
 public:
  template <concepts::InputLayer IL>
  using stack_t = TestLayer<IL::parameter_count + ParCount>;

  template <concepts::InputLayer IL>
  constexpr auto stack(const IL& /* il */) const {
    return TestLayer<IL::parameter_count + ParCount>();
  }
};

constexpr Model<TestInputLayer> kTestModel;
template <size_t ParCount>
constexpr Layer<TestLayerDesc<ParCount>> kTestLayer;

TEST(ModelTest, SingleLayer) {
  Model<TestInputLayer> model;
  static_assert(model.kLayers == 1);
  EXPECT_EQ(model(5, {}), 10.f);
}

TEST(ModelTest, TwoLayers) {
  Model<TestInputLayer, TestLayer<3>> model(
      std::make_tuple(TestInputLayer(), TestLayer<3>()));
  static_assert(model.kLayers == 2);
  EXPECT_EQ(decltype(model)::L<1>::parameter_count, 3);
}

TEST(ModelTest, FourLayers) {
  Model<TestInputLayer, TestLayer<3>, TestLayer<2>, TestLayer<4>> model =
      Model(std::make_tuple(TestInputLayer(), TestLayer<3>(), TestLayer<2>(),
                            TestLayer<4>()));
  static_assert(model.kLayers == 4);
  EXPECT_EQ(model.all_parameters_count(), 9);
  EXPECT_EQ(decltype(model)::L<1>::parameter_count, 3);
  EXPECT_EQ(decltype(model)::L<3>::parameter_count, 4);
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
  auto r = layers::SimpleInput<float, 2>({1, 2}, {});
  EXPECT_THAT(std::vector(std::begin(r), std::end(r)),
              testing::ElementsAre(1, 2));
  r = (layers::SimpleInput<float, 2> | layers::Linear<2>)({1, 2},
                                                          {1, 2, 3, 4, 5, 6});
  EXPECT_THAT(std::vector(std::begin(r), std::end(r)),
              testing::ElementsAre(8, 20));
  r = (layers::SimpleInput<float, 2> | layers::Linear<2> | layers::Relu)(
      {1, 2}, {-1, -2, -3, 4, 5, 6});
  EXPECT_THAT(std::vector(std::begin(r), std::end(r)),
              testing::ElementsAre(0, 20));
}

class Interceptor {
 public:
  template <concepts::Arithmetic V>
  void operator()(const auto& model, const std::valarray<V>& input) {
    records_.emplace_back(input.size());
  }

  template <concepts::Arithmetic V, size_t C1>
  void operator()(const auto& model, const Vector<V, C1>& input) {
    records_.emplace_back(C1);
  }

  std::vector<size_t> records() const { return records_; }

 private:
  std::vector<size_t> records_;
};

TEST(ModelTest, Interceptor) {
  auto model = layers::SimpleInput<float, 2> | layers::Linear<3> |
               layers::Linear<4> | layers::Linear<1>;
  Interceptor interceptor;
  model.infer(&interceptor, {1, 2},
              std::valarray<float>(2, model.all_parameters_count()));
  EXPECT_THAT(interceptor.records(), ::testing::ElementsAre(2, 2, 3, 4));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}