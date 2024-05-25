#include "uchen/layers.h"

#include <array>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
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
#include "test/test_lib.h"
#include "uchen/layer_traits.h"
#include "uchen/linear.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/softmax.h"

namespace uchen {
namespace testing {

template <typename V, size_t Elements>
struct InputLayer {
  using input_t = std::valarray<V>;
  using output_t = Vector<V, Elements>;
  constexpr static size_t parameter_count = 0;

  constexpr InputLayer() {}

  output_t operator()(const input_t& inputs) const {
    return Vector<V, Elements>(inputs);
  }
};

}  // namespace testing

template <typename V, size_t El>
struct LayerTraits<testing::InputLayer<V, El>, std::valarray<V>>
    : public LayerTraitFields<Vector<V, El>> {};

namespace testing {

template <typename V, size_t Elements>
constexpr Model<InputLayer<V, Elements>> SimpleInput;

TEST(LayersTest, LinearThreeInputsOneOutput) {
  Linear<Vector<float, 3>, 1> model;
  Parameters<4> params = MakeParametersAndValues<4>({4, -1, 2, -3});
  EXPECT_THAT(model({1, -2, 3}, params),
              ::testing::ElementsAre(-1 - 4 - 9 + 4));
}

TEST(LayersTest, LinearTwoInputsThreeOutputs) {
  Linear<Vector<float, 2>, 3> model;
  EXPECT_THAT(model({1, -2}, MakeParametersAndValues<9>(
                                 {-3, -6, 9, -1, -4, 7, 2, 5, -8})),
              ::testing::ElementsAre(-1 - 4 - 3, -4 - 10 - 6, 7 + 16 + 9));
}

TEST(LayersTest, ReluTenElements) {
  auto result = ElementWise<Vector<float, 10>, Relu>()(
      Vector<float, 10>{-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  EXPECT_THAT(result, ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
}

TEST(LayersTest, Categories) {
  constexpr std::array<std::string_view, 3> aa = {"a", "b", "c"};
  constexpr Model model =
      SimpleInput<float, 2> | layers::Categories<std::string_view, 3>(aa);
  auto r = model(
      {1.f, 2.f},
      ModelParameters(&model,
                      RearrangeLinear({{1, .5, 0}, {.5, .5, 0}, {.5, 1, 0}})));
  EXPECT_EQ(r, "c");
  EXPECT_THAT(
      r.MatchDetails(),
      ::testing::ElementsAre(std::make_pair("a", 2), std::make_pair("b", 1.5),
                             std::make_pair("c", 2.5)));
}

TEST(LayersTest, MappedLayerSimple) {
  auto m = SimpleInput<float, 1> |
           layers::Mapped<1>(::uchen::layers::Linear<1>) |
           ::uchen::layers::Relu | ::uchen::layers::Linear<1>;
  EXPECT_EQ(m.all_parameters_count(), 4);
  EXPECT_THAT(m({2}, {&m, {2, 1, 4, 3}}), ::testing::ElementsAre(16));
}

TEST(LayersTest, MappedLayer3Elements) {
  auto m =
      SimpleInput<float, 3> | layers::Mapped<3>(::uchen::layers::Linear<2>);
  EXPECT_EQ(m.all_parameters_count(), 4);
  EXPECT_THAT(m({2, 3, 4}, {&m, RearrangeLinear({{1, -2}, {3, -4}})}),
              ::testing::ElementsAre(0, 2, 1, 5, 2, 8));
}

TEST(LayersTest, MappedLayer2Inputs) {
  auto m =
      SimpleInput<float, 4> | layers::Mapped<2>(::uchen::layers::Linear<3>);
  EXPECT_EQ(m.all_parameters_count(), 9);
  EXPECT_THAT(m({2, -3, .4, -.5},
                {&m, RearrangeLinear({{1, -2, 3}, {-4, 5, -6}, {7, -8, 9}})}),
              ::testing::ElementsAre(11, -29, 47, 4.4, -10.1, 15.8));
}

TEST(LayersTest, SigmoidTest) {
  using Lim = std::numeric_limits<double>;

  Vector<double, 9> v = {
      Lim::min(),      -Lim::min(),      0, -0, Lim::max(), -Lim::max(),
      Lim::infinity(), -Lim::infinity(), 1,
  };
  Model m = layers::Input<decltype(v)> | layers::Sigmoid;
  EXPECT_THAT(m(v, ModelParameters<decltype(m)>(&m)),
              ::testing::ElementsAre(0.5, 0.5, 0.5, 0.5, 1, 0, 1, 0,
                                     ::testing::DoubleNear(0.731, 0.001)));
}

}  // namespace testing

}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}