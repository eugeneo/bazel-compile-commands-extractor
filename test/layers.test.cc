#include "uchen/layers.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <span>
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
#include "uchen/core.h"
#include "uchen/model.h"

namespace uchen::testing {
namespace {

TEST(LayersTest, LinearThreeInputsOneOutput) {
  Linear<float, 3, 1> model;
  EXPECT_THAT(
      model({1, -2, 3}, MakeParametersAndValues<4>({-1, 2, -3, 4})->first),
      ::testing::ElementsAre(-1 - 4 - 9 + 4));
}

TEST(LayersTest, LinearTwoInputsThreeOutputs) {
  Linear<float, 2, 3> model;
  EXPECT_THAT(
      model(
          {1, -2},
          MakeParametersAndValues<9>({-1, 2, -3, -4, 5, -6, 7, -8, 9})->first),
      ::testing::ElementsAre(-1 - 4 - 3, -4 - 10 - 6, 7 + 16 + 9));
}

TEST(LayersTest, ReluTenElements) {
  auto result =
      Relu<float, 10>()(Vector<float, 10>{-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  EXPECT_THAT(result, ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
}

TEST(LayersTest, Categories) {
  Model<InputLayer<float, 2>, Linear<float, 2, 3>,
        Categories<float, std::string, 3>>
      model = layers::SimpleInput<float, 2> |
              layers::Categories<std::string, 3>({"a", "b", "c"});
  auto r = model({1.f, 2.f}, MakeModelParametersAndValues(
                                 &model, {1, .5, 0, .5, .5, 0, .5, 1, 0})
                                 ->first);
  EXPECT_EQ(r, "c");
  auto details = r.MatchDetails();
  EXPECT_THAT(
      r.MatchDetails(),
      ::testing::ElementsAre(std::make_pair("a", 2), std::make_pair("b", 1.5),
                             std::make_pair("c", 2.5)));
}

TEST(LayersTest, MappedLayerSimple) {
  auto m = ::uchen::layers::SimpleInput<float, 1> |
           layers::Mapped<1>(::uchen::layers::Linear<1>) |
           ::uchen::layers::Relu | ::uchen::layers::Linear<1>;
  EXPECT_EQ(m.all_parameters_count(), 4);
  EXPECT_THAT(m({2}, MakeModelParametersAndValues(&m, {1, 2, 3, 4})->first),
              ::testing::ElementsAre(16));
}

TEST(LayersTest, MappedLayer3Elements) {
  auto m = ::uchen::layers::SimpleInput<float, 3> |
           layers::Mapped<3>(::uchen::layers::Linear<2>);
  EXPECT_EQ(m.all_parameters_count(), 4);
  EXPECT_THAT(
      m({2, 3, 4}, MakeModelParametersAndValues(&m, {1, -2, 3, -4})->first),
      ::testing::ElementsAre(0, 2, 1, 5, 2, 8));
}

TEST(LayersTest, MappedLayer2Inputs) {
  auto m = ::uchen::layers::SimpleInput<float, 4> |
           layers::Mapped<2>(::uchen::layers::Linear<3>);
  EXPECT_EQ(m.all_parameters_count(), 9);
  EXPECT_THAT(m({2, -3, .4, -.5}, MakeModelParametersAndValues(
                                      &m, {1, -2, 3, -4, 5, -6, 7, -8, 9})
                                      ->first),
              ::testing::ElementsAre(11, -29, 47, 4.4, -10.1, 15.8));
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}