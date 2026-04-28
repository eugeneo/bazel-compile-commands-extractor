#include "uchen/text/embeddings.h"

#include <array>
#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "gmock/gmock.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/text/embeddings_training.h"  // IWYU pragma: keep
#include "uchen/training/loss.h"
#include "uchen/training/training_pass.h"

namespace uchen::text::testing {

TEST(EmbeddingsTest, Test) {
  Model model = Embeddings<3, 3, 3>;
  EXPECT_EQ(model.all_parameters_count(), 9u);
  std::array<uint32_t, 3> tokens = {0, 2, 0};
  ModelParameters parameters(&model, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  EXPECT_THAT(model(tokens, parameters),
              ::testing::ElementsAre(1, 2, 3, 7, 8, 9, 1, 2, 3));
}

// TEST(EmbeddingsGradientsTest, TEST) {
//   Model model = Embeddings<3, 3, 3>;
//   typename uchen::training::TrainingPass<
//       decltype(model), Vector<const uint32_t, 3>,
//       training::SquaredLoss<float, 9>>::ContextForGradientCalculation
//       context;
//   std::array<uint32_t, 3> tokens = {0, 2, 0};
//   Vector<const uint32_t, 3> tokens_span(tokens);
//   ModelParameters p(&model, {1, 2, 3, 4, 5, 6, 7, 8, 9});
//   auto r = model(tokens_span, p, context);
//   training::TrainingPass fpr(&model, tokens_span, p,
//                              training::SquaredLoss<float, 9>{});
//   EXPECT_THAT(fpr.BackPass({1, 2, 3, 4, 5, 6, 7, 8, 9}).parameter_gradients,
//               ::testing::ElementsAre(-12, -12, -12, 0, 0, 0, 6, 6, 6));
// }

}  // namespace uchen::text::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}
