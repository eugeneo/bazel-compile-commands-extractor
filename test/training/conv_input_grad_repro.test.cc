// Ad-hoc reproducer for suspected Conv2dInputGradients multi-y indexing bug.
// 6x6 input, 3x3 kernel, no padding, 4x4 output. Center input pixel (2,2)
// should gather output_grad at positions (2-y)*4 + (2-x). Each y transition
// must skip unread output/kernel slots; if it doesn't, the scan walks a
// contiguous flat range and produces the wrong answer.

#include <array>
#include <numeric>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/convolution.h"

using uchen::convolution::implementation::Conv2dInputGradients;

TEST(Conv2dInputGradients, ReproMultiRowIndexing) {
  constexpr int kInput = 6;
  constexpr int kOutput = 4;
  std::array<float, 4 * 3 * 3> kernel alignas(16);
  kernel.fill(0.f);
  // Channel 0 only: weights 1..9 at each kernel position.
  for (int el = 0; el < 9; ++el) kernel[el * 4] = static_cast<float>(el + 1);

  std::array<float, kOutput * kOutput> output_grad alignas(16);
  std::iota(output_grad.begin(), output_grad.end(), 1.f);  // 1..16

  std::array<float, 4 * kInput * kInput> receiver alignas(16);
  receiver.fill(0.f);

  Conv2dInputGradients(output_grad, kernel, receiver, kInput,
                       {
                           .input_channels = 4,
                           .output_channels = 1,
                           .padding_height = 0,
                           .padding_width = 0,
                           .kernel_height = 3,
                           .kernel_width = 3,
                       });

  // Center input pixel (2,2) channel 0 is at offset (2*6+2)*4 = 56.
  // Expected: sum over (y,x) of output_grad[(2-y)*4 + (2-x)] * kernel[y*3+x]
  //   = 11*1 + 10*2 + 9*3 + 7*4 + 6*5 + 5*6 + 3*7 + 2*8 + 1*9 = 192.
  EXPECT_FLOAT_EQ(receiver[56], 192.f);
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  return RUN_ALL_TESTS();
}