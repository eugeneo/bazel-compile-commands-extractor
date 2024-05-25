#include "uchen/rnn.h"

#include <array>
#include <cctype>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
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
#include "test/test_lib.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/vector.h"

namespace uchen::testing {
namespace {

class TokenStream {
 public:
  using result_t = Vector<float, 'z' - 'a' + 4>;

  TokenStream(const char* input) : input_(input) {}
  TokenStream(std::string_view input) : input_(input) {}

  std::optional<result_t> Next() {
    size_t i = index_++;
    auto store =
        std::make_shared<details::ArrayStore<float, result_t::elements>>(
            std::valarray<float>(result_t::elements));
    std::span<float, result_t::elements> span(&store->data()[0],
                                              result_t::elements);
    if (i == 0) {
      // Start token
      return result_t::OneHot(0, span, std::move(store));
    } else if (i == input_.size() + 1) {
      // End token
      return result_t::OneHot(1, span, std::move(store));
    } else if (i > input_.size() + 1) {
      // End of stream
      return std::nullopt;
    }
    char c = input_[i - 1];
    if (std::islower(c)) {
      return result_t::OneHot(c - 'a' + 3, span, std::move(store));
    }
    if (std::isupper(c)) {
      return result_t::OneHot(c - 'A' + 3, span, std::move(store));
    }
    return result_t::OneHot(2, span, std::move(store));
  }

 private:
  std::string_view input_;
  size_t index_ = 0;
};

TokenStream Emancipate(TokenStream&& stream) { return stream; }

TEST(RnnTest, TokenStream) {
  Model<InputLayer<TokenStream>> m;
  auto tokens = m("azAZ!", ModelParameters(&m, 0));
  std::vector<size_t> argmax;
  while (auto token = tokens.Next()) {
    EXPECT_THAT(*token, ::testing::SizeIs(29));
    argmax.push_back(token->ArgMax());
  }
  EXPECT_THAT(argmax, ::testing::ElementsAre(0, 3, 28, 3, 28, 2, 1));
}

struct TestStream {
  using value_type = Vector<float, 1>;

  class Iterator {
   public:
    explicit Iterator(size_t index) : index_(index) {}

    bool operator==(const Iterator& it) const { return index_ == it.index_; }

    Iterator& operator++() {
      ++index_;
      return *this;
    }

    value_type operator*() const { return {2}; }

   private:
    size_t index_ = 0;
  };

  Iterator begin() const { return Iterator(0); }
  Iterator end() const { return Iterator(2); }

  std::optional<Vector<float, 1>> Next() {
    if (ind_++ < 2) {
      return Vector<float, 1>({2});
    } else {
      return std::nullopt;
    }
  }

  int ind_ = 0;
};

TEST(RnnTest, Model) {
  constexpr Model m = layers::Rnn<TestStream, 1>(layers::Linear<1>);
  EXPECT_EQ(m.all_parameters_count(), 5);
  auto out = m({}, ModelParameters(&m, {3, 1, 2, 5, 1}));
  EXPECT_THAT(out, ::testing::ElementsAre(2 * 1 + 10 * 2 + 3));
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}