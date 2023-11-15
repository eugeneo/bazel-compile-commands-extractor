#ifndef TEST_UCHEN_TEST_LIB_H_
#define TEST_UCHEN_TEST_LIB_H_

#include <string>

#include "absl/functional/any_invocable.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"

namespace uchen::testing {
template <typename T, typename P>
bool matches(const T& arg, const P& predicate,
             ::testing::MatchResultListener* result_listener) {
  bool ok = true;
  for (typename std::remove_reference_t<decltype(arg)>::Ind ind; !ind.is_end();
       ++ind) {
    if (arg[ind] != predicate(ind)) {
      ok = false;
      *result_listener << "at index " << ind << " with value " << arg[ind]
                       << " expected to match " << predicate(ind) << "\n";
    }
  }
  return ok;
}

MATCHER_P(MatchesPredicate, predicate, "") {
  return matches(arg, predicate, result_listener);
}

MATCHER_P(EqualsTensor, expected, "") {
  return matches(
      arg, [&](auto ind) { return expected[ind]; }, result_listener);
}

}  // namespace uchen::testing

#endif  // TEST_UCHEN_TEST_LIB_H_