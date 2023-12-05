#ifndef UCHEN_UTILS_CC_
#define UCHEN_UTILS_CC_

#include <ostream>
#include <valarray>

namespace std {

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::valarray<T>& v) {
  if (v.size() == 0) {
    os << "{}";
    return os;
  }
  if (v.size() == 1) {
    os << v[0];
    return os;
  }
  os << "{";
  bool first = true;
  for (auto& e : v) {
    if (!first) {
      os << ", ";
    }
    os << e;
    first = false;
  }
  os << "}";
  return os;
}

}  // namespace std

#endif  // UCHEN_UTILS_CC_