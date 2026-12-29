#pragma once
// Oracle stub: keeps an exception thrown inside a callback for a rethrow.
#include <exception>
#include <utility>

namespace gufo::ffi {
struct CallbackFailure {
  std::exception_ptr caught{};
  template<class T, class F>
  T Guard(T failed, F&& body) noexcept {
    try {
      return body();
    } catch (...) {
      caught = std::current_exception();
      return failed;
    }
  }
  template<class F>
  void Guard(F&& body) noexcept {
    try {
      body();
    } catch (...) {
      caught = std::current_exception();
    }
  }
  void Rethrow() {
    if (caught)
      std::rethrow_exception(caught);
  }
};
}  // namespace gufo::ffi
