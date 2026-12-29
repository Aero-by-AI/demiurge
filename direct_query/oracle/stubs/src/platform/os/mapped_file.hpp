#pragma once
// Oracle stub: the few platform calls gguf_reader.cpp and ngram.cpp make.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::platform {
using PlatformFile = std::intptr_t;  // HANDLE on Windows, descriptor on Linux.
inline constexpr PlatformFile kInvalidFile = -1;
inline bool FileValid(PlatformFile file) noexcept {
  return file != kInvalidFile;
}
void CloseFile(PlatformFile file) noexcept;
PlatformFile DuplicateFile(PlatformFile file) noexcept;
PlatformFile ReopenCachedRandomReadFile(PlatformFile file) noexcept;
PlatformFile ReopenRandomReadFile(PlatformFile file, bool& direct) noexcept;
std::size_t ReadAt(PlatformFile file, std::uint64_t offset, void* dst,
                   std::size_t bytes, std::error_code& ec) noexcept;

class ReadOnlyMappedFile {
public:
  ReadOnlyMappedFile() = default;
  ~ReadOnlyMappedFile() { Close(); }
  ReadOnlyMappedFile(ReadOnlyMappedFile&& other) noexcept {
    *this = static_cast<ReadOnlyMappedFile&&>(other);
  }
  ReadOnlyMappedFile& operator=(ReadOnlyMappedFile&& other) noexcept;
  static ReadOnlyMappedFile Open(const std::filesystem::path& path,
                                 std::string* error);
  void Close() noexcept;
  bool valid() const noexcept { return data_ != nullptr; }
  const std::uint8_t* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  PlatformFile PlatformHandle() const noexcept { return file_; }

private:
  const std::uint8_t* data_{nullptr};
  std::size_t size_{0};
  PlatformFile file_{kInvalidFile};
};
}  // namespace gufo::platform
