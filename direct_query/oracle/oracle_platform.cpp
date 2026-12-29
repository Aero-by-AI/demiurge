// Oracle glue: platform calls and the GGUF header parser the engine takes
// from Rust. Written for the oracle only; src/ does not use it.
#include <cstring>
#include <string>
#include <vector>

#include "gufo/gguf.h"
#include "src/platform/os/mapped_file.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace gufo::platform {

#ifdef _WIN32
static HANDLE ToHandle(PlatformFile file) {
  return reinterpret_cast<HANDLE>(file);
}
void CloseFile(PlatformFile file) noexcept {
  CloseHandle(ToHandle(file));
}
PlatformFile DuplicateFile(PlatformFile file) noexcept {
  HANDLE out = nullptr;
  if (!DuplicateHandle(GetCurrentProcess(), ToHandle(file), GetCurrentProcess(),
                       &out, 0, FALSE, DUPLICATE_SAME_ACCESS))
    return kInvalidFile;
  return reinterpret_cast<PlatformFile>(out);
}
std::size_t ReadAt(PlatformFile file, std::uint64_t offset, void* dst,
                   std::size_t bytes, std::error_code& ec) noexcept {
  OVERLAPPED at{};
  at.Offset = static_cast<DWORD>(offset);
  at.OffsetHigh = static_cast<DWORD>(offset >> 32);
  DWORD got = 0;
  if (!ReadFile(ToHandle(file), dst, static_cast<DWORD>(bytes), &got, &at)) {
    ec = std::error_code(static_cast<int>(GetLastError()),
                         std::system_category());
    return 0;
  }
  return got;
}
ReadOnlyMappedFile ReadOnlyMappedFile::Open(const std::filesystem::path& path,
                                            std::string* error) {
  ReadOnlyMappedFile m;
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, 0, nullptr);
  LARGE_INTEGER size{};
  if (file == INVALID_HANDLE_VALUE || !GetFileSizeEx(file, &size)) {
    if (error)
      *error = "cannot open";
    return m;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (map != nullptr) {
    m.data_ = static_cast<const std::uint8_t*>(
        MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(map);
  }
  m.size_ = static_cast<std::size_t>(size.QuadPart);
  m.file_ = reinterpret_cast<PlatformFile>(file);
  if (m.data_ == nullptr && error)
    *error = "cannot map";
  return m;
}
void ReadOnlyMappedFile::Close() noexcept {
  if (data_ != nullptr)
    UnmapViewOfFile(data_);
  if (FileValid(file_))
    CloseFile(file_);
  data_ = nullptr;
  size_ = 0;
  file_ = kInvalidFile;
}
#else
void CloseFile(PlatformFile file) noexcept {
  ::close(static_cast<int>(file));
}
PlatformFile DuplicateFile(PlatformFile file) noexcept {
  return ::dup(static_cast<int>(file));
}
std::size_t ReadAt(PlatformFile file, std::uint64_t offset, void* dst,
                   std::size_t bytes, std::error_code& ec) noexcept {
  const auto got = ::pread(static_cast<int>(file), dst, bytes,
                           static_cast<off_t>(offset));
  if (got < 0) {
    ec = std::error_code(errno, std::generic_category());
    return 0;
  }
  return static_cast<std::size_t>(got);
}
ReadOnlyMappedFile ReadOnlyMappedFile::Open(const std::filesystem::path& path,
                                            std::string* error) {
  ReadOnlyMappedFile m;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  struct stat st {};
  if (fd < 0 || ::fstat(fd, &st) != 0) {
    if (error)
      *error = "cannot open";
    return m;
  }
  void* p = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ,
                   MAP_SHARED, fd, 0);
  if (p != MAP_FAILED)
    m.data_ = static_cast<const std::uint8_t*>(p);
  else if (error)
    *error = "cannot map";
  m.size_ = static_cast<std::size_t>(st.st_size);
  m.file_ = fd;
  return m;
}
void ReadOnlyMappedFile::Close() noexcept {
  if (data_ != nullptr)
    ::munmap(const_cast<std::uint8_t*>(data_), size_);
  if (FileValid(file_))
    CloseFile(file_);
  data_ = nullptr;
  size_ = 0;
  file_ = kInvalidFile;
}
#endif

PlatformFile ReopenCachedRandomReadFile(PlatformFile) noexcept {
  return kInvalidFile;  // NgramTable then reads through a duplicate handle.
}
PlatformFile ReopenRandomReadFile(PlatformFile, bool& direct) noexcept {
  direct = false;  // No direct I/O: NgramTable starts no warm-up thread.
  return kInvalidFile;
}
ReadOnlyMappedFile& ReadOnlyMappedFile::operator=(
    ReadOnlyMappedFile&& other) noexcept {
  if (this != &other) {
    Close();
    data_ = other.data_;
    size_ = other.size_;
    file_ = other.file_;
    other.data_ = nullptr;
    other.size_ = 0;
    other.file_ = kInvalidFile;
  }
  return *this;
}

}  // namespace gufo::platform

namespace {

struct Cursor {
  const std::uint8_t* data;
  std::size_t size;
  std::size_t at{0};
  bool ok{true};

  template<class T>
  T Take() {
    T value{};
    if (!ok || size - at < sizeof(T)) {
      ok = false;
      return value;
    }
    std::memcpy(&value, data + at, sizeof(T));
    at += sizeof(T);
    return value;
  }
  GufoGgufSlice Text() {
    const auto len = Take<std::uint64_t>();
    if (!ok || size - at < len) {
      ok = false;
      return {nullptr, 0};
    }
    const GufoGgufSlice s{data + at, static_cast<std::size_t>(len)};
    at += s.len;
    return s;
  }
};

struct Scalar {
  GufoGgufKind kind{GUFO_GGUF_UNSIGNED};
  std::uint64_t u{0};
  std::int64_t i{0};
  double f{0};
  GufoGgufSlice s{nullptr, 0};
};

Scalar TakeScalar(Cursor& c, std::uint32_t type) {
  Scalar v;
  switch (type) {
    case 0: v.u = c.Take<std::uint8_t>(); break;
    case 2: v.u = c.Take<std::uint16_t>(); break;
    case 4: v.u = c.Take<std::uint32_t>(); break;
    case 10: v.u = c.Take<std::uint64_t>(); break;
    case 1: v.kind = GUFO_GGUF_SIGNED; v.i = c.Take<std::int8_t>(); break;
    case 3: v.kind = GUFO_GGUF_SIGNED; v.i = c.Take<std::int16_t>(); break;
    case 5: v.kind = GUFO_GGUF_SIGNED; v.i = c.Take<std::int32_t>(); break;
    case 11: v.kind = GUFO_GGUF_SIGNED; v.i = c.Take<std::int64_t>(); break;
    case 6: v.kind = GUFO_GGUF_FLOAT; v.f = c.Take<float>(); break;
    case 12: v.kind = GUFO_GGUF_FLOAT; v.f = c.Take<double>(); break;
    case 7: v.kind = GUFO_GGUF_BOOL; v.u = c.Take<std::uint8_t>(); break;
    case 8: v.kind = GUFO_GGUF_STRING; v.s = c.Text(); break;
    default: c.ok = false;
  }
  return v;
}

}  // namespace

GufoGgufParse gufo_gguf_parse_header(
    const std::uint8_t* data, std::size_t size, const GufoGgufLimits* limits,
    GufoGgufSizeFn tensor_bytes, GufoGgufCountsFn counts, GufoGgufItemsFn items,
    GufoGgufMetadataFn metadata, GufoGgufTensorFn tensor, GufoGgufBytesFn error,
    void* context, GufoGgufHeader* header) {
  const auto reject = [&](const std::string& text) {
    if (error != nullptr)
      error(context, reinterpret_cast<const std::uint8_t*>(text.data()),
            text.size());
    return GUFO_GGUF_REJECTED;
  };
  Cursor c{data, size};
  if (c.Take<std::uint32_t>() != 0x46554747U)
    return reject("not a GGUF file");
  header->version = c.Take<std::uint32_t>();
  if (header->version != 2 && header->version != 3)
    return reject("unsupported GGUF version");
  const auto tensor_count = c.Take<std::uint64_t>();
  const auto kv_count = c.Take<std::uint64_t>();
  if (!c.ok || tensor_count > size / 24 || kv_count > size / 12)
    return reject("truncated GGUF header");
  header->alignment = 32;
  if (counts(context, kv_count, tensor_count) != 0)
    return GUFO_GGUF_STOPPED;
  for (std::uint64_t n = 0; n < kv_count; ++n) {
    GufoGgufMetadata entry{};
    entry.key = c.Text();
    entry.value_type = c.Take<std::uint32_t>();
    if (entry.value_type != 9) {
      const Scalar v = TakeScalar(c, entry.value_type);
      entry.kind = v.kind;
      entry.unsigned_value = v.u;
      entry.signed_value = v.i;
      entry.float_value = v.f;
      entry.string = v.s;
      if (c.ok &&
          std::string(reinterpret_cast<const char*>(entry.key.data),
                      entry.key.len) == "general.alignment")
        header->alignment = v.u;
    } else {
      const auto type = c.Take<std::uint32_t>();
      const auto len = c.Take<std::uint64_t>();
      if (!c.ok || len > size - c.at)
        return reject("truncated GGUF array");
      GufoGgufItems block{};
      std::vector<GufoGgufSlice> strings;
      std::vector<std::uint64_t> unsigneds;
      std::vector<std::int64_t> signeds;
      std::vector<double> floats;
      for (std::uint64_t i = 0; i < len && c.ok; ++i) {
        const Scalar v = TakeScalar(c, type);
        strings.push_back(v.s);
        unsigneds.push_back(v.u);
        signeds.push_back(v.i);
        floats.push_back(v.f);
      }
      const bool is_signed = type == 1 || type == 3 || type == 5 || type == 11;
      block.kind = type == 8                 ? GUFO_GGUF_STRINGS
                   : type == 6 || type == 12 ? GUFO_GGUF_FLOATS
                   : is_signed               ? GUFO_GGUF_SIGNEDS
                                             : GUFO_GGUF_UNSIGNEDS;
      block.count = block.len = strings.size();
      block.strings = strings.data();
      block.unsigneds = unsigneds.data();
      block.signeds = signeds.data();
      block.floats = floats.data();
      if (!c.ok)
        return reject("truncated GGUF array");
      if (items(context, &block) != 0)
        return GUFO_GGUF_STOPPED;
      entry.kind = block.kind;
    }
    if (!c.ok)
      return reject("truncated GGUF metadata");
    if (metadata(context, &entry) != 0)
      return GUFO_GGUF_STOPPED;
  }
  struct Row {
    GufoGgufSlice name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type;
    std::uint64_t offset;
  };
  std::vector<Row> table;
  for (std::uint64_t n = 0; n < tensor_count; ++n) {
    Row row;
    row.name = c.Text();
    const auto nd = c.Take<std::uint32_t>();
    if (!c.ok || nd > 4)
      return reject("bad GGUF tensor entry");
    for (std::uint32_t d = 0; d < nd; ++d)
      row.dims.push_back(c.Take<std::uint64_t>());
    row.type = c.Take<std::uint32_t>();
    row.offset = c.Take<std::uint64_t>();
    if (!c.ok)
      return reject("truncated GGUF tensor table");
    table.push_back(row);
  }
  const auto a = header->alignment;
  if (a == 0)
    return reject("bad GGUF alignment");
  const std::uint64_t base = (c.at + a - 1) / a * a;
  for (const Row& row : table) {
    std::uint64_t elements = 1;
    for (auto d : row.dims)
      elements *= d;
    const std::size_t bytes =
        tensor_bytes(context, row.type, elements, row.dims.empty() ? 1 : row.dims[0]);
    if (bytes == 0 && !limits->allow_unsized_tensors)
      return reject("Invalid GGUF tensor shape or unsupported storage type");
    if (base + row.offset > size || bytes > size - (base + row.offset))
      return reject("GGUF tensor runs past the file");
    const GufoGgufTensor out{row.name,   row.dims.data(), row.dims.size(),
                             row.type,   row.offset,
                             static_cast<std::size_t>(base + row.offset),
                             bytes,      bytes != 0};
    if (tensor(context, &out) != 0)
      return GUFO_GGUF_STOPPED;
  }
  return GUFO_GGUF_COMPLETE;
}
