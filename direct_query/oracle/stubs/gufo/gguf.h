#pragma once
// Oracle stub: C interface of the engine's Rust GGUF header parser, rebuilt
// from how gguf_reader.cpp uses it. The Rust source is not in gufo_ref.
#include <cstddef>
#include <cstdint>

struct GufoGgufSlice {
  const std::uint8_t* data;
  std::size_t len;
};

enum GufoGgufKind {
  GUFO_GGUF_UNSIGNED,
  GUFO_GGUF_SIGNED,
  GUFO_GGUF_FLOAT,
  GUFO_GGUF_BOOL,
  GUFO_GGUF_STRING,
  GUFO_GGUF_STRINGS,
  GUFO_GGUF_UNSIGNEDS,
  GUFO_GGUF_SIGNEDS,
  GUFO_GGUF_FLOATS
};

enum GufoGgufParse {
  GUFO_GGUF_COMPLETE,
  GUFO_GGUF_REJECTED,
  GUFO_GGUF_NO_MEMORY,
  GUFO_GGUF_STOPPED,
  GUFO_GGUF_INTERNAL
};

struct GufoGgufItems {
  GufoGgufKind kind;
  std::size_t first;
  std::size_t count;
  std::size_t len;
  const GufoGgufSlice* strings;
  const std::uint64_t* unsigneds;
  const std::int64_t* signeds;
  const double* floats;
};

struct GufoGgufMetadata {
  GufoGgufSlice key;
  std::uint32_t value_type;
  GufoGgufKind kind;
  std::uint64_t unsigned_value;
  std::int64_t signed_value;
  double float_value;
  GufoGgufSlice string;
};

struct GufoGgufTensor {
  GufoGgufSlice name;
  const std::uint64_t* dimensions;
  std::size_t dimension_count;
  std::uint32_t ggml_type;
  std::uint64_t offset;
  std::size_t start;
  std::size_t size;
  int sized;
};

struct GufoGgufLimits {
  std::size_t descriptor_budget;
  std::size_t metadata_entry_bytes;
  std::size_t tensor_entry_bytes;
  std::size_t string_item_bytes;
  int allow_unsized_tensors;
};

struct GufoGgufHeader {
  std::uint32_t version;
  std::uint64_t alignment;
  std::size_t descriptor_bytes;
};

using GufoGgufSizeFn = std::size_t (*)(void*, std::uint32_t, std::uint64_t,
                                       std::uint64_t);
using GufoGgufCountsFn = int (*)(void*, std::size_t, std::size_t);
using GufoGgufItemsFn = int (*)(void*, const GufoGgufItems*);
using GufoGgufMetadataFn = int (*)(void*, const GufoGgufMetadata*);
using GufoGgufTensorFn = int (*)(void*, const GufoGgufTensor*);
using GufoGgufBytesFn = void (*)(void*, const std::uint8_t*, std::size_t);

GufoGgufParse gufo_gguf_parse_header(
    const std::uint8_t* data, std::size_t size, const GufoGgufLimits* limits,
    GufoGgufSizeFn tensor_bytes, GufoGgufCountsFn counts, GufoGgufItemsFn items,
    GufoGgufMetadataFn metadata, GufoGgufTensorFn tensor, GufoGgufBytesFn error,
    void* context, GufoGgufHeader* header);
