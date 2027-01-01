#pragma once
// Metadata -> ModelConfig, and each operator's weight -> its tensor, including
// the tensors that store two operators as consecutive rows.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "GgufRead.h"

static const uint32_t MAX_PLE_HEADS = 16;
static const uint32_t MAX_PLE_NGRAM = 3;

// factor 1 = off. The file never sets it: the caller does, after BindModel.
struct RopeScale
{
	float factor = 1.0f;
	uint32_t originalContext = 0;
	float betaFast = 32.0f;
	float betaSlow = 1.0f;
};

struct ModelConfig
{
	uint32_t layers = 0;    // Trunk only.
	uint32_t allLayers = 0; // With the draft block.
	uint32_t draftLayers = 0;
	uint32_t hidden = 0;
	uint32_t vocab = 0;
	uint32_t contextLength = 0;
	float normEps = 0;

	uint32_t streams = 0; // Parallel residuals of `hidden` each.
	uint32_t mixRank = 0;

	uint32_t attentionInterval = 0; // Every n-th layer is full attention.
	uint32_t heads = 0;
	uint32_t kvHeads = 0;
	uint32_t headDim = 0;
	uint32_t rotaryDim = 0;
	float ropeTheta = 0;
	uint32_t ropeSections[4] = {};
	RopeScale ropeScale;

	uint32_t indexHeads = 0;
	uint32_t indexDim = 0;
	uint32_t indexTopK = 0;  // In positions.
	uint32_t blockSize = 0;  // Positions per scored block.

	uint32_t ssmKernel = 0;
	uint32_t ssmHeadDim = 0;
	uint32_t ssmKeyHeads = 0;
	uint32_t ssmValueHeads = 0;
	uint32_t ssmInner = 0;

	uint32_t experts = 0;
	uint32_t expertsUsed = 0;
	uint32_t expertWidth = 0;
	uint32_t sharedWidth = 0;

	int32_t pleLayer = -1; // -1: the file has no PLE.
	uint32_t pleNgram = 0;
	uint32_t pleHeadsPerNgram = 0;
	uint32_t pleHeads = 0;
	uint32_t pleHeadDim = 0;
	uint32_t pleKernel = 0;
	uint32_t pleEos = 0;
	uint64_t pleMultipliers[MAX_PLE_NGRAM] = {};
	uint32_t pleOffsets[MAX_PLE_HEADS] = {};
	uint32_t pleVocab[MAX_PLE_HEADS] = {};
	uint64_t pleRows = 0;
};

inline uint32_t GetWideDim(const ModelConfig& c) { return c.streams * c.hidden; }
inline uint32_t GetSsmKeyDim(const ModelConfig& c) { return c.ssmKeyHeads * c.ssmHeadDim; }
inline uint32_t GetSsmValueDim(const ModelConfig& c) { return c.ssmValueHeads * c.ssmHeadDim; }
inline uint32_t GetSsmChannels(const ModelConfig& c) { return 2 * GetSsmKeyDim(c) + GetSsmValueDim(c); }
inline uint32_t GetPleHistory(const ModelConfig& c) { return (c.pleKernel - 1) * c.pleNgram; }

inline bool IsLinearLayer(const ModelConfig& c, uint32_t layer)
{
	return layer < c.layers && (layer + 1) % c.attentionInterval != 0;
}

struct ConfigReader
{
	const GgufFile& file;
	std::string& error;
	bool failed;
	std::set<std::string> used = {}; // Keys asked for, in the file or not.
};

// Keeps the first message only.
inline void FailConfig(ConfigReader& reader, const std::string& message)
{
	if (!reader.failed)
		reader.error = message;
	reader.failed = true;
}

// Every key of the model is looked up here, so that what nobody asked for is known (CheckConfigLeftovers).
inline const GgufValue* FindConfig(ConfigReader& reader, const std::string& key)
{
	reader.used.insert(key);
	return FindValue(reader.file, key);
}

inline uint32_t ReadConfigUint(ConfigReader& reader, const char* name)
{
	std::string key = std::string("qwen4exp.") + name;
	uint64_t value = 0;
	if (!GetUint(FindConfig(reader, key), UINT32_MAX, value))
	{
		FailConfig(reader, "missing or invalid integer " + key);
		return 0;
	}
	return (uint32_t)value;
}

// Absent is fine; present but not an integer is an error.
inline uint32_t ReadOptionalUint(ConfigReader& reader, const char* name, uint32_t fallback)
{
	if (!FindConfig(reader, std::string("qwen4exp.") + name))
		return fallback;
	return ReadConfigUint(reader, name);
}

inline float ReadConfigReal(ConfigReader& reader, const char* name)
{
	std::string key = std::string("qwen4exp.") + name;
	const GgufValue* value = FindConfig(reader, key);
	if (!value || value->isArray || value->realItems.empty() || !std::isfinite((float)value->realItems[0]))
	{
		FailConfig(reader, "missing or invalid real " + key);
		return 1.0f;
	}
	return (float)value->realItems[0];
}

inline std::vector<uint64_t> ReadConfigList(ConfigReader& reader, const char* name, bool required)
{
	std::string key = std::string("qwen4exp.") + name;
	const GgufValue* value = FindConfig(reader, key);
	if (!value)
	{
		if (required)
			FailConfig(reader, "missing list " + key);
		return {};
	}
	if (!value->isArray || !value->realItems.empty() || !value->textItems.empty())
	{
		FailConfig(reader, key + " must be a list of integers");
		return {};
	}
	std::vector<uint64_t> list = value->unsignedItems;
	for (int64_t item : value->signedItems)
	{
		if (item < 0)
		{
			FailConfig(reader, key + " has a negative item");
			return {};
		}
		list.push_back((uint64_t)item);
	}
	return list;
}

inline void ReadRopeSections(ConfigReader& reader, ModelConfig& c)
{
	std::vector<uint64_t> sections = ReadConfigList(reader, "rope.dimension_sections", true);
	if (sections.size() != 4 || sections[3] != 0)
	{
		FailConfig(reader, "rope.dimension_sections must be three axes and a zero");
		return;
	}
	uint64_t half = c.rotaryDim / 2;
	for (int i = 0; i < 3; i++)
	{
		if (sections[i] == 0 || sections[i] > half)
		{
			FailConfig(reader, "invalid rope section");
			return;
		}
		c.ropeSections[i] = (uint32_t)sections[i];
	}
	if (sections[0] + sections[1] + sections[2] != half)
		FailConfig(reader, "rope sections must sum to half the rotary dimension");
}

// One ratio per layer: 0 on linear layers, one shared value on attention layers.
inline void ReadBlockSize(ConfigReader& reader, ModelConfig& c)
{
	std::vector<uint64_t> ratios = ReadConfigList(reader, "attention.compress_ratios", true);
	if (ratios.size() != c.allLayers || c.attentionInterval == 0)
	{
		FailConfig(reader, "attention.compress_ratios must describe every layer");
		return;
	}
	for (uint32_t layer = 0; layer < c.allLayers; layer++)
	{
		uint64_t ratio = ratios[layer];
		bool valid;
		if (layer >= c.layers)
			valid = ratio == 0 || ratio == 4;
		else if (IsLinearLayer(c, layer))
			valid = ratio == 0;
		else
		{
			if (c.blockSize == 0 && ratio <= 4096)
				c.blockSize = (uint32_t)ratio;
			valid = ratio != 0 && ratio == c.blockSize;
		}
		if (!valid)
			FailConfig(reader, "invalid attention compression ratio on layer " + std::to_string(layer));
	}
}

inline void ReadPleConfig(ConfigReader& reader, ModelConfig& c)
{
	std::vector<uint64_t> layers = ReadConfigList(reader, "ple.layers", false);
	if (layers.empty())
		return;
	if (layers.size() > 1 || layers[0] >= c.layers)
	{
		FailConfig(reader, "only one PLE layer, inside the trunk, is supported");
		return;
	}
	c.pleLayer = (int32_t)layers[0];
	c.pleNgram = ReadConfigUint(reader, "ple.ngram_size");
	c.pleHeadsPerNgram = ReadConfigUint(reader, "ple.heads_per_ngram");
	c.pleKernel = ReadConfigUint(reader, "ple.conv_kernel");
	c.pleEos = ReadConfigUint(reader, "ple.eos_token_id");
	c.pleHeadDim = ReadConfigUint(reader, "embedding_length_per_layer_input");
	if (c.pleNgram < 2 || c.pleNgram > MAX_PLE_NGRAM || c.pleHeadsPerNgram == 0 || c.pleHeadsPerNgram > MAX_PLE_HEADS / (c.pleNgram - 1) || c.pleHeadDim == 0 || c.pleKernel == 0 || c.pleKernel > 64)
	{
		FailConfig(reader, "unsupported PLE shape");
		return;
	}
	c.pleHeads = (c.pleNgram - 1) * c.pleHeadsPerNgram;
	std::vector<uint64_t> multipliers = ReadConfigList(reader, "ple.layer_multipliers", true);
	std::vector<uint64_t> offsets = ReadConfigList(reader, "ple.head_offsets", true);
	std::vector<uint64_t> vocab = ReadConfigList(reader, "ple.head_vocab_sizes", true);
	if (multipliers.size() != c.pleNgram || offsets.size() != c.pleHeads || vocab.size() != c.pleHeads)
	{
		FailConfig(reader, "PLE hash lists do not match the head count");
		return;
	}
	std::copy(multipliers.begin(), multipliers.end(), c.pleMultipliers);
	for (uint32_t h = 0; h < c.pleHeads; h++)
	{
		if (vocab[h] == 0 || vocab[h] > UINT32_MAX || offsets[h] > UINT32_MAX - vocab[h])
		{
			FailConfig(reader, "a PLE head range does not fit 32 bits");
			return;
		}
		c.pleOffsets[h] = (uint32_t)offsets[h];
		c.pleVocab[h] = (uint32_t)vocab[h];
		c.pleRows = std::max(c.pleRows, offsets[h] + vocab[h]);
	}
}

// Optional, one flag per layer: 1 is a linear layer. The engine goes by the interval, so both have to say the same.
inline void CheckLayerKinds(ConfigReader& reader, const ModelConfig& c)
{
	std::vector<uint64_t> kinds = ReadConfigList(reader, "attention.recurrent_layers", false);
	if (reader.failed || kinds.empty())
		return;
	if (kinds.size() != c.allLayers)
	{
		FailConfig(reader, "attention.recurrent_layers must describe every layer");
		return;
	}
	for (uint32_t layer = 0; layer < c.layers; layer++)
		if ((kinds[layer] != 0) != IsLinearLayer(c, layer))
			FailConfig(reader, "attention.recurrent_layers gives layer " + std::to_string(layer) + " another kind than full_attention_interval");
}

struct IgnoredKey
{
	const char* name;
	const char* why;
};

// Keys of the model that the engine does not use, and why that changes no answer. A new one comes in only with its reason.
inline constexpr IgnoredKey IGNORED_KEYS[] = {
	{ "ple.image_token_id", "the place of an image in the text; the engine takes no images" },
	{ "nextn_shared_target_tensors", "says that a guesser comes without embedding and output; Draft.h always takes those of the model" },
};

// "a, b, c and 5 more"
inline std::string ListLeftovers(const std::vector<std::string>& names)
{
	const size_t MOST = 3;
	std::string text;
	for (size_t i = 0; i < names.size() && i < MOST; i++)
		text += (i ? ", " : "") + names[i];
	return names.size() > MOST ? text + " and " + std::to_string(names.size() - MOST) + " more" : text;
}

// A key that nobody read may be a piece of the arithmetic that is missing here: better no answer than a wrong one.
inline void CheckConfigLeftovers(ConfigReader& reader)
{
	const std::string family = "qwen4exp.";
	std::vector<std::string> left;
	for (const auto& [key, value] : reader.file.metadata)
	{
		bool ignored = std::any_of(std::begin(IGNORED_KEYS), std::end(IGNORED_KEYS), [&](const IgnoredKey& known) { return key == family + known.name; });
		if (key.compare(0, family.size(), family) == 0 && !ignored && !reader.used.count(key))
			left.push_back(key);
	}
	std::sort(left.begin(), left.end());
	if (!left.empty())
		FailConfig(reader, "the file has settings this engine does not know, and the answers could be wrong: " + ListLeftovers(left));
}

// Shapes the arithmetic cannot run with.
inline bool CheckShape(const ModelConfig& c)
{
	bool ok = c.contextLength > 0 && c.contextLength <= INT32_MAX && c.normEps > 0 && c.ropeTheta > 0;
	ok = ok && c.hidden > 0 && c.streams >= 2 && c.mixRank > 0;
	ok = ok && c.kvHeads > 0 && c.heads > 0 && c.heads % c.kvHeads == 0;
	ok = ok && c.rotaryDim > 0 && c.rotaryDim % 2 == 0 && c.rotaryDim <= c.headDim && c.rotaryDim <= c.indexDim;
	ok = ok && c.indexHeads > 0 && c.blockSize > 0 && c.indexTopK > 0 && c.indexTopK % c.blockSize == 0;
	ok = ok && c.ssmKernel > 0 && c.ssmHeadDim > 0 && c.ssmKeyHeads > 0 && c.ssmValueHeads > 0;
	ok = ok && c.ssmValueHeads % c.ssmKeyHeads == 0 && c.ssmInner == GetSsmValueDim(c);
	ok = ok && c.expertsUsed > 0 && c.expertsUsed <= c.experts && c.expertWidth > 0 && c.sharedWidth > 0;
	ok = ok && c.layers > 0 && c.layers % c.attentionInterval == 0;
	ok = ok && (c.pleLayer < 0 || IsLinearLayer(c, (uint32_t)c.pleLayer));
	return ok;
}

// The two models the reference engine was written for: Qwen4-35B-A3B and Flash-Next.
inline bool CheckKnownModel(const ModelConfig& c)
{
	bool ok = c.draftLayers <= 1 && c.streams == 4 && c.attentionInterval == 4 && c.kvHeads == 2 && c.headDim == 256 && c.rotaryDim == 64;
	ok = ok && c.ropeSections[0] == 11 && c.ropeSections[1] == 11 && c.ropeSections[2] == 10;
	ok = ok && c.indexHeads == 4 && c.indexDim == 128 && c.indexTopK == 2048 && c.blockSize == 4;
	ok = ok && c.ssmKernel == 4 && c.ssmHeadDim == 128 && c.ssmKeyHeads == 16;
	ok = ok && c.sharedWidth == c.expertWidth;
	ok = ok && (c.pleLayer < 0 || (c.pleNgram == 3 && c.pleHeadsPerNgram == 8 && c.pleKernel == 4));
	bool qwen4 = c.layers == 40 && c.hidden == 2048 && c.mixRank == 256 && c.heads == 16 && c.ssmValueHeads == 32 && c.experts == 256 && c.expertsUsed == 8 && c.expertWidth == 512 && (c.pleLayer < 0 || c.pleHeadDim == 128);
	bool flashNext = c.layers == 48 && c.hidden == 2560 && c.mixRank == 320 && c.heads == 24 && c.ssmValueHeads == 48 && c.experts == 512 && c.expertsUsed == 10 && c.expertWidth == 640 && (c.pleLayer < 0 || c.pleHeadDim == 160);
	return ok && (qwen4 || flashNext);
}

// anyShape = true lets the tiny test models through; a real file goes with false.
inline bool ReadConfig(const GgufFile& file, bool anyShape, ModelConfig& c, std::string& error)
{
	ConfigReader reader{ file, error, false };
	c = ModelConfig{};
	if (GetText(FindValue(file, "general.architecture")) != "qwen4exp")
	{
		error = "the architecture is not qwen4exp";
		return false;
	}
	c.allLayers = ReadConfigUint(reader, "block_count");
	c.draftLayers = ReadOptionalUint(reader, "nextn_predict_layers", 0);
	if (c.draftLayers >= c.allLayers)
	{
		FailConfig(reader, "nextn_predict_layers must be below block_count");
		return false;
	}
	c.layers = c.allLayers - c.draftLayers;
	c.hidden = ReadConfigUint(reader, "embedding_length");
	c.contextLength = ReadConfigUint(reader, "context_length");
	c.normEps = ReadConfigReal(reader, "attention.layer_norm_rms_epsilon");
	c.streams = ReadConfigUint(reader, "hyper_connection.count");
	c.mixRank = ReadConfigUint(reader, "hyper_connection.low_rank");

	c.attentionInterval = ReadConfigUint(reader, "full_attention_interval");
	c.heads = ReadConfigUint(reader, "attention.head_count");
	c.kvHeads = ReadConfigUint(reader, "attention.head_count_kv");
	c.headDim = ReadConfigUint(reader, "attention.key_length");
	if (ReadOptionalUint(reader, "attention.value_length", c.headDim) != c.headDim)
		FailConfig(reader, "the value length must equal the key length");
	c.rotaryDim = ReadConfigUint(reader, "rope.dimension_count");
	c.ropeTheta = ReadConfigReal(reader, "rope.freq_base");
	ReadRopeSections(reader, c);

	c.indexHeads = ReadConfigUint(reader, "attention.indexer.head_count");
	c.indexDim = ReadConfigUint(reader, "attention.indexer.key_length");
	c.indexTopK = ReadConfigUint(reader, "attention.indexer.top_k");
	ReadBlockSize(reader, c);

	c.ssmKernel = ReadConfigUint(reader, "ssm.conv_kernel");
	c.ssmHeadDim = ReadConfigUint(reader, "ssm.state_size");
	c.ssmKeyHeads = ReadConfigUint(reader, "ssm.group_count");
	c.ssmValueHeads = ReadConfigUint(reader, "ssm.time_step_rank");
	c.ssmInner = ReadConfigUint(reader, "ssm.inner_size");

	c.experts = ReadConfigUint(reader, "expert_count");
	c.expertsUsed = ReadConfigUint(reader, "expert_used_count");
	c.expertWidth = ReadConfigUint(reader, "expert_feed_forward_length");
	c.sharedWidth = ReadConfigUint(reader, "expert_shared_feed_forward_length");
	ReadPleConfig(reader, c);

	if (!reader.failed && !CheckShape(c))
		FailConfig(reader, "the metadata describes a shape that cannot run");
	if (!reader.failed && !anyShape && !CheckKnownModel(c))
		FailConfig(reader, "the shape is not one of the known qwen4exp models");
	if (!reader.failed)
		CheckLayerKinds(reader, c);
	if (!reader.failed)
		CheckConfigLeftovers(reader);
	return !reader.failed;
}

// cols = ne[0], the summed dimension; rows = ne[1], the output; experts = ne[2].
struct WeightView
{
	const uint8_t* data = nullptr;
	uint32_t type = 0;
	uint64_t cols = 0;
	uint64_t rows = 0;
	uint64_t experts = 0;
	uint64_t rowBytes = 0;
	uint32_t shard = 0;
	uint64_t fileOffset = 0;
	std::string tensor;
};

inline const uint8_t* GetWeightRow(const WeightView& w, uint64_t expert, uint64_t row)
{
	return w.data + (expert * w.rows + row) * w.rowBytes;
}

// Norms, biases and convolutions stored as F32.
inline const float* GetReals(const WeightView& w)
{
	return (const float*)w.data;
}

struct MixerWeights
{
	WeightView norm;
	WeightView down;
	WeightView up;
	WeightView inject; // Absent on the output head.
};

struct LayerWeights
{
	bool linear = false;
	MixerWeights attnMix;
	MixerWeights ffnMix;

	WeightView ssmQkv, ssmGate, ssmConv, ssmAlpha, ssmBeta, ssmDt, ssmA, ssmNorm, ssmOut;

	WeightView attnQ; // [q | gate] per head.
	WeightView attnK, attnV, attnOut, attnQNorm, attnKNorm;
	WeightView indexQ, indexK, indexQNorm, indexKNorm;

	WeightView pleKey, pleValue, pleNormKey, pleNormQuery, pleNormConv, pleConv;

	WeightView router, expertGate, expertUp, expertDown;
	WeightView sharedSwitch, sharedGate, sharedUp, sharedDown;
};

struct Model
{
	GgufFile file;
	ModelConfig config;
	WeightView embedding;
	WeightView output;
	MixerWeights headMix;
	WeightView pleTable;
	std::vector<LayerWeights> layers;
};

struct Binder
{
	const GgufFile& file;
	std::string& error;
	bool failed;
	std::set<std::string> used = {}; // Tensors that have an operator.
};

inline void FailBind(Binder& binder, const std::string& message)
{
	if (!binder.failed)
		binder.error = message;
	binder.failed = true;
}

inline WeightView BindWeight(Binder& binder, const std::string& name, uint64_t cols, uint64_t rows, uint64_t experts, std::initializer_list<uint32_t> types)
{
	WeightView view;
	const GgufTensor* tensor = FindTensor(binder.file, name);
	binder.used.insert(name);
	if (!tensor)
	{
		FailBind(binder, "missing tensor " + name);
		return view;
	}
	uint64_t shape[3] = { 1, 1, 1 };
	for (size_t d = 0; d < tensor->dims.size() && d < 3; d++)
		shape[d] = tensor->dims[d];
	if (tensor->dims.size() > 3 || shape[0] != cols || shape[1] != rows || shape[2] != experts)
	{
		FailBind(binder, "tensor " + name + " has shape [" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + ", " + std::to_string(shape[2]) + "], expected [" + std::to_string(cols) + ", " + std::to_string(rows) + ", " + std::to_string(experts) + "]");
		return view;
	}
	bool accepted = std::find(types.begin(), types.end(), tensor->type) != types.end();
	if (!accepted || GetRowBytes(tensor->type, cols) == 0)
	{
		FailBind(binder, "tensor " + name + " has an unsupported format, type " + std::to_string(tensor->type));
		return view;
	}
	view.data = tensor->data;
	view.type = tensor->type;
	view.cols = cols;
	view.rows = rows;
	view.experts = experts;
	view.rowBytes = GetRowBytes(tensor->type, cols);
	view.shard = tensor->shard;
	view.fileOffset = tensor->fileOffset;
	view.tensor = name;
	return view;
}

// Rows [first, first + count) of a tensor that holds two operators.
inline WeightView TakeRows(const WeightView& whole, uint64_t first, uint64_t count)
{
	WeightView view = whole;
	if (!whole.data)
		return view;
	view.data += first * whole.rowBytes;
	view.fileOffset += first * whole.rowBytes;
	view.rows = count;
	return view;
}

inline void BindMixer(Binder& binder, const ModelConfig& c, const std::string& prefix, bool withInject, MixerWeights& mixer)
{
	uint64_t wide = GetWideDim(c);
	mixer.norm = BindWeight(binder, prefix + "_norm.weight", wide, 1, 1, { TYPE_F32 });
	mixer.up = BindWeight(binder, prefix + "_up.weight", c.mixRank, wide, 1, { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 });
	std::string fusedName = prefix + "_down_inject.weight";
	if (withInject && FindTensor(binder.file, fusedName))
	{
		WeightView fused = BindWeight(binder, fusedName, wide, (uint64_t)c.mixRank + c.streams, 1, { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 });
		mixer.down = TakeRows(fused, 0, c.mixRank);
		mixer.inject = TakeRows(fused, c.mixRank, c.streams);
		return;
	}
	mixer.down = BindWeight(binder, prefix + "_down.weight", wide, c.mixRank, 1, { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 });
	if (withInject)
		mixer.inject = BindWeight(binder, prefix + "_inject.weight", wide, c.streams, 1, { TYPE_F32, TYPE_Q8_0, TYPE_BF16 });
}

inline void BindLinearLayer(Binder& binder, const ModelConfig& c, const std::string& p, LayerWeights& layer)
{
	const std::initializer_list<uint32_t> dense = { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 };
	const std::initializer_list<uint32_t> gates = { TYPE_F32, TYPE_BF16, TYPE_Q8_0 };
	uint64_t channels = GetSsmChannels(c);
	uint64_t valueDim = GetSsmValueDim(c);
	uint64_t valueHeads = c.ssmValueHeads;
	if (FindTensor(binder.file, p + "attn_qkv_gate.weight"))
	{
		WeightView fused = BindWeight(binder, p + "attn_qkv_gate.weight", c.hidden, channels + valueDim, 1, dense);
		layer.ssmQkv = TakeRows(fused, 0, channels);
		layer.ssmGate = TakeRows(fused, channels, valueDim);
	}
	else
	{
		layer.ssmQkv = BindWeight(binder, p + "attn_qkv.weight", c.hidden, channels, 1, dense);
		layer.ssmGate = BindWeight(binder, p + "attn_gate.weight", c.hidden, valueDim, 1, dense);
	}
	if (FindTensor(binder.file, p + "ssm_beta_alpha.weight"))
	{
		// Beta comes first.
		WeightView fused = BindWeight(binder, p + "ssm_beta_alpha.weight", c.hidden, 2 * valueHeads, 1, gates);
		layer.ssmBeta = TakeRows(fused, 0, valueHeads);
		layer.ssmAlpha = TakeRows(fused, valueHeads, valueHeads);
	}
	else
	{
		layer.ssmBeta = BindWeight(binder, p + "ssm_beta.weight", c.hidden, valueHeads, 1, gates);
		layer.ssmAlpha = BindWeight(binder, p + "ssm_alpha.weight", c.hidden, valueHeads, 1, gates);
	}
	layer.ssmConv = BindWeight(binder, p + "ssm_conv1d.weight", c.ssmKernel, channels, 1, { TYPE_F32 });
	layer.ssmDt = BindWeight(binder, p + "ssm_dt.bias", valueHeads, 1, 1, { TYPE_F32 });
	layer.ssmA = BindWeight(binder, p + "ssm_a", valueHeads, 1, 1, { TYPE_F32 });
	layer.ssmNorm = BindWeight(binder, p + "ssm_norm.weight", c.ssmHeadDim, 1, 1, { TYPE_F32 });
	layer.ssmOut = BindWeight(binder, p + "ssm_out.weight", valueDim, c.hidden, 1, dense);
}

inline void BindAttentionLayer(Binder& binder, const ModelConfig& c, const std::string& p, LayerWeights& layer)
{
	const std::initializer_list<uint32_t> dense = { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 };
	uint64_t queryDim = (uint64_t)c.heads * c.headDim;
	uint64_t kvDim = (uint64_t)c.kvHeads * c.headDim;
	layer.attnQ = BindWeight(binder, p + "attn_q.weight", c.hidden, 2 * queryDim, 1, dense);
	layer.attnK = BindWeight(binder, p + "attn_k.weight", c.hidden, kvDim, 1, dense);
	layer.attnV = BindWeight(binder, p + "attn_v.weight", c.hidden, kvDim, 1, dense);
	layer.attnOut = BindWeight(binder, p + "attn_output.weight", queryDim, c.hidden, 1, dense);
	layer.attnQNorm = BindWeight(binder, p + "attn_q_norm.weight", c.headDim, 1, 1, { TYPE_F32 });
	layer.attnKNorm = BindWeight(binder, p + "attn_k_norm.weight", c.headDim, 1, 1, { TYPE_F32 });
	layer.indexQ = BindWeight(binder, p + "indexer.q_proj.weight", c.hidden, (uint64_t)c.indexHeads * c.indexDim, 1, dense);
	layer.indexK = BindWeight(binder, p + "indexer.k_proj.weight", c.hidden, c.indexDim, 1, dense);
	layer.indexQNorm = BindWeight(binder, p + "indexer.q_norm.weight", c.indexDim, 1, 1, { TYPE_F32 });
	layer.indexKNorm = BindWeight(binder, p + "indexer.k_norm.weight", c.indexDim, 1, 1, { TYPE_F32 });
}

inline void BindPle(Binder& binder, const ModelConfig& c, const std::string& p, LayerWeights& layer)
{
	const std::initializer_list<uint32_t> dense = { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 };
	uint64_t wide = GetWideDim(c);
	uint64_t embeddingDim = (uint64_t)c.pleHeads * c.pleHeadDim;
	layer.pleKey = BindWeight(binder, p + "ple_key.weight", embeddingDim, wide, 1, dense);
	layer.pleValue = BindWeight(binder, p + "ple_value.weight", embeddingDim, c.hidden, 1, dense);
	layer.pleNormKey = BindWeight(binder, p + "ple_norm_key.weight", wide, 1, 1, { TYPE_F32 });
	layer.pleNormQuery = BindWeight(binder, p + "ple_norm_query.weight", wide, 1, 1, { TYPE_F32 });
	layer.pleNormConv = BindWeight(binder, p + "ple_norm_conv.weight", wide, 1, 1, { TYPE_F32 });
	layer.pleConv = BindWeight(binder, p + "ple_conv1d.weight", c.pleKernel, wide, 1, { TYPE_F32, TYPE_F16, TYPE_BF16 });
}

inline void BindExperts(Binder& binder, const ModelConfig& c, const std::string& p, LayerWeights& layer)
{
	const std::initializer_list<uint32_t> dense = { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 };
	const std::initializer_list<uint32_t> routed = { TYPE_Q8_0, TYPE_BF16, TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K };
	layer.router = BindWeight(binder, p + "ffn_gate_inp.weight", c.hidden, c.experts, 1, { TYPE_F32 });
	layer.expertGate = BindWeight(binder, p + "ffn_gate_exps.weight", c.hidden, c.expertWidth, c.experts, routed);
	layer.expertUp = BindWeight(binder, p + "ffn_up_exps.weight", c.hidden, c.expertWidth, c.experts, routed);
	layer.expertDown = BindWeight(binder, p + "ffn_down_exps.weight", c.expertWidth, c.hidden, c.experts, routed);
	layer.sharedSwitch = BindWeight(binder, p + "ffn_gate_inp_shexp.weight", c.hidden, 1, 1, { TYPE_F32 });
	layer.sharedGate = BindWeight(binder, p + "ffn_gate_shexp.weight", c.hidden, c.sharedWidth, 1, dense);
	layer.sharedUp = BindWeight(binder, p + "ffn_up_shexp.weight", c.hidden, c.sharedWidth, 1, dense);
	layer.sharedDown = BindWeight(binder, p + "ffn_down_shexp.weight", c.sharedWidth, c.hidden, 1, dense);
}

// A tensor without an operator is a piece of the model that would be left out in silence. `isOther`: true for the names that
// somebody else reads.
template <class IsOther>
inline void CheckTensorLeftovers(Binder& binder, IsOther isOther)
{
	std::vector<std::string> left;
	for (const GgufTensor& tensor : binder.file.tensors)
		if (!binder.used.count(tensor.name) && !isOther(tensor.name))
			left.push_back(tensor.name);
	if (!left.empty())
		FailBind(binder, "the file has tensors this engine does not use, and the answers could be wrong: " + ListLeftovers(left));
}

// The layers after the trunk are the model's own guesser: Draft.h reads them.
inline bool IsDraftTensor(const ModelConfig& c, const std::string& name)
{
	for (uint32_t layer = c.layers; layer < c.allLayers; layer++)
	{
		std::string p = "blk." + std::to_string(layer) + ".";
		if (name.compare(0, p.size(), p) == 0)
			return true;
	}
	return false;
}

inline bool BindModel(Model& model, std::string& error)
{
	ModelConfig& c = model.config;
	Binder binder{ model.file, error, false };
	const GgufTensor* embedding = FindTensor(model.file, "token_embd.weight");
	if (!embedding || embedding->dims.size() != 2)
	{
		error = "missing token_embd.weight";
		return false;
	}
	c.vocab = (uint32_t)embedding->dims[1]; // No metadata key carries it.
	model.embedding = BindWeight(binder, "token_embd.weight", c.hidden, c.vocab, 1, { TYPE_Q8_0, TYPE_IQ4_NL, TYPE_BF16, TYPE_F16, TYPE_F32 });
	if (FindTensor(model.file, "output.weight"))
		model.output = BindWeight(binder, "output.weight", c.hidden, c.vocab, 1, { TYPE_Q8_0, TYPE_BF16, TYPE_F16, TYPE_F32 });
	else
		model.output = model.embedding;
	BindMixer(binder, c, "output_hc", false, model.headMix);
	if (c.pleLayer >= 0)
	{
		// The table may be padded past the hashed range.
		const GgufTensor* table = FindTensor(model.file, "per_layer_token_embd.weight");
		uint64_t rows = table && table->dims.size() == 2 ? table->dims[1] : 0;
		if (rows < c.pleRows)
			FailBind(binder, "per_layer_token_embd.weight is missing or too short");
		else
			model.pleTable = BindWeight(binder, "per_layer_token_embd.weight", c.pleHeadDim, rows, 1, { TYPE_IQ4_NL, TYPE_Q8_0, TYPE_BF16 });
	}
	model.layers.assign(c.layers, LayerWeights{});
	for (uint32_t i = 0; i < c.layers; i++)
	{
		LayerWeights& layer = model.layers[i];
		std::string p = "blk." + std::to_string(i) + ".";
		layer.linear = IsLinearLayer(c, i);
		BindMixer(binder, c, p + "hc_attn", true, layer.attnMix);
		BindMixer(binder, c, p + "hc_ffn", true, layer.ffnMix);
		if (layer.linear)
			BindLinearLayer(binder, c, p, layer);
		else
			BindAttentionLayer(binder, c, p, layer);
		if ((int32_t)i == c.pleLayer)
			BindPle(binder, c, p, layer);
		BindExperts(binder, c, p, layer);
	}
	CheckTensorLeftovers(binder, [&](const std::string& name) { return IsDraftTensor(c, name); });
	return !binder.failed;
}

inline void CloseModel(Model& model)
{
	CloseGguf(model.file);
	model = Model{};
}

inline bool OpenModel(const std::string& path, bool anyShape, Model& model, std::string& error, bool writable = false)
{
	model = Model{};
	bool ok = ReadGguf(path, model.file, error, writable) && ReadConfig(model.file, anyShape, model.config, error) && BindModel(model, error);
	if (!ok)
		CloseModel(model);
	return ok;
}

typedef std::vector<std::pair<std::string, const WeightView*>> BindingList;

inline void ListBinding(BindingList& list, const std::string& name, const WeightView& view)
{
	if (view.data)
		list.emplace_back(name, &view);
}

inline void ListMixer(BindingList& list, const std::string& name, const MixerWeights& mixer)
{
	ListBinding(list, name + ".norm", mixer.norm);
	ListBinding(list, name + ".down", mixer.down);
	ListBinding(list, name + ".up", mixer.up);
	ListBinding(list, name + ".inject", mixer.inject);
}

// Operator names of the reference engine, so both tables can be compared.
inline BindingList ListBindings(const Model& model)
{
	BindingList list;
	ListBinding(list, "token_embd", model.embedding);
	ListBinding(list, "output", model.output);
	ListMixer(list, "hc_head", model.headMix);
	ListBinding(list, "ple_table", model.pleTable);
	for (size_t i = 0; i < model.layers.size(); i++)
	{
		const LayerWeights& layer = model.layers[i];
		std::string p = "layer" + std::to_string(i) + ".";
		ListMixer(list, p + "hc_attn", layer.attnMix);
		ListMixer(list, p + "hc_ffn", layer.ffnMix);
		ListBinding(list, p + "ssm_qkv", layer.ssmQkv);
		ListBinding(list, p + "ssm_gate", layer.ssmGate);
		ListBinding(list, p + "ssm_conv1d", layer.ssmConv);
		ListBinding(list, p + "ssm_alpha", layer.ssmAlpha);
		ListBinding(list, p + "ssm_beta", layer.ssmBeta);
		ListBinding(list, p + "ssm_dt", layer.ssmDt);
		ListBinding(list, p + "ssm_a", layer.ssmA);
		ListBinding(list, p + "ssm_norm", layer.ssmNorm);
		ListBinding(list, p + "ssm_out", layer.ssmOut);
		ListBinding(list, p + "attn_q", layer.attnQ);
		ListBinding(list, p + "attn_k", layer.attnK);
		ListBinding(list, p + "attn_v", layer.attnV);
		ListBinding(list, p + "attn_out", layer.attnOut);
		ListBinding(list, p + "attn_q_norm", layer.attnQNorm);
		ListBinding(list, p + "attn_k_norm", layer.attnKNorm);
		ListBinding(list, p + "indexer_q", layer.indexQ);
		ListBinding(list, p + "indexer_k", layer.indexK);
		ListBinding(list, p + "indexer_q_norm", layer.indexQNorm);
		ListBinding(list, p + "indexer_k_norm", layer.indexKNorm);
		ListBinding(list, p + "ple_key", layer.pleKey);
		ListBinding(list, p + "ple_value", layer.pleValue);
		ListBinding(list, p + "ple_norm_key", layer.pleNormKey);
		ListBinding(list, p + "ple_norm_query", layer.pleNormQuery);
		ListBinding(list, p + "ple_norm_conv", layer.pleNormConv);
		ListBinding(list, p + "ple_conv1d", layer.pleConv);
		ListBinding(list, p + "router", layer.router);
		ListBinding(list, p + "ffn_gate_exps", layer.expertGate);
		ListBinding(list, p + "ffn_up_exps", layer.expertUp);
		ListBinding(list, p + "ffn_down_exps", layer.expertDown);
		ListBinding(list, p + "shexp_gate_inp", layer.sharedSwitch);
		ListBinding(list, p + "shexp_gate", layer.sharedGate);
		ListBinding(list, p + "shexp_up", layer.sharedUp);
		ListBinding(list, p + "shexp_down", layer.sharedDown);
	}
	return list;
}

inline std::string FormatRealBits(float value)
{
	uint32_t bits;
	memcpy(&bits, &value, 4);
	char text[16];
	snprintf(text, sizeof(text), "0x%08x", bits);
	return text;
}

// One "key=value" line per field, with the reference engine's field names.
inline std::string FormatConfig(const ModelConfig& c)
{
	std::string text;
	auto put = [&](const std::string& name, uint64_t value) { text += name + "=" + std::to_string(value) + "\n"; };
	put("num_layers", c.layers);
	put("num_layers_all", c.allLayers);
	put("hidden_size", c.hidden);
	put("vocab_size", c.vocab);
	put("context_length", c.contextLength);
	text += "rms_eps=" + FormatRealBits(c.normEps) + "\n";
	put("hc_count", c.streams);
	put("hc_low_rank", c.mixRank);
	put("full_attention_interval", c.attentionInterval);
	put("num_heads", c.heads);
	put("num_kv_heads", c.kvHeads);
	put("head_dim", c.headDim);
	put("rotary_dim", c.rotaryDim);
	text += "rope_theta=" + FormatRealBits(c.ropeTheta) + "\n";
	for (int i = 0; i < 4; i++)
		put("rope_sections" + std::to_string(i), c.ropeSections[i]);
	put("indexer_heads", c.indexHeads);
	put("indexer_head_dim", c.indexDim);
	put("indexer_top_k", c.indexTopK);
	put("compress_ratio", c.blockSize);
	put("ssm_conv_kernel", c.ssmKernel);
	put("ssm_head_dim", c.ssmHeadDim);
	put("ssm_num_k_heads", c.ssmKeyHeads);
	put("ssm_num_v_heads", c.ssmValueHeads);
	put("ssm_inner_size", c.ssmInner);
	put("num_experts", c.experts);
	put("num_experts_used", c.expertsUsed);
	put("expert_ff", c.expertWidth);
	put("shared_expert_ff", c.sharedWidth);
	text += "ple_layer=" + std::to_string(c.pleLayer) + "\n";
	put("ple_ngram_size", c.pleNgram);
	put("ple_heads_per_ngram", c.pleHeadsPerNgram);
	put("ple_heads", c.pleHeads);
	put("ple_head_dim", c.pleHeadDim);
	put("ple_conv_kernel", c.pleKernel);
	put("ple_eos_token", c.pleEos);
	for (uint32_t i = 0; i < c.pleNgram; i++)
		put("ple_multiplier" + std::to_string(i), c.pleMultipliers[i]);
	for (uint32_t h = 0; h < c.pleHeads; h++)
	{
		put("ple_head_offset" + std::to_string(h), c.pleOffsets[h]);
		put("ple_head_vocab" + std::to_string(h), c.pleVocab[h]);
	}
	put("ple_rows", c.pleRows);
	put("nextn_layers", c.draftLayers);
	return text;
}
