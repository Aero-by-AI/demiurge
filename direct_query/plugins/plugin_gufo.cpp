// gufo 0.42 as an engine of the Demiurge (src/Plugin.h), in the card. Compiled inside a copy of the gufo source
// (gufo/build_plugin.sh), because its engine is a C++ class with no public library.
//
// Words of --plugin: mtp=FILE turns on the guesses of the model. They only count when the pick is always the highest
// score; with a draw the Demiurge picks and the engine goes one token at a time. agents=N: how many conversations go in one pass.

#include <algorithm>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "src/runtime/sampling/sampling.hpp"

#include "Plugin.h"

namespace engine = gufo::models::qwen4exp;
namespace card = gufo::models::qwen4_35b_a3b;

struct GufoWork
{
	std::shared_ptr<engine::Model> model;
	std::unique_ptr<engine::Session> session;
	std::vector<int32_t> tokens;
	bool (*stopped)() = nullptr;
};

inline std::string FindWord(const std::string& extra, const std::string& name)
{
	for (size_t at = 0; at < extra.size();)
	{
		size_t end = std::min(extra.find(',', at), extra.size());
		std::string word = extra.substr(at, end - at);
		if (word.rfind(name + "=", 0) == 0)
			return word.substr(name.size() + 1);
		at = end + 1;
	}
	return "";
}

inline bool OpenWork(GufoWork& work, const PluginOrder& order, bool& guesses, PluginText* error)
{
	std::string why;
	if (order.cardLayers == 0)
		return FailPlugin(error, "gufo only runs in the card: use --card -1");
	if (order.edit)
		return FailPlugin(error, "the gufo plugin does not edit weights yet: open it without --edit");
	engine::ModelOptions options;
	options.max_context = order.context;
	options.mtp_model_path = FindWord(order.extra, "mtp");
	options.traits = &card::Traits();
	options.ops = &card::rocm::Ops();
	guesses = !options.mtp_model_path.empty();
	if (std::string agents = FindWord(order.extra, "agents"); !agents.empty())
		options.decode_concurrency = (uint32_t)std::max(1, std::stoi(agents));
	work.model = engine::Model::Load(order.model, options, &why);
	if (!work.model)
		return FailPlugin(error, why.c_str());
	work.session = work.model->CreateSession(guesses ? gufo::core::SessionMode::kSpeculative : gufo::core::SessionMode::kAutoregressive, order.context, &why);
	if (!work.session)
		return FailPlugin(error, why.c_str());
	work.stopped = order.stopped;
	return true;
}

void CloseGufo(void* data)
{
	GufoWork* work = (GufoWork*)data;
	work->session.reset(); // Before the model.
	delete work;
}

void* OpenGufo(const PluginOrder* order, PluginFacts* facts, PluginText* error)
{
	GufoWork* work = new GufoWork;
	bool guesses = false;
	try
	{
		if (OpenWork(*work, *order, guesses, error))
		{
			*facts = PluginFacts{ work->model->VocabSize(), work->session->ContextSize(), guesses ? (uint32_t)POWER_GUESS : 0u };
			return work;
		}
	}
	catch (const std::exception& e)
	{
		FailPlugin(error, e.what());
	}
	CloseGufo(work);
	return nullptr;
}

bool ClearGufo(void* data, PluginText* error)
{
	GufoWork& work = *(GufoWork*)data;
	try
	{
		work.tokens.clear();
		work.session->SetCancellationCheck(work.stopped); // A stopped session stays stopped until this.
		work.session->Reset();
		work.session->ResetDraftPolicy();
		return true;
	}
	catch (const std::exception& e)
	{
		return FailPlugin(error, e.what());
	}
}

inline bool CopyScores(GufoWork& work, float* scores, PluginText* error)
{
	std::span<const float> last = work.session->Logits();
	if (last.size() != work.model->VocabSize())
		return FailPlugin(error, "gufo gave no scores");
	std::copy(last.begin(), last.end(), scores);
	return true;
}

bool FeedGufo(void* data, const int32_t* tokens, uint32_t count, float* scores, PluginText* error)
{
	GufoWork& work = *(GufoWork*)data;
	std::string why;
	try
	{
		bool first = work.tokens.empty();
		work.tokens.insert(work.tokens.end(), tokens, tokens + count);
		bool good = count == 1 && !first ? work.session->Evaluate(tokens[0], &why) : work.session->Sync(work.tokens, &why);
		if (!good)
			return FailPlugin(error, why.empty() ? "gufo did not read the tokens" : why.c_str());
		return !scores || CopyScores(work, scores, error);
	}
	catch (const std::exception& e)
	{
		return FailPlugin(error, e.what());
	}
}

bool GuessGufo(void* data, uint32_t most, int32_t* tokens, uint32_t* made, float* scores, PluginText* error)
{
	GufoWork& work = *(GufoWork*)data;
	std::string why;
	try
	{
		gufo::sampling::SamplerState highest; // Temperature 0, nothing else.
		engine::Session::DecodeResult result;
		*made = 0;
		if (!work.session->DecodeStep(most, highest, &result, &why))
			return FailPlugin(error, why.empty() ? "gufo did not run ahead" : why.c_str());
		if (result.tokens.size() > most)
			return FailPlugin(error, "gufo ran further than asked");
		std::copy(result.tokens.begin(), result.tokens.end(), tokens);
		work.tokens.insert(work.tokens.end(), result.tokens.begin(), result.tokens.end());
		*made = (uint32_t)result.tokens.size();
		return CopyScores(work, scores, error);
	}
	catch (const std::exception& e)
	{
		return FailPlugin(error, e.what());
	}
}

extern "C" __attribute__((visibility("default"))) const PluginTable* DescribeDemiurgePlugin()
{
	static const PluginTable table = { DEMIURGE_PLUGIN_VERSION, sizeof(PluginTable), "gufo", OpenGufo, CloseGufo, ClearGufo, FeedGufo, GuessGufo, nullptr, nullptr, nullptr };
	return &table;
}
