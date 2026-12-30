// The gufo plugin with the door to its state (src/PluginState.h). plugin_gufo.cpp comes inside, unchanged.
//
// What is kept stays in the card, as gufo's own checkpoints do. The pieces are read and written straight in the buffers
// of the session. gufo keeps those private; Reveal below reaches them, because an explicit instantiation may name
// private members. The gufo source is not changed.
//
// Before a write, the two things gufo itself does before writing over old rows are done here: PreserveSnapshots saves
// the rows a checkpoint borrows from the live session, and UnshareKv gives the session its own copy of shared pages.
// So a write should never reach a kept state.
//
// Left out on purpose: the raw rows of the indexer that are not in a closed block yet, and the state of the guesser
// (MTP). An old guesser can only guess worse, never change a word: gufo checks every guess.

#define DescribeDemiurgePlugin DescribeGufoAlone // Its table is given again at the end, closing what was kept too.
#include "plugin_gufo.cpp"
#undef DescribeDemiurgePlugin

#include <map>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

#include "PluginState.h"

namespace hidden
{
	namespace rocm = gufo::models::qwen4exp::rocm;

	template<typename Tag, auto Member>
	struct Reveal
	{
		friend constexpr auto Reach(Tag) { return Member; }
	};

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-template-friend"
#define REVEAL(TAG, MEMBER) \
	struct TAG { friend constexpr auto Reach(TAG); }; \
	template struct Reveal<TAG, MEMBER>;

	REVEAL(ModelExecutor, &engine::Model::executor_)
	REVEAL(EngineSession, &engine::Session::session_)
	REVEAL(Linear, &rocm::Session::linear_)
	REVEAL(Attention, &rocm::Session::attention_)
	REVEAL(Words, &rocm::Session::ple_history_)
	REVEAL(Blocks, &rocm::Session::blocks_)
	REVEAL(Pending, &rocm::Session::spec_tokens_)
	REVEAL(Guesser, &rocm::Session::mtp_)
	REVEAL(Lineage, &rocm::Session::snapshot_lineage_)
	REVEAL(Epoch, &rocm::Session::mutation_epoch_)
	REVEAL(Preserve, &rocm::Session::PreserveSnapshots)
#pragma GCC diagnostic pop
}

#define KEPT_MOST 256

struct GufoKept
{
	uint32_t next = 1;
	std::map<uint32_t, std::unique_ptr<engine::SessionSnapshot>> states;
};

// One per opening. What is kept has to go before the session.
static std::map<void*, GufoKept> g_kept;

struct GufoInside
{
	hidden::rocm::Executor& executor;
	hidden::rocm::Session& session;
};

inline GufoInside LookInside(GufoWork& work)
{
	return { *((*work.model).*Reach(hidden::ModelExecutor{})), *((*work.session).*Reach(hidden::EngineSession{})) };
}

struct GufoPiece
{
	StatePiece facts{};
	uint8_t* device = nullptr;
};

inline void ListGufoPieces(GufoWork& work, std::vector<GufoPiece>& pieces)
{
	GufoInside in = LookInside(work);
	const auto& c = in.executor.config();
	const auto& heads = in.executor.trunk_heads();
	auto& linear = in.session.*Reach(hidden::Linear{});
	auto& attention = in.session.*Reach(hidden::Attention{});
	uint32_t blocks = in.session.*Reach(hidden::Blocks{}), rows = in.session.position();
	auto add = [&](uint32_t kind, uint32_t layer, uint32_t bits, uint32_t many, uint64_t numbers, void* device)
	{
		if (device && many && numbers)
			pieces.push_back({ { kind, layer, bits, many, numbers * (bits / 8) }, (uint8_t*)device });
	};
	// The same sizes as Executor::WalkSnapshot.
	for (uint32_t layer = 0; layer < c.num_layers; layer++)
		if (c.IsLinearLayer(layer))
		{
			add(STATE_CONV, layer, 32, 1, (uint64_t)(c.ssm_conv_kernel - 1) * heads.SsmConvChannels(), linear[layer].conv_state);
			add(STATE_SSM, layer, 32, 1, (uint64_t)heads.ssm_v * heads.ssm_dim * heads.ssm_dim, linear[layer].state);
		}
		else
		{
			add(STATE_KEY, layer, 16, rows, heads.AttentionKvDim(), attention[layer].k_cache);
			add(STATE_VALUE, layer, 16, rows, heads.AttentionKvDim(), attention[layer].v_cache);
			add(STATE_BLOCK, layer, 16, blocks, c.indexer_head_dim, attention[layer].block_k);
		}
	if (c.ple_layer >= 0)
		add(STATE_WORDS, (uint32_t)c.ple_layer, 32, 1, (uint64_t)c.PleConvHistory() * c.HcDim(), in.session.*Reach(hidden::Words{}));
}

// Everything the engine still owes to the buffers is done, and nothing is running over them.
inline bool SettleGufo(GufoWork& work, PluginText* error)
{
	std::string why;
	GufoInside in = LookInside(work);
	if (!work.session->IsValid() || work.session->Tokens().empty())
		return FailPlugin(error, "gufo holds no conversation");
	if (in.session.*Reach(hidden::Pending{}))
		return FailPlugin(error, "gufo is in the middle of a guess");
	if (!in.executor.MaterializeGdn(in.session, &why))
		return FailPlugin(error, why.empty() ? "gufo could not finish its state" : why.c_str());
	if (hipStreamSynchronize(in.executor.stream()) != hipSuccess)
		return FailPlugin(error, "the card did not finish");
	return true;
}

inline bool FindGufoPiece(GufoWork& work, uint32_t kind, uint32_t layer, uint64_t at, uint64_t bytes, GufoPiece& piece, PluginText* error)
{
	std::vector<GufoPiece> pieces;
	ListGufoPieces(work, pieces);
	for (const GufoPiece& one : pieces)
		if (one.facts.kind == kind && one.facts.layer == layer)
		{
			uint64_t size = one.facts.rows * one.facts.rowBytes;
			if (!bytes || at > size || bytes > size - at)
				return FailPlugin(error, "past the end of that piece");
			piece = one;
			return true;
		}
	return FailPlugin(error, "gufo has no such piece of state");
}

// No exception may cross to the Demiurge.
template<typename Do>
inline bool GuardGufo(void* data, PluginText* error, Do&& act)
{
	try
	{
		return act(*(GufoWork*)data);
	}
	catch (const std::exception& e)
	{
		return FailPlugin(error, e.what());
	}
	catch (...)
	{
		return FailPlugin(error, "gufo failed without saying why");
	}
}

bool KeepGufo(void* data, uint32_t* id, uint32_t* tokens, uint64_t* bytes, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		GufoKept& kept = g_kept[data];
		if (kept.states.size() >= KEPT_MOST)
			return FailPlugin(error, "too many states kept: drop one");
		work.session->SetCancellationCheck(work.stopped);
		auto state = work.session->SaveSnapshot(&why);
		if (!state)
			return FailPlugin(error, why.empty() ? "gufo did not keep the state" : why.c_str());
		*id = kept.next++;
		*tokens = (uint32_t)work.session->Tokens().size();
		*bytes = state->SizeBytes();
		kept.states[*id] = std::move(state);
		return true;
	});
}

bool BackGufo(void* data, uint32_t id, uint32_t* tokens, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		GufoKept& kept = g_kept[data];
		auto found = kept.states.find(id);
		if (found == kept.states.end())
			return FailPlugin(error, "gufo has no such state");
		work.tokens.clear();
		work.session->SetCancellationCheck(work.stopped);
		if (!work.session->RestoreSnapshot(*found->second, &why))
			return FailPlugin(error, why.empty() ? "gufo did not come back" : why.c_str());
		work.session->ResetDraftPolicy(); // Another answer starts here.
		auto held = work.session->Tokens();
		work.tokens.assign(held.begin(), held.end());
		*tokens = (uint32_t)held.size();
		return true;
	});
}

bool DropGufo(void* data, uint32_t id, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork&)
	{
		return g_kept[data].states.erase(id) == 1 || FailPlugin(error, "gufo has no such state");
	});
}

bool ListGufo(void* data, StatePiece* pieces, uint32_t most, uint32_t* count, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::vector<GufoPiece> all;
		ListGufoPieces(work, all);
		*count = (uint32_t)all.size();
		for (uint32_t i = 0; i < std::min(most, *count); i++)
			pieces[i] = all[i].facts;
		return true;
	});
}

bool ReadGufo(void* data, uint32_t kind, uint32_t layer, uint64_t at, uint64_t bytes, void* out, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		GufoPiece piece;
		if (!SettleGufo(work, error) || !FindGufoPiece(work, kind, layer, at, bytes, piece, error))
			return false;
		return hipMemcpy(out, piece.device + at, bytes, hipMemcpyDeviceToHost) == hipSuccess || FailPlugin(error, "the card did not give the piece");
	});
}

bool WriteGufo(void* data, uint32_t kind, uint32_t layer, uint64_t at, uint64_t bytes, const void* in, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		GufoPiece piece;
		if (!SettleGufo(work, error) || !FindGufoPiece(work, kind, layer, at, bytes, piece, error))
			return false;
		GufoInside inside = LookInside(work);
		uint32_t blocks = inside.session.*Reach(hidden::Blocks{}), rows = inside.session.position();
		if (kind == STATE_KEY || kind == STATE_VALUE || kind == STATE_BLOCK)
		{
			bool block = kind == STATE_BLOCK;
			uint32_t first = (uint32_t)(at / piece.facts.rowBytes), end = (uint32_t)((at + bytes - 1) / piece.facts.rowBytes) + 1;
			uint32_t token = block ? first * inside.executor.config().compress_ratio : first;
			(inside.session.*Reach(hidden::Preserve{}))(token, (inside.session.*Reach(hidden::Guesser{})).position);
			if (!inside.executor.UnshareKv(inside.session, false, block ? 0 : first, block ? 0 : end, rows, block ? first : 0, block ? end : 0, blocks, &why))
				return FailPlugin(error, why.empty() ? "gufo did not free the rows" : why.c_str());
		}
		// The rows are no longer the ones a kept state may take for its own.
		(inside.session.*Reach(hidden::Lineage{})).reset();
		(inside.session.*Reach(hidden::Epoch{}))++;
		return hipMemcpy(piece.device + at, in, bytes, hipMemcpyHostToDevice) == hipSuccess || FailPlugin(error, "the card did not take the piece");
	});
}

uint32_t StepGufo(void* data)
{
	return std::max<uint32_t>(1, LookInside(*(GufoWork*)data).executor.config().compress_ratio);
}

// gufo keeps the checkpoints inside its own passes: no reading is cut short for them.
bool FeedGufoKeeping(void* data, const int32_t* tokens, uint32_t count, const uint32_t* cuts, uint32_t cutCount, float* scores, uint32_t* ids, uint64_t* bytes, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		std::vector<std::unique_ptr<engine::SessionSnapshot>> made;
		GufoKept& kept = g_kept[data];
		if (kept.states.size() + cutCount > KEPT_MOST)
			return FailPlugin(error, "too many states kept: drop one");
		work.tokens.insert(work.tokens.end(), tokens, tokens + count);
		if (!work.session->SyncThrough(work.tokens, std::span<const std::uint32_t>(cuts, cutCount), &made, &why))
			return FailPlugin(error, why.empty() ? "gufo did not read the tokens" : why.c_str());
		if (made.size() != cutCount || !std::all_of(made.begin(), made.end(), [](const auto& state) { return state != nullptr; }))
			return FailPlugin(error, "gufo did not keep every state");
		if (scores && !CopyScores(work, scores, error))
			return false;
		for (uint32_t i = 0; i < cutCount; i++)
		{
			ids[i] = kept.next++;
			bytes[i] = made[i]->SizeBytes();
			kept.states[ids[i]] = std::move(made[i]);
		}
		return true;
	});
}

void CloseGufoState(void* data)
{
	g_kept.erase(data);
	CloseGufo(data);
}

extern "C" __attribute__((visibility("default"))) const StateTable* DescribeDemiurgeState()
{
	static const StateTable table = { DEMIURGE_STATE_VERSION, sizeof(StateTable), KeepGufo, BackGufo, DropGufo, ListGufo, ReadGufo, WriteGufo, StepGufo, FeedGufoKeeping };
	return &table;
}

extern "C" __attribute__((visibility("default"))) const PluginTable* DescribeDemiurgePlugin()
{
	static const PluginTable table = []
	{
		PluginTable t = *DescribeGufoAlone();
		t.close = CloseGufoState;
		return t;
	}();
	return &table;
}
