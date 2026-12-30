// The gufo plugin with several agents (src/PluginAgents.h). plugin_gufo_state.cpp comes inside, unchanged. The passes
// for several conversations are gufo's own (Session::DecodeBatch).

#include "plugin_gufo_state.cpp"

#include <chrono>

#include "PluginAgents.h"

struct GufoAgent
{
	std::unique_ptr<engine::Session> session;
	gufo::sampling::SamplerState highest; // Temperature 0, nothing else.
};

static std::map<void*, std::vector<GufoAgent>> g_agents;

bool OpenGufoAgents(void* data, uint32_t agents, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		std::vector<GufoAgent>& all = g_agents[data];
		all.clear();
		for (uint32_t i = 0; i < agents; i++)
		{
			GufoAgent& agent = all.emplace_back();
			agent.session = work.model->CreateSession(work.model->HasMtp() ? gufo::core::SessionMode::kSpeculative : gufo::core::SessionMode::kAutoregressive, work.session->ContextSize(), &why);
			if (!agent.session)
				return FailPlugin(error, why.empty() ? "gufo has no room for that many agents" : why.c_str());
		}
		return true;
	});
}

void CloseGufoAgents(void* data)
{
	g_agents.erase(data);
}

bool StartGufoAgent(void* data, uint32_t at, uint32_t id, const int32_t* tokens, uint32_t count, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork& work)
	{
		std::string why;
		std::vector<GufoAgent>& all = g_agents[data];
		auto& states = g_kept[data].states;
		auto found = states.find(id);
		if (at >= all.size() || (id && found == states.end()))
			return FailPlugin(error, "gufo has no such agent or state");
		GufoAgent& agent = all[at];
		agent.highest = gufo::sampling::SamplerState{};
		agent.session->SetCancellationCheck(work.stopped);
		if (!id)
			agent.session->Reset();
		else if (!agent.session->RestoreSnapshot(*found->second, &why))
			return FailPlugin(error, why.empty() ? "gufo did not go to the state" : why.c_str());
		agent.session->ResetDraftPolicy();
		return agent.session->Sync(std::span<const int32_t>(tokens, count), &why) || FailPlugin(error, why.empty() ? "gufo did not read the tokens" : why.c_str());
	});
}

bool StepGufoAgents(void* data, const uint32_t* agents, const uint32_t* most, uint32_t count, int32_t* tokens, uint32_t room, uint32_t* made, PluginText* error)
{
	return GuardGufo(data, error, [&](GufoWork&)
	{
		std::string why;
		std::vector<GufoAgent>& all = g_agents[data];
		std::vector<engine::Session::DecodeResult> results(count);
		std::vector<engine::Session::BatchOutcome> outcomes(count);
		std::vector<engine::Session::DecodeRequest> requests;
		for (uint32_t i = 0; i < count; i++)
		{
			if (agents[i] >= all.size() || !most[i] || most[i] > room)
				return FailPlugin(error, "gufo has no such agent or room");
			GufoAgent& agent = all[agents[i]];
			requests.push_back({ agent.session.get(), most[i], &agent.highest, &results[i], false, &outcomes[i] });
		}
		// DQ_AGENTS_TRACE=1: a line per pass with what went in and what was kept.
		static const bool trace = getenv("DQ_AGENTS_TRACE") != nullptr;
		auto sum = [&] { engine::Session::SpeculativeStats all; for (auto& r : requests) { const auto& s = r.session->Statistics(); all.drafted += s.drafted; all.accepted += s.accepted; all.lookup += s.lookup; } return all; };
		auto before = sum();
		auto begin = std::chrono::steady_clock::now();
		if (!engine::Session::DecodeBatch(requests, &why))
			return FailPlugin(error, why.empty() ? "gufo did not make the pass" : why.c_str());
		for (uint32_t i = 0; i < count; i++)
		{
			if (!outcomes[i].completed || results[i].tokens.size() > most[i])
				return FailPlugin(error, outcomes[i].error.empty() ? "an agent did not finish the pass" : outcomes[i].error.c_str());
			std::copy(results[i].tokens.begin(), results[i].tokens.end(), tokens + (size_t)i * room);
			made[i] = (uint32_t)results[i].tokens.size();
		}
		if (trace)
		{
			auto after = sum();
			uint32_t kept = 0;
			for (uint32_t i = 0; i < count; i++)
				kept += made[i];
			fprintf(stderr, "{\"agents\":%u,\"ms\":%.2f,\"made\":%u,\"drafted\":%llu,\"accepted\":%llu,\"copied\":%llu}\n", count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(), kept,
				(unsigned long long)(after.drafted - before.drafted), (unsigned long long)(after.accepted - before.accepted), (unsigned long long)(after.lookup - before.lookup));
		}
		return true;
	});
}

extern "C" __attribute__((visibility("default"))) const AgentsTable* DescribeDemiurgeAgents()
{
	static const AgentsTable table = { DEMIURGE_AGENTS_VERSION, sizeof(AgentsTable), OpenGufoAgents, CloseGufoAgents, StartGufoAgent, StepGufoAgents };
	return &table;
}
