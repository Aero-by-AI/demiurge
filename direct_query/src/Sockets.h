#pragma once
// A socket on every head and every expert: the point where its result is ready and has not yet been added
// to the others. For a head, after the norm and its own gate, before ssm_out or attn_output. For an expert,
// before the share the router gave it. A plug reads it there, changes its strength, puts another value in
// its place or turns it off, while the model runs. The weights stay as they are.
//
// No plug: nothing is computed and the bits are those of the engine alone.
// The memory and the keys of the layer itself do not change; every layer after it reacts.
// An expert acts only in the words whose router chose it. Off, it is not replaced and the shares of the
// others stay.
// What the changed words left in the state stays there: unplugging is for the words that come next.
// To go back to the untouched answer, start the state again (ResetState).

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

enum AddressKind
{
	ADDRESS_HEAD,
	ADDRESS_EXPERT,
	ADDRESS_SHARED, // The expert every word takes.
};

enum PlugAction
{
	PLUG_READ,    // Only tells what the head wrote.
	PLUG_SCALE,   // Multiplies it by `scale`. 0: off.
	PLUG_REPLACE, // Puts `value` there.
};

struct Plug
{
	AddressKind kind = ADDRESS_HEAD;
	uint32_t layer = 0;
	uint32_t index = 0; // Of the head or of the expert; 0 for the shared one.
	PlugAction action = PLUG_READ;
	float scale = 1;
	std::vector<float> value;   // [head dim], or [hidden] for an expert.
	uint32_t from = 0;          // Positions of the text: from this one
	uint32_t to = UINT32_MAX;   // up to the one before this.
};

struct Sockets
{
	std::vector<Plug> plugs; // On the same piece they act in this order. Change them between two calls of the engine.
	// Called by the PLUG_READ ones, word by word. A guess that is taken back later is told too:
	// the last call for a position is the one that counts.
	std::function<void(const Plug& plug, uint32_t position, const float* result, uint32_t dim)> read;
};

// True if some plug changes a position from `first` on, before `end`.
inline bool ChangesWords(const Sockets* sockets, uint32_t first = 0, uint32_t end = UINT32_MAX)
{
	if (!sockets)
		return false;
	return std::any_of(sockets->plugs.begin(), sockets->plugs.end(), [&](const Plug& plug)
	{
		return plug.action != PLUG_READ && std::max(plug.from, first) < std::min(plug.to, end);
	});
}

inline void ApplyPlug(const Sockets& sockets, const Plug& plug, uint32_t position, float* result, uint32_t dim)
{
	if (position < plug.from || position >= plug.to)
		return;
	if (plug.action == PLUG_READ)
	{
		if (sockets.read)
			sockets.read(plug, position, result, dim);
	}
	else if (plug.action == PLUG_REPLACE)
		std::copy_n(plug.value.begin(), dim, result);
	else
		for (uint32_t i = 0; i < dim; i++)
			result[i] = plug.scale == 0 ? 0.0f : result[i] * plug.scale;
}

// results: [count][heads][dim], of the words from `position` on. The first `skip` were not computed.
inline void PlugHeads(const Sockets& sockets, uint32_t layer, uint32_t position, uint32_t count, uint32_t skip, uint32_t heads, uint32_t dim, float* results)
{
	for (const Plug& plug : sockets.plugs)
		if (plug.kind == ADDRESS_HEAD && plug.layer == layer)
			for (uint32_t t = skip; t < count; t++)
				ApplyPlug(sockets, plug, position + t, results + ((size_t)t * heads + plug.index) * dim, dim);
}

// parts: [count][used][dim], what each chosen expert wrote; shared: [count][dim].
inline void PlugExperts(const Sockets& sockets, uint32_t layer, uint32_t position, uint32_t count, uint32_t used, const uint32_t* chosen, uint32_t dim, float* parts, float* shared)
{
	for (const Plug& plug : sockets.plugs)
	{
		if (plug.kind == ADDRESS_HEAD || plug.layer != layer)
			continue;
		for (uint32_t t = 0; t < count; t++)
			if (plug.kind == ADDRESS_SHARED)
				ApplyPlug(sockets, plug, position + t, shared + (size_t)t * dim, dim);
			else
				for (uint32_t i = 0; i < used; i++)
					if (chosen[(size_t)t * used + i] == plug.index)
						ApplyPlug(sockets, plug, position + t, parts + ((size_t)t * used + i) * dim, dim);
	}
}
