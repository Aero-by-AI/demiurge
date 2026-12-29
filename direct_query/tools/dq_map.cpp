// Where a piece of the model is. dq_map MODEL.gguf head|expert|shared LAYER INDEX [--any-shape]
// One JSON line per part: what it is, its tensor, the first byte in the shard, the length of a run, the runs, and who else uses it.

#include "../src/Lines.h"
#include "../src/PieceMap.h"

int main(int argc, char** argv)
{
	if (argc < 5)
		return PrintError("usage: dq_map MODEL.gguf head|expert|shared LAYER INDEX [--any-shape]");
	std::string error, kind = argv[2];
	Model model;
	if (kind != "head" && kind != "expert" && kind != "shared")
		return PrintError("the piece is head, expert or shared");
	if (!OpenModel(argv[1], argc > 5 && std::string(argv[5]) == "--any-shape", model, error))
		return PrintError(error);
	std::vector<PiecePart> parts;
	PieceAddress address = { kind == "head" ? ADDRESS_HEAD : kind == "expert" ? ADDRESS_EXPERT : ADDRESS_SHARED, (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]) };
	if (!ListParts(model, address, parts, error))
		return PrintError(error);
	for (const PiecePart& part : parts)
	{
		std::vector<ByteRun> runs = ListBytes(part);
		uint64_t bytes = 0;
		for (const ByteRun& run : runs)
			bytes += run.length;
		std::string users;
		for (uint32_t user : part.users)
			users += (users.empty() ? "" : ",") + std::to_string(user);
		PrintLine("{\"part\":\"" + std::string(part.role) + "\",\"tensor\":\"" + EscapeJson(part.view.tensor) + "\",\"shard\":" + std::to_string(part.view.shard) + ",\"offset\":" + std::to_string(runs[0].offset)
			+ ",\"run\":" + std::to_string(runs[0].length) + ",\"runs\":" + std::to_string(runs.size()) + ",\"bytes\":" + std::to_string(bytes) + ",\"shared_blocks\":" + (HasSplitBlocks(part) ? "true" : "false") + ",\"users\":[" + users + "]}");
	}
	CloseModel(model);
	return 0;
}
