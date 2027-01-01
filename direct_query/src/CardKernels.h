#pragma once
// The two kernels of the output layer, in PTX: the driver compiles them, no CUDA toolkit is needed.
//
// A weight row is as in the file: blocks of 2 bytes of scale (16-bit) and 32 digits. The input is digits, then for each block
// { scale, reach } as floats: reach = 128 * sum of |digits| of the block, so that p * reach holds every sum inside the block,
// with p = scale of the weight * scale of the input, exact in a float (11 bits each).
//
// output_rows: 32 threads for a row, each with the blocks lane, lane + 32, ... It adds in another order than the engine, so it
// proves for each row that the strict order gives the same float. B = sum of p * reach, rounded up: no partial sum, in any
// order, is farther from zero.
//   1. Every term is a whole multiple of 2^-22 * (the least p that is not zero). If B < 2^31 * that, every partial sum in any
//      order fits in the 53 bits of a double: no addition rounds, and all orders give the same sum.
//   2. If not, 2048 additions in the strict order and at most 16 here are each wrong by 2^-53 * B at most: with 2^-41 * B, twice
//      that, both ends have to round to the same float. With 2^-40 * B for rows of 2049 to 4096 columns; not for longer ones.
//   3. If not, the row goes to the list.
// output_strict: one thread for a row of the list, term after term, as RunMatVec.

#include <string>

inline constexpr unsigned CARD_LIST = 16384; // Rows of one launch that can be added again.
inline constexpr unsigned CARD_LANES = 32;
inline constexpr unsigned CARD_STRICT_LANES = 64;

inline std::string WriteCardKernels()
{
	std::string text = R"(.version 7.0
.target sm_75
.address_size 64

.visible .entry output_rows(.param .u64 pw, .param .u64 px, .param .u64 ps, .param .u64 py, .param .u64 plist, .param .u32 pblocks)
{
  .reg .u64 %w, %v, %s, %y, %t, %row, %list, %at;
  .reg .u32 %blocks, %lane, %group, %k, %x, %a, %b, %n;
  .reg .s32 %p, %q, %sum;
  .reg .b16 %h0, %h1;
  .reg .f32 %f, %g, %reach, %bound, %least, %other, %low, %high;
  .reg .f64 %d, %e, %total, %margin;
  .reg .pred %c, %z;
  .shared .align 8 .b8 sums[256];
  .shared .align 4 .b8 bounds[128];
  .shared .align 4 .b8 leasts[128];
  ld.param.u64 %w, [pw];
  ld.param.u64 %v, [px];
  ld.param.u64 %s, [ps];
  ld.param.u64 %y, [py];
  ld.param.u64 %list, [plist];
  ld.param.u32 %blocks, [pblocks];
  cvta.to.global.u64 %w, %w;
  cvta.to.global.u64 %v, %v;
  cvta.to.global.u64 %s, %s;
  cvta.to.global.u64 %y, %y;
  cvta.to.global.u64 %list, %list;
  mov.u32 %lane, %tid.x;
  mov.u32 %group, %ctaid.x;
  mul.wide.u32 %row, %group, %blocks;
  mul.lo.u64 %row, %row, 34;
  add.u64 %w, %w, %row;
  mul.wide.u32 %t, %lane, 34;
  add.u64 %w, %w, %t;
  mul.wide.u32 %t, %lane, 32;
  add.u64 %v, %v, %t;
  mul.wide.u32 %t, %lane, 8;
  add.u64 %s, %s, %t;
  mov.f64 %total, 0d0000000000000000;
  mov.f32 %bound, 0f00000000;
  mov.f32 %least, 0f7F800000;
  mov.u32 %k, %lane;
Next:
  setp.ge.u32 %c, %k, %blocks;
  @%c bra Added;
  mov.s32 %sum, 0;
)";
	for (int word = 0; word < 8; word++)
	{
		std::string first = std::to_string(2 + 4 * word), second = std::to_string(4 + 4 * word);
		text += "  ld.global.u16 %h0, [%w+" + first + "];\n  ld.global.u16 %h1, [%w+" + second + "];\n  ld.global.u32 %x, [%v+" + std::to_string(4 * word) + "];\n";
		text += "  cvt.u32.u16 %a, %h0;\n  cvt.u32.u16 %b, %h1;\n  shl.b32 %b, %b, 16;\n  or.b32 %a, %a, %b;\n";
		for (int byte = 0; byte < 4; byte++)
		{
			std::string bit = std::to_string(8 * byte);
			text += "  bfe.s32 %p, %a, " + bit + ", 8;\n  bfe.s32 %q, %x, " + bit + ", 8;\n  mad.lo.s32 %sum, %p, %q, %sum;\n";
		}
	}
	text += R"(  ld.global.u16 %h0, [%w];
  cvt.f32.f16 %f, %h0;
  ld.global.f32 %g, [%s];
  ld.global.f32 %reach, [%s+4];
  mul.rn.f32 %f, %f, %g;
  cvt.f64.f32 %d, %f;
  cvt.rn.f64.s32 %e, %sum;
  fma.rn.f64 %total, %d, %e, %total;
  abs.f32 %f, %f;
  fma.rp.f32 %bound, %f, %reach, %bound;
  setp.gt.f32 %z, %f, 0f00000000;
  @%z min.f32 %least, %least, %f;
  add.u64 %w, %w, 1088;
  add.u64 %v, %v, 1024;
  add.u64 %s, %s, 256;
  add.u32 %k, %k, 32;
  bra Next;
Added:
  mov.u64 %t, sums;
  mul.wide.u32 %at, %lane, 8;
  add.u64 %t, %t, %at;
  mov.u64 %row, bounds;
  mul.wide.u32 %at, %lane, 4;
  add.u64 %row, %row, %at;
  st.shared.f64 [%t], %total;
  st.shared.f32 [%row], %bound;
  st.shared.f32 [%row+LEAST], %least;
  bar.sync 0;
)";
	for (int step = 16; step > 0; step /= 2)
	{
		std::string n = std::to_string(step);
		text += "  setp.lt.u32 %c, %lane, " + n + ";\n  @!%c bra Skip" + n + ";\n  ld.shared.f64 %e, [%t+" + std::to_string(8 * step) + "];\n  add.rn.f64 %total, %total, %e;\n  st.shared.f64 [%t], %total;\n"
			"  ld.shared.f32 %other, [%row+" + std::to_string(4 * step) + "];\n  add.rp.f32 %bound, %bound, %other;\n  st.shared.f32 [%row], %bound;\n"
			"  ld.shared.f32 %other, [%row+LEAST" + std::to_string(4 * step) + "];\n  min.f32 %least, %least, %other;\n  st.shared.f32 [%row+LEAST], %least;\nSkip" + n + ":\n  bar.sync 0;\n";
	}
	text += R"(  setp.ne.u32 %c, %lane, 0;
  @%c ret;
  cvt.rn.f32.f64 %f, %total;
  mul.wide.u32 %at, %group, 4;
  add.u64 %y, %y, %at;
  st.global.f32 [%y], %f;
  mul.rz.f32 %least, %least, 0f4F000000;
  setp.lt.f32 %c, %bound, %least;
  @%c ret;
  setp.gt.u32 %c, %blocks, 128;
  @%c bra Doubt;
  setp.gt.u32 %c, %blocks, 64;
  cvt.f64.f32 %margin, %bound;
  @!%c mul.rn.f64 %margin, %margin, 0d3D60000000000000;
  @%c mul.rn.f64 %margin, %margin, 0d3D70000000000000;
  sub.rn.f64 %d, %total, %margin;
  add.rn.f64 %e, %total, %margin;
  cvt.rn.f32.f64 %low, %d;
  cvt.rn.f32.f64 %high, %e;
  mov.b32 %a, %low;
  mov.b32 %b, %high;
  setp.eq.u32 %c, %a, %b;
  @%c ret;
Doubt:
  atom.global.add.u32 %n, [%list], 1;
  setp.ge.u32 %c, %n, LISTROOM;
  @%c ret;
  mul.wide.u32 %at, %n, 4;
  add.u64 %list, %list, %at;
  st.global.u32 [%list+16], %group;
  ret;
}

.visible .entry output_strict(.param .u64 pw, .param .u64 px, .param .u64 ps, .param .u64 py, .param .u64 plist, .param .u32 pblocks)
{
  .reg .u64 %w, %v, %s, %y, %t, %list;
  .reg .u32 %blocks, %lane, %group, %k, %i, %n, %row;
  .reg .s32 %p, %q;
  .reg .b16 %h0;
  .reg .f32 %f, %g;
  .reg .f64 %d, %e, %total;
  .reg .pred %c;
  ld.param.u64 %w, [pw];
  ld.param.u64 %v, [px];
  ld.param.u64 %s, [ps];
  ld.param.u64 %y, [py];
  ld.param.u64 %list, [plist];
  ld.param.u32 %blocks, [pblocks];
  cvta.to.global.u64 %w, %w;
  cvta.to.global.u64 %v, %v;
  cvta.to.global.u64 %s, %s;
  cvta.to.global.u64 %y, %y;
  cvta.to.global.u64 %list, %list;
  mov.u32 %lane, %tid.x;
  mov.u32 %group, %ctaid.x;
  mov.u32 %n, %ntid.x;
  mad.lo.u32 %group, %group, %n, %lane;
  ld.global.u32 %n, [%list];
  setp.ge.u32 %c, %group, %n;
  @%c ret;
  mul.wide.u32 %t, %group, 4;
  add.u64 %list, %list, %t;
  ld.global.u32 %row, [%list+16];
  mul.wide.u32 %t, %row, 4;
  add.u64 %y, %y, %t;
  mul.wide.u32 %t, %row, %blocks;
  mul.lo.u64 %t, %t, 34;
  add.u64 %w, %w, %t;
  mov.f64 %total, 0d0000000000000000;
  mov.u32 %k, 0;
Block:
  setp.ge.u32 %c, %k, %blocks;
  @%c bra Done;
  ld.global.u16 %h0, [%w];
  cvt.f32.f16 %f, %h0;
  ld.global.f32 %g, [%s];
  mul.rn.f32 %f, %f, %g;
  cvt.f64.f32 %d, %f;
  add.u64 %w, %w, 2;
  mov.u32 %i, 0;
Term:
  ld.global.s8 %p, [%w];
  ld.global.s8 %q, [%v];
  mul.lo.s32 %p, %p, %q;
  cvt.rn.f64.s32 %e, %p;
  fma.rn.f64 %total, %d, %e, %total;
  add.u64 %w, %w, 1;
  add.u64 %v, %v, 1;
  add.u32 %i, %i, 1;
  setp.lt.u32 %c, %i, 32;
  @%c bra Term;
  add.u64 %s, %s, 8;
  add.u32 %k, %k, 1;
  bra Block;
Done:
  cvt.rn.f32.f64 %f, %total;
  st.global.f32 [%y], %f;
  ret;
}
)";
	auto swap = [&](const std::string& from, const std::string& to)
	{
		for (size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size())
			text.replace(at, from.size(), to);
	};
	// The least ones are 128 bytes after the bounds: one list of 256 bytes.
	swap("  .shared .align 4 .b8 bounds[128];\n  .shared .align 4 .b8 leasts[128];\n", "  .shared .align 4 .b8 bounds[256];\n");
	for (int step = 16; step > 0; step /= 2)
		swap("+LEAST" + std::to_string(4 * step) + "]", "+" + std::to_string(128 + 4 * step) + "]");
	swap("+LEAST]", "+128]");
	swap("LISTROOM", std::to_string(CARD_LIST));
	return text;
}
