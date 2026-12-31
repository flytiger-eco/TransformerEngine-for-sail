#pragma once
#include <cutlass/epilogue/thread/linear_combination.h>

namespace moe_gemm {
template<int BM, int BN, class Fragment, class Coordinates>
CUTLASS_DEVICE void scatter(cutlass::bfloat16_t* out, const int* inverse, int pitch, int width,
                            int rows, int mi, int ni, Fragment& acc, Coordinates& coords) {
  using namespace cute;
  using BF = cutlass::bfloat16_t;
  using Convert = cutlass::epilogue::thread::LinearCombination<
      BF, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>;
  Convert convert(typename Convert::Params{1, 0});
  // Index the inverse once for all column fragments of this MMA row.
  auto rows_per_atom = size<1>(shape<0>(coords));
  auto cols_per_atom = size<2>(shape<0>(coords));
  CUTLASS_PRAGMA_UNROLL
  for (int r = 0; r < size<1>(coords) * rows_per_atom; ++r) {
    int lane_row = r % rows_per_atom, tile_row = r / rows_per_atom;
    int row = mi * BM + get<0>(coords(make_coord(_0{}, lane_row, _0{}), tile_row, _0{}));
    int dest = row < rows ? inverse[row] : -1;
    if (dest >= 0) {
      BF* output = out + int64_t(dest) * pitch + ni * BN;
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < size<2>(coords) * cols_per_atom; ++c) {
        auto sub = make_coord(_0{}, lane_row, c % cols_per_atom);
        auto index = make_coord(sub, tile_row, c / cols_per_atom);
        int col = get<1>(coords(index));
        if (width % BN == 0 || ni * BN + col < width) {
          auto pair = convert(*reinterpret_cast<const typename Convert::FragmentAccumulator*>(
              &acc(index)));
          *reinterpret_cast<uint32_t*>(output + col) =
              *reinterpret_cast<const uint32_t*>(pair.data());
        }
      }
    }
  }
}
}  // namespace moe_gemm
