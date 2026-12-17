// NumPy SeedSequence, PCG64 and choice draws for albedo sampling.
#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "albedo_detail.hpp"

namespace cd::albedo_detail {
namespace {

using u128 = unsigned __int128;

// SeedSequence constants.
constexpr uint32_t kInitA = 0x43b0d7e5u;
constexpr uint32_t kMultA = 0x931e8875u;
constexpr uint32_t kInitB = 0x8b51f9ddu;
constexpr uint32_t kMultB = 0x58f38dedu;
constexpr uint32_t kMixMultL = 0xca01f9ddu;
constexpr uint32_t kMixMultR = 0x4973f715u;
constexpr int kXShift = 16;
constexpr int kPoolSize = 4;

uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
  value ^= hash_const;
  hash_const *= kMultA;
  value *= hash_const;
  value ^= value >> kXShift;
  return value;
}

uint32_t mix(uint32_t x, uint32_t y) {
  uint32_t result = kMixMultL * x - kMixMultR * y;
  result ^= result >> kXShift;
  return result;
}

const u128 kPcgMult = (static_cast<u128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;

}  // namespace

NumpyRng::NumpyRng(uint32_t seed) {
  // SeedSequence(seed): the entropy of a seed below 2**32 is one uint32 word.
  uint32_t pool[kPoolSize];
  uint32_t hash_const = kInitA;
  for (int i = 0; i < kPoolSize; ++i) pool[i] = hashmix(i == 0 ? seed : 0u, hash_const);
  for (int src = 0; src < kPoolSize; ++src)
    for (int dst = 0; dst < kPoolSize; ++dst)
      if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src], hash_const));

  // generate_state(4, np.uint64): 8 uint32 words viewed as little-endian uint64.
  uint32_t words[8];
  uint32_t hb = kInitB;
  for (int i = 0; i < 8; ++i) {
    uint32_t v = pool[i % kPoolSize];
    v ^= hb;
    hb *= kMultB;
    v *= hb;
    v ^= v >> kXShift;
    words[i] = v;
  }
  uint64_t val[4];
  for (int k = 0; k < 4; ++k) val[k] = static_cast<uint64_t>(words[2 * k]) | (static_cast<uint64_t>(words[2 * k + 1]) << 32);

  // pcg64_set_seed -> pcg_setseq_128_srandom_r(initstate, initseq).
  const u128 initstate = (static_cast<u128>(val[0]) << 64) | val[1];
  const u128 initseq = (static_cast<u128>(val[2]) << 64) | val[3];
  const u128 inc = (initseq << 1) | 1u;
  u128 state = 0;
  state = state * kPcgMult + inc;
  state += initstate;
  state = state * kPcgMult + inc;
  state_hi_ = static_cast<uint64_t>(state >> 64);
  state_lo_ = static_cast<uint64_t>(state);
  inc_hi_ = static_cast<uint64_t>(inc >> 64);
  inc_lo_ = static_cast<uint64_t>(inc);
}

uint64_t NumpyRng::next_uint64() {
  u128 state = (static_cast<u128>(state_hi_) << 64) | state_lo_;
  const u128 inc = (static_cast<u128>(inc_hi_) << 64) | inc_lo_;
  state = state * kPcgMult + inc;
  state_hi_ = static_cast<uint64_t>(state >> 64);
  state_lo_ = static_cast<uint64_t>(state);
  // XSL-RR output of the new state.
  const uint64_t x = state_hi_ ^ state_lo_;
  const unsigned rot = static_cast<unsigned>(state >> 122);
  return (x >> rot) | (x << ((-rot) & 63u));
}

uint32_t NumpyRng::next_uint32() {
  if (has_uint32_) {
    has_uint32_ = false;
    return uinteger_;
  }
  const uint64_t next = next_uint64();
  has_uint32_ = true;
  uinteger_ = static_cast<uint32_t>(next >> 32);
  return static_cast<uint32_t>(next & 0xffffffffu);
}

uint64_t NumpyRng::bounded(uint64_t rng) {
  if (rng == 0) return 0;
  if (rng <= 0xffffffffULL) {
    if (rng == 0xffffffffULL) return next_uint32();
    // buffered_bounded_lemire_uint32
    const uint32_t rng32 = static_cast<uint32_t>(rng);
    const uint32_t rng_excl = rng32 + 1;
    uint64_t m = static_cast<uint64_t>(next_uint32()) * rng_excl;
    uint32_t leftover = static_cast<uint32_t>(m & 0xffffffffu);
    if (leftover < rng_excl) {
      const uint32_t threshold = (UINT32_MAX - rng32) % rng_excl;
      while (leftover < threshold) {
        m = static_cast<uint64_t>(next_uint32()) * rng_excl;
        leftover = static_cast<uint32_t>(m & 0xffffffffu);
      }
    }
    return m >> 32;
  }
  if (rng == UINT64_MAX) return next_uint64();
  // bounded_lemire_uint64
  const uint64_t rng_excl = rng + 1;
  u128 m = static_cast<u128>(next_uint64()) * rng_excl;
  uint64_t leftover = static_cast<uint64_t>(m);
  if (leftover < rng_excl) {
    const uint64_t threshold = (UINT64_MAX - rng) % rng_excl;
    while (leftover < threshold) {
      m = static_cast<u128>(next_uint64()) * rng_excl;
      leftover = static_cast<uint64_t>(m);
    }
  }
  return static_cast<uint64_t>(m >> 64);
}

void NumpyRng::shuffle_int(int64_t n, int64_t first, int64_t* data) {
  for (int64_t i = n - 1; i >= first; --i) {
    const int64_t j = static_cast<int64_t>(bounded(static_cast<uint64_t>(i)));
    std::swap(data[i], data[j]);
  }
}

std::vector<int64_t> NumpyRng::choice_without_replacement(int64_t pop, int64_t size) {
  if (size < 0 || size > pop) throw std::invalid_argument("albedo: choice size must be in [0, pop]");
  // Heuristic of Generator.choice for shuffle=True.
  constexpr int64_t kCutoff = 50;
  if (pop > 10000 && size > pop / kCutoff) {
    // Tail shuffle of arange(pop), keep the last `size` entries.
    std::vector<int64_t> idx(static_cast<size_t>(pop));
    std::iota(idx.begin(), idx.end(), int64_t{0});
    shuffle_int(pop, std::max<int64_t>(pop - size, 1), idx.data());
    return std::vector<int64_t>(idx.end() - size, idx.end());
  }
  // Floyd's algorithm with numpy's open-addressing set (linear probing over
  // the smallest power of two above 1.2 * size), then a full shuffle.
  std::vector<int64_t> idx(static_cast<size_t>(size));
  uint64_t mask = static_cast<uint64_t>(1.2 * static_cast<double>(size));
  for (int sh = 1; sh <= 32; sh <<= 1) mask |= mask >> sh;
  constexpr uint64_t kEmpty = UINT64_MAX;
  std::vector<uint64_t> set(mask + 1, kEmpty);
  for (int64_t j = pop - size; j < pop; ++j) {
    const uint64_t val = bounded(static_cast<uint64_t>(j));
    uint64_t loc = val & mask;
    while (set[loc] != kEmpty && set[loc] != val) loc = (loc + 1) & mask;
    if (set[loc] == kEmpty) {
      set[loc] = val;
      idx[j - pop + size] = static_cast<int64_t>(val);
    } else {
      loc = static_cast<uint64_t>(j) & mask;
      while (set[loc] != kEmpty) loc = (loc + 1) & mask;
      set[loc] = static_cast<uint64_t>(j);
      idx[j - pop + size] = j;
    }
  }
  shuffle_int(size, 1, idx.data());
  return idx;
}

int64_t NumpyRng::integers(int64_t high) {
  if (high <= 0) throw std::invalid_argument("albedo: integer bound must be positive");
  return static_cast<int64_t>(bounded(static_cast<uint64_t>(high - 1)));
}

}  // namespace cd::albedo_detail
