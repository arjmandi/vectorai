// Three query implementations. Compare whole index and batch times separately.
#pragma once
#include "window_events.hpp"

namespace win {
using Wide = std::uint64_t;
struct Snapshot {
  int step, n;
  vector<int> end, prev, pages, offset;
  Snapshot(const Flow &f, int width)
      : step(width), n(f.n), end(f.end), prev(f.prev), offset({0, 0}) {
    if (width < 1 || width > limit || Count(f.p / width) * f.paths > 150000000)
      throw invalid_argument("Check checkpoint spacing and maximum memory");
    vector<int> live;
    live.reserve(f.paths);
    pages.reserve(Count(f.p / width) * f.paths);
    for (int i = 0; i < f.p; ++i) {
      Flow::update(live, prev[i], end[i]);
      if ((i + 1) % step == 0) {
        pages.insert(pages.end(), live.begin(), live.end());
        offset.push_back(int(pages.size()));
      }
    }
  }
  Count bytes() const {
    return (end.capacity() + prev.capacity() + pages.capacity() +
            offset.capacity()) *
           sizeof(int);
  }
  Ints lookup(const Ints &queries) const {
    check_queries(queries, n);
    Ints out(queries.shape(0));
    auto data = out.mutable_data();
    for (int q = 0; q < queries.shape(0); ++q) {
      int a = queries.data()[2 * q], b = queries.data()[2 * q + 1];
      int stop = int(std::upper_bound(end.begin(), end.end(), b) - end.begin());
      int block = stop / step;
      auto last = pages.begin() + offset[block + 1];
      int current = 0;
      // Width smaller than the block: only the suffix after a contributes.
      if (block == 0 || end[block * step - 1] <= a) {
        for (int l = block * step; l < stop; ++l)
          current += (end[l] > a) & (prev[l] <= a);
      } else {
        auto first = pages.begin() + offset[block];
        current = int(last - std::upper_bound(first, last, a));
        for (int l = block * step; l < stop; ++l)
          current += prev[l] <= a;
      }
      data[q] = current;
    }
    return out;
  }
};

struct Level {
  vector<Wide> packed;
  vector<int> count;
  int lower;
  inline int rank(int amount) const {
    int b = amount >> 6;
    return count[b] +
           __builtin_popcountll(packed[b] & ((Wide(1) << (amount & 63)) - 1));
  }
};
struct Wave {
  int n;
  vector<int> end;
  vector<Level> levels;
  explicit Wave(const Flow &f) : n(f.n), end(f.end) {
    vector<int> cur = f.prev, to(f.p);
    int height = 0;
    while ((1 << height) <= n)
      ++height;
    int blocks = (f.p >> 6) + 1;
    if (Count(blocks) * height > 50000000)
      throw invalid_argument("Rank table too large");
    levels.resize(height);
    for (int k = height - 1; k >= 0; --k) {
      auto &L = levels[k];
      L.packed.resize(blocks, 0);
      L.count.resize(blocks, 0);
      for (int i = 0; i < f.p; ++i)
        L.packed[i >> 6] |= Wide((cur[i] >> k) & 1) << (i & 63);
      for (int i = 1; i < blocks; ++i)
        L.count[i] = L.count[i - 1] + __builtin_popcountll(L.packed[i - 1]);
      L.lower = f.p - L.rank(f.p);
      int i = 0, j = L.lower;
      for (int v : cur) {
        if ((v >> k) & 1)
          to[j++] = v;
        else
          to[i++] = v;
      }
      std::swap(cur, to);
    }
  }
  Count bytes() const {
    Count total = end.capacity() * sizeof(int);
    for (auto &L : levels)
      total +=
          L.packed.capacity() * sizeof(Wide) + L.count.capacity() * sizeof(int);
    return total;
  }
  Ints lookup(const Ints &queries) const {
    check_queries(queries, n);
    Ints out(queries.shape(0));
    auto data = out.mutable_data();
    for (int q = 0; q < queries.shape(0); ++q) {
      int a = queries.data()[2 * q], b = queries.data()[2 * q + 1];
      if (a == b) {
        data[q] = 0;
        continue;
      }
      int l = int(std::upper_bound(end.begin(), end.end(), a) - end.begin());
      int r =
          int(std::upper_bound(end.begin() + l, end.end(), b) - end.begin());
      int tally = 0;
      for (int i = int(levels.size()) - 1; i >= 0 && l != r; --i) {
        auto &L = levels[i];
        int x = L.rank(l), y = L.rank(r);
        if (((a + 1) >> i) & 1) {
          tally += r - l - (y - x);
          l = L.lower + x;
          r = L.lower + y;
        } else {
          l -= x;
          r -= y;
        }
      }
      data[q] = tally;
    }
    return out;
  }
};

// Direct Myers/Hyyrö-style bitset LCS. Keep a pattern mask per distinct
// query term. Empty rows leave the state unchanged, so they can be skipped.
struct Direct {
  int n, m, blocks;
  std::unordered_map<int, int> term;
  vector<Wide> mask;
  vector<int> address, which;
  Direct(const Ints &source, const Ints &query, bool sparse) {
    checkseq(source);
    checkseq(query);
    n = int(source.size());
    m = int(query.size());
    blocks = (m + 63) / 64;
    for (int k = 0; k < m; ++k) {
      auto ix = term.emplace(query.data()[k], int(term.size()));
      if (ix.second) {
        if (Count(blocks) * term.size() > 50000000)
          throw invalid_argument("Too many reference masks");
        mask.resize(mask.size() + blocks, 0);
      }
      mask[blocks * ix.first->second + (k >> 6)] |= Wide(1) << (k & 63);
    }
    if (sparse) {
      for (int i = 0; i < n; ++i) {
        auto it = term.find(source.data()[i]);
        if (it != term.end()) {
          address.push_back(i + 1);
          which.push_back(blocks * it->second);
        }
      }
    } else {
      which.resize(n, -1);
      for (int i = 0; i < n; ++i) {
        auto it = term.find(source.data()[i]);
        if (it != term.end())
          which[i] = blocks * it->second;
      }
    }
  }
  Count bytes() const {
    return mask.capacity() * sizeof(Wide) +
           (which.capacity() + address.capacity()) * sizeof(int);
  }
  Ints lookup(const Ints &queries) const {
    check_queries(queries, n);
    Ints out(queries.shape(0));
    int *data = out.mutable_data();
    vector<Wide> state(blocks, 0);
    for (int q = 0; q < queries.shape(0); ++q) {
      int l = queries.data()[2 * q], r = queries.data()[2 * q + 1];
      if (which.empty() || !blocks) {
        data[q] = 0;
        continue;
      }
      if (!address.empty()) {
        l = int(std::upper_bound(address.begin(), address.end(), l) -
                address.begin());
        r = int(std::upper_bound(address.begin() + l, address.end(), r) -
                address.begin());
      }
      if (blocks == 1) {
        Wide v = 0;
        for (int i = l; i < r; ++i)
          if (which[i] >= 0) {
            Wide w = v | mask[which[i]];
            v = w & ~(w - ((v << 1) | 1));
          }
        data[q] = __builtin_popcountll(v);
        continue;
      }
      std::fill(state.begin(), state.end(), 0);
      for (int i = l; i < r; ++i) {
        if (which[i] < 0)
          continue;
        Wide borrow = 0, carry = 1;
        const auto *t = mask.data() + which[i];
        for (int k = 0; k < blocks; ++k) {
          Wide v = state[k], a = v | t[k], b = (v << 1) | carry;
          carry = v >> 63;
          Wide diff = a - b - borrow;
          borrow = (a < b) || ((a == b) && borrow);
          state[k] = a & ~diff;
        }
      }
      int total = 0;
      for (auto k : state)
        total += __builtin_popcountll(k);
      data[q] = total;
    }
    return out;
  }
};
} // namespace win
