// Distinct display membership sets for every nonblank literal substring.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
using Word = std::uint64_t;
using Bits = py::array_t<Word, py::array::c_style | py::array::forcecast>;
constexpr char32_t BREAK = 0x110000;

struct State {
    int link = -1;
    int length = 0;
    int run = 0;
    int white = 0;
    int piece = -1;
    std::vector<std::pair<char32_t,int>> edges;
};

void require(bool ok) {
    if (!ok) throw std::invalid_argument("Invalid substring inventory");
}

class Index {
    std::vector<State> states;
    int last = 0;

    int lookup(int u, char32_t ch) const {
        for (auto e : states[u].edges) if (e.first == ch) return e.second;
        return -1;
    }

    void extend(char32_t ch, int piece, int run, int white) {
        const int cur = int(states.size());
        states.push_back(State{0,states[last].length+1,run,white,piece,{}});
        int u = last;
        last = cur;
        while (u >= 0 && lookup(u,ch) == -1) {
            states[u].edges.emplace_back(ch,cur);
            u = states[u].link;
        }
        if (u < 0) return;
        const int v = lookup(u,ch);
        if (states[u].length + 1 == states[v].length) {
            states[cur].link = v;
            return;
        }
        // A clone has a representative end, but is not itself a new end.
        const int clone = int(states.size());
        State duplicate = states[v];
        duplicate.length = states[u].length + 1;
        duplicate.piece = -1;
        states.push_back(std::move(duplicate));
        while (u >= 0 && lookup(u,ch) == v) {
            for (auto& e : states[u].edges) if (e.first == ch) {
                e.second = clone;
                break;
            }
            u = states[u].link;
        }
        states[cur].link = states[v].link = clone;
    }

public:
    explicit Index(const std::vector<std::u32string>& pieces) {
        std::size_t n = 0;
        for (const auto& s : pieces) {
            n += s.size()+1;
            require(n < std::size_t(std::numeric_limits<int>::max()/2));
        }
        states.reserve(n+n+1);
        states.push_back(State{});
        for (int j=0; j<int(pieces.size()); ++j) {
            int run=0, white=0;
            for (char32_t ch : pieces[j]) {
                require(ch < BREAK);
                ++run;
                white = Py_UNICODE_ISSPACE(ch) ? white+1 : 0;
                extend(ch,j,run,white);
            }
            extend(BREAK,-1,0,0);
        }
    }

    py::tuple collect(Bits bits) const {
        const int words = int(bits.shape(1)), n = int(states.size());
        std::vector<int> count(states[last].length+1), order(n);
        for (const State& v : states) ++count[v.length];
        for (std::size_t j=1; j<count.size(); ++j) count[j] += count[j-1];
        for (int v=0; v<n; ++v) order[--count[states[v].length]] = v;
        require(order[0]==0);
        std::vector<Word> mask(std::size_t(n)*words);
        std::vector<int> valid;
        for (int j=n-1; j>0; --j) {
            const int v = order[j];
            const State& s = states[v];
            const State& parent = states[s.link];
            require(parent.length < s.length);
            auto* p = mask.data() + std::size_t(v)*words;
            auto* q = mask.data() + std::size_t(s.link)*words;
            if (s.piece >= 0) {
                const auto* z = bits.data() + std::size_t(s.piece)*words;
                for (int k=0;k<words;++k) p[k] |= z[k];
            }
            for (int k=0;k<words;++k) q[k] |= p[k];
            if (std::max(parent.length,s.white) < std::min(s.run,s.length)) valid.push_back(v);
        }
        int eligible=int(valid.size());
        // Sort indices, never copy a dense matrix of repeated membership rows.
        auto row = [&](int v) { return mask.data()+std::size_t(v)*words; };
        std::sort(valid.begin(),valid.end(),[&](int a,int b) {
            return std::lexicographical_compare(row(a),row(a)+words,row(b),row(b)+words);
        });
        auto end = std::unique(valid.begin(),valid.end(),[&](int a,int b) {
            return std::equal(row(a),row(a)+words,row(b));
        });
        valid.erase(end,valid.end());
        Bits answer({int(valid.size())+1,words});
        std::fill_n(answer.mutable_data(),words,Word(0));
        for (std::size_t i=0;i<valid.size();++i)
            std::copy_n(row(valid[i]),words,answer.mutable_data()+(i+1)*words);
        return py::make_tuple(answer,n,eligible);
    }
};

py::tuple membership(const std::vector<std::u32string>& pieces, Bits bits) {
    require(bits.ndim()==2 && std::size_t(bits.shape(0))==pieces.size());
    require(bits.shape(1)>0 && bits.shape(1)<=128);
    for (int j=0;j<bits.shape(0);++j) {
        const auto* p = bits.data()+j*bits.shape(1);
        require(std::any_of(p,p+bits.shape(1),[](Word v) { return v!=0; }));
    }
    Index idx(pieces);
    return idx.collect(bits);
}
} // namespace
PYBIND11_MODULE(_acacia,m) { m.def("membership",&membership); }
