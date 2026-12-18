// MovieMatch engine: portable random numbers.
//
// std::shuffle and std::uniform_real_distribution give different results on
// GCC and MSVC. This file uses only the raw std::mt19937_64 output, which the
// C++ standard fixes, so a seed gives the same split and the same starting
// factors on Windows and Linux.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace mm {

class Rng {
public:
    explicit Rng(uint64_t seed) : gen_(seed) {}

    // Uniform double in [0, 1) built from the top 53 bits.
    double uniform() { return static_cast<double>(gen_() >> 11) * (1.0 / 9007199254740992.0); }

    // Integer in [0, n); the modulo bias is negligible for our sizes.
    uint64_t below(uint64_t n) { return gen_() % n; }

    // Fisher-Yates shuffle with a fixed algorithm.
    template <typename T>
    void shuffle(std::vector<T>& v) {
        for (size_t i = v.size(); i > 1; --i) {
            size_t j = static_cast<size_t>(below(i));
            std::swap(v[i - 1], v[j]);
        }
    }

private:
    std::mt19937_64 gen_;
};

}  // namespace mm
