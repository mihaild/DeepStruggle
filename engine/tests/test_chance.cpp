// ts/chance.hpp: the engine's random picks through one function and its scoped hook (owner, 2026-12-16).
#include "test_framework.hpp"
#include "ts/chance.hpp"
#include "ts/prng.hpp"

#include <cstdint>

namespace {

uint32_t last_index(const void*, const ts::GameState&, ts::chance::PickSite, const uint8_t*, uint32_t cnt) noexcept {
    return cnt - 1;
}

}  // namespace

TEST(Chance, WithNoHookAPickIsRandomIndexAndDrawsAlike) {
    const uint8_t cands[5] = {3, 9, 27, 40, 81};
    for (uint64_t seed = 1; seed < 2000; ++seed) {
        for (uint32_t cnt = 1; cnt <= 5; ++cnt) {
            ts::GameState s{};
            s.rng_state = seed * 0x9E3779B97F4A7C15ULL;
            uint64_t plain = s.rng_state;
            const uint32_t want = ts::Prng::random_index(plain, cnt);
            ASSERT_EQ(ts::chance::pick(s, ts::chance::PickSite::GRAIN_SALES, cands, cnt), want);
            ASSERT_EQ(s.rng_state, plain);
        }
    }
}

TEST(Chance, AHookNamesTheIndexAndTheDrawStillAdvancesTheStream) {
    const uint8_t cands[4] = {3, 9, 27, 40};
    const ts::chance::PickHook h{&last_index, nullptr};
    ts::GameState s{};
    s.rng_state = 12345;
    uint64_t plain = s.rng_state;
    ts::Prng::random_index(plain, 4);
    {
        const ts::chance::ScopedPickHook guard(&h);
        ASSERT_TRUE(ts::chance::hook_set());
        ASSERT_EQ(ts::chance::pick(s, ts::chance::PickSite::TERRORISM, cands, 4), 3u);
        ASSERT_EQ(ts::chance::pick(s, ts::chance::PickSite::TERRORISM, cands, 1), 0u);   // one candidate: no draw
    }
    ASSERT_EQ(s.rng_state, plain);
    ASSERT_TRUE(!ts::chance::hook_set());
}
