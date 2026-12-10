// The path tracer's random numbers on the GPU: a line-by-line port of pathTracerRandom() and pathTracerRandomPair() in
// plugins/visualizer/src/PathTracer.cpp (shuffled, Owen-scrambled 2D Sobol points; Burley 2020, Vegdahl 2021). Integer arithmetic only,
// so the device draws exactly the CPU's numbers; any change there must be made here too (the self-test compares them bit for bit).
// Needs 64-bit integers in shaders (shaderInt64): the including shader must enable GL_EXT_shader_explicit_arithmetic_types_int64
// before any code.

// SplitMix64 finalizer, keeping the high 32 bits
uint randomHashKey(uint64_t key) {
    key += 0x9E3779B97F4A7C15UL;
    key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9UL;
    key = (key ^ (key >> 27)) * 0x94D049BB133111EBUL;
    key ^= key >> 31;
    return uint(key >> 32);
}

// SplitMix64 finalizer, all 64 bits
uint64_t randomHashKey64(uint64_t key) {
    key += 0x9E3779B97F4A7C15UL;
    key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9UL;
    key = (key ^ (key >> 27)) * 0x94D049BB133111EBUL;
    return key ^ (key >> 31);
}

// Owen scrambling of a 32-bit fixed-point number by a seed (Laine-Karras-style permutation of the reversed bits, Vegdahl's constants)
uint randomOwenScramble(uint x, uint seed) {
    x = bitfieldReverse(x);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return bitfieldReverse(x);
}

// First (which = 0) or second (which = 1) dimension of point "index" of the Sobol sequence, as a 32-bit fixed-point number in [0,1)
uint randomSobolPoint(uint index, uint which) {
    if (which == 0u) {
        return bitfieldReverse(index);
    }
    uint direction = 1u << 31;
    uint result = 0u;
    for (; index != 0u; index >>= 1, direction ^= direction >> 1) {
        if ((index & 1u) != 0u) {
            result ^= direction;
        }
    }
    return result;
}

// Scrambling state of one pair of dimensions of one sample
struct RandomPairState {
    uint64_t pair_key;
    uint shuffled_index;
};

RandomPairState randomPairState(uint seed, uint pixel, uint sample_index, uint pair) {
    RandomPairState state;
    state.pair_key = randomHashKey64((uint64_t(seed) * 0x9E3779B97F4A7C15UL) ^ (uint64_t(pixel) * 0xC2B2AE3D27D4EB4FUL) ^ (uint64_t(pair) * 0x27D4EB2F165667C5UL));
    state.shuffled_index = randomOwenScramble(sample_index, randomHashKey(state.pair_key));
    return state;
}

float randomPairValue(RandomPairState state, uint which) {
    uint value = randomOwenScramble(randomSobolPoint(state.shuffled_index, which), randomHashKey(state.pair_key + 1UL + uint64_t(which)));
    // The top 24 bits give a float in [0,1) that can never round up to 1
    return float(value >> 8) * (1.0 / 16777216.0);
}

// pathTracerRandom(seed, pixel, sample, dimension)
float pathTracerRandom(uint seed, uint pixel, uint sample_index, uint dimension) {
    return randomPairValue(randomPairState(seed, pixel, sample_index, dimension / 2u), dimension % 2u);
}

// pathTracerRandomPair(seed, pixel, sample, first_dimension), first_dimension even
vec2 pathTracerRandomPair(uint seed, uint pixel, uint sample_index, uint first_dimension) {
    RandomPairState state = randomPairState(seed, pixel, sample_index, first_dimension / 2u);
    return vec2(randomPairValue(state, 0u), randomPairValue(state, 1u));
}
