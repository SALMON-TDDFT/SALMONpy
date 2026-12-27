/* SHA-256 block transform (FIPS 180-4, section 6.2).
 * The caller supplies eight host-order words and complete 64-byte blocks. */
#include <stdint.h>
#include <stddef.h>

#ifdef CHECKPOINT_ARM
#if !defined(__aarch64__) || !defined(__ARM_FEATURE_SHA2) || defined(__AARCH64EB__)
#error "Requires little-endian AArch64 with SHA2"
#endif
#include <arm_neon.h>
#else
static uint32_t ror(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

#endif

void checkpoint_sha_blocks(uint32_t state[8], const uint8_t *p, size_t blocks) {
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    for (size_t b = 0; b < blocks; ++b, p += 64) {
#ifdef CHECKPOINT_ARM
        uint32x4_t a = vld1q_u32(state), e = vld1q_u32(state + 4);
        const uint32x4_t a0 = a, e0 = e;
        uint32x4_t w[4];
        for (unsigned i = 0; i < 4; ++i)
            w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16*i)));
        /* Four rounds per instruction pair. Both halves use the old ABCD. */
#ifdef __clang__
#pragma clang loop unroll(full)
#endif
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned j = i % 4;
            uint32x4_t wk = vaddq_u32(w[j], vld1q_u32(k + 4*i));
            if (i < 12) {
                uint32x4_t t = vsha256su0q_u32(w[j], w[(j+1)%4]);
                w[j] = vsha256su1q_u32(t, w[(j+2)%4], w[(j+3)%4]);
            }
            uint32x4_t old = a;
            a = vsha256hq_u32(a, e, wk);
            e = vsha256h2q_u32(e, old, wk);
        }
        vst1q_u32(state, vaddq_u32(a0, a));
        vst1q_u32(state + 4, vaddq_u32(e0, e));
#else
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i) {
            const uint8_t *q = p + 4*i;
            w[i] = ((uint32_t)q[0]<<24) | ((uint32_t)q[1]<<16) | ((uint32_t)q[2]<<8) | q[3];
        }
        for (unsigned i = 16; i < 64; ++i) {
            uint32_t x = w[i-15], y = w[i-2];
            w[i] = w[i-16] + (ror(x,7)^ror(x,18)^(x>>3)) + w[i-7]
                 + (ror(y,17)^ror(y,19)^(y>>10));
        }
        uint32_t a=state[0], v=state[1], c=state[2], d=state[3];
        uint32_t e=state[4], f=state[5], g=state[6], h=state[7];
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t t = h + (ror(e,6)^ror(e,11)^ror(e,25)) + ((e&f)^(~e&g)) + k[i] + w[i];
            uint32_t u = (ror(a,2)^ror(a,13)^ror(a,22)) + ((a&v)^(a&c)^(v&c));
            h=g; g=f; f=e; e=d+t; d=c; c=v; v=a; a=t+u;
        }
        state[0]+=a; state[1]+=v; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
#endif
    }
}
