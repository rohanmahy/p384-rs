//! wasm32 SIMD128 field backend.
//!
//! wasm has no 64x64->128 multiply, so the product is formed with SIMD128
//! `u64x2.extmul_{low,high}_u32x4` (two 32x32->64 products per instruction) on
//! a redundant radix-2^28 representation: 14 limbs of 28 bits (392 bits). With
//! 28-bit limbs every partial product is < 2^56 and a column of 14 of them is
//! < 2^60, so whole columns are accumulated in 64-bit lanes with no carries.
//!
//! Each `i64x2` accumulator holds a pair of adjacent columns. Two rows of the
//! schoolbook product are handled at once: `X = [a_i, a_i, a_{i+1}, a_{i+1}]`
//! times `B = [b_j, b_{j+1}, b_{j-1}, b_j]` gives, in the low half, row `i` at
//! columns `(i+j, i+j+1)` and, in the high half, row `i+1` at the same columns,
//! so `extmul_low(B, X) + extmul_high(B, X)` goes into one accumulator.
//!
//! Montgomery reduction is done word-by-word in radix 2^28 with R' = 2^392.
//! Since `p = 2^384 - 2^128 - 2^96 + 2^32 - 1`, `-p^-1 = 1 (mod 2^28)`, so each
//! quotient digit is just the low 28 bits of the current column and adding
//! `u*p` costs only shifts and adds (no multiplies). To get the library's
//! R = 2^384 rather than 2^392, one operand is pre-shifted by 2^8 (for `sqr`,
//! both by 2^4): `(a*2^8)*b / 2^392 = a*b / 2^384`. The result is < 2p, so a
//! single masked (constant-time) subtraction of p fully reduces it.
//!
//! Operands are converted to radix 2^28 directly in SIMD: two 28-bit limbs are
//! exactly 7 bytes, so each operand vector is one unaligned 16-byte load, a
//! byte swizzle, and a per-lane `(x * {16 or 1}) >> 4` (see [`Pattern`]).
//!
//! Codegen note: the swizzle/multiplier constants pass through `black_box`.
//! Otherwise LLVM sees the lane structure of the operands and rewrites
//! `extmul` into `extend + i64x2.mul` (or scalarizes the gathers), which
//! wasmtime (Cranelift) cannot turn back into a single widening multiply and
//! instead emulates with ~6 instructions. The barrier costs two vector spills.
//!
//! `add` and `sub` (and the tail of the reduction) work on seven 56-bit
//! digits held in i64: digit-wise add/subtract without carries, then two
//! independent 7-step carry chains (the result and the result -/+ p) and a
//! masked select. This avoids the long compare-based carry chains that 64-bit
//! limb arithmetic needs on wasm (which has no add-with-carry).

use core::arch::wasm32::{
    i8x16_add, i8x16_splat, i8x16_swizzle, i32x4_mul, i64x2_extract_lane, u8x16, u32x4, u32x4_shl,
    u32x4_shr, u64x2_add, u64x2_extmul_high_u32x4, u64x2_extmul_low_u32x4, u64x2_splat, v128,
    v128_load,
};
use core::hint::black_box;

use super::portable::P;
use crate::ct;

const M28: u64 = (1 << 28) - 1;
/// Number of radix-2^28 limbs (also the number of column-pair accumulators).
const L: usize = 14;

/// Optimization barrier: afterwards LLVM must assume `*x` holds unknown data.
#[inline(always)]
fn opaque<T>(x: &mut T) {
    black_box(x);
}

/// Byte swizzle + per-lane multiplier describing which radix-2^28 limbs a
/// [`gather`] vector holds. Limb `j` of `a * 2^SH` (SH in {0, 4, 8}) starts at
/// bit `28j - SH` of `a`: at a whole byte (keep the low 28 bits of the 4 bytes
/// there: `(x * 16) >> 4`) or a half byte (drop the low nibble: `(x * 1) >> 4`).
/// Relative to the vector's base byte the pattern is the same for every k, so
/// each is one constant, made opaque so that LLVM neither narrows the loads nor
/// sees through the products (see the module docs).
#[derive(Clone, Copy)]
struct Pattern {
    idx: v128,
    mul: v128,
}

impl Pattern {
    #[inline(always)]
    fn new(lanes: [u8; 4], whole_byte: [bool; 4]) -> Pattern {
        // Lane l takes the 4 bytes starting at relative byte lanes[l].
        let b: [u8; 16] = core::array::from_fn(|i| lanes[i / 4] + (i % 4) as u8);
        let m = whole_byte.map(|w| if w { 16 } else { 1 });
        let mut p = Pattern {
            idx: u8x16(
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                b[13], b[14], b[15],
            ),
            mul: u32x4(m[0], m[1], m[2], m[3]),
        };
        opaque(&mut p);
        p
    }
}

/// Extract four 28-bit limbs per `p` from the bytes of `a` starting at byte
/// `BASE` (bytes outside `a` read as zero). `BASE` is a compile-time constant,
/// so memory accesses are data-independent.
#[inline(always)]
fn gather<const BASE: isize>(a: &[u64; 6], p: Pattern) -> v128 {
    // Clamp the 16-byte window into a's 48 bytes and shift the swizzle indices
    // to match. Every pattern spans at most 11 bytes, so all needed bytes inside
    // `a` stay in the window; indices for bytes outside `a` end up >= 16
    // (wrapping for negative ones), which swizzle maps to 0.
    let lo = const {
        if BASE < 0 {
            0
        } else if BASE > 32 {
            32
        } else {
            BASE
        }
    };
    // SAFETY: 0 <= lo <= 32, so the 16 bytes read lie within the 48 bytes of `a`;
    // `v128_load` has no alignment requirement.
    let v = unsafe { v128_load(a.as_ptr().cast::<u8>().add(lo as usize).cast()) };
    let idx = if BASE == lo {
        p.idx
    } else {
        i8x16_add(p.idx, i8x16_splat((BASE - lo) as i8))
    };
    u32x4_shr(i32x4_mul(i8x16_swizzle(v, idx), p.mul), 4)
}

/// `[gather::<BASE + 7*k>(a, p) for k in ks]`.
macro_rules! gather_arr {
    ($base:literal, $a:expr, $p:expr, $($k:literal)*) => {
        [ $( gather::<{ $base + 7 * $k }>($a, $p) ),* ]
    };
}

/// Both halves of `X * B`, summed: two rows' contributions to one column pair.
#[inline(always)]
fn mul2(b: v128, x: v128) -> v128 {
    u64x2_add(u64x2_extmul_low_u32x4(b, x), u64x2_extmul_high_u32x4(b, x))
}

/// Rows (2K, 2K+1) of a product: `B_t * X_K` lands on columns (2(K+t), 2(K+t)+1).
#[inline(always)]
fn mul_rows<const K: usize>(acc: &mut [v128; L], x: &[v128; 7], bv: &[v128; 8]) {
    for t in 0..7 {
        acc[K + t] = u64x2_add(acc[K + t], mul2(bv[t], x[K]));
    }
    // B_7 = [b_14, b_15, b_13, b_14] = [0, 0, b_13, 0]: only the high half is nonzero.
    acc[K + 7] = u64x2_add(acc[K + 7], u64x2_extmul_high_u32x4(bv[7], x[K]));
}

/// Rows (2K, 2K+1) of the square's cross terms: `Q_t * X_K` for t >= K, on
/// columns (2(K+t)+1, 2(K+t)+2).
#[inline(always)]
fn sqr_rows<const K: usize>(oacc: &mut [v128; L], x: &[v128; 7], q: &[v128; 7]) {
    // t = K: the high half would be row 2K+1 times d_{2K}, d_{2K+1} (j <= i), so
    // only the low half is used.
    oacc[2 * K] = u64x2_add(oacc[2 * K], u64x2_extmul_low_u32x4(q[K], x[K]));
    for t in K + 1..7 {
        oacc[K + t] = u64x2_add(oacc[K + t], mul2(q[t], x[K]));
    }
}

/// `unroll!(f (args) 0 1 2 ...)` calls `f::<0>(args); f::<1>(args); ...`
/// (forces full unrolling with compile-time indices).
macro_rules! unroll {
    ($f:ident $args:tt $($k:literal)*) => {
        $( $f::<$k> $args; )*
    };
}

/// Unpack column-pair accumulators into 28 signed column sums.
#[inline(always)]
fn columns(acc: &[v128; L]) -> [i64; 2 * L] {
    let mut t = [0i64; 2 * L];
    for s in 0..L {
        t[2 * s] = i64x2_extract_lane::<0>(acc[s]);
        t[2 * s + 1] = i64x2_extract_lane::<1>(acc[s]);
    }
    t
}

/// One word-by-word Montgomery step at limb `I`: add `u*p`, `u = t[I] mod 2^28`.
/// In radix 2^28, `p = 2^384 - 2^128 - 2^96 + 2^32 - 1` is
/// `-1 @ 0, +2^4 @ 1, -2^12 @ 3, -2^16 @ 4, +2^20 @ 13`.
#[inline(always)]
fn redc_step<const I: usize>(t: &mut [i64; 2 * L]) {
    let u = t[I] & M28 as i64;
    // t[I] - u is a multiple of 2^28; carry it up.
    t[I + 1] += (t[I] >> 28) + (u << 4);
    t[I + 3] -= u << 12;
    t[I + 4] -= u << 16;
    t[I + 13] += u << 20;
}

const M56: i64 = (1 << 56) - 1;

/// p in radix 2^56 (7 digits).
const P56: [i64; 7] = {
    let mut d = [0i64; 7];
    let mut j = 0;
    while j < 7 {
        let (wi, off) = (56 * j / 64, 56 * j % 64);
        let mut v = P[wi] >> off;
        if off > 8 && wi + 1 < 6 {
            v |= P[wi + 1] << (64 - off);
        }
        d[j] = (v & M56 as u64) as i64;
        j += 1;
    }
    d
};

/// Montgomery-reduce the 28 column sums `t` by 2^392 and fully reduce mod p.
/// The value must be `< 2^392 * p` and every column `< 2^60`.
#[inline(always)]
fn reduce(mut t: [i64; 2 * L]) -> [u64; 6] {
    unroll!(redc_step (&mut t) 0 1 2 3 4 5 6 7 8 9 10 11 12 13);
    // The result r = sum t[L + k] 2^(28k) < 2p. Shrink each column to ~33 bits
    // in one parallel pass, then merge pairs into seven radix-2^56 digits.
    // (t[2L - 1] is always 0: no product or reduction term reaches column 27.)
    let mut n = [0i64; L];
    for k in 0..L {
        n[k] = t[L + k] & M28 as i64;
        if k > 0 {
            n[k] += t[L + k - 1] >> 28;
        }
    }
    let mut v = [0i64; 7];
    for j in 0..7 {
        v[j] = n[2 * j] + (n[2 * j + 1] << 28);
    }
    let neg_p = P56.map(|d| -d);
    let (r, _, rp, crp) = carry2(&v, &neg_p);
    // crp = -1 iff r < p: then keep r, else r - p.
    select_pack(&r, &rp, crp)
}

/// Carry-propagate the radix-2^56 digit vectors `v` and `v + adj` side by side
/// (two independent 7-step chains), returning each with its final carry
/// (0 or -1 for the values used here).
#[inline(always)]
fn carry2(v: &[i64; 7], adj: &[i64; 7]) -> ([i64; 7], i64, [i64; 7], i64) {
    let (mut x, mut y) = ([0i64; 7], [0i64; 7]);
    let (mut cx, mut cy) = (0i64, 0i64);
    for j in 0..7 {
        let vx = v[j] + cx;
        let vy = v[j] + adj[j] + cy;
        x[j] = vx & M56;
        y[j] = vy & M56;
        cx = vx >> 56;
        cy = vy >> 56;
    }
    (x, cx, y, cy)
}

/// `mask` (all-ones or zero) ? `x` : `y`, packed from radix 2^56 (normalized,
/// value < 2^384) into 64-bit limbs.
#[inline(always)]
fn select_pack(x: &[i64; 7], y: &[i64; 7], mask: i64) -> [u64; 6] {
    let mask = ct::barrier(mask as u64);
    let mut s = [0u64; 7];
    for j in 0..7 {
        s[j] = y[j] as u64 ^ (mask & (x[j] ^ y[j]) as u64);
    }
    [
        s[0] | (s[1] << 56),
        (s[1] >> 8) | (s[2] << 48),
        (s[2] >> 16) | (s[3] << 40),
        (s[3] >> 24) | (s[4] << 32),
        (s[4] >> 32) | (s[5] << 24),
        (s[5] >> 40) | (s[6] << 16),
    ]
}

/// Split `a < 2^384` into seven 56-bit digits.
#[inline(always)]
fn to_r56(a: &[u64; 6]) -> [i64; 7] {
    [
        (a[0] & M56 as u64) as i64,
        (((a[0] >> 56) | (a[1] << 8)) & M56 as u64) as i64,
        (((a[1] >> 48) | (a[2] << 16)) & M56 as u64) as i64,
        (((a[2] >> 40) | (a[3] << 24)) & M56 as u64) as i64,
        (((a[3] >> 32) | (a[4] << 32)) & M56 as u64) as i64,
        (((a[4] >> 24) | (a[5] << 40)) & M56 as u64) as i64,
        (a[5] >> 16) as i64,
    ]
}

/// Modular addition `a + b mod p`: digit-wise sum in radix 2^56, then carry
/// chains for `a + b` and `a + b - p` in parallel and a masked select.
#[inline]
pub(crate) fn add(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    let (a, b) = (to_r56(a), to_r56(b));
    let mut v = [0i64; 7];
    for j in 0..7 {
        v[j] = a[j] + b[j] - P56[j];
    }
    // v = a + b - p; the second chain computes v + p = a + b.
    let (r, cr, s, _) = carry2(&v, &P56);
    // cr = -1 iff a + b < p: then use a + b.
    select_pack(&s, &r, cr)
}

/// Modular subtraction `a - b mod p`: digit-wise difference in radix 2^56, then
/// carry chains for `a - b` and `a - b + p` in parallel and a masked select.
#[inline]
pub(crate) fn sub(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    let (a, b) = (to_r56(a), to_r56(b));
    let mut v = [0i64; 7];
    for j in 0..7 {
        v[j] = a[j] - b[j];
    }
    let (r, cr, s, _) = carry2(&v, &P56);
    // cr = -1 iff a < b: then use a - b + p.
    select_pack(&s, &r, cr)
}

/// Montgomery multiplication: `a * b * 2^-384 mod p`.
#[inline]
pub(crate) fn mul(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    // X_k = [a_{2k}, a_{2k}, a_{2k+1}, a_{2k+1}] (limbs of a * 2^8), k = 0..7:
    // bits 56k - 8 (whole byte) and 56k + 20 (half byte), from byte 7k - 1.
    let px = Pattern::new([0, 0, 3, 3], [true, true, false, false]);
    let x = gather_arr!(-1, a, px, 0 1 2 3 4 5 6);
    // B_t = [b_{2t}, b_{2t+1}, b_{2t-1}, b_{2t}], t = 0..8: bits 56t (whole),
    // 56t + 28 (half), 56t - 28 (half), from byte 7t - 4.
    let pb = Pattern::new([4, 7, 0, 4], [true, false, false, true]);
    let bv = gather_arr!(-4, b, pb, 0 1 2 3 4 5 6 7);
    let mut acc = [u64x2_splat(0); L];
    unroll!(mul_rows (&mut acc, &x, &bv) 0 1 2 3 4 5 6);
    reduce(columns(&acc))
}

/// Montgomery squaring: `a * a * 2^-384 mod p`.
#[inline]
pub(crate) fn sqr(a: &[u64; 6]) -> [u64; 6] {
    // X_k = [a_{2k}, a_{2k}, a_{2k+1}, a_{2k+1}] (limbs of a * 2^4), k = 0..7:
    // bits 56k - 4 (half byte) and 56k + 24 (whole byte), from byte 7k - 1.
    let px = Pattern::new([0, 0, 4, 4], [false, false, true, true]);
    let x = gather_arr!(-1, a, px, 0 1 2 3 4 5 6);
    // Cross terms 2*a_i*a_j (j > i) go on odd-aligned column pairs (2s+1, 2s+2).
    // Q_t = [d_{2t+1}, d_{2t+2}, d_{2t}, d_{2t+1}] (d = 2a): against X_k the low half
    // is row 2k times d_{2t+1}, d_{2t+2} and the high half is row 2k+1 times
    // d_{2t}, d_{2t+1}, both at columns (2(k+t)+1, 2(k+t)+2).
    // Bits 56t + 24 (whole), 56t + 52 (half), 56t - 4 (half), from byte 7t - 1.
    let pq = Pattern::new([4, 7, 0, 4], [true, false, false, true]);
    let q = gather_arr!(-1, a, pq, 0 1 2 3 4 5 6).map(|v| u32x4_shl(v, 1));
    let mut oacc = [u64x2_splat(0); L];
    unroll!(sqr_rows (&mut oacc, &x, &q) 0 1 2 3 4 5 6);
    let mut t = [0i64; 2 * L];
    let o = columns(&oacc);
    t[1..].copy_from_slice(&o[..2 * L - 1]);
    // Diagonal a_i^2 at column 2i: lane 0 of X_k * X_k (low / high halves).
    for k in 0..7 {
        let lo = u64x2_extmul_low_u32x4(x[k], x[k]);
        let hi = u64x2_extmul_high_u32x4(x[k], x[k]);
        t[4 * k] += i64x2_extract_lane::<0>(lo);
        t[4 * k + 2] += i64x2_extract_lane::<0>(hi);
    }
    reduce(t)
}
