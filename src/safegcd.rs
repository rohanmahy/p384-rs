//! Constant-time modular inversion by Bernstein–Yang "safegcd" (divsteps), following the
//! structure of libsecp256k1's `modinv64` (signed 62-bit limbs, batches of 59 divsteps with
//! a 2x2 transition matrix), generalized to 384-bit odd moduli.
//!
//! This uses the *original* divstep (delta starts at 1) so that the iteration bound of
//! Bernstein–Yang Theorem 11.2 applies: floor((49*384 + 57)/17) = 1110 divsteps; we run
//! 19 batches of 59 = 1121. Extra divsteps after g reaches 0 are harmless.

/// Number of signed 62-bit limbs (7 * 62 = 434 bits of headroom for 384-bit values).
const L: usize = 7;
const M62: u64 = u64::MAX >> 2;
const BATCHES: usize = 19;
const _: () = assert!(BATCHES * 59 >= (49 * 384 + 57) / 17);

#[derive(Clone, Copy)]
struct Signed62([i64; L]);

/// Modulus description: the modulus in signed-62 form and its inverse mod 2^62.
pub(crate) struct ModInfo {
    modulus: Signed62,
    inv62: u64,
}

impl ModInfo {
    pub(crate) const fn new(m: &[u64; 6]) -> ModInfo {
        // inverse mod 2^64 by Newton iteration (m odd), then truncate to 62 bits.
        let m0 = m[0];
        let mut inv = m0; // correct to 3 bits for odd m0
        let mut i = 0;
        while i < 6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
            i += 1;
        }
        ModInfo {
            modulus: to_signed62(m),
            inv62: inv & M62,
        }
    }
}

const fn to_signed62(a: &[u64; 6]) -> Signed62 {
    let mut out = [0i64; L];
    let mut i = 0;
    while i < L {
        let bit = 62 * i;
        let limb = bit / 64;
        let sh = bit % 64;
        let mut v = 0u64;
        if limb < 6 {
            v = a[limb] >> sh;
            if sh > 2 && limb + 1 < 6 {
                v |= a[limb + 1] << (64 - sh);
            }
        }
        out[i] = (v & M62) as i64;
        i += 1;
    }
    Signed62(out)
}

/// Requires all limbs in [0, 2^62) and value < 2^384.
fn from_signed62(a: &Signed62) -> [u64; 6] {
    let mut out = [0u64; 6];
    for (i, &limb) in a.0.iter().enumerate() {
        let v = limb as u64;
        let bit = 62 * i;
        let (w, sh) = (bit / 64, bit % 64);
        if w < 6 {
            out[w] |= v << sh;
        }
        if sh > 2 && w + 1 < 6 {
            out[w + 1] |= v >> (64 - sh);
        }
    }
    out
}

struct Trans {
    u: i64,
    v: i64,
    q: i64,
    r: i64,
}

/// 59 original divsteps on the low bits of f, g. `eta = -delta`. Constant time.
#[inline(always)]
fn divsteps_59(mut eta: i64, f0: u64, g0: u64) -> (i64, Trans) {
    // Matrix starts as 8*I so that after 59 doublings it is scaled by 2^62.
    let (mut u, mut v, mut q, mut r) = (8u64, 0u64, 0u64, 8u64);
    let (mut f, mut g) = (f0, g0);
    for _ in 3..62 {
        // mask1: delta > 0 (eta < 0); mask2: g odd.
        let mask1 = crate::ct::barrier((eta >> 63) as u64);
        let mask2 = crate::ct::barrier(g & 1).wrapping_neg();
        let x = (f ^ mask1).wrapping_sub(mask1);
        let y = (u ^ mask1).wrapping_sub(mask1);
        let z = (v ^ mask1).wrapping_sub(mask1);
        g = g.wrapping_add(x & mask2);
        q = q.wrapping_add(y & mask2);
        r = r.wrapping_add(z & mask2);
        let swap = mask1 & mask2;
        // swap: eta' = -eta - 1 = !eta; otherwise eta' = eta - 1.
        eta = (eta ^ swap as i64)
            .wrapping_sub(1)
            .wrapping_sub(swap as i64);
        f = f.wrapping_add(g & swap);
        u = u.wrapping_add(q & swap);
        v = v.wrapping_add(r & swap);
        g >>= 1;
        u <<= 1;
        v <<= 1;
    }
    (
        eta,
        Trans {
            u: u as i64,
            v: v as i64,
            q: q as i64,
            r: r as i64,
        },
    )
}

#[inline(always)]
fn mul_i(a: i64, b: i64) -> i128 {
    a as i128 * b as i128
}

/// [d, e] <- (t * [d, e] + modulus * [md, me]) / 2^62, keeping d, e in (-2M, M).
#[inline(always)]
fn update_de(d: &mut Signed62, e: &mut Signed62, t: &Trans, mi: &ModInfo) {
    let (u, v, q, r) = (t.u, t.v, t.q, t.r);
    let sd = d.0[L - 1] >> 63;
    let se = e.0[L - 1] >> 63;
    let mut md = (u & sd) + (v & se);
    let mut me = (q & sd) + (r & se);
    let mut cd = mul_i(u, d.0[0]) + mul_i(v, e.0[0]);
    let mut ce = mul_i(q, d.0[0]) + mul_i(r, e.0[0]);
    md -= (mi.inv62.wrapping_mul(cd as u64).wrapping_add(md as u64) & M62) as i64;
    me -= (mi.inv62.wrapping_mul(ce as u64).wrapping_add(me as u64) & M62) as i64;
    cd += mul_i(mi.modulus.0[0], md);
    ce += mul_i(mi.modulus.0[0], me);
    debug_assert_eq!(cd as u64 & M62, 0);
    debug_assert_eq!(ce as u64 & M62, 0);
    cd >>= 62;
    ce >>= 62;
    for i in 1..L {
        cd += mul_i(u, d.0[i]) + mul_i(v, e.0[i]) + mul_i(mi.modulus.0[i], md);
        ce += mul_i(q, d.0[i]) + mul_i(r, e.0[i]) + mul_i(mi.modulus.0[i], me);
        d.0[i - 1] = (cd as u64 & M62) as i64;
        e.0[i - 1] = (ce as u64 & M62) as i64;
        cd >>= 62;
        ce >>= 62;
    }
    d.0[L - 1] = cd as i64;
    e.0[L - 1] = ce as i64;
}

/// [f, g] <- t * [f, g] / 2^62.
#[inline(always)]
fn update_fg(f: &mut Signed62, g: &mut Signed62, t: &Trans) {
    let (u, v, q, r) = (t.u, t.v, t.q, t.r);
    let mut cf = mul_i(u, f.0[0]) + mul_i(v, g.0[0]);
    let mut cg = mul_i(q, f.0[0]) + mul_i(r, g.0[0]);
    debug_assert_eq!(cf as u64 & M62, 0);
    debug_assert_eq!(cg as u64 & M62, 0);
    cf >>= 62;
    cg >>= 62;
    for i in 1..L {
        cf += mul_i(u, f.0[i]) + mul_i(v, g.0[i]);
        cg += mul_i(q, f.0[i]) + mul_i(r, g.0[i]);
        f.0[i - 1] = (cf as u64 & M62) as i64;
        g.0[i - 1] = (cg as u64 & M62) as i64;
        cf >>= 62;
        cg >>= 62;
    }
    f.0[L - 1] = cf as i64;
    g.0[L - 1] = cg as i64;
}

/// Bring r from (-2M, M) to [0, M), negating first if `sign < 0`.
fn normalize(r: &mut Signed62, sign: i64, mi: &ModInfo) {
    let m = &mi.modulus.0;
    let cond_add = crate::ct::barrier((r.0[L - 1] >> 63) as u64) as i64;
    for i in 0..L {
        r.0[i] += m[i] & cond_add;
    }
    let cond_neg = crate::ct::barrier((sign >> 63) as u64) as i64;
    for i in 0..L {
        r.0[i] = (r.0[i] ^ cond_neg) - cond_neg;
    }
    for i in 0..L - 1 {
        r.0[i + 1] += r.0[i] >> 62;
        r.0[i] &= M62 as i64;
    }
    let cond_add = crate::ct::barrier((r.0[L - 1] >> 63) as u64) as i64;
    for i in 0..L {
        r.0[i] += m[i] & cond_add;
    }
    for i in 0..L - 1 {
        r.0[i + 1] += r.0[i] >> 62;
        r.0[i] &= M62 as i64;
    }
}

/// x^-1 mod M for canonical `x < M` (0 maps to 0). Constant time.
pub(crate) fn invert(x: &[u64; 6], mi: &ModInfo) -> [u64; 6] {
    let mut d = Signed62([0; L]);
    let mut e = Signed62([0; L]);
    e.0[0] = 1;
    let mut f = mi.modulus;
    let mut g = to_signed62(x);
    let mut eta: i64 = -1; // delta = 1
    for _ in 0..BATCHES {
        let (ne, t) = divsteps_59(eta, f.0[0] as u64, g.0[0] as u64);
        eta = ne;
        update_de(&mut d, &mut e, &t, mi);
        update_fg(&mut f, &mut g, &t);
    }
    debug_assert!(g.0.iter().all(|&l| l == 0));
    normalize(&mut d, f.0[L - 1], mi);
    from_signed62(&d)
}
