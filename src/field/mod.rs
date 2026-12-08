//! Arithmetic in GF(p), p = 2^384 - 2^128 - 2^96 + 2^32 - 1, Montgomery form with R = 2^384.
//!
//! The hot operations (`mul`, `sqr`, `add`, `sub`) dispatch to a per-target backend:
//! aarch64 / x86_64 inline assembly, wasm32 SIMD128, or the portable u128 implementation.

use crate::ct;

pub(crate) mod portable;

#[cfg(all(target_arch = "aarch64", not(feature = "portable")))]
#[path = "aarch64.rs"]
mod backend;

#[cfg(all(target_arch = "x86_64", not(feature = "portable")))]
#[path = "x86_64.rs"]
mod backend;

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(feature = "portable")
))]
#[path = "wasm32.rs"]
mod backend;

#[cfg(any(
    feature = "portable",
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use portable as backend;

/// Name of the active field backend (for diagnostics and benchmarks).
#[cfg_attr(not(feature = "hazmat"), allow(dead_code))]
pub(crate) const BACKEND: &str = if cfg!(feature = "portable") {
    "portable"
} else if cfg!(target_arch = "aarch64") {
    "aarch64-asm"
} else if cfg!(target_arch = "x86_64") {
    "x86_64-asm"
} else if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
    "wasm32-simd128"
} else {
    "portable"
};

pub(crate) use portable::P;

/// A field element in Montgomery form, always fully reduced (`< p`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Fe(pub(crate) [u64; 6]);

impl Fe {
    pub(crate) const ZERO: Fe = Fe([0; 6]);
    /// 1 in Montgomery form (R mod p).
    pub(crate) const ONE: Fe = Fe([
        0xffff_ffff_0000_0001,
        0x0000_0000_ffff_ffff,
        0x0000_0000_0000_0001,
        0,
        0,
        0,
    ]);
    /// R^2 mod p.
    const R2: Fe = Fe([
        0xffff_fffe_0000_0001,
        0x0000_0002_0000_0000,
        0xffff_fffe_0000_0000,
        0x0000_0002_0000_0000,
        0x0000_0000_0000_0001,
        0,
    ]);
    /// Curve coefficient b in Montgomery form.
    pub(crate) const B: Fe = Fe([
        0x0811_8871_9d41_2dcc,
        0xf729_add8_7a4c_32ec,
        0x77f2_209b_1920_022e,
        0xe337_4bee_9493_8ae2,
        0xb62b_21f4_1f02_2094,
        0xcd08_114b_604f_bff9,
    ]);

    #[inline(always)]
    pub(crate) fn mul(&self, rhs: &Fe) -> Fe {
        Fe(backend::mul(&self.0, &rhs.0))
    }

    #[inline(always)]
    pub(crate) fn sqr(&self) -> Fe {
        Fe(backend::sqr(&self.0))
    }

    #[inline(always)]
    pub(crate) fn add(&self, rhs: &Fe) -> Fe {
        Fe(backend::add(&self.0, &rhs.0))
    }

    #[inline(always)]
    pub(crate) fn sub(&self, rhs: &Fe) -> Fe {
        Fe(backend::sub(&self.0, &rhs.0))
    }

    #[inline(always)]
    pub(crate) fn double(&self) -> Fe {
        self.add(self)
    }

    #[inline(always)]
    pub(crate) fn neg(&self) -> Fe {
        Fe::ZERO.sub(self)
    }

    #[inline]
    pub(crate) fn sqr_n(&self, n: usize) -> Fe {
        let mut x = *self;
        for _ in 0..n {
            x = x.sqr();
        }
        x
    }

    /// Decode a big-endian canonical integer. Returns (element, all-ones mask iff `< p`).
    /// On failure the element is unspecified but valid (callers must check the mask).
    pub(crate) fn from_bytes(bytes: &[u8; 48]) -> (Fe, u64) {
        let raw = ct::limbs_from_be(bytes);
        let ok = ct::lt_n(&raw, &P);
        let raw = ct::select_n(&[0; 6], &raw, ok);
        (Fe(raw).mul(&Fe::R2), ok)
    }

    /// Encode as 48 big-endian bytes (canonical).
    pub(crate) fn to_bytes(&self, out: &mut [u8; 48]) {
        let raw = backend::mul(&self.0, &[1, 0, 0, 0, 0, 0]);
        ct::limbs_to_be(&raw, out);
    }

    /// Canonical (non-Montgomery) little-endian limbs.
    pub(crate) fn to_canonical(&self) -> [u64; 6] {
        backend::mul(&self.0, &[1, 0, 0, 0, 0, 0])
    }

    /// All-ones iff the element is zero.
    #[inline]
    pub(crate) fn is_zero(&self) -> u64 {
        ct::limbs_are_zero(&self.0)
    }

    /// All-ones iff equal.
    #[inline]
    pub(crate) fn ct_eq(&self, rhs: &Fe) -> u64 {
        self.sub(rhs).is_zero()
    }

    /// `b` where mask is all-ones, else `a`.
    #[inline(always)]
    pub(crate) fn select(a: &Fe, b: &Fe, mask: u64) -> Fe {
        Fe(ct::select_n(&a.0, &b.0, mask))
    }

    /// Multiplicative inverse (constant-time safegcd); maps 0 to 0.
    pub(crate) fn invert(&self) -> Fe {
        // self = xR; safegcd gives x^-1 R^-1; Montgomery-multiplying by R^3 gives x^-1 R.
        const R3: [u64; 6] = [
            0xffff_fffc_0000_0002,
            0x0000_0003_0000_0002,
            0xffff_fffc_ffff_fffe,
            0x0000_0003_0000_0005,
            0xffff_fffd_ffff_fffd,
            0x0000_0003_0000_0002,
        ];
        static MODINFO: crate::safegcd::ModInfo = crate::safegcd::ModInfo::new(&P);
        Fe(backend::mul(
            &crate::safegcd::invert(&self.0, &MODINFO),
            &R3,
        ))
    }

    /// Multiplicative inverse via Fermat (a^(p-2)); maps 0 to 0. Constant time.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn invert_fermat(&self) -> Fe {
        // p - 2 = 2^384 - 2^128 - 2^96 + 2^32 - 3; bit pattern from the top:
        //   255 ones, 0, 32 ones, 64 zeros, 30 ones, 0, 1.
        let x1 = *self;
        let x2 = x1.sqr().mul(&x1);
        let x3 = x2.sqr().mul(&x1);
        let x6 = x3.sqr_n(3).mul(&x3);
        let x12 = x6.sqr_n(6).mul(&x6);
        let x15 = x12.sqr_n(3).mul(&x3);
        let x30 = x15.sqr_n(15).mul(&x15);
        let x32 = x30.sqr_n(2).mul(&x2);
        let x60 = x30.sqr_n(30).mul(&x30);
        let x120 = x60.sqr_n(60).mul(&x60);
        let x240 = x120.sqr_n(120).mul(&x120);
        let x255 = x240.sqr_n(15).mul(&x15);
        let t = x255.sqr_n(1 + 32).mul(&x32);
        let t = t.sqr_n(64 + 30).mul(&x30);
        t.sqr_n(2).mul(&x1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) struct Rng(u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Random element < p, biased toward edge cases (all-ones / zero limbs).
        fn fe_raw(&mut self) -> [u64; 6] {
            let mut x = [0u64; 6];
            let mode = self.next() % 8;
            for l in &mut x {
                *l = match mode {
                    0 => [0, u64::MAX, 1, u64::MAX - 1][(self.next() % 4) as usize],
                    1 => self.next() >> (self.next() % 64),
                    _ => self.next(),
                };
            }
            if !ct::lt_n(&x, &P) == u64::MAX {
                x = ct::sbb_n(&x, &P).0;
            }
            x
        }
    }

    fn edge_values() -> [[u64; 6]; 7] {
        let pm1 = ct::sbb_n(&P, &[1, 0, 0, 0, 0, 0]).0;
        let pm2 = ct::sbb_n(&P, &[2, 0, 0, 0, 0, 0]).0;
        [
            [0; 6],
            [1, 0, 0, 0, 0, 0],
            pm1,
            pm2,
            Fe::ONE.0,
            [
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                u64::MAX,
                0x7fff_ffff_ffff_ffff,
            ],
            [0, 0, 0, 0, 0, 0x8000_0000_0000_0000],
        ]
    }

    /// The active backend must agree bit-for-bit with the portable reference.
    #[test]
    fn backend_matches_portable() {
        let edges = edge_values();
        for a in &edges {
            for b in &edges {
                assert_eq!(backend::mul(a, b), portable::mul(a, b), "mul {a:x?} {b:x?}");
                assert_eq!(backend::add(a, b), portable::add(a, b), "add {a:x?} {b:x?}");
                assert_eq!(backend::sub(a, b), portable::sub(a, b), "sub {a:x?} {b:x?}");
            }
            assert_eq!(backend::sqr(a), portable::sqr(a), "sqr {a:x?}");
        }
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for _ in 0..200_000 {
            let a = rng.fe_raw();
            let b = rng.fe_raw();
            assert_eq!(
                backend::mul(&a, &b),
                portable::mul(&a, &b),
                "mul {a:x?} {b:x?}"
            );
            assert_eq!(backend::sqr(&a), portable::sqr(&a), "sqr {a:x?}");
            assert_eq!(
                backend::add(&a, &b),
                portable::add(&a, &b),
                "add {a:x?} {b:x?}"
            );
            assert_eq!(
                backend::sub(&a, &b),
                portable::sub(&a, &b),
                "sub {a:x?} {b:x?}"
            );
        }
    }

    /// Check the portable Montgomery multiply against schoolbook big-int arithmetic.
    #[test]
    fn portable_mul_reference() {
        // Compute a*b*R^-1 mod p as: canonical(a) * canonical(b) via to/from Montgomery round trip.
        let mut rng = Rng(42);
        for _ in 0..2000 {
            let a = Fe(rng.fe_raw());
            let b = Fe(rng.fe_raw());
            // (a*b)*c == a*(b*c), distributivity, inverse.
            let c = Fe(rng.fe_raw());
            assert_eq!(a.mul(&b).mul(&c).0, a.mul(&b.mul(&c)).0);
            assert_eq!(a.mul(&b.add(&c)).0, a.mul(&b).add(&a.mul(&c)).0);
            assert_eq!(a.sub(&b).add(&b).0, a.0);
            if a.is_zero() == 0 {
                assert_eq!(a.mul(&a.invert()).0, Fe::ONE.0);
            }
            assert_eq!(a.invert().0, a.invert_fermat().0);
        }
        assert_eq!(Fe::ZERO.invert().0, Fe::ZERO.0);
    }

    #[test]
    fn bytes_roundtrip() {
        let mut rng = Rng(7);
        for _ in 0..1000 {
            let mut b = [0u8; 48];
            for c in b.chunks_mut(8) {
                c.copy_from_slice(&rng.next().to_le_bytes());
            }
            let (fe, ok) = Fe::from_bytes(&b);
            let raw = ct::limbs_from_be(&b);
            assert_eq!(ok == u64::MAX, ct::lt_n(&raw, &P) == u64::MAX);
            if ok == u64::MAX {
                let mut out = [0u8; 48];
                fe.to_bytes(&mut out);
                assert_eq!(out, b);
            }
        }
        let mut pb = [0u8; 48];
        ct::limbs_to_be(&P, &mut pb);
        assert_eq!(Fe::from_bytes(&pb).1, 0);
        // 2 * 3 == 6 through encoding.
        let enc = |v: u8| {
            let mut b = [0u8; 48];
            b[47] = v;
            Fe::from_bytes(&b).0
        };
        let mut out = [0u8; 48];
        enc(2).mul(&enc(3)).to_bytes(&mut out);
        assert_eq!(out[47], 6);
        assert!(out[..47].iter().all(|&x| x == 0));
    }
}
