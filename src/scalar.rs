//! Arithmetic modulo the group order n (Montgomery form, R = 2^384) and scalar recodings.

use crate::ct;
use crate::field::portable::{add_generic, mont_mul_generic, sub_generic};
use crate::safegcd::{self, ModInfo};

pub(crate) const N: [u64; 6] = [
    0xecec_196a_ccc5_2973,
    0x581a_0db2_48b0_a77a,
    0xc763_4d81_f437_2ddf,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
];
/// -n^-1 mod 2^64.
const N_INV: u64 = 0x6ed4_6089_e88f_dc45;
/// R^2 mod n.
const R2: [u64; 6] = [
    0x2d31_9b24_19b4_09a9,
    0xff3d_81e5_df1a_a419,
    0xbc3e_483a_fcb8_2947,
    0xd40d_4917_4aab_1cc5,
    0x3fb0_5b7a_2826_6895,
    0x0c84_ee01_2b39_bf21,
];
/// 2^384 - n.
const C_N: [u64; 3] = [
    0x1313_e695_333a_d68d,
    0xa7e5_f24d_b74f_5885,
    0x389c_b27e_0bc8_d220,
];

/// A scalar in Montgomery form, fully reduced.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Scalar(pub(crate) [u64; 6]);

impl Scalar {
    #[inline]
    pub(crate) fn mul(&self, rhs: &Scalar) -> Scalar {
        Scalar(mont_mul_generic(&self.0, &rhs.0, &N, N_INV))
    }
    #[cfg(test)]
    pub(crate) fn sqr(&self) -> Scalar {
        self.mul(self)
    }
    #[inline]
    pub(crate) fn add(&self, rhs: &Scalar) -> Scalar {
        Scalar(add_generic(&self.0, &rhs.0, &N))
    }

    /// From canonical little-endian limbs (`< n`).
    #[inline]
    pub(crate) fn from_canonical(limbs: &[u64; 6]) -> Scalar {
        Scalar(mont_mul_generic(limbs, &R2, &N, N_INV))
    }

    /// Canonical little-endian limbs.
    #[inline]
    pub(crate) fn to_canonical(&self) -> [u64; 6] {
        mont_mul_generic(&self.0, &[1, 0, 0, 0, 0, 0], &N, N_INV)
    }

    /// All-ones iff zero.
    #[allow(dead_code)]
    pub(crate) fn is_zero(&self) -> u64 {
        ct::limbs_are_zero(&self.0)
    }

    /// Inverse (constant-time safegcd); maps 0 to 0.
    pub(crate) fn invert(&self) -> Scalar {
        // self = xR; safegcd gives (xR)^-1 = x^-1 R^-1; Montgomery-multiplying by R^3
        // yields x^-1 R, the Montgomery form of x^-1.
        const R3: [u64; 6] = [
            0x302a_6faf_377c_7677,
            0x2a70_cb61_d268_94bc,
            0x0c27_ddb8_ba8d_c4ba,
            0x5dbd_3f41_edb4_8eb6,
            0x16d0_8167_9522_617b,
            0xd558_bfbc_b33c_33c6,
        ];
        static MODINFO: ModInfo = ModInfo::new(&N);
        let inv = safegcd::invert(&self.0, &MODINFO);
        Scalar(mont_mul_generic(&inv, &R3, &N, N_INV))
    }

    /// Fermat inversion, kept as an independent cross-check for tests.
    #[cfg(test)]
    pub(crate) fn invert_fermat(&self) -> Scalar {
        // n - 2, little-endian limbs.
        const E: [u64; 6] = [
            0xecec_196a_ccc5_2971,
            0x581a_0db2_48b0_a77a,
            0xc763_4d81_f437_2ddf,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
        ];
        // Precompute x^0..x^15.
        let mut pow = [Scalar::from_canonical(&[1, 0, 0, 0, 0, 0]); 16];
        pow[1] = *self;
        for i in 2..16 {
            pow[i] = pow[i - 1].mul(self);
        }
        let mut acc = pow[0];
        for nib in (0..96).rev() {
            if nib != 95 {
                acc = acc.sqr().sqr().sqr().sqr();
            }
            let d = ((E[nib / 16] >> ((nib % 16) * 4)) & 0xf) as usize;
            if d != 0 {
                acc = acc.mul(&pow[d]);
            }
        }
        acc
    }
}

/// Canonical limbs reduced mod n from any 384-bit value (2^384 < 2n, one subtraction).
#[inline]
pub(crate) fn reduce384(limbs: &[u64; 6]) -> [u64; 6] {
    let (d, borrow) = ct::sbb_n(limbs, &N);
    ct::select_n(&d, limbs, ct::from_bit(borrow))
}

/// Decode a big-endian scalar, returning (limbs, all-ones mask iff `0 < x < n`).
pub(crate) fn decode_nonzero(bytes: &[u8; 48]) -> ([u64; 6], u64) {
    let x = ct::limbs_from_be(bytes);
    let ok = ct::lt_n(&x, &N) & !ct::limbs_are_zero(&x);
    (x, ok)
}

/// Map 64 uniformly random bytes to a scalar in [1, n-1] with bias < 2^-190:
/// `(x mod (n-1)) + 1` (FIPS 186-5 A.2.1 / A.3.1 "extra random bits"). Constant time.
pub(crate) fn from_wide_nonzero(bytes: &[u8; 64]) -> [u64; 6] {
    // m = n - 1, c = 2^384 - m = C_N + 1.
    let mut m = N;
    m[0] -= 1;
    let c = [C_N[0] + 1, C_N[1], C_N[2]];
    let mut lo = [0u64; 6];
    for (i, l) in lo.iter_mut().enumerate() {
        *l = u64::from_be_bytes(bytes[64 - 8 * (i + 1)..64 - 8 * i].try_into().unwrap());
    }
    let hi = [
        u64::from_be_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
    ];
    // x = hi*2^384 + lo == hi*c + lo (mod m). hi*c < 2^319, so t < 2^384 + 2^319 < 2m.
    let mut t = [0u64; 7];
    t[..6].copy_from_slice(&lo);
    for (i, &h) in hi.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &cj) in c.iter().enumerate() {
            let v = (h as u128) * (cj as u128) + t[i + j] as u128 + carry;
            t[i + j] = v as u64;
            carry = v >> 64;
        }
        let mut k = i + 3;
        while k < 7 {
            let v = t[k] as u128 + carry;
            t[k] = v as u64;
            carry = v >> 64;
            k += 1;
        }
    }
    let m7 = [m[0], m[1], m[2], m[3], m[4], m[5], 0];
    let (d, borrow) = ct::sbb_n(&t, &m7);
    let r = ct::select_n(&d, &t, ct::from_bit(borrow));
    let r6 = [r[0], r[1], r[2], r[3], r[4], r[5]];
    // + 1 (cannot overflow: r6 < n - 1).
    ct::adc_n(&r6, &[1, 0, 0, 0, 0, 0]).0
}

/// Conditionally replace `k` by `n - k` so the result is odd. Returns (k', negated mask).
/// Requires `0 < k < n`.
pub(crate) fn make_odd(k: &[u64; 6]) -> ([u64; 6], u64) {
    let neg = ct::sbb_n(&N, k).0;
    let even = ct::from_bit(!k[0] & 1);
    (ct::select_n(k, &neg, even), even)
}

/// Number of signed width-5 digits for a 384-bit odd scalar.
pub(crate) const DIGITS: usize = 77;

/// Regular signed recoding (Joye–Tunstall) of an odd `k < 2^384` into 77 odd digits in
/// [-31, 31] with `k = sum d_i 32^i`; the top digit is positive. Constant time.
pub(crate) fn recode_odd_w5(k: &[u64; 6]) -> [i8; DIGITS] {
    let mut t = [k[0], k[1], k[2], k[3], k[4], k[5], 0u64];
    let mut out = [0i8; DIGITS];
    for d in out.iter_mut().take(DIGITS - 1) {
        // digit = (t mod 64) - 32, odd since t is odd.
        let digit = (t[0] & 63) as i64 - 32;
        *d = digit as i8;
        // t = (t - digit) >> 5. t - digit = t - (t mod 64) + 32: clear the low 6 bits, add 32.
        t[0] = (t[0] & !63) | 32;
        for i in 0..6 {
            t[i] = (t[i] >> 5) | (t[i + 1] << 59);
        }
        t[6] >>= 5;
    }
    out[DIGITS - 1] = t[0] as i8;
    out
}

/// Width-w NAF of a (public) scalar; `out[i]` is the coefficient of 2^i. Variable time.
/// `out` must have at least `bits + 1` entries. Returns the index of the highest nonzero digit + 1.
pub(crate) fn wnaf_vartime(k: &[u64; 6], w: u32, out: &mut [i8]) -> usize {
    let mut t = [k[0], k[1], k[2], k[3], k[4], k[5], 0u64];
    let window = 1i64 << w;
    let half = window >> 1;
    let mut i = 0;
    let mut top = 0;
    out.iter_mut().for_each(|d| *d = 0);
    while t.iter().any(|&l| l != 0) {
        if t[0] & 1 == 1 {
            let mut d = (t[0] & (window as u64 - 1)) as i64;
            if d >= half {
                d -= window;
            }
            out[i] = d as i8;
            top = i + 1;
            // t -= d
            let (sub, neg) = if d >= 0 {
                (d as u64, false)
            } else {
                ((-d) as u64, true)
            };
            let mut carry = sub as u128;
            for l in t.iter_mut() {
                if carry == 0 {
                    break;
                }
                if neg {
                    let v = *l as u128 + carry;
                    *l = v as u64;
                    carry = v >> 64;
                } else {
                    let (v, b) = l.overflowing_sub(carry as u64);
                    *l = v;
                    carry = b as u128;
                }
            }
        }
        for j in 0..6 {
            t[j] = (t[j] >> 1) | (t[j + 1] << 63);
        }
        t[6] >>= 1;
        i += 1;
    }
    top
}

#[allow(dead_code)]
pub(crate) fn sub(a: &Scalar, b: &Scalar) -> Scalar {
    Scalar(sub_generic(&a.0, &b.0, &N))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from_u64(v: u64) -> Scalar {
        Scalar::from_canonical(&[v, 0, 0, 0, 0, 0])
    }

    #[test]
    fn safegcd_matches_fermat() {
        let mut s = 0x0123_4567_89ab_cdefu64;
        let nm1 = ct::sbb_n(&N, &[1, 0, 0, 0, 0, 0]).0;
        let mut cases = vec![
            [1, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0],
            nm1,
            [0, 0, 0, 0, 0, 1 << 63],
        ];
        for _ in 0..2000 {
            let mut k = [0u64; 6];
            for l in &mut k {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *l = s;
            }
            cases.push(reduce384(&k));
        }
        for k in cases {
            let x = Scalar::from_canonical(&k);
            assert_eq!(x.invert().0, x.invert_fermat().0, "k = {k:x?}");
        }
        assert_eq!(Scalar::default().invert().0, [0; 6]);
        // Also exercise the field modulus.
        let mi = ModInfo::new(&crate::field::P);
        for v in [1u64, 2, 3, 0xffff_ffff] {
            let x = crate::field::Fe::from_bytes(&{
                let mut b = [0u8; 48];
                b[40..].copy_from_slice(&v.to_be_bytes());
                b
            })
            .0;
            let inv = safegcd::invert(&x.to_canonical(), &mi);
            let mut b = [0u8; 48];
            ct::limbs_to_be(&inv, &mut b);
            let invf = crate::field::Fe::from_bytes(&b).0;
            assert_eq!(x.mul(&invf).0, crate::field::Fe::ONE.0);
        }
    }

    #[test]
    fn invert_and_mul() {
        for v in [1u64, 2, 3, 12345, u64::MAX] {
            let x = from_u64(v);
            assert_eq!(x.mul(&x.invert()).to_canonical(), [1, 0, 0, 0, 0, 0]);
        }
        let nm1 = ct::sbb_n(&N, &[1, 0, 0, 0, 0, 0]).0;
        let x = Scalar::from_canonical(&nm1);
        assert_eq!(x.mul(&x).to_canonical(), [1, 0, 0, 0, 0, 0]); // (-1)^2
        assert_eq!(x.invert().to_canonical(), nm1);
    }

    #[test]
    fn recoding_reconstructs() {
        let check = |k: [u64; 6]| {
            let d = recode_odd_w5(&k);
            assert!(d[DIGITS - 1] > 0);
            // Horner in 7 limbs, signed digits.
            let mut acc = [0i128; 8];
            for &di in d.iter().rev() {
                // acc = acc*32 + di, with 64-bit limbs kept in i128 to absorb carries.
                let mut carry = di as i128;
                for l in acc.iter_mut() {
                    let v = *l * 32 + carry;
                    *l = v.rem_euclid(1 << 64);
                    carry = v.div_euclid(1 << 64);
                }
                assert_eq!(carry, 0);
                assert!(di % 2 != 0 && (-31..=31).contains(&di));
            }
            let got: [u64; 6] = core::array::from_fn(|i| acc[i] as u64);
            assert_eq!(got, k);
            assert_eq!(acc[6], 0);
        };
        check([1, 0, 0, 0, 0, 0]);
        check(make_odd(&[2, 0, 0, 0, 0, 0]).0);
        check(ct::sbb_n(&N, &[2, 0, 0, 0, 0, 0]).0);
        check([u64::MAX; 6]);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..500 {
            let mut k = [0u64; 6];
            for l in &mut k {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *l = s;
            }
            k[0] |= 1;
            check(k);
        }
    }

    #[test]
    fn wnaf_reconstructs() {
        let mut s = 0x1234_5678u64;
        for w in [5u32, 7] {
            for _ in 0..200 {
                let mut k = [0u64; 6];
                for l in &mut k {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    *l = s;
                }
                let k = reduce384(&k);
                let mut d = [0i8; 385];
                let top = wnaf_vartime(&k, w, &mut d);
                let mut acc = [0i128; 8];
                for &di in d[..top].iter().rev() {
                    let mut carry = di as i128;
                    for l in acc.iter_mut() {
                        let v = *l * 2 + carry;
                        *l = v.rem_euclid(1 << 64);
                        carry = v.div_euclid(1 << 64);
                    }
                }
                let got: [u64; 6] = core::array::from_fn(|i| acc[i] as u64);
                assert_eq!(got, k);
            }
        }
    }

    #[test]
    fn wide_reduction_range() {
        let one = from_wide_nonzero(&[0u8; 64]);
        assert_eq!(one, [1, 0, 0, 0, 0, 0]);
        let x = from_wide_nonzero(&[0xff; 64]);
        assert_eq!(ct::lt_n(&x, &N), u64::MAX);
        assert_eq!(ct::limbs_are_zero(&x), 0);
    }
}
