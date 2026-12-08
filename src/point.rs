//! Group operations on P-384: y^2 = x^3 - 3x + b.
//!
//! * `Proj`     — homogeneous (X:Y:Z), complete Renes–Costello–Batina formulas (a = -3).
//! * `Jacobian` — (X/Z^2, Y/Z^3), fast incomplete formulas, used only where exceptional
//!   cases are provably impossible (constant-time variable-base ladder) or are handled
//!   explicitly by branching on public data (`*_vartime`).
//! * `Affine`   — normalized points (table entries, encodings). Never the identity.

use crate::ct;
use crate::field::Fe;
use crate::scalar::{self, DIGITS};
use crate::tables::{G_COMB, G_ODD, G192_ODD};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Affine {
    pub(crate) x: Fe,
    pub(crate) y: Fe,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Proj {
    pub(crate) x: Fe,
    pub(crate) y: Fe,
    pub(crate) z: Fe,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Jacobian {
    pub(crate) x: Fe,
    pub(crate) y: Fe,
    pub(crate) z: Fe,
}

impl Affine {
    /// Decode an uncompressed SEC1 point and validate it (canonical coordinates, on curve).
    /// Returns None for any invalid encoding. Variable time (public input).
    pub(crate) fn decode(bytes: &[u8; 97]) -> Option<Affine> {
        if bytes[0] != 0x04 {
            return None;
        }
        let (x, okx) = Fe::from_bytes(bytes[1..49].try_into().unwrap());
        let (y, oky) = Fe::from_bytes(bytes[49..97].try_into().unwrap());
        if okx & oky != u64::MAX {
            return None;
        }
        let p = Affine { x, y };
        if p.is_on_curve() != u64::MAX {
            return None;
        }
        Some(p)
    }

    pub(crate) fn encode(&self, out: &mut [u8; 97]) {
        out[0] = 0x04;
        self.x.to_bytes((&mut out[1..49]).try_into().unwrap());
        self.y.to_bytes((&mut out[49..97]).try_into().unwrap());
    }

    /// All-ones iff y^2 == x^3 - 3x + b.
    pub(crate) fn is_on_curve(&self) -> u64 {
        let x2 = self.x.sqr();
        let rhs = x2
            .mul(&self.x)
            .sub(&self.x.double().add(&self.x))
            .add(&Fe::B);
        self.y.sqr().ct_eq(&rhs)
    }

    #[inline(always)]
    fn neg_if(&self, mask: u64) -> Affine {
        Affine {
            x: self.x,
            y: Fe::select(&self.y, &self.y.neg(), mask),
        }
    }

    /// Constant-time lookup of `table[idx]` (idx public range, secret value).
    #[inline(always)]
    fn ct_lookup(table: &[Affine; 16], idx: u64) -> Affine {
        let mut r = Affine::default();
        for (i, e) in table.iter().enumerate() {
            let m = ct::eq(i as u64, idx);
            r.x = Fe::select(&r.x, &e.x, m);
            r.y = Fe::select(&r.y, &e.y, m);
        }
        r
    }
}

impl Proj {
    pub(crate) const IDENTITY: Proj = Proj {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ZERO,
    };

    /// Complete addition (RCB 2015, Algorithm 4, a = -3).
    pub(crate) fn add(&self, q: &Proj) -> Proj {
        let (x1, y1, z1) = (&self.x, &self.y, &self.z);
        let (x2, y2, z2) = (&q.x, &q.y, &q.z);
        let mut t0 = x1.mul(x2);
        let mut t1 = y1.mul(y2);
        let mut t2 = z1.mul(z2);
        let mut t3 = x1.add(y1);
        let mut t4 = x2.add(y2);
        t3 = t3.mul(&t4);
        t4 = t0.add(&t1);
        t3 = t3.sub(&t4);
        t4 = y1.add(z1);
        let mut x3 = y2.add(z2);
        t4 = t4.mul(&x3);
        x3 = t1.add(&t2);
        t4 = t4.sub(&x3);
        x3 = x1.add(z1);
        let mut y3 = x2.add(z2);
        x3 = x3.mul(&y3);
        y3 = t0.add(&t2);
        y3 = x3.sub(&y3);
        let mut z3 = Fe::B.mul(&t2);
        x3 = y3.sub(&z3);
        z3 = x3.double();
        x3 = x3.add(&z3);
        z3 = t1.sub(&x3);
        x3 = t1.add(&x3);
        y3 = Fe::B.mul(&y3);
        t1 = t2.double();
        t2 = t1.add(&t2);
        y3 = y3.sub(&t2);
        y3 = y3.sub(&t0);
        t1 = y3.double();
        y3 = t1.add(&y3);
        t1 = t0.double();
        t0 = t1.add(&t0);
        t0 = t0.sub(&t2);
        t1 = t4.mul(&y3);
        t2 = t0.mul(&y3);
        y3 = x3.mul(&z3);
        y3 = y3.add(&t2);
        x3 = t3.mul(&x3);
        x3 = x3.sub(&t1);
        z3 = t4.mul(&z3);
        t1 = t3.mul(&t0);
        z3 = z3.add(&t1);
        Proj {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Complete mixed addition with an affine point (RCB 2015, Algorithm 5, a = -3).
    /// `self` may be the identity; `q` never is.
    pub(crate) fn add_affine(&self, q: &Affine) -> Proj {
        let (x1, y1, z1) = (&self.x, &self.y, &self.z);
        let (x2, y2) = (&q.x, &q.y);
        let mut t0 = x1.mul(x2);
        let mut t1 = y1.mul(y2);
        let mut t3 = x2.add(y2);
        let mut t4 = x1.add(y1);
        t3 = t3.mul(&t4);
        t4 = t0.add(&t1);
        t3 = t3.sub(&t4);
        t4 = y2.mul(z1);
        t4 = t4.add(y1);
        let mut y3 = x2.mul(z1);
        y3 = y3.add(x1);
        let mut z3 = Fe::B.mul(z1);
        let mut x3 = y3.sub(&z3);
        z3 = x3.double();
        x3 = x3.add(&z3);
        z3 = t1.sub(&x3);
        x3 = t1.add(&x3);
        y3 = Fe::B.mul(&y3);
        t1 = z1.double();
        let t2 = t1.add(z1);
        y3 = y3.sub(&t2);
        y3 = y3.sub(&t0);
        t1 = y3.double();
        y3 = t1.add(&y3);
        t1 = t0.double();
        t0 = t1.add(&t0);
        t0 = t0.sub(&t2);
        t1 = t4.mul(&y3);
        let t2 = t0.mul(&y3);
        y3 = x3.mul(&z3);
        y3 = y3.add(&t2);
        x3 = t3.mul(&x3);
        x3 = x3.sub(&t1);
        z3 = t4.mul(&z3);
        t1 = t3.mul(&t0);
        z3 = z3.add(&t1);
        Proj {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Complete doubling (RCB 2015, Algorithm 6, a = -3).
    pub(crate) fn double(&self) -> Proj {
        let (x, y, z) = (&self.x, &self.y, &self.z);
        let mut t0 = x.sqr();
        let t1 = y.sqr();
        let mut t2 = z.sqr();
        let mut t3 = x.mul(y);
        t3 = t3.double();
        let mut z3 = x.mul(z);
        z3 = z3.double();
        let mut y3 = Fe::B.mul(&t2);
        y3 = y3.sub(&z3);
        let mut x3 = y3.double();
        y3 = x3.add(&y3);
        x3 = t1.sub(&y3);
        y3 = t1.add(&y3);
        y3 = x3.mul(&y3);
        x3 = x3.mul(&t3);
        t3 = t2.double();
        t2 = t2.add(&t3);
        z3 = Fe::B.mul(&z3);
        z3 = z3.sub(&t2);
        z3 = z3.sub(&t0);
        t3 = z3.double();
        z3 = z3.add(&t3);
        t3 = t0.double();
        t0 = t3.add(&t0);
        t0 = t0.sub(&t2);
        t0 = t0.mul(&z3);
        y3 = y3.add(&t0);
        t0 = y.mul(z);
        t0 = t0.double();
        z3 = t0.mul(&z3);
        x3 = x3.sub(&z3);
        z3 = t0.mul(&t1);
        z3 = z3.double().double();
        Proj {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    #[inline(always)]
    pub(crate) fn neg_if(&self, mask: u64) -> Proj {
        Proj {
            x: self.x,
            y: Fe::select(&self.y, &self.y.neg(), mask),
            z: self.z,
        }
    }

    /// Normalize. Returns (affine, all-ones mask iff the point is NOT the identity).
    pub(crate) fn to_affine(&self) -> (Affine, u64) {
        let zi = self.z.invert();
        (
            Affine {
                x: self.x.mul(&zi),
                y: self.y.mul(&zi),
            },
            !self.z.is_zero(),
        )
    }
}

impl From<&Affine> for Jacobian {
    fn from(p: &Affine) -> Jacobian {
        Jacobian {
            x: p.x,
            y: p.y,
            z: Fe::ONE,
        }
    }
}

impl Jacobian {
    const IDENTITY: Jacobian = Jacobian {
        x: Fe::ONE,
        y: Fe::ONE,
        z: Fe::ZERO,
    };

    /// Doubling, dbl-2001-b (a = -3): 3M + 5S. Correct for every input, including identity.
    #[inline]
    pub(crate) fn double(&self) -> Jacobian {
        let delta = self.z.sqr();
        let gamma = self.y.sqr();
        let beta = self.x.mul(&gamma);
        let t = self.x.sub(&delta).mul(&self.x.add(&delta));
        let alpha = t.double().add(&t);
        let beta4 = beta.double().double();
        let x3 = alpha.sqr().sub(&beta4.double());
        let z3 = self.y.add(&self.z).sqr().sub(&gamma).sub(&delta);
        let g2 = gamma.sqr();
        let y3 = alpha
            .mul(&beta4.sub(&x3))
            .sub(&g2.double().double().double());
        Jacobian {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Addition, add-2007-bl: 11M + 5S. Requires self != ±q and neither is the identity.
    #[inline]
    fn add_unchecked(&self, q: &Jacobian) -> Jacobian {
        let z1z1 = self.z.sqr();
        let z2z2 = q.z.sqr();
        let u1 = self.x.mul(&z2z2);
        let u2 = q.x.mul(&z1z1);
        let s1 = self.y.mul(&q.z).mul(&z2z2);
        let s2 = q.y.mul(&self.z).mul(&z1z1);
        let h = u2.sub(&u1);
        let i = h.double().sqr();
        let j = h.mul(&i);
        let r = s2.sub(&s1).double();
        let v = u1.mul(&i);
        let x3 = r.sqr().sub(&j).sub(&v.double());
        let y3 = r.mul(&v.sub(&x3)).sub(&s1.mul(&j).double());
        let z3 = self.z.add(&q.z).sqr().sub(&z1z1).sub(&z2z2).mul(&h);
        Jacobian {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Mixed addition, madd-2007-bl: 7M + 4S. Requires self != ±q, self not identity.
    #[inline]
    fn add_affine_unchecked(&self, q: &Affine) -> Jacobian {
        let z1z1 = self.z.sqr();
        let u2 = q.x.mul(&z1z1);
        let s2 = q.y.mul(&self.z).mul(&z1z1);
        let h = u2.sub(&self.x);
        let hh = h.sqr();
        let i = hh.double().double();
        let j = h.mul(&i);
        let r = s2.sub(&self.y).double();
        let v = self.x.mul(&i);
        let x3 = r.sqr().sub(&j).sub(&v.double());
        let y3 = r.mul(&v.sub(&x3)).sub(&self.y.mul(&j).double());
        let z3 = self.z.add(&h).sqr().sub(&z1z1).sub(&hh);
        Jacobian {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    fn is_identity_vartime(&self) -> bool {
        self.z.is_zero() == u64::MAX
    }

    /// General addition handling all cases by branching. Variable time: public data only.
    fn add_vartime(&self, q: &Jacobian) -> Jacobian {
        if self.is_identity_vartime() {
            return *q;
        }
        if q.is_identity_vartime() {
            return *self;
        }
        let z1z1 = self.z.sqr();
        let z2z2 = q.z.sqr();
        let u1 = self.x.mul(&z2z2);
        let u2 = q.x.mul(&z1z1);
        if u1.ct_eq(&u2) == u64::MAX {
            let s1 = self.y.mul(&q.z).mul(&z2z2);
            let s2 = q.y.mul(&self.z).mul(&z1z1);
            return if s1.ct_eq(&s2) == u64::MAX {
                self.double()
            } else {
                Jacobian::IDENTITY
            };
        }
        self.add_unchecked(q)
    }

    /// Mixed addition handling all cases by branching. Variable time: public data only.
    fn add_affine_vartime(&self, q: &Affine) -> Jacobian {
        if self.is_identity_vartime() {
            return Jacobian::from(q);
        }
        let z1z1 = self.z.sqr();
        let u2 = q.x.mul(&z1z1);
        if u2.ct_eq(&self.x) == u64::MAX {
            let s2 = q.y.mul(&self.z).mul(&z1z1);
            return if s2.ct_eq(&self.y) == u64::MAX {
                self.double()
            } else {
                Jacobian::IDENTITY
            };
        }
        self.add_affine_unchecked(q)
    }

    fn neg(&self) -> Jacobian {
        Jacobian {
            x: self.x,
            y: self.y.neg(),
            z: self.z,
        }
    }

    /// Homogeneous projective equivalent: (X*Z, Y, Z^3).
    #[inline]
    fn to_proj(self) -> Proj {
        let z2 = self.z.sqr();
        Proj {
            x: self.x.mul(&self.z),
            y: self.y,
            z: z2.mul(&self.z),
        }
    }

    /// Constant-time lookup of `table[idx]`.
    #[inline(always)]
    fn ct_lookup(table: &[Jacobian; 16], idx: u64) -> Jacobian {
        let mut r = table[0];
        for (i, e) in table.iter().enumerate().skip(1) {
            let m = ct::eq(i as u64, idx);
            r.x = Fe::select(&r.x, &e.x, m);
            r.y = Fe::select(&r.y, &e.y, m);
            r.z = Fe::select(&r.z, &e.z, m);
        }
        r
    }
}

/// Split a signed odd digit into (table index (|d|-1)/2, negative mask). Constant time.
#[inline(always)]
fn digit_parts(d: i8) -> (u64, u64) {
    let d = d as i64 as u64;
    let neg = ct::from_bit(d >> 63);
    let abs = (d ^ neg).wrapping_sub(neg);
    (abs >> 1, neg)
}

/// Constant-time k*G for secret `k` in [1, n-1] (canonical limbs).
/// Comb over the precomputed table: 77 complete mixed additions + 15 complete doublings.
pub(crate) fn mul_base(k: &[u64; 6]) -> Proj {
    let (k_odd, negated) = scalar::make_odd(k);
    let digits = scalar::recode_odd_w5(&k_odd);
    let mut acc = Proj::IDENTITY;
    for b in (0..4).rev() {
        if b != 3 {
            for _ in 0..5 {
                acc = acc.double();
            }
        }
        let mut i = b;
        let mut a = 0;
        while i < DIGITS {
            let (idx, neg) = digit_parts(digits[i]);
            let pt = Affine::ct_lookup(&G_COMB[a], idx).neg_if(neg);
            acc = acc.add_affine(&pt);
            i += 4;
            a += 1;
        }
    }
    acc.neg_if(negated)
}

/// Constant-time k*P for secret `k` in [1, n-1] and a validated point `p`.
pub(crate) fn mul_var(p: &Affine, k: &[u64; 6]) -> Proj {
    let (k_odd, negated) = scalar::make_odd(k);
    let digits = scalar::recode_odd_w5(&k_odd);

    // Odd multiples P, 3P, ..., 31P. (2j+1)P + 2P never hits an exceptional case.
    let mut table = [Jacobian::from(p); 16];
    let p2 = table[0].double();
    for j in 1..16 {
        table[j] = table[j - 1].add_unchecked(&p2);
    }

    // Prefix values k_i = sum_{j>=i} d_j 32^(j-i) satisfy 1 <= k_i < n/32 for i >= 1, so
    // 32*k_{i+1} != ±d_i and the incomplete Jacobian addition is exact. Only the final
    // addition (i = 0) could be exceptional; it uses complete projective formulas.
    let (idx, _) = digit_parts(digits[DIGITS - 1]);
    let mut acc = Jacobian::ct_lookup(&table, idx);
    for i in (1..DIGITS - 1).rev() {
        for _ in 0..5 {
            acc = acc.double();
        }
        let (idx, neg) = digit_parts(digits[i]);
        let mut pt = Jacobian::ct_lookup(&table, idx);
        pt.y = Fe::select(&pt.y, &pt.y.neg(), neg);
        acc = acc.add_unchecked(&pt);
    }
    for _ in 0..5 {
        acc = acc.double();
    }
    let (idx, neg) = digit_parts(digits[0]);
    let pt = Jacobian::ct_lookup(&table, idx).to_proj().neg_if(neg);
    acc.to_proj().add(&pt).neg_if(negated)
}

/// Odd multiples of a public point for wNAF, in affine form (cached verifying keys).
pub(crate) fn odd_multiples_affine<const M: usize>(p: &Affine) -> [Affine; M] {
    let mut jac = [Jacobian::from(p); M];
    let p2 = jac[0].double();
    for j in 1..M {
        jac[j] = jac[j - 1].add_vartime(&p2);
    }
    // Batch inversion (Montgomery's trick); all Z are non-zero for a non-identity point
    // of prime order > 2M.
    let mut prefix = [Fe::ONE; M];
    let mut acc = Fe::ONE;
    for j in 0..M {
        prefix[j] = acc;
        acc = acc.mul(&jac[j].z);
    }
    let mut inv = acc.invert();
    let mut out = [Affine::default(); M];
    for j in (0..M).rev() {
        let zi = inv.mul(&prefix[j]);
        inv = inv.mul(&jac[j].z);
        let zi2 = zi.sqr();
        out[j] = Affine {
            x: jac[j].x.mul(&zi2),
            y: jac[j].y.mul(&zi2.mul(&zi)),
        };
    }
    out
}

/// 2^192 * P (public point; variable time is fine).
pub(crate) fn mul_pow2_192(p: &Affine) -> Affine {
    let mut j = Jacobian::from(p);
    for _ in 0..192 {
        j = j.double();
    }
    let zi = j.z.invert();
    let zi2 = zi.sqr();
    Affine {
        x: j.x.mul(&zi2),
        y: j.y.mul(&zi2.mul(&zi)),
    }
}

/// Source of odd multiples for one term of a multi-scalar multiplication.
pub(crate) enum OddTable<'a> {
    Affine(&'a [Affine]),
    Jacobian(&'a [Jacobian]),
}

/// One term `digits * table` of a variable-time multi-scalar multiplication.
pub(crate) struct Term<'a> {
    pub(crate) digits: &'a [i8],
    pub(crate) top: usize,
    pub(crate) table: OddTable<'a>,
}

/// Interleaved wNAF multi-scalar multiplication. Variable time: public scalars only.
pub(crate) fn lincomb_vartime(terms: &[Term<'_>]) -> Jacobian {
    let top = terms.iter().map(|t| t.top).max().unwrap_or(0);
    let mut acc = Jacobian::IDENTITY;
    for i in (0..top).rev() {
        if !acc.is_identity_vartime() {
            acc = acc.double();
        }
        for t in terms {
            let d = *t.digits.get(i).unwrap_or(&0);
            if d == 0 {
                continue;
            }
            let idx = (d.unsigned_abs() >> 1) as usize;
            acc = match t.table {
                OddTable::Affine(tab) => {
                    let pt = if d > 0 {
                        tab[idx]
                    } else {
                        Affine {
                            x: tab[idx].x,
                            y: tab[idx].y.neg(),
                        }
                    };
                    acc.add_affine_vartime(&pt)
                }
                OddTable::Jacobian(tab) => {
                    let pt = if d > 0 { tab[idx] } else { tab[idx].neg() };
                    acc.add_vartime(&pt)
                }
            };
        }
    }
    acc
}

/// Odd multiples P, 3P, ..., (2M-1)P in Jacobian form (uncached verification).
pub(crate) fn odd_multiples_jacobian<const M: usize>(p: &Affine) -> [Jacobian; M] {
    let mut t = [Jacobian::from(p); M];
    let p2 = t[0].double();
    for j in 1..M {
        t[j] = t[j - 1].add_vartime(&p2);
    }
    t
}

/// Static tables for u*G in verification.
pub(crate) fn g_odd() -> &'static [Affine; 32] {
    &G_ODD
}
pub(crate) fn g192_odd() -> &'static [Affine; 32] {
    &G192_ODD
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::N;
    use std::vec::Vec;

    fn g() -> Affine {
        G_ODD[0]
    }

    /// Simple, obviously-correct double-and-add over complete formulas.
    fn reference_mul(p: &Affine, k: &[u64; 6]) -> Proj {
        let base = Proj {
            x: p.x,
            y: p.y,
            z: Fe::ONE,
        };
        let mut acc = Proj::IDENTITY;
        for bit in (0..384).rev() {
            acc = acc.double();
            if (k[bit / 64] >> (bit % 64)) & 1 == 1 {
                acc = acc.add(&base);
            }
        }
        acc
    }

    fn same(a: &Proj, b: &Proj) -> bool {
        let (aa, an) = a.to_affine();
        let (ba, bn) = b.to_affine();
        an == bn && (an == 0 || (aa.x.ct_eq(&ba.x) & aa.y.ct_eq(&ba.y)) == u64::MAX)
    }

    fn interesting_scalars() -> Vec<[u64; 6]> {
        let sub = |v: u64| ct::sbb_n(&N, &[v, 0, 0, 0, 0, 0]).0;
        let mut v = vec![
            [1, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0],
            [31, 0, 0, 0, 0, 0],
            [32, 0, 0, 0, 0, 0],
            [33, 0, 0, 0, 0, 0],
            sub(1),
            sub(2),
            sub(3),
            sub(31),
            sub(32),
            sub(33),
            [0, 0, 0, 1 << 63, 0, 0],
            [0, 0, 0, 0, 0, 1 << 63],
        ];
        // Values whose top part is large and digits extreme.
        for i in 0..16u64 {
            v.push(sub(i * 17 + 5));
            v.push(scalar::reduce384(&[
                u64::MAX - i,
                u64::MAX,
                i,
                u64::MAX,
                0,
                1 << (i % 64),
            ]));
        }
        let mut s = 0xdead_beef_cafe_f00du64;
        for _ in 0..24 {
            let mut k = [0u64; 6];
            for l in &mut k {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *l = s;
            }
            let k = scalar::reduce384(&k);
            if ct::limbs_are_zero(&k) == 0 {
                v.push(k);
            }
        }
        v
    }

    #[test]
    fn generator_on_curve_and_order() {
        assert_eq!(g().is_on_curve(), u64::MAX);
        let nm1 = ct::sbb_n(&N, &[1, 0, 0, 0, 0, 0]).0;
        // (n-1)G + G = identity.
        let p = reference_mul(&g(), &nm1).add_affine(&g());
        assert_eq!(p.to_affine().1, 0);
    }

    #[test]
    fn mul_base_matches_reference() {
        for k in interesting_scalars() {
            assert!(same(&mul_base(&k), &reference_mul(&g(), &k)), "k = {k:x?}");
        }
    }

    #[test]
    fn mul_var_matches_reference() {
        let p = mul_base(&[0x1234_5678, 7, 0, 0, 0, 0]).to_affine().0;
        for k in interesting_scalars() {
            assert!(
                same(&mul_var(&g(), &k), &reference_mul(&g(), &k)),
                "G, k = {k:x?}"
            );
            assert!(
                same(&mul_var(&p, &k), &reference_mul(&p, &k)),
                "P, k = {k:x?}"
            );
        }
    }

    #[test]
    fn complete_formulas_edge_cases() {
        let gp = Proj {
            x: g().x,
            y: g().y,
            z: Fe::ONE,
        };
        assert!(same(&gp.add(&gp), &gp.double()));
        assert!(same(&Proj::IDENTITY.add(&gp), &gp));
        assert!(same(&gp.add(&Proj::IDENTITY), &gp));
        assert!(same(&Proj::IDENTITY.add_affine(&g()), &gp));
        assert!(same(&gp.add_affine(&g()), &gp.double()));
        assert_eq!(gp.add(&gp.neg_if(u64::MAX)).to_affine().1, 0);
        assert_eq!(gp.add_affine(&g().neg_if(u64::MAX)).to_affine().1, 0);
        assert_eq!(Proj::IDENTITY.double().to_affine().1, 0);
        // Jacobian <-> Proj consistency.
        let j = Jacobian::from(&g()).double().double();
        assert!(same(&j.to_proj(), &gp.double().double()));
    }

    #[test]
    fn tables_are_correct() {
        // G_COMB[a][j] = (2j+1) 2^(20a) G, G_ODD[j] = (2j+1) G, G192_ODD[j] = (2j+1) 2^192 G.
        // Expected (2j+1) 2^(20a) G = 2^(20a) * ((2j+1) G); 2^(20a) fits in 384 bits.
        for a in 0..20 {
            let bit = 20 * a;
            let mut k = [0u64; 6];
            k[bit / 64] = 1 << (bit % 64);
            for j in 0..16 {
                let base = reference_mul(&g(), &[(2 * j + 1) as u64, 0, 0, 0, 0, 0])
                    .to_affine()
                    .0;
                let e = reference_mul(&base, &k).to_affine().0;
                let t = G_COMB[a][j];
                assert_eq!(
                    (e.x.ct_eq(&t.x) & e.y.ct_eq(&t.y)),
                    u64::MAX,
                    "comb {a} {j}"
                );
            }
        }
        let g192 = mul_pow2_192(&g());
        let odd = odd_multiples_affine::<32>(&g());
        let odd192 = odd_multiples_affine::<32>(&g192);
        for j in 0..32 {
            assert_eq!(
                odd[j].x.ct_eq(&G_ODD[j].x) & odd[j].y.ct_eq(&G_ODD[j].y),
                u64::MAX
            );
            assert_eq!(
                odd192[j].x.ct_eq(&G192_ODD[j].x) & odd192[j].y.ct_eq(&G192_ODD[j].y),
                u64::MAX
            );
        }
    }

    #[test]
    fn lincomb_matches_reference() {
        let q = mul_base(&[99, 1, 0, 0, 0, 0]).to_affine().0;
        let qt = odd_multiples_jacobian::<8>(&q);
        for k in interesting_scalars().iter().take(20) {
            let mut d1 = [0i8; 385];
            let mut d2 = [0i8; 385];
            let t1 = scalar::wnaf_vartime(k, 7, &mut d1);
            let k2 = scalar::reduce384(&[k[5], k[4], k[3], k[2], k[1], k[0]]);
            let t2 = scalar::wnaf_vartime(&k2, 5, &mut d2);
            let r = lincomb_vartime(&[
                Term {
                    digits: &d1,
                    top: t1,
                    table: OddTable::Affine(&G_ODD),
                },
                Term {
                    digits: &d2,
                    top: t2,
                    table: OddTable::Jacobian(&qt),
                },
            ]);
            let expect = reference_mul(&g(), k).add(&reference_mul(&q, &k2));
            assert!(same(&r.to_proj(), &expect));
        }
    }
}
