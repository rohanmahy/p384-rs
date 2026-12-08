//! Portable 64-bit backend (u128 multiply) for Montgomery arithmetic.
//!
//! Every backend module exposes the same four functions on fully-reduced inputs
//! (`< p`, little-endian 64-bit limbs, Montgomery form) and returns fully-reduced outputs:
//! `mul(a, b) = a*b/R`, `sqr(a) = a*a/R`, `add(a, b) = a+b`, `sub(a, b) = a-b` (all mod p).

// Unused items are expected when an arch backend replaces this one; they remain the
// reference for differential tests.
#![allow(dead_code)]

use crate::ct;

pub(crate) const P: [u64; 6] = [
    0x0000_0000_ffff_ffff,
    0xffff_ffff_0000_0000,
    0xffff_ffff_ffff_fffe,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
];
/// -p^-1 mod 2^64.
const P_INV: u64 = 0x0000_0001_0000_0001;

#[inline(always)]
fn mac(acc: u64, a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) * (b as u128) + acc as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 + b as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// Generic CIOS Montgomery multiplication modulo `m` (odd, 6 limbs, `m[5] != 0`).
/// Inputs must be `< m`; output is `< m`. Constant time.
#[inline(always)]
pub(crate) fn mont_mul_generic(a: &[u64; 6], b: &[u64; 6], m: &[u64; 6], m_inv: u64) -> [u64; 6] {
    let mut t = [0u64; 8];
    for i in 0..6 {
        let mut carry = 0;
        for j in 0..6 {
            (t[j], carry) = mac(t[j], a[j], b[i], carry);
        }
        let (s, c) = adc(t[6], carry, 0);
        t[6] = s;
        t[7] = c;

        let u = t[0].wrapping_mul(m_inv);
        let (_, mut carry) = mac(t[0], u, m[0], 0);
        for j in 1..6 {
            (t[j - 1], carry) = mac(t[j], u, m[j], carry);
        }
        let (s, c) = adc(t[6], carry, 0);
        t[5] = s;
        t[6] = t[7] + c;
    }
    let r = [t[0], t[1], t[2], t[3], t[4], t[5]];
    let (d, borrow) = ct::sbb_n(&r, m);
    // Keep r only if it was < m and there is no carry-out word.
    let keep = ct::from_bit(borrow) & ct::is_zero(t[6]);
    ct::select_n(&d, &r, keep)
}

#[inline]
pub(crate) fn mul(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    mont_mul_generic(a, b, &P, P_INV)
}

#[inline]
pub(crate) fn sqr(a: &[u64; 6]) -> [u64; 6] {
    mont_mul_generic(a, a, &P, P_INV)
}

/// Modular addition for any 6-limb modulus with `a, b < m`.
#[inline(always)]
pub(crate) fn add_generic(a: &[u64; 6], b: &[u64; 6], m: &[u64; 6]) -> [u64; 6] {
    let (s, carry) = ct::adc_n(a, b);
    let (d, borrow) = ct::sbb_n(&s, m);
    // Use s iff (carry, s) < m, i.e. the subtraction borrowed and there was no carry.
    let keep = ct::from_bit(borrow & !carry);
    ct::select_n(&d, &s, keep)
}

/// Modular subtraction for any 6-limb modulus with `a, b < m`.
#[inline(always)]
pub(crate) fn sub_generic(a: &[u64; 6], b: &[u64; 6], m: &[u64; 6]) -> [u64; 6] {
    let (d, borrow) = ct::sbb_n(a, b);
    let mask = ct::from_bit(borrow);
    let mut mm = [0u64; 6];
    for i in 0..6 {
        mm[i] = m[i] & mask;
    }
    ct::adc_n(&d, &mm).0
}

#[inline]
pub(crate) fn add(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    add_generic(a, b, &P)
}

#[inline]
pub(crate) fn sub(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
    sub_generic(a, b, &P)
}
