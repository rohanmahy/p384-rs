//! Constant-time helpers. A "mask" is a `u64` that is either all-zeros or all-ones.

/// Optimization barrier so LLVM cannot turn mask arithmetic back into branches.
#[inline(always)]
pub(crate) fn barrier(x: u64) -> u64 {
    core::hint::black_box(x)
}

/// All-ones if `x == 0`, else zero.
#[inline(always)]
pub(crate) fn is_zero(x: u64) -> u64 {
    // (x | -x) has the top bit set iff x != 0.
    barrier(((x | x.wrapping_neg()) >> 63).wrapping_sub(1))
}

/// All-ones if `a == b`, else zero.
#[inline(always)]
pub(crate) fn eq(a: u64, b: u64) -> u64 {
    is_zero(a ^ b)
}

/// All-ones if the bit is 1.
#[inline(always)]
pub(crate) fn from_bit(bit: u64) -> u64 {
    barrier(bit & 1).wrapping_neg()
}

/// All-ones if every limb of `a` is zero.
#[inline(always)]
pub(crate) fn limbs_are_zero<const N: usize>(a: &[u64; N]) -> u64 {
    let mut acc = 0;
    for &l in a {
        acc |= l;
    }
    is_zero(acc)
}

/// `a - b` over N limbs, returning (difference, borrow-out in {0,1}).
#[inline(always)]
pub(crate) fn sbb_n<const N: usize>(a: &[u64; N], b: &[u64; N]) -> ([u64; N], u64) {
    let mut out = [0u64; N];
    let mut borrow = 0u64;
    for i in 0..N {
        let t = (a[i] as u128)
            .wrapping_sub(b[i] as u128)
            .wrapping_sub(borrow as u128);
        out[i] = t as u64;
        borrow = ((t >> 64) as u64) & 1;
    }
    (out, borrow)
}

/// `a + b` over N limbs, returning (sum, carry-out).
#[inline(always)]
pub(crate) fn adc_n<const N: usize>(a: &[u64; N], b: &[u64; N]) -> ([u64; N], u64) {
    let mut out = [0u64; N];
    let mut carry = 0u64;
    for i in 0..N {
        let t = a[i] as u128 + b[i] as u128 + carry as u128;
        out[i] = t as u64;
        carry = (t >> 64) as u64;
    }
    (out, carry)
}

/// Select `b` where mask is all-ones, else `a`.
#[inline(always)]
pub(crate) fn select_n<const N: usize>(a: &[u64; N], b: &[u64; N], mask: u64) -> [u64; N] {
    let mut out = [0u64; N];
    for i in 0..N {
        out[i] = a[i] ^ (mask & (a[i] ^ b[i]));
    }
    out
}

/// All-ones if `a < b` (as N-limb integers).
#[inline(always)]
pub(crate) fn lt_n<const N: usize>(a: &[u64; N], b: &[u64; N]) -> u64 {
    let (_, borrow) = sbb_n(a, b);
    from_bit(borrow)
}

/// Big-endian bytes to little-endian 64-bit limbs.
#[inline]
pub(crate) fn limbs_from_be(bytes: &[u8; 48]) -> [u64; 6] {
    let mut out = [0u64; 6];
    for (i, limb) in out.iter_mut().enumerate() {
        let off = 48 - 8 * (i + 1);
        *limb = u64::from_be_bytes(bytes[off..off + 8].try_into().unwrap());
    }
    out
}

/// Little-endian 64-bit limbs to big-endian bytes.
#[inline]
pub(crate) fn limbs_to_be(limbs: &[u64; 6], out: &mut [u8; 48]) {
    for (i, limb) in limbs.iter().enumerate() {
        let off = 48 - 8 * (i + 1);
        out[off..off + 8].copy_from_slice(&limb.to_be_bytes());
    }
}

/// Best-effort zeroization of secret material that the compiler cannot elide.
#[inline]
pub(crate) fn zeroize<T: Copy + Default, const N: usize>(v: &mut [T; N]) {
    // SAFETY: `v` is a valid, aligned, exclusive reference.
    unsafe { core::ptr::write_volatile(v, [T::default(); N]) };
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}
