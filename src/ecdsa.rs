//! ECDSA over P-384 with SHA-384 (FIPS 186-5). Signatures are `r || s` (96 bytes),
//! public keys are uncompressed SEC1 points (97 bytes), secret keys are 48-byte big-endian
//! scalars in [1, n-1].
//!
//! Randomness is supplied by the caller: `keygen` and `sign` each take 64 bytes that MUST be
//! fresh, uniformly random, and never reused. They are reduced to a scalar in [1, n-1] with
//! the FIPS 186-5 "extra random bits" method (bias < 2^-190). Reusing `rand` for two
//! different messages under the same key reveals the secret key.

use crate::ct;
use crate::point::{self, Affine, OddTable, Term};
use crate::scalar::{self, Scalar};
use crate::sha2::Sha384;
use crate::{Error, PUBLIC_KEY_LEN, SECRET_KEY_LEN, SIGNATURE_LEN};

/// Length of the randomness accepted by [`keygen`] and [`sign`].
pub const RANDOM_LEN: usize = 64;

/// Generate a key pair from 64 bytes of fresh randomness.
pub fn keygen(
    rand: &[u8; RANDOM_LEN],
    sk_out: &mut [u8; SECRET_KEY_LEN],
    pk_out: &mut [u8; PUBLIC_KEY_LEN],
) {
    let mut d = scalar::from_wide_nonzero(rand);
    ct::limbs_to_be(&d, sk_out);
    let (pk, _) = point::mul_base(&d).to_affine();
    pk.encode(pk_out);
    ct::zeroize(&mut d);
}

/// Sign `msg` (hashed internally with SHA-384) using 64 bytes of fresh randomness.
pub fn sign(
    sk: &[u8; SECRET_KEY_LEN],
    msg: &[u8],
    rand: &[u8; RANDOM_LEN],
    sig_out: &mut [u8; SIGNATURE_LEN],
) -> Result<(), Error> {
    let (d, ok) = scalar::decode_nonzero(sk);
    if ok != u64::MAX {
        return Err(Error::InvalidSecretKey);
    }
    let mut d = Scalar::from_canonical(&d);
    let r = sign_prehash_scalar(
        &d,
        &Sha384::digest(msg),
        &scalar::from_wide_nonzero(rand),
        sig_out,
    );
    ct::zeroize(&mut d.0);
    r
}

/// Verify an `r || s` signature on `msg` (hashed internally with SHA-384).
pub fn verify(
    pk: &[u8; PUBLIC_KEY_LEN],
    msg: &[u8],
    sig: &[u8; SIGNATURE_LEN],
) -> Result<(), Error> {
    let q = Affine::decode(pk).ok_or(Error::InvalidPublicKey)?;
    verify_prehash_uncached(&q, &Sha384::digest(msg), sig)
}

/// A signing key with its scalar and public key precomputed.
#[derive(Clone)]
pub struct SigningKey {
    d: Scalar,
    vk: VerifyingKey,
}

impl SigningKey {
    /// Load a 48-byte big-endian secret scalar (must be in [1, n-1]).
    pub fn from_bytes(sk: &[u8; SECRET_KEY_LEN]) -> Result<Self, Error> {
        let (mut d, ok) = scalar::decode_nonzero(sk);
        if ok != u64::MAX {
            return Err(Error::InvalidSecretKey);
        }
        let (q, _) = point::mul_base(&d).to_affine();
        let key = SigningKey {
            d: Scalar::from_canonical(&d),
            vk: VerifyingKey::from_affine(q),
        };
        ct::zeroize(&mut d);
        Ok(key)
    }

    /// Write the secret scalar.
    pub fn to_bytes(&self, out: &mut [u8; SECRET_KEY_LEN]) {
        ct::limbs_to_be(&self.d.to_canonical(), out);
    }

    /// Sign `msg` using 64 bytes of fresh randomness.
    pub fn sign(
        &self,
        msg: &[u8],
        rand: &[u8; RANDOM_LEN],
        sig_out: &mut [u8; SIGNATURE_LEN],
    ) -> Result<(), Error> {
        sign_prehash_scalar(
            &self.d,
            &Sha384::digest(msg),
            &scalar::from_wide_nonzero(rand),
            sig_out,
        )
    }

    /// The corresponding verifying key.
    pub fn verifying_key(&self) -> &VerifyingKey {
        &self.vk
    }
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        ct::zeroize(&mut self.d.0);
    }
}

impl core::fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SigningKey").finish_non_exhaustive()
    }
}

/// wNAF window for cached verifying-key tables.
const W_CACHED: u32 = 7;
/// wNAF window for an uncached public key.
const W_UNCACHED: u32 = 5;

/// A validated public key with precomputed tables for fast verification
/// (odd multiples of Q and of 2^192·Q, ~6 KiB).
#[derive(Clone)]
pub struct VerifyingKey {
    q: Affine,
    q_odd: [Affine; 32],
    q192_odd: [Affine; 32],
}

impl VerifyingKey {
    /// Decode and validate an uncompressed SEC1 public key, then precompute tables.
    pub fn from_bytes(pk: &[u8; PUBLIC_KEY_LEN]) -> Result<Self, Error> {
        let q = Affine::decode(pk).ok_or(Error::InvalidPublicKey)?;
        Ok(Self::from_affine(q))
    }

    fn from_affine(q: Affine) -> Self {
        let q192 = point::mul_pow2_192(&q);
        VerifyingKey {
            q,
            q_odd: point::odd_multiples_affine(&q),
            q192_odd: point::odd_multiples_affine(&q192),
        }
    }

    /// Write the uncompressed SEC1 encoding.
    pub fn to_bytes(&self, out: &mut [u8; PUBLIC_KEY_LEN]) {
        self.q.encode(out);
    }

    /// Verify an `r || s` signature on `msg`.
    pub fn verify(&self, msg: &[u8], sig: &[u8; SIGNATURE_LEN]) -> Result<(), Error> {
        self.verify_prehash(&Sha384::digest(msg), sig)
    }

    pub(crate) fn verify_prehash(
        &self,
        z: &[u8; 48],
        sig: &[u8; SIGNATURE_LEN],
    ) -> Result<(), Error> {
        let (r, u1, u2) = prepare(z, sig)?;
        let split = |k: &[u64; 6]| ([k[0], k[1], k[2], 0, 0, 0], [k[3], k[4], k[5], 0, 0, 0]);
        let (u1l, u1h) = split(&u1);
        let (u2l, u2h) = split(&u2);
        let mut d = [[0i8; 194]; 4];
        let t0 = scalar::wnaf_vartime(&u1l, W_CACHED, &mut d[0]);
        let t1 = scalar::wnaf_vartime(&u1h, W_CACHED, &mut d[1]);
        let t2 = scalar::wnaf_vartime(&u2l, W_CACHED, &mut d[2]);
        let t3 = scalar::wnaf_vartime(&u2h, W_CACHED, &mut d[3]);
        let res = point::lincomb_vartime(&[
            Term {
                digits: &d[0],
                top: t0,
                table: OddTable::Affine(point::g_odd()),
            },
            Term {
                digits: &d[1],
                top: t1,
                table: OddTable::Affine(point::g192_odd()),
            },
            Term {
                digits: &d[2],
                top: t2,
                table: OddTable::Affine(&self.q_odd),
            },
            Term {
                digits: &d[3],
                top: t3,
                table: OddTable::Affine(&self.q192_odd),
            },
        ]);
        finish(&res, &r)
    }
}

impl core::fmt::Debug for VerifyingKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut b = [0u8; PUBLIC_KEY_LEN];
        self.to_bytes(&mut b);
        write!(f, "VerifyingKey(")?;
        for x in b {
            write!(f, "{x:02x}")?;
        }
        write!(f, ")")
    }
}

impl PartialEq for VerifyingKey {
    fn eq(&self, other: &Self) -> bool {
        self.q.x.ct_eq(&other.q.x) & self.q.y.ct_eq(&other.q.y) == u64::MAX
    }
}
impl Eq for VerifyingKey {}

/// Core signing: secret scalar `d` (Montgomery), digest `z`, nonce `k` in [1, n-1] (canonical).
pub(crate) fn sign_prehash_scalar(
    d: &Scalar,
    z: &[u8; 48],
    k: &[u64; 6],
    sig_out: &mut [u8; SIGNATURE_LEN],
) -> Result<(), Error> {
    let (rp, _) = point::mul_base(k).to_affine();
    // r = x(R) mod n
    let r = scalar::reduce384(&rp.x.to_canonical());
    let mut ks = Scalar::from_canonical(k);
    let rs = Scalar::from_canonical(&r);
    let zs = Scalar::from_canonical(&scalar::reduce384(&ct::limbs_from_be(z)));
    let s = ks.invert().mul(&zs.add(&rs.mul(d)));
    ct::zeroize(&mut ks.0);
    let s = s.to_canonical();
    if (ct::limbs_are_zero(&r) | ct::limbs_are_zero(&s)) != 0 {
        return Err(Error::InvalidNonce);
    }
    ct::limbs_to_be(&r, (&mut sig_out[..48]).try_into().unwrap());
    ct::limbs_to_be(&s, (&mut sig_out[48..]).try_into().unwrap());
    Ok(())
}

/// Parse r, s and compute (r, u1 = z/s, u2 = r/s) as canonical limbs.
/// (r, u1, u2) as canonical limbs.
type Prepared = ([u64; 6], [u64; 6], [u64; 6]);

fn prepare(z: &[u8; 48], sig: &[u8; SIGNATURE_LEN]) -> Result<Prepared, Error> {
    let (r, okr) = scalar::decode_nonzero(sig[..48].try_into().unwrap());
    let (s, oks) = scalar::decode_nonzero(sig[48..].try_into().unwrap());
    if okr & oks != u64::MAX {
        return Err(Error::InvalidSignature);
    }
    let w = Scalar::from_canonical(&s).invert();
    let zs = Scalar::from_canonical(&scalar::reduce384(&ct::limbs_from_be(z)));
    let u1 = zs.mul(&w).to_canonical();
    let u2 = Scalar::from_canonical(&r).mul(&w).to_canonical();
    Ok((r, u1, u2))
}

/// Accept iff x(R) mod n == r, compared projectively (no inversion): r*Z^2 == X, or
/// (r + n)*Z^2 == X when r + n < p.
fn finish(res: &point::Jacobian, r: &[u64; 6]) -> Result<(), Error> {
    if res.z.is_zero() == u64::MAX {
        return Err(Error::InvalidSignature);
    }
    let z2 = res.z.sqr();
    let mut rb = [0u8; 48];
    ct::limbs_to_be(r, &mut rb);
    let (rf, _) = crate::field::Fe::from_bytes(&rb); // r < n < p
    if rf.mul(&z2).ct_eq(&res.x) == u64::MAX {
        return Ok(());
    }
    let (rn, carry) = ct::adc_n(r, &scalar::N);
    if carry == 0 && ct::lt_n(&rn, &crate::field::P) == u64::MAX {
        ct::limbs_to_be(&rn, &mut rb);
        let (rnf, _) = crate::field::Fe::from_bytes(&rb);
        if rnf.mul(&z2).ct_eq(&res.x) == u64::MAX {
            return Ok(());
        }
    }
    Err(Error::InvalidSignature)
}

/// Verification without cached tables: u1*G (static w=7 table) + u2*Q (w=5, Jacobian).
pub(crate) fn verify_prehash_uncached(
    q: &Affine,
    z: &[u8; 48],
    sig: &[u8; SIGNATURE_LEN],
) -> Result<(), Error> {
    let (r, u1, u2) = prepare(z, sig)?;
    let mut d1 = [0i8; 385];
    let mut d2 = [0i8; 385];
    let t1 = scalar::wnaf_vartime(&u1, W_CACHED, &mut d1);
    let t2 = scalar::wnaf_vartime(&u2, W_UNCACHED, &mut d2);
    let qt = point::odd_multiples_jacobian::<8>(q);
    let res = point::lincomb_vartime(&[
        Term {
            digits: &d1,
            top: t1,
            table: OddTable::Affine(point::g_odd()),
        },
        Term {
            digits: &d2,
            top: t2,
            table: OddTable::Jacobian(&qt),
        },
    ]);
    finish(&res, &r)
}
