//! Low-level operations (feature `hazmat`). Misuse of these functions — in particular
//! reusing or biasing `k` in [`sign_prehash_with_k`] — leaks secret keys.

use crate::point::{self, Affine};
use crate::scalar::{self, Scalar};
use crate::sha2::Sha384;
use crate::{Error, PUBLIC_KEY_LEN, SECRET_KEY_LEN, SIGNATURE_LEN, ct, ecdsa};

/// SHA-384 of `msg`.
pub fn sha384(msg: &[u8]) -> [u8; 48] {
    Sha384::digest(msg)
}

/// ECDSA-sign a 48-byte digest with an explicit nonce `k` in [1, n-1].
pub fn sign_prehash_with_k(
    sk: &[u8; SECRET_KEY_LEN],
    z: &[u8; 48],
    k: &[u8; 48],
    sig_out: &mut [u8; SIGNATURE_LEN],
) -> Result<(), Error> {
    let (d, okd) = scalar::decode_nonzero(sk);
    if okd != u64::MAX {
        return Err(Error::InvalidSecretKey);
    }
    let (mut k, okk) = scalar::decode_nonzero(k);
    if okk != u64::MAX {
        return Err(Error::InvalidNonce);
    }
    let mut d = Scalar::from_canonical(&d);
    let r = ecdsa::sign_prehash_scalar(&d, z, &k, sig_out);
    ct::zeroize(&mut d.0);
    ct::zeroize(&mut k);
    r
}

/// ECDSA-verify a signature over a 48-byte digest.
pub fn verify_prehash(
    pk: &[u8; PUBLIC_KEY_LEN],
    z: &[u8; 48],
    sig: &[u8; SIGNATURE_LEN],
) -> Result<(), Error> {
    let q = Affine::decode(pk).ok_or(Error::InvalidPublicKey)?;
    ecdsa::verify_prehash_uncached(&q, z, sig)
}

/// Raw ECDH: the x-coordinate of `sk * pk`.
pub fn ecdh(
    sk: &[u8; SECRET_KEY_LEN],
    pk: &[u8; PUBLIC_KEY_LEN],
    out: &mut [u8; 48],
) -> Result<(), Error> {
    let (mut d, ok) = scalar::decode_nonzero(sk);
    if ok != u64::MAX {
        return Err(Error::InvalidSecretKey);
    }
    let p = Affine::decode(pk).ok_or(Error::InvalidPublicKey)?;
    let (r, not_identity) = point::mul_var(&p, &d).to_affine();
    ct::zeroize(&mut d);
    if not_identity != u64::MAX {
        return Err(Error::InvalidPublicKey);
    }
    r.x.to_bytes(out);
    Ok(())
}

/// Public key `sk * G`.
pub fn mul_base(sk: &[u8; SECRET_KEY_LEN], pk_out: &mut [u8; PUBLIC_KEY_LEN]) -> Result<(), Error> {
    let (mut d, ok) = scalar::decode_nonzero(sk);
    if ok != u64::MAX {
        return Err(Error::InvalidSecretKey);
    }
    point::mul_base(&d).to_affine().0.encode(pk_out);
    ct::zeroize(&mut d);
    Ok(())
}

/// Name of the compiled-in field arithmetic backend.
pub fn backend() -> &'static str {
    crate::field::BACKEND
}
