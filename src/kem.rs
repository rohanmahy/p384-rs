//! DHKEM(P-384, HKDF-SHA384), RFC 9180 KEM ID 0x0011.
//!
//! `enc` and public keys are 97-byte uncompressed SEC1 points, secret keys are 48-byte
//! scalars, shared secrets are 48 bytes. The `ikm_e` passed to [`encap`] MUST be fresh
//! randomness for every call (RFC 9180 recommends at least 48 bytes).

use crate::ct;
use crate::point::{self, Affine};
use crate::scalar;
use crate::sha2::{hkdf_expand, hkdf_extract};
use crate::{Error, PUBLIC_KEY_LEN, SECRET_KEY_LEN, SHARED_SECRET_LEN};

/// Length of the encapsulated key.
pub const ENC_LEN: usize = PUBLIC_KEY_LEN;

const SUITE_ID: &[u8] = b"KEM\x00\x11";
const VERSION: &[u8] = b"HPKE-v1";

fn labeled_extract(label: &[u8], ikm: &[u8]) -> [u8; 48] {
    hkdf_extract(b"", &[VERSION, SUITE_ID, label, ikm])
}

fn labeled_expand(prk: &[u8; 48], label: &[u8], info: &[&[u8]], out: &mut [u8]) {
    let len = (out.len() as u16).to_be_bytes();
    let mut parts: [&[u8]; 6] = [&len, VERSION, SUITE_ID, label, &[], &[]];
    debug_assert!(info.len() <= 2);
    for (slot, part) in parts[4..].iter_mut().zip(info) {
        *slot = part;
    }
    hkdf_expand(prk, &parts, out);
}

/// RFC 9180 DeriveKeyPair: returns the secret scalar (canonical limbs).
fn derive_scalar(ikm: &[u8]) -> Result<[u64; 6], Error> {
    let mut prk = labeled_extract(b"dkp_prk", ikm);
    let mut bytes = [0u8; 48];
    for counter in 0..=255u8 {
        labeled_expand(&prk, b"candidate", &[&[counter]], &mut bytes);
        // bitmask 0xff for P-384: no masking. The rejection test only leaks whether a
        // candidate was rejected (probability ~2^-190).
        let (d, ok) = scalar::decode_nonzero(&bytes);
        if ok == u64::MAX {
            ct::zeroize(&mut prk);
            ct::zeroize(&mut bytes);
            return Ok(d);
        }
    }
    Err(Error::DeriveKeyPair)
}

fn extract_and_expand(
    dh: &[u8; 48],
    enc: &[u8; 97],
    pk_r: &[u8; 97],
    ss_out: &mut [u8; SHARED_SECRET_LEN],
) {
    let mut prk = labeled_extract(b"eae_prk", dh);
    labeled_expand(&prk, b"shared_secret", &[enc, pk_r], ss_out);
    ct::zeroize(&mut prk);
}

/// x-coordinate of d*P, failing if the result is the identity.
fn dh(d: &[u64; 6], p: &Affine, out: &mut [u8; 48]) -> Result<(), Error> {
    let (r, not_identity) = point::mul_var(p, d).to_affine();
    if not_identity != u64::MAX {
        return Err(Error::InvalidPublicKey);
    }
    r.x.to_bytes(out);
    Ok(())
}

/// DeriveKeyPair(ikm): deterministic key pair from input keying material.
pub fn keygen(
    ikm: &[u8],
    sk_out: &mut [u8; SECRET_KEY_LEN],
    pk_out: &mut [u8; PUBLIC_KEY_LEN],
) -> Result<(), Error> {
    let mut d = derive_scalar(ikm)?;
    ct::limbs_to_be(&d, sk_out);
    point::mul_base(&d).to_affine().0.encode(pk_out);
    ct::zeroize(&mut d);
    Ok(())
}

/// Encap(pkR) with ephemeral key DeriveKeyPair(ikm_e). `ikm_e` MUST be fresh randomness.
pub fn encap(
    pk_r: &[u8; PUBLIC_KEY_LEN],
    ikm_e: &[u8],
    ss_out: &mut [u8; SHARED_SECRET_LEN],
    enc_out: &mut [u8; ENC_LEN],
) -> Result<(), Error> {
    let q = Affine::decode(pk_r).ok_or(Error::InvalidPublicKey)?;
    let mut e = derive_scalar(ikm_e)?;
    point::mul_base(&e).to_affine().0.encode(enc_out);
    let mut z = [0u8; 48];
    let res = dh(&e, &q, &mut z);
    ct::zeroize(&mut e);
    res?;
    extract_and_expand(&z, enc_out, pk_r, ss_out);
    ct::zeroize(&mut z);
    Ok(())
}

/// Decap(enc, skR).
pub fn decap(
    enc: &[u8; ENC_LEN],
    sk_r: &[u8; SECRET_KEY_LEN],
    ss_out: &mut [u8; SHARED_SECRET_LEN],
) -> Result<(), Error> {
    DecapsulationKey::from_bytes(sk_r)?.decap(enc, ss_out)
}

/// A KEM secret key with its public key cached, avoiding a base-point multiplication on
/// every [`decap`](DecapsulationKey::decap).
#[derive(Clone)]
pub struct DecapsulationKey {
    d: [u64; 6],
    pk: [u8; PUBLIC_KEY_LEN],
}

impl DecapsulationKey {
    /// Load a 48-byte secret key (must be in [1, n-1]).
    pub fn from_bytes(sk: &[u8; SECRET_KEY_LEN]) -> Result<Self, Error> {
        let (d, ok) = scalar::decode_nonzero(sk);
        if ok != u64::MAX {
            return Err(Error::InvalidSecretKey);
        }
        let mut pk = [0u8; PUBLIC_KEY_LEN];
        point::mul_base(&d).to_affine().0.encode(&mut pk);
        Ok(DecapsulationKey { d, pk })
    }

    /// The encoded public key.
    pub fn public_key(&self) -> &[u8; PUBLIC_KEY_LEN] {
        &self.pk
    }

    /// Decap(enc, skR).
    pub fn decap(
        &self,
        enc: &[u8; ENC_LEN],
        ss_out: &mut [u8; SHARED_SECRET_LEN],
    ) -> Result<(), Error> {
        let p = Affine::decode(enc).ok_or(Error::InvalidPublicKey)?;
        let mut z = [0u8; 48];
        dh(&self.d, &p, &mut z)?;
        extract_and_expand(&z, enc, &self.pk, ss_out);
        ct::zeroize(&mut z);
        Ok(())
    }
}

impl Drop for DecapsulationKey {
    fn drop(&mut self) {
        ct::zeroize(&mut self.d);
    }
}

impl core::fmt::Debug for DecapsulationKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DecapsulationKey").finish_non_exhaustive()
    }
}
