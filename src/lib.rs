//! Fast, constant-time P-384 (FIPS 186-5 / SEC 2 `secp384r1`):
//!
//! * [`ecdsa`]: ECDSA with SHA-384 — [`ecdsa::keygen`], [`ecdsa::sign`], [`ecdsa::verify`],
//!   plus [`ecdsa::SigningKey`] / [`ecdsa::VerifyingKey`] that cache expanded keys.
//! * [`kem`]: RFC 9180 DHKEM(P-384, HKDF-SHA384), KEM ID `0x0011` — [`kem::keygen`],
//!   [`kem::encap`], [`kem::decap`].
//!
//! `#![no_std]`, no dependencies, no allocator. All outputs go into caller-provided
//! fixed-size buffers, and all randomness is supplied by the caller.
//!
//! # Encodings
//! Secret keys: 48-byte big-endian scalars in [1, n-1]. Public keys / `enc`: 97-byte
//! uncompressed SEC1 points (`0x04 || x || y`), fully validated on input. Signatures:
//! 96-byte `r || s`.
//!
//! # Constant time
//! Operations on secret data (key generation, signing, ECDH/encap/decap) use no
//! secret-dependent branches or memory indices: fixed-window scalar recoding, full-table
//! masked lookups, constant-time field arithmetic (backend-specific: aarch64/x86_64 inline
//! assembly, wasm32 SIMD128, or portable `u128` code that compiles to constant-time
//! multiply instructions on 64-bit targets). Verification handles only public data and
//! uses faster variable-time algorithms. On 32-bit targets other than wasm32 the
//! portable backend relies on `u128` multiplication emulation, which may not be constant time.
//!
//! # Backends
//! The field backend is chosen at compile time: aarch64 and x86_64 use inline assembly,
//! wasm32 uses SIMD128 when built with `-C target-feature=+simd128`, everything else uses
//! the portable 64-bit code. The `portable` feature forces the portable backend.

#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
// Index loops over fixed-size limb arrays are clearer than iterator chains here, and
// `to_*` methods take `&self` deliberately for 48-288 byte types.
#![allow(clippy::needless_range_loop, clippy::wrong_self_convention)]

#[cfg(any(test, feature = "std"))]
#[macro_use]
extern crate std;

mod ct;
mod field;
mod point;
mod safegcd;
mod scalar;
mod sha2;
mod tables;

pub mod ecdsa;
pub mod kem;

#[cfg(feature = "hazmat")]
pub mod hazmat;

/// Secret key length (bytes).
pub const SECRET_KEY_LEN: usize = 48;
/// Uncompressed SEC1 public key length (bytes).
pub const PUBLIC_KEY_LEN: usize = 97;
/// `r || s` signature length (bytes).
pub const SIGNATURE_LEN: usize = 96;
/// KEM shared secret length (bytes).
pub const SHARED_SECRET_LEN: usize = 48;

/// Errors. Deliberately coarse to avoid leaking detail through error channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Error {
    /// The secret key is not a scalar in [1, n-1].
    InvalidSecretKey,
    /// The public key / `enc` is not a valid uncompressed point on P-384, or a
    /// Diffie–Hellman result was the identity.
    InvalidPublicKey,
    /// The signature is malformed or does not verify.
    InvalidSignature,
    /// The nonce produced r = 0 or s = 0 (probability ~2^-384), or an explicit `k` was
    /// out of range. Retry with fresh randomness.
    InvalidNonce,
    /// RFC 9180 DeriveKeyPair failed to find a valid scalar (probability ~2^-48000).
    DeriveKeyPair,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidSecretKey => "invalid secret key",
            Error::InvalidPublicKey => "invalid public key",
            Error::InvalidSignature => "invalid signature",
            Error::InvalidNonce => "invalid nonce; retry with fresh randomness",
            Error::DeriveKeyPair => "DeriveKeyPair failed",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
