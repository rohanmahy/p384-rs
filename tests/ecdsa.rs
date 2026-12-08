//! ECDSA P-384 / SHA-384 integration tests.
//!
//! Vectors: RFC 6979 A.2.6 (key pair, signatures), Wycheproof `ecdsa_secp384r1_sha384_p1363_test`.

use p384_rs::Error;
use p384_rs::ecdsa::{self, SigningKey, VerifyingKey};
use serde_json::Value;

const RFC6979_X: &str = "6B9D3DAD2E1B8C1C05B19875B6659F4DE23C3B667BF297BA9AA47740787137D896D5724E4C70A825F872C9EA60D2EDF5";
const RFC6979_UX: &str = "EC3A4E415B4E19A4568618029F427FA5DA9A8BC4AE92E02E06AAE5286B300C64DEF8F0EA9055866064A254515480BC13";
const RFC6979_UY: &str = "8015D9B72D7D57244EA8EF9AC0C621896708A59367F9DFB9F54CA84B3F1C9DB1288B231C3AE0D4FE7344FD2533264720";
const N_HEX: &str = "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973";

/// (message, k, r, s) for SHA-384 from RFC 6979 A.2.6.
const RFC6979_SHA384: [(&str, &str, &str, &str); 2] = [
    (
        "sample",
        "94ED910D1A099DAD3254E9242AE85ABDE4BA15168EAF0CA87A555FD56D10FBCA2907E3E83BA95368623B8C4686915CF9",
        "94EDBB92A5ECB8AAD4736E56C691916B3F88140666CE9FA73D64C4EA95AD133C81A648152E44ACF96E36DD1E80FABE46",
        "99EF4AEB15F178CEA1FE40DB2603138F130E740A19624526203B6351D0A3A94FA329C145786E679E7B82C71A38628AC8",
    ),
    (
        "test",
        "015EE46A5BF88773ED9123A5AB0807962D193719503C527B031B4C2D225092ADA71F4A459BC0DA98ADB95837DB8312EA",
        "8203B63D3C853E8D77227FB377BCF7B7B772E97892A80F36AB775D509D7A5FEB0542A7F0812998DA8F1DD3CA3CF023DB",
        "DDD0760448D42D8A43AF45AF836FCE4DE8BE06B485E9B61B827C2F13173923E06A739F040649A667BF3B828246BAA5A5",
    ),
];

fn h<const N: usize>(s: &str) -> [u8; N] {
    let v = hex::decode(s).unwrap();
    v.try_into().unwrap()
}

fn rfc6979_pk() -> [u8; 97] {
    h(&format!("04{RFC6979_UX}{RFC6979_UY}"))
}

fn rfc6979_sig(r: &str, s: &str) -> [u8; 96] {
    h(&format!("{r}{s}"))
}

/// Deterministic pseudo-random bytes for tests (SplitMix64).
fn rand_bytes<const N: usize>(seed: u64) -> [u8; N] {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut out = [0u8; N];
    for chunk in out.chunks_mut(8) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes()[..chunk.len()]);
    }
    out
}

#[test]
fn rfc6979_public_key_derivation() {
    let sk = SigningKey::from_bytes(&h(RFC6979_X)).unwrap();
    let mut pk = [0u8; 97];
    sk.verifying_key().to_bytes(&mut pk);
    assert_eq!(pk, rfc6979_pk());
}

#[test]
fn rfc6979_signatures_verify() {
    let pk = rfc6979_pk();
    let vk = VerifyingKey::from_bytes(&pk).unwrap();
    for (msg, _k, r, s) in RFC6979_SHA384 {
        let sig = rfc6979_sig(r, s);
        assert_eq!(ecdsa::verify(&pk, msg.as_bytes(), &sig), Ok(()), "{msg}");
        assert_eq!(vk.verify(msg.as_bytes(), &sig), Ok(()), "{msg}");
        // Wrong message must fail.
        assert_eq!(
            ecdsa::verify(&pk, b"other", &sig),
            Err(Error::InvalidSignature)
        );
    }
}

#[cfg(feature = "hazmat")]
#[test]
fn rfc6979_sign_with_explicit_k() {
    use p384_rs::hazmat;
    let sk = h::<48>(RFC6979_X);
    for (msg, k, r, s) in RFC6979_SHA384 {
        let z = hazmat::sha384(msg.as_bytes());
        let mut sig = [0u8; 96];
        hazmat::sign_prehash_with_k(&sk, &z, &h(k), &mut sig).unwrap();
        assert_eq!(sig, rfc6979_sig(r, s), "{msg}");
        assert_eq!(hazmat::verify_prehash(&rfc6979_pk(), &z, &sig), Ok(()));
    }
}

#[test]
fn wycheproof_p1363_verify() {
    let data: Value = serde_json::from_str(include_str!(
        "vectors/ecdsa_secp384r1_sha384_p1363_test.json"
    ))
    .unwrap();
    let mut n_valid = 0;
    let mut n_invalid = 0;
    for group in data["testGroups"].as_array().unwrap() {
        assert_eq!(group["sha"], "SHA-384");
        let pk_hex = group["publicKey"]["uncompressed"].as_str().unwrap();
        let pk: [u8; 97] = h(pk_hex);
        let vk = VerifyingKey::from_bytes(&pk);
        for t in group["tests"].as_array().unwrap() {
            let id = t["tcId"].as_u64().unwrap();
            let msg = hex::decode(t["msg"].as_str().unwrap()).unwrap();
            let sig_bytes = hex::decode(t["sig"].as_str().unwrap()).unwrap();
            let expect_valid = match t["result"].as_str().unwrap() {
                "valid" => true,
                "invalid" => false,
                "acceptable" => continue,
                other => panic!("unknown result {other}"),
            };
            let Ok(sig) = <[u8; 96]>::try_from(sig_bytes.as_slice()) else {
                assert!(
                    !expect_valid,
                    "tcId {id}: wrong-length signature marked valid"
                );
                n_invalid += 1;
                continue;
            };
            let res = ecdsa::verify(&pk, &msg, &sig);
            assert_eq!(res.is_ok(), expect_valid, "tcId {id}: {}", t["comment"]);
            if let Ok(vk) = &vk {
                assert_eq!(
                    vk.verify(&msg, &sig),
                    res,
                    "tcId {id}: cached key disagrees"
                );
            } else {
                assert!(!expect_valid, "tcId {id}: key rejected but signature valid");
            }
            if expect_valid {
                n_valid += 1
            } else {
                n_invalid += 1
            }
        }
    }
    let total = data["numberOfTests"].as_u64().unwrap();
    assert_eq!(n_valid + n_invalid, total, "every vector must be checked");
    assert!(
        n_valid > 150 && n_invalid > 50,
        "valid={n_valid} invalid={n_invalid}"
    );
}

#[test]
fn sign_verify_roundtrip() {
    for i in 0..32u64 {
        let mut sk = [0u8; 48];
        let mut pk = [0u8; 97];
        ecdsa::keygen(&rand_bytes(i), &mut sk, &mut pk);
        assert_eq!(pk[0], 0x04);
        let msg = rand_bytes::<40>(1000 + i);
        let msg = &msg[..(i as usize % 41).min(40)];
        let mut sig = [0u8; 96];
        ecdsa::sign(&sk, msg, &rand_bytes(2000 + i), &mut sig).unwrap();
        assert_eq!(ecdsa::verify(&pk, msg, &sig), Ok(()));

        // Cached keys agree with the free functions.
        let ssk = SigningKey::from_bytes(&sk).unwrap();
        let mut sig2 = [0u8; 96];
        ssk.sign(msg, &rand_bytes(2000 + i), &mut sig2).unwrap();
        assert_eq!(sig, sig2, "same randomness must yield same signature");
        let mut pk2 = [0u8; 97];
        ssk.verifying_key().to_bytes(&mut pk2);
        assert_eq!(pk, pk2);
        let vk = VerifyingKey::from_bytes(&pk).unwrap();
        assert_eq!(vk.verify(msg, &sig), Ok(()));

        // Different randomness yields a different, still-valid signature.
        let mut sig3 = [0u8; 96];
        ecdsa::sign(&sk, msg, &rand_bytes(3000 + i), &mut sig3).unwrap();
        assert_ne!(sig, sig3);
        assert_eq!(vk.verify(msg, &sig3), Ok(()));

        // Any single bit flip in the signature or message is rejected.
        for bit in [0usize, 7, 200, 383, 384, 500, 767] {
            let mut bad = sig;
            bad[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(
                vk.verify(msg, &bad),
                Err(Error::InvalidSignature),
                "sig bit {bit}"
            );
        }
        let mut bad_msg = msg.to_vec();
        bad_msg.push(0);
        assert_eq!(vk.verify(&bad_msg, &sig), Err(Error::InvalidSignature));
    }
}

#[test]
fn keygen_is_deterministic_and_distinct() {
    let mut a = ([0u8; 48], [0u8; 97]);
    let mut b = ([0u8; 48], [0u8; 97]);
    ecdsa::keygen(&rand_bytes(7), &mut a.0, &mut a.1);
    ecdsa::keygen(&rand_bytes(7), &mut b.0, &mut b.1);
    assert_eq!(a, b);
    ecdsa::keygen(&rand_bytes(8), &mut b.0, &mut b.1);
    assert_ne!(a.0, b.0);
    assert_ne!(a.1, b.1);
    // Extreme seeds still yield valid keys in [1, n-1].
    for seed in [[0u8; 64], [0xffu8; 64]] {
        let (mut sk, mut pk) = ([0u8; 48], [0u8; 97]);
        ecdsa::keygen(&seed, &mut sk, &mut pk);
        assert!(SigningKey::from_bytes(&sk).is_ok());
        assert!(VerifyingKey::from_bytes(&pk).is_ok());
    }
}

#[test]
fn signature_with_wrong_key_fails() {
    let (mut sk1, mut pk1, mut pk2) = ([0u8; 48], [0u8; 97], [0u8; 97]);
    let mut sk2 = [0u8; 48];
    ecdsa::keygen(&rand_bytes(11), &mut sk1, &mut pk1);
    ecdsa::keygen(&rand_bytes(12), &mut sk2, &mut pk2);
    let mut sig = [0u8; 96];
    ecdsa::sign(&sk1, b"hello", &rand_bytes(13), &mut sig).unwrap();
    assert_eq!(ecdsa::verify(&pk1, b"hello", &sig), Ok(()));
    assert_eq!(
        ecdsa::verify(&pk2, b"hello", &sig),
        Err(Error::InvalidSignature)
    );
}

#[test]
fn invalid_secret_keys_rejected() {
    let n: [u8; 48] = h(N_HEX);
    let mut n_plus_1 = n;
    n_plus_1[47] += 1;
    let mut n_minus_1 = n;
    n_minus_1[47] -= 1;
    let mut sig = [0u8; 96];
    for bad in [[0u8; 48], n, n_plus_1, [0xff; 48]] {
        assert_eq!(
            SigningKey::from_bytes(&bad).err(),
            Some(Error::InvalidSecretKey)
        );
        assert_eq!(
            ecdsa::sign(&bad, b"m", &rand_bytes(1), &mut sig),
            Err(Error::InvalidSecretKey)
        );
    }
    // n-1 and 1 are valid.
    let mut one = [0u8; 48];
    one[47] = 1;
    for good in [n_minus_1, one] {
        let sk = SigningKey::from_bytes(&good).unwrap();
        sk.sign(b"m", &rand_bytes(1), &mut sig).unwrap();
        assert_eq!(sk.verifying_key().verify(b"m", &sig), Ok(()));
    }
}

#[test]
fn invalid_public_keys_rejected() {
    let good = rfc6979_pk();
    let mut cases: Vec<[u8; 97]> = Vec::new();
    // Bad prefixes.
    for prefix in [0x00u8, 0x02, 0x03, 0x05, 0x06, 0x07, 0xff] {
        let mut pk = good;
        pk[0] = prefix;
        cases.push(pk);
    }
    // Off-curve.
    let mut off = good;
    off[96] ^= 1;
    cases.push(off);
    // All-zero (identity-like) and coordinates >= p.
    let mut zero = [0u8; 97];
    zero[0] = 4;
    cases.push(zero);
    let mut big = [0xffu8; 97];
    big[0] = 4;
    cases.push(big);
    // x = p (encodes 0 mod p) with a y of the original point.
    let p: [u8; 48] = h(
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff",
    );
    let mut xp = good;
    xp[1..49].copy_from_slice(&p);
    cases.push(xp);
    let sig = [1u8; 96];
    for pk in cases {
        assert_eq!(
            VerifyingKey::from_bytes(&pk).err(),
            Some(Error::InvalidPublicKey)
        );
        assert_eq!(ecdsa::verify(&pk, b"m", &sig), Err(Error::InvalidPublicKey));
    }
}

#[test]
fn degenerate_signatures_rejected() {
    let pk = rfc6979_pk();
    let n: [u8; 48] = h(N_HEX);
    let (_, _, r, s) = RFC6979_SHA384[0];
    let (r, s): ([u8; 48], [u8; 48]) = (h(r), h(s));
    let cat = |a: &[u8; 48], b: &[u8; 48]| -> [u8; 96] {
        let mut o = [0u8; 96];
        o[..48].copy_from_slice(a);
        o[48..].copy_from_slice(b);
        o
    };
    for sig in [
        cat(&[0; 48], &s),
        cat(&r, &[0; 48]),
        cat(&n, &s),
        cat(&r, &n),
        cat(&[0xff; 48], &s),
        [0u8; 96],
    ] {
        assert_eq!(
            ecdsa::verify(&pk, b"sample", &sig),
            Err(Error::InvalidSignature)
        );
    }
}

#[test]
fn error_display() {
    // Error must be Copy + Debug + Eq and printable.
    let e = Error::InvalidSignature;
    let e2 = e;
    assert_eq!(e, e2);
    assert!(!format!("{e:?}").is_empty());
    assert!(!format!("{e}").is_empty());
}
