//! Low-level API tests (feature `hazmat`): Wycheproof ECDH, SHA-384, base-point multiplication.
#![cfg(feature = "hazmat")]

use p384_rs::{Error, hazmat};
use serde_json::Value;

/// Parse a Wycheproof private key (big-endian, may carry a leading 00 or be short) into 48 bytes.
fn parse_scalar(hex_str: &str) -> Option<[u8; 48]> {
    let v = hex::decode(hex_str).unwrap();
    let first = v.iter().position(|&b| b != 0).unwrap_or(v.len());
    let v = &v[first..];
    if v.len() > 48 {
        return None;
    }
    let mut out = [0u8; 48];
    out[48 - v.len()..].copy_from_slice(v);
    Some(out)
}

#[test]
fn wycheproof_ecdh_ecpoint() {
    let data: Value =
        serde_json::from_str(include_str!("vectors/ecdh_secp384r1_ecpoint_test.json")).unwrap();
    let (mut ok, mut rejected) = (0, 0);
    for group in data["testGroups"].as_array().unwrap() {
        for t in group["tests"].as_array().unwrap() {
            let id = t["tcId"].as_u64().unwrap();
            let public = hex::decode(t["public"].as_str().unwrap()).unwrap();
            let result = t["result"].as_str().unwrap();
            let sk = parse_scalar(t["private"].as_str().unwrap()).expect("scalar fits");
            let mut shared = [0u8; 48];
            let res = match <[u8; 97]>::try_from(public.as_slice()) {
                Ok(pk) => hazmat::ecdh(&sk, &pk, &mut shared),
                // Compressed / malformed lengths are not supported by this API.
                Err(_) => Err(Error::InvalidPublicKey),
            };
            match result {
                "valid" => {
                    assert_eq!(res, Ok(()), "tcId {id}: {}", t["comment"]);
                    assert_eq!(
                        hex::encode(shared),
                        t["shared"].as_str().unwrap(),
                        "tcId {id}"
                    );
                    ok += 1;
                }
                "invalid" => {
                    assert!(res.is_err(), "tcId {id}: {}", t["comment"]);
                    rejected += 1;
                }
                // "acceptable": compressed points etc. Either outcome is fine, but if we
                // accept, the answer must be right.
                _ => {
                    if res.is_ok() {
                        assert_eq!(
                            hex::encode(shared),
                            t["shared"].as_str().unwrap(),
                            "tcId {id}"
                        );
                    }
                }
            }
        }
    }
    assert!(ok > 700 && rejected > 10, "ok={ok} rejected={rejected}");
}

#[test]
fn sha384_known_answers() {
    // FIPS 180-2 examples.
    assert_eq!(
        hex::encode(hazmat::sha384(b"")),
        "38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da274edebfe76f65fbd51ad2f14898b95b"
    );
    assert_eq!(
        hex::encode(hazmat::sha384(b"abc")),
        "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
    );
    assert_eq!(
        hex::encode(hazmat::sha384(
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
        )),
        "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039"
    );
    // One million 'a' exercises multi-block streaming.
    let big = vec![b'a'; 1_000_000];
    assert_eq!(
        hex::encode(hazmat::sha384(&big)),
        "9d0e1809716474cb086e834e310a4a1ced149e9c00f248527972cec5704c2a5b07b8b3dc38ecc4ebae97ddd87f3d8985"
    );
}

#[test]
fn mul_base_matches_ecdh_with_generator() {
    let g: [u8; 97] = hex::decode(concat!(
        "04aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7",
        "3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f"
    ))
    .unwrap()
    .try_into()
    .unwrap();
    let mut one = [0u8; 48];
    one[47] = 1;
    let mut pk = [0u8; 97];
    hazmat::mul_base(&one, &mut pk).unwrap();
    assert_eq!(pk, g);
    for seed in 1..64u8 {
        let mut sk = [seed; 48];
        sk[0] = seed >> 1; // keep < n
        let mut pk = [0u8; 97];
        hazmat::mul_base(&sk, &mut pk).unwrap();
        let (mut x1, mut x2) = ([0u8; 48], [0u8; 48]);
        hazmat::ecdh(&sk, &g, &mut x1).unwrap();
        x2.copy_from_slice(&pk[1..49]);
        assert_eq!(x1, x2, "seed {seed}: fixed-base and variable-base disagree");
    }
}
