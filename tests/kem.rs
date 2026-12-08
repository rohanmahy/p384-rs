//! DHKEM(P-384, HKDF-SHA384) (RFC 9180 KEM 0x0011) integration tests.
//!
//! `dhkem_p384_vectors.json` is produced by `tools/gen_kem_vectors.py`, an independent
//! pure-Python reference that is itself validated against RFC 6979 and Wycheproof ECDH.

use p384_rs::{Error, kem};
use serde_json::Value;

fn h<const N: usize>(s: &str) -> [u8; N] {
    hex::decode(s).unwrap().try_into().unwrap()
}

fn vectors() -> Vec<Value> {
    let data: Value =
        serde_json::from_str(include_str!("vectors/dhkem_p384_vectors.json")).unwrap();
    assert_eq!(data["kem_id"], 17);
    data["vectors"].as_array().unwrap().clone()
}

#[test]
fn derive_key_pair_vectors() {
    for (i, v) in vectors().iter().enumerate() {
        let ikm = hex::decode(v["ikmR"].as_str().unwrap()).unwrap();
        let (mut sk, mut pk) = ([0u8; 48], [0u8; 97]);
        kem::keygen(&ikm, &mut sk, &mut pk).unwrap();
        assert_eq!(sk, h::<48>(v["skRm"].as_str().unwrap()), "vector {i}");
        assert_eq!(pk, h::<97>(v["pkRm"].as_str().unwrap()), "vector {i}");
    }
}

#[test]
fn encap_decap_vectors() {
    for (i, v) in vectors().iter().enumerate() {
        let pk_r: [u8; 97] = h(v["pkRm"].as_str().unwrap());
        let sk_r: [u8; 48] = h(v["skRm"].as_str().unwrap());
        let ikm_e = hex::decode(v["ikmE"].as_str().unwrap()).unwrap();
        let expect_ss: [u8; 48] = h(v["shared_secret"].as_str().unwrap());
        let expect_enc: [u8; 97] = h(v["enc"].as_str().unwrap());

        let (mut ss, mut enc) = ([0u8; 48], [0u8; 97]);
        kem::encap(&pk_r, &ikm_e, &mut ss, &mut enc).unwrap();
        assert_eq!(enc, expect_enc, "vector {i} enc");
        assert_eq!(ss, expect_ss, "vector {i} encap ss");

        let mut ss2 = [0u8; 48];
        kem::decap(&expect_enc, &sk_r, &mut ss2).unwrap();
        assert_eq!(ss2, expect_ss, "vector {i} decap ss");
    }
}

#[test]
fn roundtrip_and_independence() {
    let (mut sk, mut pk) = ([0u8; 48], [0u8; 97]);
    kem::keygen(&[42u8; 48], &mut sk, &mut pk).unwrap();
    let mut seen = Vec::new();
    for i in 0..16u8 {
        let ikm_e = [i; 48];
        let (mut ss, mut enc) = ([0u8; 48], [0u8; 97]);
        kem::encap(&pk, &ikm_e, &mut ss, &mut enc).unwrap();
        let mut ss2 = [0u8; 48];
        kem::decap(&enc, &sk, &mut ss2).unwrap();
        assert_eq!(ss, ss2);
        assert!(
            !seen.contains(&ss),
            "fresh ikm_e must give fresh shared secret"
        );
        seen.push(ss);
    }
    // Decapsulating with the wrong key yields a different secret (implicit rejection).
    let (mut sk2, mut pk2) = ([0u8; 48], [0u8; 97]);
    kem::keygen(&[43u8; 48], &mut sk2, &mut pk2).unwrap();
    let (mut ss, mut enc) = ([0u8; 48], [0u8; 97]);
    kem::encap(&pk, &[9u8; 48], &mut ss, &mut enc).unwrap();
    let mut wrong = [0u8; 48];
    kem::decap(&enc, &sk2, &mut wrong).unwrap();
    assert_ne!(ss, wrong);
}

#[test]
fn invalid_inputs_rejected() {
    let v = &vectors()[0];
    let pk: [u8; 97] = h(v["pkRm"].as_str().unwrap());
    let sk: [u8; 48] = h(v["skRm"].as_str().unwrap());
    let enc: [u8; 97] = h(v["enc"].as_str().unwrap());

    let mut bad_points: Vec<[u8; 97]> = Vec::new();
    for prefix in [0x00u8, 0x02, 0x03, 0x05] {
        let mut p = pk;
        p[0] = prefix;
        bad_points.push(p);
    }
    let mut off = pk;
    off[50] ^= 0x80;
    bad_points.push(off);
    let mut zero = [0u8; 97];
    zero[0] = 4;
    bad_points.push(zero);
    let mut big = [0xffu8; 97];
    big[0] = 4;
    bad_points.push(big);

    let (mut ss, mut out) = ([0u8; 48], [0u8; 97]);
    for bad in &bad_points {
        assert_eq!(
            kem::encap(bad, &[1u8; 48], &mut ss, &mut out),
            Err(Error::InvalidPublicKey)
        );
        assert_eq!(kem::decap(bad, &sk, &mut ss), Err(Error::InvalidPublicKey));
    }
    let n: [u8; 48] = h(
        "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973",
    );
    for bad_sk in [[0u8; 48], n, [0xff; 48]] {
        assert_eq!(
            kem::decap(&enc, &bad_sk, &mut ss),
            Err(Error::InvalidSecretKey)
        );
    }
}
