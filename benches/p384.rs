//! Benchmarks. Native targets use criterion; wasm32 (WASI) uses a simple timing loop:
//!   cargo bench --target wasm32-wasip1   (with a wasmtime runner, see README)

use p384_rs::{ecdsa, kem};
use std::hint::black_box;

struct Fixture {
    sk: [u8; 48],
    pk: [u8; 97],
    sig: [u8; 96],
    enc: [u8; 97],
    msg: [u8; 64],
}

fn fixture() -> Fixture {
    let (mut sk, mut pk, mut sig) = ([0u8; 48], [0u8; 97], [0u8; 96]);
    ecdsa::keygen(&[7u8; 64], &mut sk, &mut pk);
    let msg = [0x5au8; 64];
    ecdsa::sign(&sk, &msg, &[9u8; 64], &mut sig).unwrap();
    let (mut ss, mut enc) = ([0u8; 48], [0u8; 97]);
    kem::encap(&pk, &[3u8; 48], &mut ss, &mut enc).unwrap();
    Fixture {
        sk,
        pk,
        sig,
        enc,
        msg,
    }
}

type Op<'a> = (&'static str, Box<dyn FnMut() + 'a>);

fn ops(f: &Fixture) -> Vec<Op<'_>> {
    let ssk = ecdsa::SigningKey::from_bytes(&f.sk).unwrap();
    let vk = ecdsa::VerifyingKey::from_bytes(&f.pk).unwrap();
    vec![
        (
            "ecdsa/keygen",
            Box::new(|| {
                let (mut sk, mut pk) = ([0u8; 48], [0u8; 97]);
                ecdsa::keygen(black_box(&[1u8; 64]), &mut sk, &mut pk);
                black_box((sk, pk));
            }),
        ),
        (
            "ecdsa/sign",
            Box::new(|| {
                let mut sig = [0u8; 96];
                ecdsa::sign(black_box(&f.sk), &f.msg, &[2u8; 64], &mut sig).unwrap();
                black_box(sig);
            }),
        ),
        (
            "ecdsa/sign (SigningKey)",
            Box::new(move || {
                let mut sig = [0u8; 96];
                ssk.sign(black_box(&f.msg), &[2u8; 64], &mut sig).unwrap();
                black_box(sig);
            }),
        ),
        (
            "ecdsa/verify",
            Box::new(|| {
                ecdsa::verify(black_box(&f.pk), &f.msg, &f.sig).unwrap();
            }),
        ),
        (
            "ecdsa/verify (VerifyingKey)",
            Box::new(move || {
                vk.verify(black_box(&f.msg), &f.sig).unwrap();
            }),
        ),
        (
            "kem/keygen",
            Box::new(|| {
                let (mut sk, mut pk) = ([0u8; 48], [0u8; 97]);
                kem::keygen(black_box(&[4u8; 48]), &mut sk, &mut pk).unwrap();
                black_box((sk, pk));
            }),
        ),
        (
            "kem/encap",
            Box::new(|| {
                let (mut ss, mut enc) = ([0u8; 48], [0u8; 97]);
                kem::encap(black_box(&f.pk), &[5u8; 48], &mut ss, &mut enc).unwrap();
                black_box((ss, enc));
            }),
        ),
        (
            "kem/decap",
            Box::new(|| {
                let mut ss = [0u8; 48];
                kem::decap(black_box(&f.enc), &f.sk, &mut ss).unwrap();
                black_box(ss);
            }),
        ),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use criterion::Criterion;
    let f = fixture();
    let mut c = Criterion::default().configure_from_args();
    for (name, mut op) in ops(&f) {
        c.bench_function(name, |b| b.iter(&mut op));
    }
    c.final_summary();
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use std::time::Instant;
    let f = fixture();
    for (name, mut op) in ops(&f) {
        for _ in 0..20 {
            op();
        }
        let mut iters = 1u64;
        loop {
            let t = Instant::now();
            for _ in 0..iters {
                op();
            }
            let el = t.elapsed();
            if el.as_millis() >= 1000 {
                println!(
                    "{name:<28} {:>10.2} µs/op ({iters} iters)",
                    el.as_secs_f64() * 1e6 / iters as f64
                );
                break;
            }
            iters *= 2;
        }
    }
}
