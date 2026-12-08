# Benchmarks

All numbers are median time per operation. They were measured on an Apple M4 Pro
(macOS) with Rust 1.98.1 and `cargo bench --bench p384` (criterion on native targets, a
simple timing loop on wasm32). The message is 64 bytes.

| Operation                   | aarch64 asm | aarch64 portable | x86_64 asm (Rosetta 2) | wasm32 SIMD128 (wasmtime 51) |
|-----------------------------|------------:|-----------------:|-----------------------:|-----------------------------:|
| ecdsa/keygen                |     26.8 µs |          52.4 µs |                55.6 µs |                      52.3 µs |
| ecdsa/sign                  |     31.4 µs |          57.0 µs |                60.3 µs |                      60.0 µs |
| ecdsa/sign (SigningKey)     |     31.4 µs |          57.0 µs |                60.3 µs |                      59.9 µs |
| ecdsa/verify                |     95.0 µs |         205.7 µs |               212.9 µs |                     217.8 µs |
| ecdsa/verify (VerifyingKey) |     55.9 µs |         112.9 µs |               120.6 µs |                     123.8 µs |
| kem/keygen                  |     28.6 µs |          54.2 µs |                58.0 µs |                      55.0 µs |
| kem/encap                   |    115.8 µs |         242.3 µs |               250.2 µs |                     256.5 µs |
| kem/decap                   |    113.9 µs |         241.5 µs |               247.5 µs |                     253.6 µs |

Notes:

* **x86_64** was measured under Rosetta 2 translation, which does not expose BMI2/ADX, so
  these numbers use the baseline `mul`/`adc` path. Treat them as relative numbers only:
  the asm path is about 1.8x faster than the portable code under the same translation.
  The MULX/ADCX/ADOX path was verified for correctness under QEMU (`-cpu max`) but has
  not been benchmarked on native Intel or AMD hardware.
* **wasm32** requires `-C target-feature=+simd128`; it is about 3.8x faster than the
  portable backend compiled for wasm32.
* `verify (VerifyingKey)` uses about 6 KiB of cached tables for Q and 2^192·Q, which halves
  the number of doublings. `kem::DecapsulationKey` saves one base-point multiplication
  per `decap` (about 25 µs on aarch64).

Reproduce:

```sh
cargo bench --bench p384                                  # native backend
cargo bench --bench p384 --features portable              # portable backend
cargo bench --bench p384 --target x86_64-apple-darwin
cargo bench --bench p384 --target wasm32-wasip1           # needs wasmtime
```
