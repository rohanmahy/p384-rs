#!/usr/bin/env python3
"""Independent pure-Python reference for DHKEM(P-384, HKDF-SHA384) (RFC 9180, KEM 0x0011).

Generates tests/vectors/dhkem_p384_vectors.json. No public HPKE vector set includes
KEM 0x0011, so this script is the oracle. Before generating, it validates its own curve
arithmetic against RFC 6979 A.2.6 and against the Wycheproof ECDH vectors.

Usage: python3 -I tools/gen_kem_vectors.py tests/vectors
"""
import hashlib
import hmac
import json
import os
import sys

P = 2**384 - 2**128 - 2**96 + 2**32 - 1
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973
A = P - 3
B = 0xB3312FA7E23EE7E4988E056BE3F82D19181D9C6EFE8141120314088F5013875AC656398D8A2ED19D2A85C8EDD3EC2AEF
G = (
    0xAA87CA22BE8B05378EB1C71EF320AD746E1D3B628BA79B9859F741E082542A385502F25DBF55296C3A545E3872760AB7,
    0x3617DE4A96262C6F5D9E98BF9292DC29F8F41DBD289A147CE9DA3113B5F0B8C00A60B1CE1D7E819D7A431D7C90EA0E5F,
)


def on_curve(pt):
    x, y = pt
    return (y * y - (x * x * x + A * x + B)) % P == 0


def add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = (3 * x1 * x1 + A) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    return (x3, (lam * (x1 - x3) - y1) % P)


def mul(k, pt):
    r = None
    for bit in bin(k)[2:]:
        r = add(r, r)
        if bit == "1":
            r = add(r, pt)
    return r


def i2b(v, n):
    return v.to_bytes(n, "big")


def encode(pt):
    return b"\x04" + i2b(pt[0], 48) + i2b(pt[1], 48)


def decode(buf):
    if len(buf) != 97 or buf[0] != 4:
        raise ValueError("bad encoding")
    x = int.from_bytes(buf[1:49], "big")
    y = int.from_bytes(buf[49:], "big")
    if x >= P or y >= P or not on_curve((x, y)):
        raise ValueError("invalid point")
    return (x, y)


# ---- HKDF-SHA384 / RFC 9180 labeled functions ----
SUITE_ID = b"KEM" + (0x0011).to_bytes(2, "big")


def extract(salt, ikm):
    return hmac.new(salt if salt else b"\x00" * 48, ikm, hashlib.sha384).digest()


def expand(prk, info, length):
    out, t, i = b"", b"", 1
    while len(out) < length:
        t = hmac.new(prk, t + info + bytes([i]), hashlib.sha384).digest()
        out += t
        i += 1
    return out[:length]


def labeled_extract(salt, label, ikm):
    return extract(salt, b"HPKE-v1" + SUITE_ID + label + ikm)


def labeled_expand(prk, label, info, length):
    return expand(prk, length.to_bytes(2, "big") + b"HPKE-v1" + SUITE_ID + label + info, length)


def derive_key_pair(ikm):
    dkp_prk = labeled_extract(b"", b"dkp_prk", ikm)
    for counter in range(256):
        cand = bytearray(labeled_expand(dkp_prk, b"candidate", bytes([counter]), 48))
        cand[0] &= 0xFF
        sk = int.from_bytes(cand, "big")
        if 0 < sk < N:
            return sk, mul(sk, G)
    raise RuntimeError("DeriveKeyPairError")


def extract_and_expand(dh, kem_context):
    eae_prk = labeled_extract(b"", b"eae_prk", dh)
    return labeled_expand(eae_prk, b"shared_secret", kem_context, 48)


def encap(pk_r_bytes, ikm_e):
    pk_r = decode(pk_r_bytes)
    sk_e, pk_e = derive_key_pair(ikm_e)
    dh = mul(sk_e, pk_r)
    if dh is None:
        raise ValueError("identity")
    dh_bytes = i2b(dh[0], 48)
    enc = encode(pk_e)
    return extract_and_expand(dh_bytes, enc + pk_r_bytes), enc, sk_e, dh_bytes


def decap(enc, sk_r):
    pk_e = decode(enc)
    dh = mul(sk_r, pk_e)
    pk_r = encode(mul(sk_r, G))
    return extract_and_expand(i2b(dh[0], 48), enc + pk_r)


# ---- self-validation ----
def self_check(vector_dir):
    assert on_curve(G)
    assert mul(N, G) is None
    # RFC 6979 A.2.6 key pair and SHA-384 "sample" signature (r = (kG).x mod n).
    x = 0x6B9D3DAD2E1B8C1C05B19875B6659F4DE23C3B667BF297BA9AA47740787137D896D5724E4C70A825F872C9EA60D2EDF5
    U = mul(x, G)
    assert U[0] == 0xEC3A4E415B4E19A4568618029F427FA5DA9A8BC4AE92E02E06AAE5286B300C64DEF8F0EA9055866064A254515480BC13
    assert U[1] == 0x8015D9B72D7D57244EA8EF9AC0C621896708A59367F9DFB9F54CA84B3F1C9DB1288B231C3AE0D4FE7344FD2533264720
    k = 0x94ED910D1A099DAD3254E9242AE85ABDE4BA15168EAF0CA87A555FD56D10FBCA2907E3E83BA95368623B8C4686915CF9
    r = mul(k, G)[0] % N
    assert r == 0x94EDBB92A5ECB8AAD4736E56C691916B3F88140666CE9FA73D64C4EA95AD133C81A648152E44ACF96E36DD1E80FABE46
    h = int.from_bytes(hashlib.sha384(b"sample").digest(), "big")
    s = pow(k, -1, N) * (h + r * x) % N
    assert s == 0x99EF4AEB15F178CEA1FE40DB2603138F130E740A19624526203B6351D0A3A94FA329C145786E679E7B82C71A38628AC8
    # Wycheproof ECDH: every valid uncompressed-point vector must match.
    with open(os.path.join(vector_dir, "ecdh_secp384r1_ecpoint_test.json")) as f:
        wp = json.load(f)
    checked = 0
    for grp in wp["testGroups"]:
        for t in grp["tests"]:
            if t["result"] != "valid" or not t["public"].startswith("04"):
                continue
            pt = decode(bytes.fromhex(t["public"]))
            d = int(t["private"], 16)
            assert i2b(mul(d, pt)[0], 48).hex() == t["shared"], t["tcId"]
            checked += 1
    assert checked > 10
    return checked


def main():
    vector_dir = sys.argv[1] if len(sys.argv) > 1 else "tests/vectors"
    n_wp = self_check(vector_dir)
    vectors = []
    # Deterministic IKMs of various lengths (RFC 9180 recommends >= Nsk bytes; shorter is still defined).
    lengths = [48, 48, 48, 64, 32, 1, 0, 100, 48, 48, 72, 48, 48, 48, 49, 47]
    for i, ln in enumerate(lengths):
        seed = hashlib.sha512(b"p384-rs kem vector %d" % i).digest() * 2
        ikm_r = seed[:ln]
        ikm_e = hashlib.sha512(b"p384-rs kem eph %d" % i).digest()[: max(ln, 48)]
        sk_r, pk_r = derive_key_pair(ikm_r)
        pk_r_bytes = encode(pk_r)
        ss, enc, sk_e, dh = encap(pk_r_bytes, ikm_e)
        assert decap(enc, sk_r) == ss
        vectors.append({
            "ikmR": ikm_r.hex(), "skRm": i2b(sk_r, 48).hex(), "pkRm": pk_r_bytes.hex(),
            "ikmE": ikm_e.hex(), "skEm": i2b(sk_e, 48).hex(), "enc": enc.hex(),
            "dh": dh.hex(), "shared_secret": ss.hex(),
        })
    out = os.path.join(vector_dir, "dhkem_p384_vectors.json")
    with open(out, "w") as f:
        json.dump({"kem_id": 17, "generator": "tools/gen_kem_vectors.py", "vectors": vectors}, f, indent=1)
    print(f"self-check ok ({n_wp} Wycheproof ECDH vectors); wrote {len(vectors)} vectors to {out}")


if __name__ == "__main__":
    main()
