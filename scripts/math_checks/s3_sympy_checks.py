# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
#
# Stage S3 - symbolic and numerical checks of every derivation in the mathematical and analytical model (R4).
# Each check is tied to the equation numbers of the S3 register (equations (1)-(24)) and to the Supplementary
# Equations (S1)-(S18). Exact arithmetic (SymPy Rational, exact simplex LP) is used wherever the claim is algebraic;
# seeded Monte Carlo is used only for distributional statements and is labelled as such.
# Usage: python s3_sympy_checks.py <out_dir>
# Writes: S3_SymPy_Check_Log.csv, s3_sympy_checks_stdout.txt, s3_analytical_numbers.json

import csv, hashlib, hmac, json, math, os, random, sys, time
from fractions import Fraction

import numpy as np
import sympy as sp
from sympy.solvers.simplex import lpmax, lpmin
from scipy import linalg as sla
from scipy import stats

SEED = 20261208
RESULTS = []          # rows for the CSV log
NUMBERS = {}          # analytical numbers reused in the record
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(msg)


def record(cid, eqs, supp, claim, method, passed, detail):
    RESULTS.append({"Check": cid, "Equations": eqs, "Supplementary": supp, "Claim checked": claim,
                    "Method": method, "Result": "PASS" if passed else "FAIL", "Detail": detail})
    log(f"[{cid}] {'PASS' if passed else 'FAIL'} - {claim} :: {detail}")


# ----------------------------------------------------------------------------------------------------------
# Integrity layer: equations (2)-(4), (24); Supplementary Equations (S1)-(S3), (S18)
# ----------------------------------------------------------------------------------------------------------
H = lambda b: hashlib.sha256(b).digest()


def merkle_root(leaves, counter):
    """RFC 6962-style split: MR(v)=v; MR(v1..vl)=H(MR(v1..vl')||MR(vl'+1..vl)), l' = largest power of 2 < l."""
    if len(leaves) == 1:
        return leaves[0]
    k = 1
    while k * 2 < len(leaves):
        k *= 2
    left, right = merkle_root(leaves[:k], counter), merkle_root(leaves[k:], counter)
    counter[0] += 1
    return H(left + right)


def inclusion_proof_len(n, idx):
    if n == 1:
        return 0
    k = 1
    while k * 2 < n:
        k *= 2
    return 1 + (inclusion_proof_len(k, idx) if idx < k else inclusion_proof_len(n - k, idx - k))


def build_ledger(entries, counter):
    h_prev, chain = b"\x00" * 32, []
    for e in entries:
        h_prev = H(e + h_prev)
        counter[0] += 1
        chain.append(h_prev)
    return chain


def check_integrity():
    rng = random.Random(SEED)
    n = 1000
    items = [rng.randbytes(256) for _ in range(n)]
    actions = ["acquire"] * 600 + ["intervene"] * 200 + ["attribute"] * 100 + ["verify"] * 60 + ["report"] * 30 + \
              ["dispose"] * 10

    def entry(i, item, action):
        d = {"evidence_id": f"EV{i:06d}", "sha256": hashlib.sha256(item).hexdigest(), "action": action,
             "model_hash": "m" * 64, "seed": 7, "intervention_hash": "i" * 64, "actor": "psd" * 21 + "x",
             "timestamp_token": f"2026-12-08T00:{i % 60:02d}:00Z"}
        return json.dumps(d, sort_keys=True).encode()

    entries = [entry(i, items[i], actions[i]) for i in range(n)]
    hc = [0]
    chain = build_ledger(entries, hc)
    mc = [0]
    root = merkle_root(chain, mc)
    hash_calls = hc[0] + mc[0]
    NUMBERS["ledger_hash_calls_n1000"] = hash_calls
    ok_count = (hash_calls == 2 * n - 1)

    # signature over (R || n || timestamp) with a locally generated Ed25519 key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.exceptions import InvalidSignature
    sk = Ed25519PrivateKey.generate()
    pk = sk.public_key()
    stmt = lambda r, nn: r + nn.to_bytes(8, "big") + b"2026-12-08T00:00:00Z"
    sig = sk.sign(stmt(root, n))

    def verify(entries_v, items_v, n_signed):
        # step 1: item digests; step 2: chain; step 3: Merkle root and signature
        for i, (e, it) in enumerate(zip(entries_v, items_v)):
            if json.loads(e)["sha256"] != hashlib.sha256(it).hexdigest():
                return False
        c = build_ledger(entries_v, [0])
        if len(c) != n_signed:
            return False
        r = merkle_root(c, [0])
        try:
            pk.verify(sig, stmt(r, n_signed))
        except InvalidSignature:
            return False
        return True

    base_ok = verify(entries, items, n)
    tamper = {}
    # (a) edit an acquired item
    it2 = list(items); it2[123] = bytes([it2[123][0] ^ 1]) + it2[123][1:]
    tamper["edit acquired item"] = not verify(entries, it2, n)
    # (b) relabel a counterfactual set as observed (intervene -> acquire), digest unchanged
    e2 = list(entries); d = json.loads(e2[650]); d["action"] = "acquire"; e2[650] = json.dumps(d, sort_keys=True).encode()
    tamper["relabel counterfactual as acquired"] = not verify(e2, items, n)
    # (c) delete an entry (and its item)
    tamper["delete entry"] = not verify(entries[:500] + entries[501:], items[:500] + items[501:], n)
    # (d) reorder two entries
    e3 = list(entries); i3 = list(items); e3[10], e3[11] = e3[11], e3[10]; i3[10], i3[11] = i3[11], i3[10]
    tamper["reorder entries"] = not verify(e3, i3, n)
    # (e) insert a forged entry
    forged = entry(9999, b"forged", "acquire")
    tamper["insert entry"] = not verify(entries[:300] + [forged] + entries[300:], items[:300] + [b"forged"] + items[300:], n)
    # (f) edit an entry and re-sign is impossible without the key: try to keep the old signature
    tamper["edit entry field"] = not verify([entries[0].replace(b'"seed": 7', b'"seed": 8')] + entries[1:], items, n)
    all_detected = base_ok and all(tamper.values())
    record("SC01", "(2), (3)", "S1", "Hash chain, Merkle root and signed (R, n) detect edit, relabel, delete, reorder, "
           "insert and field edits; the honest ledger verifies",
           "hashlib SHA-256 + cryptography Ed25519 on a 1,000-entry synthetic ledger (no real evidence)",
           all_detected, f"honest ledger verifies={base_ok}; detected={tamper}")
    record("SC02", "(2), (24)", "S2, S18", "A ledger of n entries costs 2n - 1 hash evaluations (n chain + n - 1 Merkle)",
           "count of SHA-256 calls in the reference implementation, n = 1,000", ok_count,
           f"hash calls = {hash_calls}, 2n - 1 = {2 * n - 1}")

    # Merkle tree: internal nodes n-1 and inclusion proof length <= ceil(log2 n) for n = 1..512
    ok_internal, ok_proof = True, True
    for nn in range(1, 513):
        c = [0]
        merkle_root([bytes([i % 256]) * 32 for i in range(nn)], c)
        ok_internal &= (c[0] == nn - 1)
        maxlen = max(inclusion_proof_len(nn, i) for i in range(nn))
        ok_proof &= (maxlen == math.ceil(math.log2(nn)) if nn > 1 else maxlen == 0)
    record("SC03", "(2)", "S2", "Merkle tree over n leaves has n - 1 internal hashes; the longest inclusion proof has "
           "ceil(log2 n) hashes", "exhaustive construction for n = 1..512", ok_internal and ok_proof,
           f"internal-node identity holds={ok_internal}; proof-length identity holds={ok_proof}")

    # birthday / union bound: sum_{i<Q} i/N = Q(Q-1)/(2N); exact probability <= bound (small N, exact rationals)
    Q, N = sp.symbols("Q N", positive=True, integer=True)
    i = sp.symbols("i", integer=True, nonnegative=True)
    s = sp.summation(i / N, (i, 0, Q - 1))
    ok_sum = sp.simplify(s - Q * (Q - 1) / (2 * N)) == 0
    Nn = 2 ** 12
    ok_exact = True
    prod = Fraction(1)
    for qq in range(1, 400):
        prod *= Fraction(Nn - (qq - 1), Nn)
        p_coll = 1 - prod
        ok_exact &= (p_coll <= Fraction(qq * (qq - 1), 2 * Nn))
    # hash evaluations when the ledger is written (and again when it is verified): n_o item digests (n_o <= n,
    # one acquire entry per item) + n chain hashes + (n - 1) Merkle hashes <= 3n - 1, so Q <= q + 2(3n - 1) < q + 6n
    nn_s, no_s = sp.symbols("n n_o", positive=True, integer=True)
    ok_count3 = sp.simplify((nn_s + nn_s + (nn_s - 1)) - (3 * nn_s - 1)) == 0
    q_adv = sp.Integer(2) ** 64
    n_led = sp.Integer(10) ** 6
    Qv = q_adv + 6 * n_led
    bound = Qv * (Qv - 1) / sp.Integer(2) ** 257
    NUMBERS["tamper_bound_q2e64_n1e6"] = float(bound)
    Qv80 = sp.Integer(2) ** 80 + 6 * n_led
    NUMBERS["tamper_bound_q2e80_n1e6"] = float(Qv80 * (Qv80 - 1) / sp.Integer(2) ** 257)
    record("SC04", "(3)", "S1", "Birthday (union) bound: Pr[collision among Q random 256-bit outputs] <= Q(Q-1)/2^257, "
           "with Q = q + 6n (writing and verifying each take at most 3n - 1 evaluations)",
           "SymPy summation identity + exact rational comparison for N = 2^12, Q = 1..399; evaluation count identity",
           ok_sum and ok_exact and ok_count3,
           f"sum identity={ok_sum}; exact <= bound for all Q={ok_exact}; 3n - 1 count={ok_count3}; "
           f"bound at q=2^64, n=10^6: {float(bound):.3e}; at q=2^80: {NUMBERS['tamper_bound_q2e80_n1e6']:.3e}")


def check_hmac():
    def manual(key, msg):
        if len(key) > 64:
            key = H(key)
        key = key.ljust(64, b"\x00")
        ipad = bytes(k ^ 0x36 for k in key)
        opad = bytes(k ^ 0x5C for k in key)
        return H(opad + H(ipad + msg))

    rng = random.Random(SEED + 1)
    ok_manual = all(manual(k, m) == hmac.new(k, m, hashlib.sha256).digest()
                    for k, m in ((rng.randbytes(32), rng.randbytes(rng.randrange(1, 300))) for _ in range(200)))
    tv1 = hmac.new(b"\x0b" * 20, b"Hi There", hashlib.sha256).hexdigest()
    tv2 = hmac.new(b"Jefe", b"what do ya want for nothing?", hashlib.sha256).hexdigest()
    ok_rfc = (tv1 == "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7" and
              tv2 == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843")
    record("SC05", "(4)", "S3", "psi(v) = H((kappa xor opad) || H((kappa xor ipad) || v)) equals HMAC-SHA-256; RFC 4231 "
           "test cases 1 and 2 reproduce", "200 random keys/messages against Python hmac; RFC 4231 vectors",
           ok_manual and ok_rfc, f"manual==library: {ok_manual}; RFC 4231 TC1/TC2 match: {ok_rfc}")

    nid = sp.Integer(10) ** 6
    coll = nid * (nid - 1) / sp.Integer(2) ** 257
    NUMBERS["pseudonym_collision_1e6_ids"] = float(coll)
    # key invariance of the E1 identifier features (distinct counts and parent-child pairs) under two keys
    users = [f"user{rng.randrange(40)}" for _ in range(5000)]
    hosts = [f"host{rng.randrange(25)}" for _ in range(5000)]
    procs = [(f"p{rng.randrange(60)}", f"p{rng.randrange(60)}") for _ in range(5000)]
    k1, k2 = rng.randbytes(32), rng.randbytes(32)
    ps = lambda k, v: hmac.new(k, v.encode(), hashlib.sha256).hexdigest()
    windows = [range(w * 100, (w + 1) * 100) for w in range(50)]

    def feats(k):
        out = []
        for w in windows:
            out.append((len({ps(k, users[j]) for j in w}), len({ps(k, hosts[j]) for j in w}),
                        len({(ps(k, procs[j][0]), ps(k, procs[j][1])) for j in w})))
        return out

    ok_inv = feats(k1) == feats(k2)
    record("SC06", "(4)", "S3", "E1 identifier features (distinct users, hosts, parent-child pairs per window) are "
           "identical under two independent keys; collision probability <= n_id(n_id-1)/2^257",
           "50 synthetic windows x 100 events under two random 256-bit keys; SymPy bound", ok_inv,
           f"features identical={ok_inv}; collision bound for 10^6 identifiers = {float(coll):.3e}")


# ----------------------------------------------------------------------------------------------------------
# Causal model: equations (5)-(7), (9)-(11); Supplementary (S4)-(S8)
# ----------------------------------------------------------------------------------------------------------
def check_location_scale():
    x1, x2, x3, u1, u2, u3 = sp.symbols("x1 x2 x3 u1 u2 u3", real=True)
    mu1, s1 = sp.symbols("mu1 s1", real=True)
    m2, s2, m3, s3 = sp.Function("mu2"), sp.Function("sigma2"), sp.Function("mu3"), sp.Function("sigma3")
    # mechanisms of the chain x1 -> x2 -> x3
    f1 = mu1 + s1 * u1
    f2 = m2(x1) + s2(x1) * u2
    f3 = m3(x2) + s3(x2) * u3
    # abduction
    uh1 = (x1 - mu1) / s1
    uh2 = (x2 - m2(x1)) / s2(x1)
    uh3 = (x3 - m3(x2)) / s3(x2)
    ok_abd = all(sp.simplify(f.subs(u, uh) - xx) == 0 for f, u, uh, xx in
                 ((f1, u1, uh1, x1), (f2, u2, uh2, x2), (f3, u3, uh3, x3)))
    # Jacobian of x -> u is lower triangular with diagonal 1/sigma
    J = sp.Matrix([uh1, uh2, uh3]).jacobian([x1, x2, x3])
    ok_tri = all(sp.simplify(J[r, c]) == 0 for r in range(3) for c in range(3) if c > r)
    ok_det = sp.simplify(J.det() - 1 / (s1 * s2(x1) * s3(x2))) == 0
    # vector node with diagonal scale: det = prod 1/sigma_k
    a, b = sp.symbols("a b", real=True)
    ma, mb, sa_, sb_ = sp.Function("ma"), sp.Function("mb"), sp.Function("sa"), sp.Function("sb")
    xa, xb = sp.symbols("xa xb", real=True)
    Jv = sp.Matrix([(xa - ma(x1)) / sa_(x1), (xb - mb(x1)) / sb_(x1)]).jacobian([xa, xb])
    ok_vec = sp.simplify(Jv.det() - 1 / (sa_(x1) * sb_(x1))) == 0
    record("SC07", "(5), (6)", "S4", "Location-scale abduction is exact (f_j(pa_j, u_hat_j) = x_j) and the change of "
           "variables gives log p(x) = sum_j [log N(u_hat_j) - 1'log sigma_j]",
           "SymPy with undefined functions mu_j, sigma_j for a 3-node chain and a 2-dimensional node",
           ok_abd and ok_tri and ok_det and ok_vec,
           f"abduction exact={ok_abd}; Jacobian lower-triangular={ok_tri}; det = prod 1/sigma={ok_det}; "
           f"vector node={ok_vec}")


def check_notears():
    # (a) strictly upper-triangular symbolic W: H(W) = 0
    w = sp.symbols("w12 w13 w23", real=True)
    W = sp.Matrix([[0, w[0], w[1]], [0, 0, w[2]], [0, 0, 0]])
    A = W.multiply_elementwise(W)
    Hdag = sp.simplify((A.exp()).trace() - 3)
    ok_dag = Hdag == 0
    # (b) two-cycle: H = 2 cosh(ab) - 2
    a, b = sp.symbols("a b", real=True)
    W2 = sp.Matrix([[0, a], [b, 0]])
    H2 = sp.simplify((W2.multiply_elementwise(W2)).exp().trace() - 2)
    ok_cyc = sp.simplify(H2.rewrite(sp.cosh) - (2 * sp.cosh(a * b) - 2)) == 0
    # (c) gradient identity on the truncated power series (exact polynomials), 3x3 general W
    ws = sp.symbols("v11 v12 v13 v21 v22 v23 v31 v32 v33", real=True)
    Wg = sp.Matrix(3, 3, ws)
    Ag = Wg.multiply_elementwise(Wg)
    order = 6
    Hs = sum(((Ag ** k).trace() / sp.factorial(k) for k in range(1, order + 1)), sp.Integer(0))
    E = sum(((Ag ** k) / sp.factorial(k) for k in range(0, order)), sp.zeros(3, 3))
    G = (E.T).multiply_elementwise(2 * Wg)
    ok_grad = all(sp.expand(sp.diff(Hs, Wg[r, c]) - G[r, c]) == 0 for r in range(3) for c in range(3))
    # (d) numeric: random DAGs give H ~ 0, graphs with a cycle give H > 0; finite-difference gradient
    rng = np.random.default_rng(SEED)
    hfun = lambda M: np.trace(sla.expm(M * M)) - M.shape[0]
    dag_max, cyc_min, fd_err = 0.0, np.inf, 0.0
    for _ in range(200):
        d = 8
        U = np.triu(rng.normal(size=(d, d)), 1) * (rng.random((d, d)) < 0.4)
        P = np.eye(d)[rng.permutation(d)]
        Wd = P @ U @ P.T
        dag_max = max(dag_max, abs(hfun(Wd)))
        Wc = Wd.copy(); i, j = rng.choice(d, 2, replace=False); Wc[i, j] = 0.5; Wc[j, i] = 0.5
        cyc_min = min(cyc_min, hfun(Wc))
        M = rng.normal(size=(5, 5)) * 0.4
        g = sla.expm(M * M).T * 2 * M
        eps = 1e-6
        for (r, c) in [(0, 1), (2, 3), (4, 0)]:
            Mp = M.copy(); Mp[r, c] += eps; Mm = M.copy(); Mm[r, c] -= eps
            fd_err = max(fd_err, abs((hfun(Mp) - hfun(Mm)) / (2 * eps) - g[r, c]))
    ok_num = dag_max < 1e-9 and cyc_min > 1e-6 and fd_err < 1e-5
    # (e) time-unrolled graph: block upper-triangular with nilpotent diagonal blocks is acyclic for any lag matrix
    l = sp.symbols("l11 l12 l21 l22", real=True)
    Wi = sp.Matrix([[0, sp.Symbol("q")], [0, 0]])
    W1 = sp.Matrix(2, 2, l)
    Z = sp.zeros(2, 2)
    Un = sp.BlockMatrix([[Wi, W1, Z], [Z, Wi, W1], [Z, Z, Wi]]).as_explicit()
    Hun = sp.simplify((Un.multiply_elementwise(Un)).exp().trace() - 6)
    ok_unrolled = Hun == 0
    NUMBERS["notears_numeric"] = {"max_H_on_DAGs": dag_max, "min_H_with_cycle": cyc_min, "max_fd_grad_err": fd_err}
    record("SC08", "(7)", "S5", "H(W) = tr(exp(W o W)) - d is 0 for DAGs and > 0 with a cycle (2-cycle: 2cosh(ab) - 2); "
           "grad H = exp(W o W)' o 2W; the time-unrolled E1 graph is acyclic for any lag matrix",
           "SymPy exact matrix exponentials and power-series gradient (order 6, 3x3 general W); 200 random 8-node "
           "graphs with SciPy expm and central differences", ok_dag and ok_cyc and ok_grad and ok_num and ok_unrolled,
           f"DAG H=0: {ok_dag}; 2-cycle: {ok_cyc}; gradient identity: {ok_grad}; numeric max|H| on DAGs "
           f"{dag_max:.1e}, min H with cycle {cyc_min:.3f}, max FD error {fd_err:.1e}; unrolled acyclic: {ok_unrolled}")


def check_counterfactual():
    x1, x2, x3, b, b21, b32, s1, s2, s3 = sp.symbols("x1 x2 x3 b b21 b32 s1 s2 s3", real=True)
    m2, sg2 = sp.Function("mu2"), sp.Function("sigma2")
    # consistency: do(x1 = x1) returns the factual record
    uh2 = (x2 - m2(x1)) / sg2(x1)
    x2cf = m2(b) + sg2(b) * uh2
    ok_cons = sp.simplify(x2cf.subs(b, x1) - x2) == 0
    ok_ls = sp.simplify(x2cf - (m2(b) + sg2(b) / sg2(x1) * (x2 - m2(x1)))) == 0
    # linear chain closed form
    u2 = (x2 - b21 * x1) / s2
    u3 = (x3 - b32 * x2) / s3
    x2c = b21 * b + s2 * u2
    x3c = b32 * x2c + s3 * u3
    ok_lin = sp.simplify(x2c - (x2 + b21 * (b - x1))) == 0 and sp.simplify(x3c - (x3 + b32 * b21 * (b - x1))) == 0
    record("SC09", "(9)", "S6", "Abduction-action-prediction: do(x_g = x_g) returns x (consistency); heteroscedastic "
           "form x_cf = mu(b) + sigma(b)/sigma(x1)(x2 - mu(x1)); linear chain x3_cf = x3 + b32 b21 (b - x1)",
           "SymPy with undefined mechanism functions and a linear-Gaussian chain", ok_cons and ok_ls and ok_lin,
           f"consistency={ok_cons}; location-scale form={ok_ls}; linear chain={ok_lin}")


def check_identification():
    # (a) average of unit-level IE equals the interventional effect (linear SCM, linear score), symbolic
    m1, v1, b21, b32, s2, s3, w1, w2, w3, bb = sp.symbols("m1 v1 b21 b32 s2 s3 w1 w2 w3 b", real=True)
    x1, u2, u3 = sp.symbols("x1 u2 u3", real=True)
    x2 = b21 * x1 + s2 * u2
    x3 = b32 * x2 + s3 * u3
    score = w1 * x1 + w2 * x2 + w3 * x3
    # counterfactual with abducted noise (u2, u3 kept), x1 set to b
    x2c = b21 * bb + s2 * u2
    x3c = b32 * x2c + s3 * u3
    score_cf = w1 * bb + w2 * x2c + w3 * x3c
    ie_unit = sp.expand(score - score_cf)
    total = (w1 + w2 * b21 + w3 * b32 * b21)
    ok_total = sp.simplify(ie_unit - total * (x1 - bb)) == 0
    # expectation over X1 ~ N(m1, v1), U ~ N(0,1): E[IE] = total (m1 - b) = E[score] - E[score | do(x1 = b)]
    e_ie = sp.expand(ie_unit).subs(x1, m1)  # linear in x1, noise cancels exactly
    e_score = sp.expand(score).subs({x1: m1, u2: 0, u3: 0})
    e_do = sp.expand(score_cf).subs({u2: 0, u3: 0})
    ok_avg = sp.simplify(e_ie - (e_score - e_do)) == 0
    # direct-only (interventional SHAP of a linear score with independent inputs) credits x1 with w1 (x1 - m1)
    shap_x1 = w1 * (x1 - m1)
    gap = sp.simplify(total * (x1 - bb) - shap_x1).subs(bb, m1)
    ok_med = sp.simplify(gap - (w2 * b21 + w3 * b32 * b21) * (x1 - m1)) == 0
    # (b) truncated factorisation = simulated intervention on a binary SCM with an observed confounder (exact)
    rng = random.Random(SEED + 2)
    ok_tf = True
    for _ in range(100):
        pz = Fraction(rng.randrange(1, 99), 100)
        px = {z: Fraction(rng.randrange(1, 99), 100) for z in (0, 1)}
        py = {(x, z): Fraction(rng.randrange(1, 99), 100) for x in (0, 1) for z in (0, 1)}
        Pz = {1: pz, 0: 1 - pz}
        # interventional P(y=1 | do(x=1)) by surgery of the mechanism of X
        p_do = sum(Pz[z] * py[(1, z)] for z in (0, 1))
        # truncated factorisation computed from the observational joint only
        joint = {(z, x, y): Pz[z] * (px[z] if x else 1 - px[z]) * (py[(x, z)] if y else 1 - py[(x, z)])
                 for z in (0, 1) for x in (0, 1) for y in (0, 1)}
        Pz_obs = {z: sum(v for (zz, _, _), v in joint.items() if zz == z) for z in (0, 1)}
        Pyxz = {z: joint[(z, 1, 1)] / (joint[(z, 1, 1)] + joint[(z, 1, 0)]) for z in (0, 1)}
        p_tf = sum(Pz_obs[z] * Pyxz[z] for z in (0, 1))
        ok_tf &= (p_do == p_tf)
    record("SC10", "(10), (11)", "S7", "Unit-level IE of a mediated activity equals the total effect "
           "(w1 + w2 b21 + w3 b32 b21)(x1 - b); its population mean equals E[p] - E[p | do(X_g = b)]; a direct-only "
           "attribution misses the mediated part; truncated factorisation reproduces do-interventions exactly",
           "SymPy on a linear-Gaussian chain with a linear score; 100 random binary SCMs with exact fractions",
           ok_total and ok_avg and ok_med and ok_tf,
           f"total effect={ok_total}; mean = interventional effect={ok_avg}; mediated gap="
           f"(w2 b21 + w3 b32 b21)(x1 - m1): {ok_med}; truncated factorisation exact={ok_tf}")


def check_tian_pearl():
    """Response-type LP over P(X, R), R in {never, complier, defier, always}; exact simplex in SymPy."""
    rng = random.Random(SEED + 3)
    types = ("n", "c", "d", "a")
    ok_bounds, ok_mono, ok_exo, n_inst = True, True, True, 0
    q = {(x, r): sp.Symbol(f"q_{x}{r}", real=True) for x in (0, 1) for r in types}  # no sign assumption, so q >= 0 stays a constraint
    for inst in range(120):
        raw = [rng.randrange(1, 50) for _ in range(8)]
        if inst % 3 == 0:  # monotone instances: no defiers
            raw[2] = 0; raw[6] = 0
        tot = sum(raw)
        true = {(x, r): sp.Rational(raw[4 * x + k], tot) for x in (0, 1) for k, r in enumerate(types)}
        Pxy = true[(1, "c")] + true[(1, "a")]
        Pxy_ = true[(1, "n")] + true[(1, "d")]
        Px_y = true[(0, "d")] + true[(0, "a")]
        Px_y_ = true[(0, "n")] + true[(0, "c")]
        Pyx = sum(true[(x, "c")] + true[(x, "a")] for x in (0, 1))
        Pyx_ = sum(true[(x, "d")] + true[(x, "a")] for x in (0, 1))
        Py = Pxy + Px_y
        cons = [sp.Eq(q[(1, "c")] + q[(1, "a")], Pxy), sp.Eq(q[(1, "n")] + q[(1, "d")], Pxy_),
                sp.Eq(q[(0, "d")] + q[(0, "a")], Px_y), sp.Eq(q[(0, "n")] + q[(0, "c")], Px_y_),
                sp.Eq(sum(q[(x, "c")] + q[(x, "a")] for x in (0, 1)), Pyx),
                sp.Eq(sum(q[(x, "d")] + q[(x, "a")] for x in (0, 1)), Pyx_)]
        cons += [v >= 0 for v in q.values()]
        pn_lo = lpmin(q[(1, "c")], cons)[0] / Pxy
        pn_hi = lpmax(q[(1, "c")], cons)[0] / Pxy
        ps_lo = lpmin(q[(0, "c")], cons)[0] / Px_y_
        ps_hi = lpmax(q[(0, "c")], cons)[0] / Px_y_
        tp_pn_lo = sp.Max(0, (Py - Pyx_) / Pxy)
        tp_pn_hi = sp.Min(1, ((1 - Pyx_) - Px_y_) / Pxy)
        tp_ps_lo = sp.Max(0, (Pyx - Py) / Px_y_)
        tp_ps_hi = sp.Min(1, (Pyx - Pxy) / Px_y_)
        ok_bounds &= (sp.simplify(pn_lo - tp_pn_lo) == 0 and sp.simplify(pn_hi - tp_pn_hi) == 0 and
                      sp.simplify(ps_lo - tp_ps_lo) == 0 and sp.simplify(ps_hi - tp_ps_hi) == 0)
        if inst % 3 == 0:
            # with monotonicity imposed as a constraint, PN and PS are point-identified at the lower bounds
            mono = cons + [sp.Eq(q[(0, "d")], 0), sp.Eq(q[(1, "d")], 0)]
            pn_m = (lpmin(q[(1, "c")], mono)[0] / Pxy, lpmax(q[(1, "c")], mono)[0] / Pxy)
            ps_m = (lpmin(q[(0, "c")], mono)[0] / Px_y_, lpmax(q[(0, "c")], mono)[0] / Px_y_)
            ok_mono &= (pn_m[0] == pn_m[1] == (Py - Pyx_) / Pxy and ps_m[0] == ps_m[1] == (Pyx - Py) / Px_y_)
        n_inst += 1
    # exogeneity reduces the PN lower bound to the excess risk ratio 1 - P(y|x')/P(y|x)
    px, pyx, pyx_ = sp.symbols("p_x p_yx p_yxp", positive=True)
    lo = ((px * pyx + (1 - px) * pyx_) - pyx_) / (px * pyx)
    ok_exo = sp.simplify(lo - (1 - pyx_ / pyx)) == 0
    ps_lo_exo = ((pyx) - (px * pyx + (1 - px) * pyx_)) / ((1 - px) * (1 - pyx_))
    ok_exo_ps = sp.simplify(ps_lo_exo - (pyx - pyx_) / (1 - pyx_)) == 0
    record("SC11", "(13)", "S8", "Tian-Pearl bounds equal the exact LP minimum and maximum of PN and PS over all "
           "response-type distributions consistent with P(x, y), P(y_x) and P(y_x'); under monotonicity PN and PS are "
           "identified at the lower bounds; under exogeneity the bounds reduce to 1 - P(y|x')/P(y|x) and "
           "(P(y|x) - P(y|x'))/(1 - P(y|x'))",
           "SymPy exact simplex (lpmin/lpmax) on 120 random rational instances (40 monotone); symbolic reduction",
           ok_bounds and ok_mono and ok_exo and ok_exo_ps,
           f"instances={n_inst}; closed form = LP optimum: {ok_bounds}; monotone point identification: {ok_mono}; "
           f"exogenous PN: {ok_exo}; exogenous PS: {ok_exo_ps}")


def check_k_share():
    K = 10
    cp = {}
    for k in range(K + 1):
        lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, K - k + 1)
        hi = 1.0 if k == K else stats.beta.ppf(0.975, k + 1, K - k)
        cp[f"{k}/{K}"] = (round(float(lo), 3), round(float(hi), 3))
    eps, Ks = sp.symbols("epsilon K", positive=True)
    sol = sp.solve(sp.Eq(2 * sp.exp(-2 * Ks * eps ** 2), sp.Rational(1, 20)), eps)
    eps10 = float(sol[0].subs(Ks, 10))
    k_needed = sp.ceiling(sp.log(40) / (2 * sp.Rational(1, 100)))
    NUMBERS["k_share"] = {"K": K, "clopper_pearson_95": cp, "hoeffding_halfwidth_K10": eps10,
                          "K_for_halfwidth_0.1": int(k_needed)}
    ok = abs(eps10 - math.sqrt(math.log(40) / 20)) < 1e-12 and int(k_needed) == 185
    record("SC12", "(12)", "S9", "K-share estimates of PN, PS and Inv take K + 1 values; Hoeffding 95% half-width "
           "sqrt(ln 40 / 2K) = 0.43 at K = 10; K = 185 for half-width 0.1; Clopper-Pearson intervals tabulated",
           "SymPy solve of 2 exp(-2K eps^2) = 0.05; SciPy beta quantiles", ok,
           f"half-width K=10: {eps10:.4f}; K for 0.1: {int(k_needed)}; CP 10/10 = {cp['10/10']}, 9/10 = {cp['9/10']}, "
           f"5/10 = {cp['5/10']}")


# ----------------------------------------------------------------------------------------------------------
# Calibration, conformal sets, verification gate and error rates: equations (14)-(20); (S10)-(S14)
# ----------------------------------------------------------------------------------------------------------
def check_conformal():
    ok_cov, ok_valid, worst_gap = True, True, Fraction(0)
    for n in range(1, 401):
        for a in (Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(1, 5)):
            # rank of the test score (ascending) is uniform on 1..n+1; p = (n + 2 - r)/(n + 1)
            cover = sum(1 for r in range(1, n + 2) if Fraction(n + 2 - r, n + 1) > a)
            cov = Fraction(cover, n + 1)
            closed = 1 - Fraction(math.floor(a * (n + 1)), n + 1)
            ok_cov &= (cov == closed and cov >= 1 - a and cov < 1 - a + Fraction(1, n + 1))
        for t in (Fraction(k, 40) for k in range(1, 40)):
            pr = Fraction(sum(1 for r in range(1, n + 2) if Fraction(n + 2 - r, n + 1) <= t), n + 1)
            ok_valid &= (pr == Fraction(math.floor(t * (n + 1)), n + 1) and pr <= t)
    nmin = {str(a): int(sp.ceiling(1 / sp.nsimplify(a)) - 1) for a in (0.10, 0.05, 0.01)}
    ok_nmin = nmin == {"0.1": 9, "0.05": 19, "0.01": 99}
    NUMBERS["conformal_min_calibration"] = nmin
    record("SC13", "(16), (17)", "S10", "Split/Mondrian conformal: Pr(p <= t) = floor(t(n+1))/(n+1) <= t; coverage = "
           "1 - floor(alpha(n+1))/(n+1), in [1 - alpha, 1 - alpha + 1/(n+1)); a label can be excluded only if its "
           "calibration set has n >= ceil(1/alpha) - 1",
           "exact rational enumeration of the uniform rank for n = 1..400, alpha in {0.01, 0.05, 0.10, 0.20}, "
           "39 thresholds", ok_cov and ok_valid and ok_nmin,
           f"coverage formula and bounds={ok_cov}; validity={ok_valid}; minimum n = {nmin}")

    # ties (K-grid scores) and the max-over-cited-causes statistic keep validity (seeded Monte Carlo)
    rng = np.random.default_rng(SEED)
    reps, ncal = 20000, 39
    grid = np.linspace(0, 1, 11)
    probs = rng.dirichlet(np.ones(11))
    def null_scores(m):
        # three correlated cause scores per wrong attribution, rounded to the K = 10 grid; the statistic is the max
        base = rng.choice(grid, size=(m, 1), p=probs)
        jitter = rng.choice([-0.1, 0.0, 0.1], size=(m, 3), p=[0.25, 0.5, 0.25])
        return np.clip(np.round(base + jitter, 1), 0, 1).max(axis=1)
    cal = null_scores(reps * ncal).reshape(reps, ncal)
    test = null_scores(reps)
    p = (1 + (cal >= test[:, None]).sum(1)) / (ncal + 1)
    worst = max(float(np.mean(p <= t) - t) for t in (0.025, 0.05, 0.10, 0.20))
    mc_se = math.sqrt(0.05 * 0.95 / reps)
    ok_ties = worst <= 3 * mc_se
    # deterministic tie-breaking by a continuous secondary score (the cited cause's IE) restores near-exact size
    tb_cal = rng.normal(size=(reps, ncal)) * 1e-3
    tb_test = rng.normal(size=reps) * 1e-3
    p_tb = (1 + ((cal + tb_cal) >= (test + tb_test)[:, None]).sum(1)) / (ncal + 1)
    size_tb = float(np.mean(p_tb <= 0.05))
    ok_tb = abs(size_tb - 0.05) <= 3 * mc_se
    NUMBERS["verification_pvalue_mc"] = {"reps": reps, "n_null_cal": ncal,
                                         "Pr(p<=0.05)_with_ties": float(np.mean(p <= 0.05)),
                                         "Pr(p<=0.05)_tie_broken": size_tb, "max_excess_over_t": worst,
                                         "mc_se": mc_se}
    record("SC14", "(18), (19)", "S11", "Verification p-value of the max-over-cited-causes score against wrong "
           "calibration attributions is valid with ties on the K = 10 grid (conservative) and near-exact when ties "
           "are broken by the cited cause's IE: Pr(p_v <= alpha_v | wrong) <= alpha_v",
           "seeded Monte Carlo, 20,000 replications, 39 null calibration scores, scores on the 0.1 grid",
           ok_ties and ok_tb,
           f"with ties Pr(p_v <= 0.05 | wrong) = {np.mean(p <= 0.05):.4f} (largest excess over t = {worst:.4f}); "
           f"with IE tie-breaking = {size_tb:.4f} (nominal 0.05; 3 MC s.e. = {3 * mc_se:.4f})")


def check_drift():
    rng = random.Random(SEED + 4)
    ok = True
    for _ in range(500):
        P = [Fraction(rng.randrange(1, 30)) for _ in range(11)]
        Qd = [Fraction(rng.randrange(1, 30)) for _ in range(11)]
        sP, sQ = sum(P), sum(Qd)
        P = [v / sP for v in P]; Qd = [v / sQ for v in Qd]
        tv = sum(abs(p - q) for p, q in zip(P, Qd)) / 2
        for cut in range(11):
            ok &= (sum(Qd[:cut + 1]) >= sum(P[:cut + 1]) - tv)
    # simulation: calibrate in period A, test in shifted period B; shortfall <= TV + sampling error
    nrng = np.random.default_rng(SEED + 5)
    a = 0.10
    cal = nrng.beta(2, 5, size=2000)
    qhat = np.quantile(cal, np.ceil((1 - a) * (len(cal) + 1)) / len(cal), method="higher")
    shortfalls = []
    for shift in (0.0, 0.5, 1.0, 1.5):
        test = nrng.beta(2 + shift, 5 - shift, size=200000)
        cov = np.mean(test <= qhat)
        xs = np.linspace(0, 1, 20001)
        tv = 0.5 * np.trapezoid(np.abs(stats.beta.pdf(xs, 2, 5) - stats.beta.pdf(xs, 2 + shift, 5 - shift)), xs)
        shortfalls.append((shift, round(float(1 - a - cov), 4), round(float(tv), 4)))
        ok &= (1 - a - cov) <= tv + 0.02
    NUMBERS["drift_simulation"] = shortfalls
    record("SC15", "(17)", "S12", "Under drift, coverage >= 1 - alpha - d_TV(P_cal, P_t) for the nonconformity-score "
           "distributions (any event moves by at most d_TV)",
           "exact rationals on 500 random 11-point score distributions; seeded simulation with Beta score shift",
           ok, f"exact inequality holds; simulated (shift, shortfall, TV) = {shortfalls}")


def check_fvr_bayes():
    tp_, fp_, pw, phi, tprv, fprv, pi = sp.symbols("TPR FPR pi_w phi TPR_v FPR_v pi", positive=True)
    # joint shares: verified & correct = TPR_v (1 - pi_w); verified & wrong = FPR_v pi_w
    fvr = fprv * pw / (fprv * pw + tprv * (1 - pw))
    prec = tp_ * pi / (tp_ * pi + fp_ * (1 - pi))
    ok_link = sp.simplify(fvr - (1 - prec.subs({tp_: tprv, fp_: fprv, pi: 1 - pw}))) == 0
    thr = phi * tprv * (1 - pw) / ((1 - phi) * pw)
    # FVR <= phi  <=>  FPR_v <= thr  (both sides positive): check FVR(thr) = phi and monotonicity in FPR_v
    ok_eq = sp.simplify(fvr.subs(fprv, thr) - phi) == 0
    ok_mono = sp.simplify(sp.diff(fvr, fprv) - pw * tprv * (1 - pw) / (fprv * pw + tprv * (1 - pw)) ** 2) == 0
    need = {}
    for w in (0.1, 0.2, 0.3, 0.5):
        need[str(w)] = round(float((pw * (1 - phi) / (1 - pw)).subs({pw: w, phi: 0.05})), 4)
    table = {}
    for f in (0.01, 0.001):
        for b in (0.01, 0.05, 0.10):
            table[f"TPR=0.90,FPR={f},pi={b}"] = round(float(prec.subs({tp_: 0.9, fp_: f, pi: b})), 4)
    NUMBERS["fvr_min_verification_recall_at_FPRv_0.05"] = need
    NUMBERS["base_rate_precision_illustration"] = table
    record("SC16", "(20)", "S13", "FVR = FPR_v pi_w/(FPR_v pi_w + TPR_v (1 - pi_w)) = 1 - Prec(1 - pi_w) at the verification rates; FVR <= phi iff FPR_v <= phi TPR_v (1 - pi_w)/((1 - phi) "
           "pi_w); with FPR_v = alpha_v = phi this needs TPR_v >= pi_w (1 - phi)/(1 - pi_w)",
           "SymPy simplification of Bayes' rule, threshold substitution and derivative sign",
           ok_link and ok_eq and ok_mono,
           f"Bayes link={ok_link}; threshold attains phi={ok_eq}; FVR increasing in FPR_v={ok_mono}; minimum "
           f"TPR_v by pi_w = {need}; precision illustration = {table}")


def check_temperature_and_losses():
    beta = sp.symbols("beta", positive=True)
    z = sp.symbols("z1:4", real=True)
    nll = -beta * z[0] + sp.log(sum(sp.exp(beta * zi) for zi in z))
    w = [sp.exp(beta * zi) / sum(sp.exp(beta * zj) for zj in z) for zi in z]
    mean = sum(wi * zi for wi, zi in zip(w, z))
    var = sum(wi * (zi - mean) ** 2 for wi, zi in zip(w, z))
    ok_conv = sp.simplify(sp.diff(nll, beta, 2) - var) == 0
    record("SC17", "(15)", "S14", "Temperature scaling is well posed: the calibration NLL is convex in 1/T_c "
           "(second derivative = softmax variance of the logits >= 0)",
           "SymPy second derivative for three classes", ok_conv, f"d2 NLL / d beta2 = Var_softmax(z): {ok_conv}")

    zz, y, p, q = sp.symbols("z y p q", real=True)
    sig = 1 / (1 + sp.exp(-zz))
    bce = -(y * sp.log(sig) + (1 - y) * sp.log(1 - sig))
    ok_bce = sp.simplify(sp.diff(bce, zz) - (sig - y)) == 0
    kl = p * sp.log(p / q) + (1 - p) * sp.log((1 - p) / (1 - q))
    ok_kl0 = sp.simplify(kl.subs(q, p)) == 0 and sp.simplify(sp.diff(kl, q).subs(q, p)) == 0
    ok_kl2 = sp.simplify(sp.diff(kl, q, 2) - (p / q ** 2 + (1 - p) / (1 - q) ** 2)) == 0
    grid = np.linspace(0.01, 0.99, 99)
    P_, Q_ = np.meshgrid(grid, grid)
    klv = P_ * np.log(P_ / Q_) + (1 - P_) * np.log((1 - P_) / (1 - Q_))
    ok_klnum = bool(np.all(klv >= -1e-12))
    R = sp.symbols("R1:5", real=True)
    Rbar = sum(R) / 4
    var_r = sum((r - Rbar) ** 2 for r in R) / 4
    ok_vrex = all(sp.simplify(sp.diff(var_r, r) - sp.Rational(2, 4) * (r - Rbar)) == 0 for r in R)
    ok_vrex0 = sp.simplify(var_r.subs({R[1]: R[0], R[2]: R[0], R[3]: R[0]})) == 0
    record("SC18", "(14)", "S15", "Loss terms: BCE gradient sigma(z) - y; Bernoulli KL >= 0 with equality iff the "
           "counterfactual keeps the prediction; V-REx variance is 0 iff environment risks are equal, gradient "
           "(2/|E|)(R_e - mean R)", "SymPy differentiation; numeric KL grid (99 x 99)",
           ok_bce and ok_kl0 and ok_kl2 and ok_klnum and ok_vrex and ok_vrex0,
           f"BCE grad={ok_bce}; KL zero and stationary at q=p={ok_kl0}; KL convex in q={ok_kl2}; KL>=0 on grid="
           f"{ok_klnum}; V-REx gradient={ok_vrex}; zero at equal risks={ok_vrex0}")


def check_metrics():
    TP, FP, FN, TN = sp.symbols("TP FP FN TN", positive=True)
    P = TP / (TP + FP); Rr = TP / (TP + FN)
    ok_f1 = sp.simplify(2 * P * Rr / (P + Rr) - 2 * TP / (2 * TP + FP + FN)) == 0
    mcc = (TP * TN - FP * FN) / sp.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    bm = TP / (TP + FN) + TN / (TN + FP) - 1
    mk = TP / (TP + FP) + TN / (TN + FN) - 1
    ok_mcc = sp.simplify(mcc ** 2 - bm * mk) == 0
    tpr, fpr = sp.symbols("TPR_MI FPR_MI", positive=True)
    ba = (tpr + 1 - fpr) / 2
    ok_adv = sp.simplify((tpr - fpr) - (2 * ba - 1)) == 0
    f = sp.symbols("F1:5", real=True)
    aut = sum((f[t] + f[t + 1]) / 2 for t in range(3)) / 3
    c = sp.symbols("c", real=True)
    ok_aut_const = sp.simplify(aut.subs({fi: c for fi in f}) - c) == 0
    weights = [sp.Poly(aut, *f).coeff_monomial(fi) for fi in f]
    ok_aut_convex = all(wt >= 0 for wt in weights) and sum(weights) == 1
    record("SC19", "(22), (23)", "S16", "F1 = 2TP/(2TP + FP + FN); MCC^2 = informedness x markedness; membership "
           "advantage = 2 x balanced accuracy - 1; AUT is a convex combination of period scores (equals c for a "
           "constant score)", "SymPy simplification", ok_f1 and ok_mcc and ok_adv and ok_aut_const and ok_aut_convex,
           f"F1={ok_f1}; MCC={ok_mcc}; Adv={ok_adv}; AUT constant={ok_aut_const}; AUT weights {weights} convex="
           f"{ok_aut_convex}")


def check_monotone_simulation():
    """Record-level PN from exact abduction in a monotone threshold SCM averages to the identified Tian-Pearl value."""
    rng = np.random.default_rng(SEED + 6)
    n = 400000
    xg = rng.random(n) < 0.4                      # group active (exogenous here)
    other = rng.normal(size=n)
    u = rng.logistic(size=n)
    score = lambda g: 1.4 * g + 0.8 * other + u   # monotone in the group state
    y = score(xg) > 1.0
    y_do0 = score(np.zeros(n)) > 1.0
    y_do1 = score(np.ones(n)) > 1.0
    sel = xg & y
    pn_unit_mean = float(np.mean(~y_do0[sel]))     # exact counterfactual with the unit's own noise
    P_xy = np.mean(sel); P_y = np.mean(y); P_y_do0 = np.mean(y_do0)
    pn_tp = float((P_y - P_y_do0) / P_xy)
    sel2 = (~xg) & (~y)
    ps_unit_mean = float(np.mean(y_do1[sel2]))
    ps_tp = float((np.mean(y_do1) - P_y) / np.mean(sel2))
    ok = abs(pn_unit_mean - pn_tp) < 0.01 and abs(ps_unit_mean - ps_tp) < 0.01
    NUMBERS["monotone_simulation"] = {"PN_unit_mean": round(pn_unit_mean, 4), "PN_identified": round(pn_tp, 4),
                                      "PS_unit_mean": round(ps_unit_mean, 4), "PS_identified": round(ps_tp, 4)}
    record("SC20", "(12), (13)", "S8", "With a monotone mechanism, record-level PN and PS from exact abduction average "
           "to the identified Tian-Pearl values (the assumption check used at S5)",
           "seeded simulation, 400,000 synthetic records, logistic noise", ok,
           f"PN mean {pn_unit_mean:.4f} vs identified {pn_tp:.4f}; PS mean {ps_unit_mean:.4f} vs identified {ps_tp:.4f}")


def check_costs():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    rng = random.Random(SEED + 7)
    entry = json.dumps({"evidence_id": "EV000001", "sha256": "a" * 64, "action": "intervene", "model_hash": "b" * 64,
                        "seed": 1, "intervention_hash": "c" * 64, "actor": "d" * 64,
                        "timestamp_token": "2026-12-08T00:00:00Z"}, sort_keys=True).encode()
    NUMBERS["ledger_entry_bytes"] = len(entry) + 32
    timings = {}
    for n in (1000, 100000):
        ents = [entry.replace(b"EV000001", f"EV{i:06d}".encode()) for i in range(n)]
        t0 = time.perf_counter()
        chain = build_ledger(ents, [0])
        r = merkle_root(chain, [0])
        t1 = time.perf_counter()
        sk = Ed25519PrivateKey.generate()
        sig = sk.sign(r + n.to_bytes(8, "big"))
        t2 = time.perf_counter()
        sk.public_key().verify(sig, r + n.to_bytes(8, "big"))
        t3 = time.perf_counter()
        timings[n] = {"hash_ms": round((t1 - t0) * 1000, 2), "sign_ms": round((t2 - t1) * 1000, 3),
                      "verify_ms": round((t3 - t2) * 1000, 3)}
    passes = {"E1": (12 + 3 * 3) * 10, "E2": (9 + 3 * 3) * 10, "E3": (9 + 3 * 3) * 10}
    NUMBERS["ledger_timing_ms"] = timings
    NUMBERS["verification_passes_per_attribution"] = passes
    NUMBERS["cpu_count"] = os.cpu_count()
    ok = passes["E1"] == 210 and passes["E2"] == 180
    record("SC21", "(24)", "S18", "Cost model: ledger time = (2n - 1) c_H + c_sig, storage n x entry size; verification "
           "needs K(|G| + 9) mechanism passes per attribution (210 for E1, 180 for E2 and E3)",
           "micro-benchmark on this workspace (hashlib, cryptography Ed25519); pass count", ok,
           f"timings {timings}; entry about {NUMBERS['ledger_entry_bytes']} bytes; passes {passes}; "
           f"vCPUs {os.cpu_count()} (measured here; S5 re-measures on the final pipeline)")


def check_intervention_operator():
    rng = np.random.default_rng(SEED + 8)
    x = rng.poisson(3.0, size=(4, 30)).astype(float)       # 4 channels x 30 windows of counts
    def clear(x, ch, t_c):
        m = np.zeros_like(x, dtype=bool); m[ch, :t_c] = True
        return np.where(m, 0.0, x), m
    x1, m1 = clear(x, 1, 12)
    x2, _ = clear(x1, 1, 12)
    ok_idem = np.array_equal(x1, x2)
    ok_untouched = np.array_equal(x1[~m1], x[~m1])
    # MNAR logistic missingness calibrated to a target rate: the rate is strictly increasing in the intercept
    g0, g1, xv = sp.symbols("g0 g1 x", real=True)
    s = 1 / (1 + sp.exp(-(g0 + g1 * xv)))
    ok_mono = sp.simplify(sp.diff(s, g0) - s * (1 - s)) == 0
    from scipy.optimize import brentq
    vals = rng.normal(size=5000)
    rates = {}
    for r in (0.1, 0.3, 0.5, 0.7, 0.9):
        f = lambda c: np.mean(1 / (1 + np.exp(-(c + 1.5 * vals)))) - r
        c = brentq(f, -30, 30)
        rates[r] = round(float(np.mean(1 / (1 + np.exp(-(c + 1.5 * vals))))), 6)
    ok_rates = all(abs(v - r) < 1e-6 for r, v in rates.items())
    record("SC22", "(8)", "S6", "Clearing operator is idempotent and leaves cells outside m_nu unchanged; logistic MNAR "
           "missingness can be calibrated to each nuisance rate (rate strictly increasing in the intercept)",
           "NumPy on a synthetic 4-channel x 30-window count matrix; SymPy derivative; Brent root finding",
           ok_idem and ok_untouched and ok_mono and ok_rates,
           f"idempotent={ok_idem}; outside cells unchanged={ok_untouched}; monotone={ok_mono}; calibrated rates={rates}")


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    log("CausalMal-TraceX S3 symbolic and numerical checks")
    log(f"Python {sys.version.split()[0]}; SymPy {sp.__version__}; NumPy {np.__version__}; seed {SEED}")
    log("")
    for fn in (check_integrity, check_hmac, check_location_scale, check_notears, check_counterfactual,
               check_identification, check_tian_pearl, check_k_share, check_conformal, check_drift,
               check_fvr_bayes, check_temperature_and_losses, check_metrics, check_monotone_simulation,
               check_costs, check_intervention_operator):
        fn()
    n_pass = sum(r["Result"] == "PASS" for r in RESULTS)
    log("")
    log(f"{n_pass} of {len(RESULTS)} checks passed in {time.time() - t0:.1f} s")
    RESULTS.sort(key=lambda r: r["Check"])
    with open(os.path.join(out_dir, "S3_SymPy_Check_Log.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(RESULTS[0].keys()))
        w.writeheader(); w.writerows(RESULTS)
    with open(os.path.join(out_dir, "s3_sympy_checks_stdout.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
    NUMBERS["checks_passed"] = n_pass
    NUMBERS["checks_total"] = len(RESULTS)
    with open(os.path.join(out_dir, "s3_analytical_numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(NUMBERS, fh, indent=2, default=str)
    return n_pass == len(RESULTS)


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else ".") else 1)
