# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Table 4 (R10: title above, notes below, description paragraph) and Supplementary Table S2 (full comparison) of
S6, from the measured S5/S6 result files and the S6 Reference Verification Log. Values are 'measured' (this work)
or 'reported in [n]'; a dagger marks a reported value read only in a search-engine extract of the full text.
Differences: CausalMal-TraceX minus the method, in percentage points (pp) and relative to the method's value (%).
Usage: python -I s6_tables.py <out_dir>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

S5RES = os.path.join(K.S6, "data", "s5res", "results")
CMP = os.path.join(K.RES, "comparison")
TEMP = "Temporal test (all periods)"
TITLE4 = ("Table 4. Comparison with state-of-the-art attribution, explanation, counterfactual and causal-learning "
          "methods (same data and protocol where reproduced; otherwise reported values marked “reported”).")
TITLE_S2 = "Supplementary Table S2. Full comparison with published methods: measured reproductions and reported values."
COMMITS = {"DomainBed": "b93c22a", "NOTEARS": "4a9ab19", "CATENets": "f8c961c", "DiCE": "8a3aea4 (v0.12)",
           "MOTIF": "68525d4"}


_NEG = __import__("re").compile(r"(^|(?<=[\s\[(;,/=]))-(?=\d)")


def uminus(t):
    """Typographic minus sign for negative numbers in table text (hyphens inside words and IDs are kept)."""
    return _NEG.sub("−", t) if isinstance(t, str) else t


def f3(v, d=3):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def ci(v, lo, hi, d=3):
    return f"{f3(v, d)} [{f3(lo, d)}, {f3(hi, d)}]"


def pfmt(p):
    if p is None or not np.isfinite(p):
        return "–"
    return "≤ 0.001" if p <= 0.0011 else f"{p:.3f}"


def s5metric(mod, model, met="macro_f1", set_=TEMP):
    a = pd.read_csv(os.path.join(S5RES, "attribution", f"{mod}_attribution_metrics.csv"))
    r = a[(a.set == set_) & (a.model == model) & (a.metric == met)].iloc[0]
    return r.value, r.ci_lo, r.ci_hi


def s6metric(mod, model, met="macro_f1", set_=TEMP):
    a = pd.read_csv(os.path.join(CMP, "S6_reproduced_attribution_metrics.csv"))
    r = a[(a.modality == mod) & (a.set == set_) & (a.model == model) & (a.metric == met)]
    return (r.iloc[0].value, r.iloc[0].ci_lo, r.iloc[0].ci_hi, int(r.iloc[0].n_seeds), r.iloc[0].variant) if len(r) else None


def delta(mod, model, met="macro_f1", set_=TEMP):
    """CausalMal-TraceX minus the method: pp, CI, relative % of the method's value, P."""
    d = pd.read_csv(os.path.join(CMP, "S6_paired_differences_vs_S5_models.csv"))
    r = d[(d.modality == mod) & (d.set == set_) & (d.model == model) & (d.reference == "cmt") & (d.metric == met)].iloc[0]
    pp, lo, hi = -r.diff_pp, -r.diff_hi_pp, -r.diff_lo_pp
    rel = 100 * pp / (100 * r.model_value) if r.model_value else np.nan
    return pp, lo, hi, rel, r.p_two_sided


def dtxt(mod, model, met="macro_f1"):
    pp, lo, hi, rel, p = delta(mod, model, met)
    return f"{mod} {pp:+.2f} pp [{lo:+.2f}, {hi:+.2f}] ({rel:+.1f}%), P {pfmt(p)}"


def p3rows():
    p = pd.read_csv(os.path.join(CMP, "S6_P3_causal_attribution_precision.csv"))
    t = pd.read_csv(os.path.join(CMP, "S6_P3_tests.csv")) if os.path.exists(os.path.join(CMP, "S6_P3_tests.csv")) else None
    return p, t


def p3val(p, mth, met):
    r = p[(p.method == mth) & (p.metric == met)]
    return (r.iloc[0].value, r.iloc[0].ci_lo, r.iloc[0].ci_hi, int(r.iloc[0].n_records), int(r.iloc[0].seeds)) if len(r) else None


def gate_summary():
    """Seed medians: within-period coverage (as in the S5 carry-forward), temporal-test coverage, gate abstention."""
    c = pd.read_csv(os.path.join(S5RES, "verification", "P4_coverage.csv"))
    cov = c[c.setting == "within period (calibration halves, swapped)"].groupby("modality").coverage.median()
    covt = c[c.setting == "temporal test, all periods"].groupby("modality").coverage.median()
    p5 = pd.read_csv(os.path.join(S5RES, "verification", "P5_summary.csv"))
    ab = p5[(p5.period == "all periods") & (p5.method == "gate")].set_index("modality").abstention_rate_median
    return cov, covt, ab


def motif_official():
    out = {}
    for tag, f in (("4.7.0", "motif_lgbm_official_protocol.json"), ("2.3.1", "motif_lgbm_official_protocol_lightgbm2.3.1.json")):
        p = os.path.join(K.RES, "reproductions", "motif_lightgbm", f)
        if os.path.exists(p):
            out[tag] = json.load(open(p))
    return out


def binary_e2():
    b = pd.read_csv(os.path.join(CMP, "S6_E2_binary_detection.csv"))
    return b.set_index(["model", "metric"])


def table4():
    rows = []
    c = {m: s5metric(m, "cmt") for m in ("E1", "E2", "E3")}
    p3, tests = p3rows()
    ie = p3val(p3, "IE (CausalMal-TraceX)", "prec3")
    ie1 = p3val(p3, "IE (CausalMal-TraceX)", "hit1")
    cov, covt, ab = gate_summary()
    be = binary_e2()
    acc = be.loc[("cmt", "binary_accuracy")]
    rows.append({"Method [ref.]": "CausalMal-TraceX (this work)",
                 "Approach": "Causal graph and deep structural causal model with invariance penalty; interventional "
                             "attribution; conformal PN/PS verification gate; hash-chained ledger",
                 "Evidence, target and protocol": "E1 host logs → 24 parent techniques (D1); E2 memory → 16 "
                             "classes (D2); E3 PE → 73 classes (D4); temporal test. P3: 403 semi-synthetic incidents "
                             "with injected causes",
                 "Source of values": "Measured (S5; 5 seeds)",
                 "Result (95% CI)": f"Macro-F1 E1 {ci(*c['E1'])}; E2 {ci(*c['E2'])}; E3 {ci(*c['E3'])}. P3 hit@1 "
                                    f"{ci(*ie1[:3])}, precision@3 {ci(*ie[:3])}. E2 binary accuracy {ci(acc.value, acc.ci_lo, acc.ci_hi)}. "
                                    f"Within-period coverage {cov['E1']:.2f}/{cov['E2']:.2f}/{cov['E3']:.2f}; gate abstention "
                                    f"{100 * ab['E1']:.1f}%/{100 * ab['E2']:.1f}%/{100 * ab['E3']:.1f}% (E1/E2/E3)",
                 "Difference: CausalMal-TraceX minus method, pp (relative %)": "Reference row"})
    v = {m: s6metric(m, "VREx-DomainBed") for m in ("E1", "E2", "E3")}
    rows.append({"Method [ref.]": "V-REx [C074]",
                 "Approach": "Invariant learning: variance of per-environment risks",
                 "Evidence, target and protocol": "Same data, splits, training environments and validation selection as "
                             "this work (E1–E3)",
                 "Source of values": f"Measured; reproduced from public code (DomainBed {COMMITS['DomainBed']}); 5 seeds",
                 "Result (95% CI)": "Macro-F1 " + "; ".join(f"{m} {ci(*v[m][:3])}" for m in v),
                 "Difference: CausalMal-TraceX minus method, pp (relative %)": "; ".join(dtxt(m, "VREx-DomainBed") for m in v)})
    n = {m: s6metric(m, "NOTEARS-authors-MB") for m in ("E1", "E2", "E3")}
    lam = pd.read_csv(os.path.join(CMP, "S6_notears_lambda_selection.csv"))
    lam = lam[lam.selected].set_index("modality").lambda1
    rows.append({"Method [ref.]": "NOTEARS [C073] + Markov-blanket classifier",
                 "Approach": "Causal discovery (continuous acyclicity constraint); classifier on each class's Markov blanket",
                 "Evidence, target and protocol": "Same data and protocol (E1–E3); L1 weight chosen on validation "
                             f"({', '.join(f'{m} {lam[m]:g}' for m in ('E1', 'E2', 'E3'))})",
                 "Source of values": f"Measured; reproduced from the authors' code (notears {COMMITS['NOTEARS']}); deterministic, one run",
                 "Result (95% CI)": "Macro-F1 " + "; ".join(f"{m} {ci(*n[m][:3])}" for m in n),
                 "Difference: CausalMal-TraceX minus method, pp (relative %)": "; ".join(dtxt(m, "NOTEARS-authors-MB") for m in n)})
    for mth, ref, appr, code in (("TARNet (public code)", "TARNet [C067]", "Treatment-effect estimation with a shared "
                                  "representation (effect of each evidence group on the label)", f"CATENets {COMMITS['CATENets']}"),
                                 ("DiCE (public code)", "DiCE [C057]", "Diverse counterfactual explanations; cited groups "
                                  "= groups the counterfactuals change most", f"DiCE {COMMITS['DiCE']}")):
        h1, pr = p3val(p3, mth, "hit1"), p3val(p3, mth, "prec3")
        if h1 is None:
            res, dif = "pending", "pending"
        else:
            res = f"P3 hit@1 {ci(*h1[:3])}, precision@3 {ci(*pr[:3])} ({pr[3]} incidents, {pr[4]} seeds)"
            dif = "–"
            if tests is not None and len(tests):
                tt = tests[(tests.baseline == mth) & (tests.test == "paired cluster bootstrap on precision@3")]
                th = tests[(tests.baseline == mth) & (tests.test == "McNemar on hit@1 (seed majority)")]
                if len(tt):
                    r = tt.iloc[0]
                    dif = (f"precision@3 {100 * r['diff']:+.2f} pp [{100 * r.diff_lo:+.2f}, {100 * r.diff_hi:+.2f}] "
                           f"({100 * r['diff'] / r.baseline_value:+.1f}%), Holm P {pfmt(r.p_holm)}")
                if len(th):
                    r = th.iloc[0]
                    dif += f"; hit@1 (seed majority) {100 * r['diff']:+.2f} pp, Holm P {pfmt(r.p_holm)}"
        rows.append({"Method [ref.]": ref, "Approach": appr,
                     "Evidence, target and protocol": "P3: same 403 semi-synthetic E1 incidents, same R0 host model "
                     "(DiCE) or covariates (TARNet) and rank metrics as this work",
                     "Source of values": f"Measured; reproduced from public code ({code})",
                     "Result (95% CI)": res, "Difference: CausalMal-TraceX minus method, pp (relative %)": dif})
    mo = motif_official()
    lm = s6metric("E3", "LightGBM-MOTIF")
    official = "; ".join(f"measured with the authors' script, LightGBM {k}: {v['accuracy_mean']:.3f} (SD {v['accuracy_sd']:.3f})"
                         for k, v in mo.items())
    pp, lo, hi, rel, p = delta("E3", "LightGBM-MOTIF")
    rows.append({"Method [ref.]": "MOTIF LightGBM baseline [C003]",
                 "Approach": "Correlational gradient-boosted trees on EMBER features (reference row)",
                 "Evidence, target and protocol": "D4 static PE. (i) Authors' protocol: 2,964 files, 323 families, "
                             "stratified 5-fold cross-validation; (ii) this work's E3 temporal protocol",
                 "Source of values": f"(i) Reported in [C003]† and measured with the public script (MOTIF {COMMITS['MOTIF']}); (ii) measured",
                 "Result (95% CI)": f"(i) Accuracy 0.724 (SD 0.021) reported†; {official}. (ii) Macro-F1 {ci(*lm[:3])}",
                 "Difference: CausalMal-TraceX minus method, pp (relative %)": f"(ii) E3 {pp:+.2f} pp [{lo:+.2f}, {hi:+.2f}] ({rel:+.1f}%), P {pfmt(p)}"})
    rows.append({"Method [ref.]": "MeMalDet [C004]",
                 "Approach": "Deep autoencoders and stacked ensemble; malicious-versus-benign detection",
                 "Evidence, target and protocol": "D2 (MemMal-D2024) memory features; binary; temporal evaluation "
                             "(training and test years not obtained)",
                 "Source of values": "Reported in [C004] (abstract)",
                 "Result (95% CI)": "Accuracy 98.82%, F1 98.72%",
                 "Difference: CausalMal-TraceX minus method, pp (relative %)":
                     f"Binary decision derived from this work's E2 family probabilities: accuracy {100 * acc.value:.2f}% "
                     f"({100 * acc.value - 98.82:+.2f} pp; {100 * (100 * acc.value - 98.82) / 98.82:+.1f}%); same dataset, split years may differ"})
    rows.append({"Method [ref.]": "SCRR [C008]",
                 "Approach": "Causal spurious-correlation filtering for detection under environment shift",
                 "Evidence, target and protocol": "Android app features; two datasets; four environment shifts",
                 "Source of values": "Reported in [C008] (abstract)",
                 "Result (95% CI)": "Accuracy gain of up to 13.4% under the shifts",
                 "Difference: CausalMal-TraceX minus method, pp (relative %)": "Not computed: different platform, data and "
                     "task (detection); no public code found"})
    rows.append({"Method [ref.]": "CCG-IDS [C068]",
                 "Approach": "Causal counterfactual graphs with conformal calibration and evidence chains",
                 "Evidence, target and protocol": "Host logs as provenance subgraphs (Windows EVTX, DARPA OpTC); IIoT "
                             "intrusion detection; split not stated",
                 "Source of values": "Reported in [C068] (abstract)",
                 "Result (95% CI)": "F1 92%, near-zero false-positive rate",
                 "Difference: CausalMal-TraceX minus method, pp (relative %)": "Not computed: detection, not attribution; "
                     "split unknown; candidate repository has no licence"})
    rows.append({"Method [ref.]": "ForensiQ [S6-N30]",
                 "Approach": "Detect-then-attribute with split-conformal prediction sets and explanations",
                 "Evidence, target and protocol": "CIC-MalMem-2022 memory (58,596 records) → 4 classes; mean of five "
                             "seeded runs (random split inferred)",
                 "Source of values": "Reported in [S6-N30] (abstract)",
                 "Result (95% CI)": "Macro-F1 0.811; coverage 90.2% at a 90% target",
                 "Difference: CausalMal-TraceX minus method, pp (relative %)":
                     f"Coverage at the same 90% target, E2: {100 * cov['E2']:.1f}% within period ({100 * cov['E2'] - 90.2:+.1f} pp; "
                     f"{100 * (100 * cov['E2'] - 90.2) / 90.2:+.1f}%) and {100 * covt['E2']:.1f}% on the temporal test "
                     f"({100 * covt['E2'] - 90.2:+.1f} pp); different data"})
    return pd.DataFrame(rows).map(uminus)


NOTES4 = ("Notes. Values are measured in this work (seed means; 95% CIs from the S5 group-aware cluster bootstrap, 2,000 "
          "resamples, 200 for rank metrics) or reported in the cited paper's abstract. † Value read in a search-engine "
          "extract of the full text, which is not reachable from the analysis workspace; to be confirmed at S8. Differences are "
          "CausalMal-TraceX minus the method on the same resamples (positive: this work higher); relative % = difference "
          "divided by the method's value; P, two-sided paired bootstrap (attribution) or Holm-adjusted paired cluster "
          "bootstrap and McNemar tests (P3); ≤ 0.001 is the bootstrap floor. Public code is pinned by commit: "
          "DomainBed b93c22a, notears 4a9ab19, CATENets f8c961c, DiCE 8a3aea4 (v0.12), MOTIF 68525d4. MOTIF row: the "
          "unchanged script reproduces the reported accuracy with LightGBM 2.3.1, the minimum version its requirements "
          "name; with LightGBM 4.7.0 its default settings let the class scores diverge. Abbreviations: "
          "CI, confidence interval; D1–D4, data sources; E1–E3, evidence modalities; EVTX, Windows event log "
          "files; IIoT, industrial Internet of Things; MB, Markov blanket; P3, causal-attribution precision on "
          "semi-synthetic incidents with known injected causes; PE, portable executable; PN/PS, probabilities of "
          "necessity and sufficiency; pp, percentage points; SD, standard deviation.")


def nice_model(m):
    """Readable model names for the Word version of Supplementary Table S2."""
    fixed = {"cmt": "CausalMal-TraceX", "LightGBM": "LightGBM (R0)", "XGBoost": "XGBoost (R0)",
             "LogReg": "logistic regression (R0)", "MLP": "MLP (R0)", "deep0": "deep head without causal terms (R0)",
             "VREx": "V-REx (R2, this work)", "NOTEARS-MB": "NOTEARS Markov blanket (R2, this work)",
             "VREx-DomainBed": "V-REx (DomainBed code)", "LightGBM-MOTIF": "LightGBM (MOTIF configuration)"}
    if m in fixed:
        return fixed[m]
    if str(m).startswith("NOTEARS-authors-MB"):
        lam = str(m)[len("NOTEARS-authors-MB-l"):] if "-l" in str(m)[len("NOTEARS-authors-MB"):] else "0.1"
        return f"NOTEARS + MB (authors' code), L1 weight {lam}"
    return m


def write_docx(df, out, title, notes, description=None, font=6.5, widths=None):
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    for mm in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, mm, Cm(1.5))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(10)
    p = doc.add_paragraph()
    p.add_run(title).bold = True
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        t.rows[0].cells[j].text = ""
        r = t.rows[0].cells[j].paragraphs[0].add_run(str(c))
        r.bold, r.font.size = True, Pt(font)
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            cells[j].paragraphs[0].add_run("" if (isinstance(v, float) and np.isnan(v)) else str(v)).font.size = Pt(font)
    if widths:
        for j, w in enumerate(widths):
            for cell in t.columns[j].cells:
                cell.width = Cm(w)
    n = doc.add_paragraph()
    n.add_run(notes).font.size = Pt(8)
    if description:
        dp = doc.add_paragraph()
        dp.add_run(f"Description paragraph ({len(description.split())} words). ").bold = True
        dp.add_run(description)
    cp = doc.core_properties
    cp.author = cp.last_modified_by = "Rijvan Beg"
    cp.title = os.path.splitext(os.path.basename(out))[0].replace("_", " ")
    cp.comments = cp.keywords = cp.subject = cp.category = ""
    doc.save(out)


def s2_measured():
    """S2a: every measured comparison (S5 models and S6 reproductions) on ID, temporal (all and per period), D3 and the
    rate-0.5 intervened sets, with the paired difference against CausalMal-TraceX."""
    a6 = pd.read_csv(os.path.join(CMP, "S6_reproduced_attribution_metrics.csv"))
    a6["code"] = a6.model.map({"VREx-DomainBed": f"DomainBed {COMMITS['DomainBed']}",
                               "NOTEARS-authors-MB": f"notears {COMMITS['NOTEARS']}", "LightGBM-MOTIF": f"MOTIF {COMMITS['MOTIF']}"})
    a6["origin"] = "S6 reproduction from public code"
    parts = [a6]
    for mod in ("E1", "E2", "E3"):
        a = pd.read_csv(os.path.join(S5RES, "attribution", f"{mod}_attribution_metrics.csv"))
        a = a[a.model.isin(["cmt", "LightGBM", "XGBoost", "LogReg", "MLP", "deep0", "VREx", "NOTEARS-MB"])]
        a["origin"] = "S5 (this work's implementation)"
        a["code"] = "project code"
        a["variant"] = a.model
        parts.append(a)
    df = pd.concat(parts, ignore_index=True)
    d = pd.read_csv(os.path.join(CMP, "S6_paired_differences_vs_S5_models.csv"))
    d = d[d.reference == "cmt"][["modality", "set", "metric", "model", "diff_pp", "diff_lo_pp", "diff_hi_pp", "p_two_sided"]]
    d["cmt_minus_method_pp"] = -d.diff_pp
    d["cmt_minus_method_lo_pp"] = -d.diff_hi_pp
    d["cmt_minus_method_hi_pp"] = -d.diff_lo_pp
    df = df.merge(d[["modality", "set", "metric", "model", "cmt_minus_method_pp", "cmt_minus_method_lo_pp",
                     "cmt_minus_method_hi_pp", "p_two_sided"]], on=["modality", "set", "metric", "model"], how="left")
    df["relative_pct_of_method"] = 100 * df.cmt_minus_method_pp / (100 * df.value)
    cols = ["modality", "set", "metric", "origin", "model", "variant", "code", "value", "ci_lo", "ci_hi", "n_records",
            "n_seeds", "seed_values", "cmt_minus_method_pp", "cmt_minus_method_lo_pp", "cmt_minus_method_hi_pp",
            "relative_pct_of_method", "p_two_sided", "change_vs_clean", "change_lo", "change_hi", "source"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df[cols]


def s2_literature():
    log = pd.read_csv(os.path.join(K.RES, "references", "S6_Reference_Verification_Log_addendum.csv"))
    out = log[["Comparator ID", "Ref #", "Why cited", "Task, data and split", "Values used and provenance",
               "Code and licence", "Placement", "Abstract-number check", "Retraction check", "DOI"]].copy()
    out.columns = ["ID", "Ref #", "Method and role", "Task, data and split", "Reported values [provenance]",
                   "Code and licence", "Placement", "Abstract-number check (S6)", "Retraction check (S6)", "DOI"]
    comp = []
    for i, r in out.iterrows():
        cid = r["ID"]
        if cid.startswith("R"):
            comp.append("Reproduced on this work's data and protocol (Table 4)")
        elif cid in ("A1", "A11"):
            comp.append("Same data source as this work; task or split differs (reference row)")
        elif cid[0] in "ABCD":
            comp.append("Reported only: different data, task or split; not reproduced")
        else:
            comp.append("")
    out.insert(6, "Comparability with this work", comp)
    return out


DESC4 = None


def main(out):
    os.makedirs(out, exist_ok=True)
    t4 = table4()
    t4.to_csv(os.path.join(out, "Table4_Comparison_State_of_the_Art.csv"), index=False)
    desc = open(os.path.join(out, "Table4_description.txt")).read().strip() if os.path.exists(
        os.path.join(out, "Table4_description.txt")) else "(description written after the results are final)"
    write_docx(t4, os.path.join(out, "Table4_Comparison_State_of_the_Art.docx"), TITLE4, NOTES4, desc, font=6.5,
               widths=[2.6, 3.6, 4.2, 3.2, 6.6, 6.5])
    s2a = s2_measured()
    s2a.to_csv(os.path.join(out, "SuppTableS2a_measured_comparison_all_sets.csv"), index=False)
    s2b = s2_literature()
    s2b.to_csv(os.path.join(out, "SuppTableS2b_published_comparators.csv"), index=False)
    # docx: S2a condensed (temporal, ID, D3; macro-F1, TPR@1%, ROC-AUC, PR-AUC) + S2b in full
    keep = s2a[s2a.set.isin(["ID (calibration split)", TEMP, "Cross-source D3"]) &
               s2a.metric.isin(["macro_f1", "tpr_fpr1", "roc_auc", "pr_auc"])].copy()
    keep["value (95% CI)"] = [ci(v, lo, hi) for v, lo, hi in zip(keep.value, keep.ci_lo, keep.ci_hi)]
    keep["CMT minus method, pp [95% CI]; P"] = [
        "–" if not np.isfinite(pp) else f"{pp:+.2f} [{lo:+.2f}, {hi:+.2f}]; P {pfmt(p)}"
        for pp, lo, hi, p in zip(keep.cmt_minus_method_pp, keep.cmt_minus_method_lo_pp, keep.cmt_minus_method_hi_pp,
                                 keep.p_two_sided)]
    keep = keep[["modality", "set", "metric", "origin", "variant", "code", "n_seeds", "value (95% CI)",
                 "CMT minus method, pp [95% CI]; P"]]
    keep["value (95% CI)"] = keep["value (95% CI)"].map(uminus)
    keep["CMT minus method, pp [95% CI]; P"] = keep["CMT minus method, pp [95% CI]; P"].map(uminus)
    doc_df = keep.rename(columns={"variant": "model"})
    doc_df["model"] = doc_df["model"].map(nice_model)
    notes_s2 = ("Notes. Part A (this page and the CSV SuppTableS2a, which adds every temporal period, the E2/E3 intervened "
                "sets at rate 0.5 and MCC, ECE and accuracy) lists measured values of this work's models (S5) and of the "
                "published methods reproduced from public code (S6) on identical splits and bootstrap resamples. Part B "
                "(CSV SuppTableS2b) lists all 65 published comparators checked at S6 with their task, data, split, "
                "reported values and provenance tag ([Abstract], [Repo file], [Search-engine, unverified]), code and "
                "licence, comparability, and the S6 verification of DOI, abstract numbers and retraction status. "
                "Abbreviations as in Table 4; CMT, CausalMal-TraceX.")
    write_docx(doc_df, os.path.join(out, "SuppTableS2_Full_Comparison.docx"), TITLE_S2 + " Part A: measured.", notes_s2,
               None, font=6.0)
    d2 = Document(os.path.join(out, "SuppTableS2_Full_Comparison.docx"))
    d2.add_page_break()
    p = d2.add_paragraph()
    p.add_run("Supplementary Table S2, Part B: published comparators (reported values; S6 verification).").bold = True
    cols = ["ID", "Ref #", "Method and role", "Task, data and split", "Reported values [provenance]",
            "Comparability with this work", "Abstract-number check (S6)", "Retraction check (S6)"]
    t = d2.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    for j, c in enumerate(cols):
        t.rows[0].cells[j].text = ""
        r = t.rows[0].cells[j].paragraphs[0].add_run(c)
        r.bold, r.font.size = True, Pt(6)
    for row in s2b[cols].itertuples(index=False):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            txt = "" if (isinstance(v, float) and np.isnan(v)) else str(v)
            if cols[j] == "Retraction check (S6)":
                txt = "none found" if txt.startswith("No retraction") else txt
            cells[j].paragraphs[0].add_run(txt).font.size = Pt(6)
    d2.core_properties.author = d2.core_properties.last_modified_by = "Rijvan Beg"
    d2.save(os.path.join(out, "SuppTableS2_Full_Comparison.docx"))
    print(t4.to_string(max_colwidth=120))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(K.RES, "tables"))
