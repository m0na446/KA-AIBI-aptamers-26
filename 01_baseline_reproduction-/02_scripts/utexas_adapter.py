#!/usr/bin/env python3
"""UTexas Aptamer Database -> positives_raw.csv adapter (aptamer-protein POSITIVES only).

Source: UTexas Aptamer Dataset (Zenodo 10.5281/zenodo.8387047), single "Dataset" sheet,
~1,495 aptamer records. The file has NO target-type column, so protein targets are found
by (1) precisely EXCLUDING clear non-proteins (small molecules, cells/organisms, nucleic
acids, materials) and (2) confirming the rest by STRICT UniProt name resolution
(utexas_resolve.py). Sequences are normalised to their native A/C/G/T/U/N alphabet
(5'/3' end-markers removed silently; any other stripped char is flagged, raw kept).

Appends source="utexas" rows to the shared positives_raw.csv (idempotent per source).
No cross-source dedup / negatives / length filter / T->U — all later steps.
"""
import csv, json, os, re, sys, collections, datetime, importlib.util

HERE   = os.path.dirname(os.path.abspath(__file__))
XLSX   = os.path.join(HERE, "UTexas", "utexas_sept2023.xlsx")
OUTCSV = os.path.join(HERE, "positives_raw.csv")
REPORT = os.path.join(HERE, "REPORT.md")
AUDIT  = os.path.join(HERE, "utexas_targets_audit.tsv")
SOURCE = "utexas"
COLS = ["aptamer_seq", "aptamer_raw", "aptamer_type", "target_name",
        "protein_seq", "uniprot_acc", "match_conf", "source", "flags"]

# import the strict UniProt resolver (shares its on-disk cache)
_spec = importlib.util.spec_from_file_location("utexas_resolve", os.path.join(HERE, "utexas_resolve.py"))
ur = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ur)

# ------------------------------------------------------------------ target classifier
FORCE = [
    ("small_molecule", ["25-hydroxyvitamin","hydroxyvitamind","isoxazolepropionic","(ampa)",
                        "brevetoxin","tetrodotoxin","aflatoxin","ochratoxin","saxitoxin",
                        "ethanolamine","sphingosylphosphorylcholine","porphyrin"]),
    ("protein_candidate", ["arno)","cytohesin","enterotoxin","abrin","ricin toxin",
                           "botulinum","lethal factor","her2/neu protein"]),
]
PROTEIN_OVERRIDE = re.compile(r"("
    r"polymerase|transcriptase|integrase|protease|proteinase|peptidase|nuclease|"
    r"kinase|phosphatase|reductase|dehydrogenase|transferase|synthetase|synthase|"
    r"oxidase|hydrolase|lyase|isomerase|ligase|esterase|anhydrase|deubiquitylating|"
    r"lysozyme|elastase|urokinase|subtilisin|carbapenemase|lactamase|\bRNase|\bDNase|"
    r"ribonuclease|deoxyribonuclease|helicase|topoisomerase|convertase|peroxidase|"
    r"glycoprotein|oncoprotein|nucleoprotein|nucleocapsid|capsid|\bVP\d|hemagglutinin|"
    r"haemagglutinin|neuraminidase|\bspike\b|envelope|\bgp\d|\bTat\b|\bRev\b|\bTax\b|\bE7\b|"
    r"\bfactors?\b|growth factor|coagulation|complement|fibrinogen|thrombin|plasmin|"
    r"immunoglobulin|\bIg[EGMA]\b|antibody|antigen|receptor|\bCD\d|\bTLR\d|"
    r"albumin|globulin|lipocalin|lactoferrin|transferrin|ferritin|calmodulin|calsenilin|"
    r"selectin|integrin|cadherin|\bmucin|lectin|annexin|tenascin|osteocalcin|osteopontin|"
    r"cytochrome|prion|\bPrP|streptavidin|avidin|interleukin|interferon|cytokine|chemokine|"
    r"insulin|erythropoietin|angiopoietin|oncostatin|fractalkine|gremlin|nucleolin|"
    r"\bVEGF|\bPDGF|\bbFGF|\bFGF|\bEGF|\bTNF|\bTGF|\beIF|\bEpCAM|\bNGAL|\bAGR2|\bACE2|"
    r"\bDKK1|\bWT1|\bAXL|\bBACE|\bAIB1|\bNPY\b|neuropeptide|hedgehog|catenin|cyclophilin|"
    r"crystallin|phospholipase|hnRNP|ribonucleoprotein|zinc finger|homolog|"
    r"peptide|polypeptide|protein|enzyme|allergen|Ara h|mammaglobin|Stoffel|Pepocin|"
    r"enterotoxin|exotoxin|Shiga|cholera toxin|\bricin\b|abrin|botulinum|neurotoxin|"
    r"crosslap|calreticulin|ubiquitin|proteasome|UCH37|14-3-3|Ole e|"
    r"gelatinase|surface glycoprotein|fibroblast|keratinocyte|hepatocyte|vitronectin)", re.I)
NUCLEIC = re.compile(r"(rRNA|tRNA|mRNA|miRNA|RNA element|RNA region|RNA stem|stem-?loop|"
    r"riboswitch|16s|18s|\bTAR\b|trans-activation responsive|oligonucleotide|\bDNA target|codon)\b", re.I)
CELL_ORG = re.compile(r"\b(cells?|cell line|oocysts?|spores?|virus|viral|iridovirus|rhabdovirus|"
    r"norovirus|bacteri\w*|escherichia|e\.\s*coli|salmonella|shigella|streptococc\w*|"
    r"staphylococc\w*|mycobacter\w*|listeria|campylobacter|lactobacill\w*|pseudomonas|"
    r"klebsiella|vibrio|helicobacter|bifidobacterium|clostridium|bacillus|"
    r"cryptosporidium|plasmodium|trypanosom\w*|leishmania|toxoplasma|giardia|"
    r"yeast|erythrocytes?|platelets?|lymphocytes?|hepatoma|carcinoma|melanoma|"
    r"tumou?r|whole cell|exosomes?|sperm|oocyte|mitochondria|pollen|metastasis|"
    r"Caov|HepG2|HCCLM9)\b", re.I)
SMALL_MOL = re.compile(r"\b(atp|gtp|adp|gdp|amp|gmp|camp|cgmp|adenosine|guanosine|cytidine|"
    r"uridine|inosine|adenine|guanine|xanthine|hypoxanthine|caffeine|theophylline|theobromine|"
    r"arginine|citrulline|tyrosine|tryptophan|histidine|phenylalanine|valine|glutamate|"
    r"glutamic acid|acetylcholine|dopamine|serotonin|histamine|epinephrine|norepinephrine|"
    r"noradrenaline|tobramycin|neomycin|kanamycin|streptomycin|lividomycin|paromomycin|"
    r"gentamicin|chloramphenicol|tetracyclin\w*|oxytetracycline|doxycyclin\w*|ampicillin|"
    r"azlocillin|penicillin|benzylpenicillin|aminoglycoside|fluoroquinolone\w*|sulfamethazine|"
    r"sulfamethoxazole|cibacron|reactive blue|sulforhodamine|malachite green|methylene blue|"
    r"rhodamine|fluorescein|porphyrin|hematoporphyrin|mesoporphyrin|protoporphyrin|hemin|"
    r"daunomycin|doxorubicin|anthracyclin\w*|vitamin|cyanocobalamin|cobinamide|cobalamin|"
    r"riboflavin|biotin|estradiol|estrogen|estrone|cortisol|testosterone|progesterone|"
    r"thyroxine|digoxin|digoxigenin|sialyllactose|sialic acid|neu5gc|glucose|fructose|"
    r"lactose|cellobiose|sucrose|cocaine|codeine|coedine|morphine|aflatoxin|ochratoxin|"
    r"microcystin|zearalenone|saxitoxin|okadaic|amanitin|bisphenol|atrazine|chlorpyrifos|"
    r"acetamiprid|melamine|diclofenac|ibuprofen|tacrolimus|ractopamine|furaneol|phthalate|"
    r"\bDDT\b|\bDEHP\b|\bBDE\d|nonylphenol|moenomycin|lipopolysaccharide|\bLPS\b|"
    r"lipoarabinomannan|manlam|sphingosylphosphorylcholine|casomorphin|8-hydroxy|8-ohdg|"
    r"methylenedianiline|palladium|cadmium|arsenate|arsenite|arsenic|mercury|lead|potassium|"
    r"hydroxyvitamin|deoxyguanosine|dimer|amino acid|nucleotide|small molecule|steroid|"
    r"antibiotic|\bdye\b|pesticide|herbicide|\bL-\w+ine\b|\bD-\w+ine\b)\b", re.I)
MATERIAL = re.compile(r"\b(sephadex|hydroxyapatite|silica|graphene|nanoparticle|gold|"
    r"magnetic bead|resin|agarose)\b", re.I)
CELL_CONTEXT = re.compile(r"\b(cells?|cell line|oocysts?|carcinoma|tumou?r|HepG2|Caov|"
    r"metastasis|whole cell|hepatoma|melanoma)\b", re.I)

def classify(name):
    n = (name or "").strip(); nl = n.lower()
    if not n or n.upper().startswith("N/A"): return "other_drop"
    for cat, needles in FORCE:
        if any(k in nl for k in needles): return cat
    if PROTEIN_OVERRIDE.search(n): return "protein_candidate"
    if NUCLEIC.search(n):   return "nucleic_acid"
    if CELL_ORG.search(n):  return "cell_organism"
    if SMALL_MOL.search(n): return "small_molecule"
    if MATERIAL.search(n):  return "material"
    return "protein_candidate"

# ------------------------------------------------------------------ sequence normalisation
ALLOWED = set("ACGTUN")
PRIMES = "'’‘´ʼ΄‵′"
def clean_seq(raw):
    s = (raw or "").strip().strip('"').strip()
    s = re.sub(rf"^\s*5\s*[{PRIMES}]\s*[-‐]?\s*", "", s)
    s = re.sub(rf"\s*[-‐]?\s*3\s*[{PRIMES}]\s*$", "", s)
    up = s.upper()
    norm = "".join(c for c in up if c in ALLOWED)
    removed = [c for c in up if c not in ALLOWED]
    return norm, removed, raw.strip()

IUPAC_AMB = set("RYSWKMBDHV")
def map_type(chem, norm):
    c = (chem or "").upper()
    base = "RNA" if "RNA" in c else ("DNA" if "DNA" in c else None)
    hasT, hasU = "T" in norm, "U" in norm
    alpha = "DNA" if (hasT and not hasU) else ("RNA" if (hasU and not hasT) else None)
    final = base or alpha or "unknown"
    conflict = bool(base and alpha and base != alpha)
    inferred = base is None
    return final, conflict, inferred

def seq_flags(removed, norm, chem, conflict, inferred):
    f = []
    if removed:
        shown = ",".join("space" if c == " " else ("newline" if c == "\n" else c)
                         for c in sorted(set(removed)))
        f.append(f"stripped_nonACGTUN[{shown}]")
        if set(removed) & IUPAC_AMB: f.append("iupac_ambiguity_code")
        if set(removed) & set("()[]"): f.append("inline_modification_annotation")
    if "\n" in (removed or []): f.append("multi_sequence_suspected")
    if "T" in norm and "U" in norm: f.append("mixed_T_and_U")
    if conflict: f.append(f"type_conflict[chem={chem}]")
    if inferred and chem: f.append(f"type_inferred[chem={chem}]")
    if not norm: f.append("empty_after_normalization")
    return f

# ------------------------------------------------------------------ main
def main():
    import pandas as pd
    df = pd.read_excel(XLSX, sheet_name="Dataset", dtype=str, engine="openpyxl")
    df.columns = [c.strip() for c in df.columns]
    df = df[df["Aptamer Sequence"].notna()].reset_index(drop=True)
    n_downloaded = len(df)

    # classify unique targets
    targets = df["Target"].fillna("").tolist()
    uniq_targets = list(dict.fromkeys(targets))
    cat_of = {t: classify(t) for t in uniq_targets}
    prot_targets = [t for t in uniq_targets if cat_of[t] == "protein_candidate"]

    # strict UniProt resolution for protein-candidate targets (cached/resumable)
    print(f"resolving {len(prot_targets)} unique protein-candidate targets via UniProt ...")
    cache = json.load(open(ur.CACHE)) if os.path.exists(ur.CACHE) else {}
    for i, t in enumerate(prot_targets, 1):
        if t in cache and cache[t].get("status") in ("high", "low", "failed"):
            r = cache[t]
        else:
            r = ur.resolve(t); cache[t] = r
            json.dump(cache, open(ur.CACHE, "w"), indent=0)
        if i % 25 == 0 or i == len(prot_targets):
            print(f"  [{i}/{len(prot_targets)}] {r['status']:6} {t[:50]}")
    json.dump(cache, open(ur.CACHE, "w"), indent=0)
    res_of = {t: cache[t] for t in prot_targets}

    # build rows
    rows_out, flagged = [], []
    dropped = collections.Counter()          # by category
    dropped_failed_rows = 0
    dropped_empty = 0
    dna = rna = xna_unknown = 0
    conf_rows = collections.Counter()
    chem_counter = collections.Counter()
    per_target_rows = collections.Counter()
    for _, r in df.iterrows():
        tgt = (r["Target"] or "").strip()
        cat = cat_of.get(tgt, "protein_candidate")
        chem = (r["Type of Nucleic Acid"] or "").strip()
        chem_counter[chem] += 1
        if cat != "protein_candidate":
            dropped[cat] += 1
            continue
        res = res_of.get(tgt, {"status": "failed"})
        if res.get("status") not in ("high", "low") or not res.get("seq"):
            dropped_failed_rows += 1
            continue
        norm, removed, raw = clean_seq(r["Aptamer Sequence"])
        if not norm:                       # nothing left after normalisation -> not a usable positive
            dropped_empty += 1
            continue
        atype, conflict, inferred = map_type(chem, norm)
        if atype == "DNA": dna += 1
        elif atype == "RNA": rna += 1
        else: xna_unknown += 1
        flags = seq_flags(removed, norm, chem, conflict, inferred)
        if CELL_CONTEXT.search(tgt): flags.append("target_selected_on_cells")
        if res.get("agree") == "curated": flags.append("uniprot_curated_override")
        flagstr = ";".join(flags)
        conf_rows[res["status"]] += 1
        per_target_rows[tgt] += 1
        if flags: flagged.append((tgt, chem, flagstr, raw[:70]))
        rows_out.append({
            "aptamer_seq": norm, "aptamer_raw": raw, "aptamer_type": atype,
            "target_name": tgt, "protein_seq": res["seq"], "uniprot_acc": res.get("acc", ""),
            "match_conf": res["status"], "source": SOURCE, "flags": flagstr,
        })

    # ---- write positives_raw.csv (append, idempotent on source) ----
    existing = []
    if os.path.exists(OUTCSV):
        with open(OUTCSV, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != COLS:
                sys.exit(f"ERROR: {OUTCSV} header {rd.fieldnames} != {COLS}")
            existing = [row for row in rd if row.get("source") != SOURCE]
    with open(OUTCSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        w.writerows(existing); w.writerows(rows_out)

    # ---- audit TSV (every unique target) ----
    with open(AUDIT, "w", encoding="utf-8") as f:
        f.write("category\tn_rows\ttarget\tstatus\tuniprot_acc\tmatched_name\torganism\tagree\n")
        rowcnt = collections.Counter(targets)
        for t in uniq_targets:
            c = cat_of[t]; rr = res_of.get(t, {})
            f.write(f"{c}\t{rowcnt[t]}\t{t}\t{rr.get('status','-')}\t{rr.get('acc','-') or '-'}"
                    f"\t{str(rr.get('matched_name','-'))[:60]}\t{str(rr.get('organism','-'))[:40]}"
                    f"\t{rr.get('agree','-')}\n")

    # ---- REPORT.md (UTexas section) ----
    high = sum(1 for t in prot_targets if res_of[t]["status"] == "high")
    low  = sum(1 for t in prot_targets if res_of[t]["status"] == "low")
    fail = sum(1 for t in prot_targets if res_of[t]["status"] == "failed")
    uniq_kept = len({r["target_name"] for r in rows_out})
    ts = datetime.date.today().isoformat()
    L = []
    L.append(f"## UTexas  ·  source=`utexas`  ·  {ts}\n")
    L.append("UTexas Aptamer Dataset (Zenodo 10.5281/zenodo.8387047, `..._Sept2023.xlsx`, one "
             "`Dataset` sheet). Clean bulk download. **The file has no target-type column**, so "
             "protein targets are found by precise exclusion of non-proteins + strict UniProt "
             "name resolution (reviewed-first, organism-aware, unambiguous=high else low).\n")
    L.append(f"- Aptamer records downloaded: **{n_downloaded}**")
    L.append(f"- Rows emitted (source=utexas): **{len(rows_out)}**  ·  unique protein targets kept: **{uniq_kept}**\n")
    L.append("### Target classification (no native category field)\n")
    L.append("| category | unique targets | rows | disposition |\n|---|--:|--:|---|")
    rc = collections.Counter(targets)
    cat_rows = collections.Counter(); cat_tgts = collections.Counter()
    for t in uniq_targets:
        cat_rows[cat_of[t]] += rc[t]; cat_tgts[cat_of[t]] += 1
    disp = {"protein_candidate":"→ UniProt", "small_molecule":"dropped",
            "cell_organism":"dropped","nucleic_acid":"dropped","material":"dropped","other_drop":"dropped"}
    for c in ["protein_candidate","small_molecule","cell_organism","nucleic_acid","material","other_drop"]:
        if cat_tgts[c]:
            L.append(f"| {c} | {cat_tgts[c]} | {cat_rows[c]} | {disp[c]} |")
    L.append("")
    L.append("### UniProt resolution of protein-candidate targets\n")
    L.append(f"- Unique protein-candidate targets: **{len(prot_targets)}** → "
             f"high **{high}**, low **{low}**, failed **{fail}**")
    L.append(f"- Rows: high-confidence **{conf_rows['high']}**, low-confidence **{conf_rows['low']}**, "
             f"dropped (target unresolved) **{dropped_failed_rows}** rows")
    L.append("- `high` = reviewed + organism-consistent + unambiguous exact identity; `low` = best "
             "reviewed hit but fuzzy/ambiguous/organism-defaulted (acc still recorded); curated "
             "overrides used for viral chains, allergens, IgE, PDGF subunits.")
    L.append(f"- Full per-target audit: `utexas_targets_audit.tsv`\n")
    L.append("### Aptamer type & chemistry\n")
    L.append(f"- Emitted rows: DNA **{dna}**, RNA **{rna}**" + (f", XNA/unknown **{xna_unknown}**" if xna_unknown else ""))
    top_chem = ", ".join(f"{k or '(blank)'}={v}" for k, v in chem_counter.most_common(6))
    L.append(f"- Declared chemistry (all downloaded rows, top): {top_chem}\n")
    L.append("### Flagged aptamers (sequence normalisation)\n")
    L.append(f"- Emitted rows with a sequence flag: **{len(flagged)}** "
             f"(5'/3' end-markers are removed silently and NOT flagged)")
    flagkinds = collections.Counter()
    for _,_,fl,_ in flagged:
        for tok in fl.split(";"):
            flagkinds[tok.split("[")[0]] += 1
    for k, v in flagkinds.most_common():
        L.append(f"  - `{k}`: {v}")
    L.append("")
    section = "\n".join(L) + "\n"

    marker = "## UTexas  ·  source=`utexas`"
    if os.path.exists(REPORT):
        old = open(REPORT, encoding="utf-8").read()
        if marker in old:
            pre = old.split(marker)[0].rstrip()
            rest = old.split(marker, 1)[1]
            tail = "\n## " + rest.split("\n## ", 1)[1] if "\n## " in rest else ""
            open(REPORT, "w", encoding="utf-8").write(pre + "\n\n" + section + tail)
        else:
            open(REPORT, "w", encoding="utf-8").write(old.rstrip() + "\n\n---\n\n" + section)
    else:
        open(REPORT, "w", encoding="utf-8").write("# positives_raw.csv — collection report\n\n" + section)

    print(f"\nrows downloaded          : {n_downloaded}")
    print(f"protein-candidate targets: {len(prot_targets)}  (high {high} / low {low} / failed {fail})")
    print(f"rows emitted (utexas)    : {len(rows_out)}  (high {conf_rows['high']} / low {conf_rows['low']})")
    print(f"rows dropped: non-protein {sum(dropped.values())} ({dict(dropped)}), unresolved {dropped_failed_rows}, empty-seq {dropped_empty}")
    print(f"emitted DNA/RNA/other    : {dna}/{rna}/{xna_unknown}")
    print(f"flagged aptamers         : {len(flagged)}")
    print(f"total rows now in CSV    : {len(existing)+len(rows_out)} (existing non-utexas {len(existing)})")
    print(f"wrote: {OUTCSV}\nwrote: {REPORT}\nwrote: {AUDIT}")

if __name__ == "__main__":
    main()
