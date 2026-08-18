#!/usr/bin/env python3
"""Strict UniProt resolution of UTexas target NAMES -> (accession, sequence, confidence).

Strategy (calibrated against the live API):
  * Query UniProt with the cleaned name + abbreviation, reviewed:true, using UniProt's
    RELEVANCE ranking (never re-sorted).
  * Organism cascade: an organism named in the target -> that taxon (or, for viruses whose
    species taxon holds no reviewed entry, rely on the organism words in the query); no
    organism named -> prefer Human (9606), then broaden.
  * Among the returned hits, PREFER a hit whose recommended name or a parenthesised synonym
    (or a gene token) EXACTLY equals the query (fixes synonym paralogs, e.g. KGF->FGF7 not
    FGF10). Only fall back to the top relevance hit that merely overlaps.
  * match_conf="high" ONLY for a reviewed, organism-consistent, EXACT + unique identity
    match ("clean single hit"). Everything else that still agrees -> "low" (acc+seq
    recorded). No agreeing hit anywhere -> "failed" (dropped, reported). Never emit a
    sequence for a hit that does not agree with the name.

Resumable JSON cache keyed by the raw target name.
"""
import json, os, re, sys, time, urllib.parse, urllib.request, urllib.error

HERE  = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "utexas_uniprot_by_name.json")
API   = "https://rest.uniprot.org/uniprotkb/search"
UA    = {"User-Agent": "kaust-utexas-adapter/1.0 (its3833r@gmail.com)"}
FIELDS = "accession,gene_names,protein_name,organism_name,organism_id,reviewed,length,sequence"

# (regex on raw name) -> (taxon_id or None, organism-name substring to verify)
ORGANISMS = [
    (r"\bHomo sapien|,\s*human\b|\bhuman\b|\bh(TNF|KGF|ACE2|nps|EPO)\b", 9606, "homo sapiens"),
    (r"\b(murine|mouse|mus musculus)\b", 10090, "mus musculus"),
    (r"\b(rat|rattus)\b", 10116, "rattus"),
    (r"\b(bovine|bos taurus|\bcow\b)\b", 9913, "bos taurus"),
    (r"\b(rabbit|oryctolagus)\b", 9986, "oryctolagus"),
    (r"\b(porcine|\bpig\b|sus scrofa)\b", 9823, "sus scrofa"),
    (r"\bThermus aquaticus|\bTaq\b", 271, "thermus aquaticus"),
    (r"\bT4 DNA polymerase|phage T4|\bgp43\b", 10665, "phage t4"),
    (r"\bEscherichia coli|E\.\s*coli\b", 562, "escherichia coli"),
    (r"\bBacillus anthracis\b", 1392, "bacillus anthracis"),
    (r"\bSARS-CoV-?2\b", 2697049, "coronavirus 2"),
    # viruses whose species taxon has no reviewed entry -> no taxon filter, verify by name
    (r"\b(HIV-?1|human immunodeficiency virus (type )?1)\b", None, "immunodeficiency virus"),
    (r"\bHTLV-?1|T-cell (leukemia|lymphotropic)\b", None, "lymphotropic virus"),
    (r"\b(HCV|hepatitis C)\b", None, "hepatitis c"),
]

def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())

# words too generic to count as evidence of identity in a name overlap
COMMON = {"protein","human","recombinant","the","of","and","full","length",
          "precursor","isoform","fragment","secretory"}
def sig_words(base):
    return [w for w in re.findall(r"[A-Za-z0-9]{2,}", base) if norm(w) not in COMMON]

# Lucene/UniProt query special characters -> spaces (prevents HTTP 400 on names with
# &, [], +, /, nested parens, etc.). Internal hyphens are KEPT (stripping them breaks
# hyphenated names like "Interleukin-8" -> "Interleukin 8", which no longer retrieves IL-8);
# only a leading/standalone hyphen (the Lucene NOT operator) is removed. The
# reviewed:/organism_id: clauses are appended AFTER sanitising.
_LUCENE = re.compile(r'[+&|!(){}\[\]^"~*?:\\/]')
def sanitize_query(q):
    q = _LUCENE.sub(" ", q)
    q = re.sub(r"(^|\s)-+", r"\1", q)      # drop NOT-operator hyphens, keep internal ones
    return re.sub(r"\s+", " ", q).strip()

def http_tsv(q):
    url = (f"{API}?query={urllib.parse.quote(q)}&fields={FIELDS}"
           f"&format=tsv&size=15")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as r:
        lines = r.read().decode("utf-8").splitlines()
    rows = []
    for ln in lines[1:]:
        c = ln.split("\t")
        if len(c) < 8:
            continue
        rows.append(dict(acc=c[0], genes=c[1], pname=c[2], organism=c[3],
                         organism_id=c[4], reviewed=c[5].strip().lower() == "reviewed",
                         length=c[6], seq=c[7]))
    return rows

def detect_organism(name):
    for pat, tid, hint in ORGANISMS:
        if re.search(pat, name, re.I):
            return tid, hint
    return None, None

VIRUS_PHRASE = re.compile(
    r"\b(human immunodeficiency virus( type)?\s*-?\s*1|HIV-?1|"
    r"human t-?cell (leukemia|lymphotropic) virus( type)?\s*-?\s*1|HTLV-?1|"
    r"hepatitis c virus|HCV|severe acute respiratory syndrome coronavirus 2|SARS-CoV-?2)\b",
    re.I)

ORG_STRIP = re.compile(r"\b(thermus aquaticus|escherichia coli|e\.?\s*coli|"
    r"saccharomyces cerevisiae|bacillus \w+|staphylococc\w* \w+|salmonella \w+|"
    r"streptococc\w* \w+|clostridium \w+|bovine|murine|porcine|rabbit|chicken|yeast)\b", re.I)

def clean_base(name):
    n = name.strip()
    n = re.sub(r"^(recombinant\s+|purified\s+|full-length\s+|synthetic\s+)+", "", n, flags=re.I)
    base = re.split(r"[(,]", n)[0].strip()
    base = re.sub(r"\b(recombinant|human|murine|mouse|rat|bovine|rabbit|porcine|chicken|"
                  r"his\d?-?tagged|full-length|respective|synthetic|purified|toxin|the|of|from|"
                  r"special|component|fused\s+to|fusion)\b", " ", base, flags=re.I)
    base = VIRUS_PHRASE.sub(" ", base)           # strip virus phrase -> leaves protein token
    base = ORG_STRIP.sub(" ", base)              # strip organism words -> leaves protein token
    base = re.sub(r"\s+", " ", base).strip(" -")
    abbrs = re.findall(r"\(([A-Za-z0-9αβγδ\-/]{2,14})\)", name)
    abbrs = [a for a in abbrs if not re.fullmatch(r"\d+", a)]
    return base, abbrs

def recommended_and_synonyms(pname):
    rec = re.split(r"\s*\(", pname, 1)[0].strip()
    rec = re.sub(r"\s*\[Cleaved.*$", "", rec).strip()
    syns = re.findall(r"\(([^()]*)\)", pname)
    chains = re.findall(r"Cleaved into:\s*([^\]]*)", pname)
    for ch in chains:
        syns += [x.strip() for x in re.split(r";", ch)]
    return rec, syns

def agree(hit, base, abbrs):
    """Return 'exact' | 'weak' | None. Hits are already constrained to the base query,
    so an abbr gene/synonym match here is safe (can't pull in an unrelated gene)."""
    bn = norm(base)
    rec, syns = recommended_and_synonyms(hit["pname"])
    name_norms = {norm(rec)} | {norm(s) for s in syns}
    gene_tokens = {norm(g) for g in re.split(r"[\s,;/]+", hit["genes"]) if g}
    abbr_norms = {norm(a) for a in abbrs if len(a) >= 2}
    pn = norm(hit["pname"])
    # EXACT: base equals a recommended/alt name, or an abbr equals a gene/short-name token
    if bn and len(bn) >= 4 and bn in name_norms:
        return "exact"
    if abbr_norms & (gene_tokens | name_norms):
        return "exact"
    # a significant base word (>=4 chars, to avoid 3-letter gene/English collisions) that
    # exactly equals a gene symbol (e.g. "SelB"->selB, "CD18"->CD18, "PSMA")
    if {norm(w) for w in sig_words(base) if len(w) >= 4} & gene_tokens:
        return "exact"
    # WEAK: base <-> protein-name containment either direction, or abbr appears as a word
    flat = hit["pname"] + " " + hit["genes"]
    if bn and len(bn) >= 4 and bn in pn:
        return "weak"
    if bn and len(bn) >= 3 and re.search(rf"\b{re.escape(base)}\b", flat, re.I):  # base as whole word (CD30, Tax, Rev)
        return "weak"
    if len(norm(rec)) >= 5 and norm(rec) in bn:      # entry name contained in target name
        return "weak"
    for a in abbrs:
        if len(a) >= 3 and re.search(rf"\b{re.escape(a)}\b", flat, re.I):
            return "weak"
    # token overlap: >=60% of the base's SIGNIFICANT (non-generic) words appear in the hit
    words = sig_words(base)
    if len(words) >= 2:
        flatn = norm(flat)
        present = sum(1 for w in words if norm(w) in flatn)
        if present / len(words) >= 0.6:
            return "weak"
    return None

def match_score(hit, base, abbrs):
    """Rank agreeing candidates by identity quality (higher = better match)."""
    bn = norm(base)
    rec, syns = recommended_and_synonyms(hit["pname"])
    name_norms = {norm(rec)} | {norm(s) for s in syns}
    gene_tokens = {norm(g) for g in re.split(r"[\s,;/]+", hit["genes"]) if g}
    flatn = norm(hit["pname"] + " " + hit["genes"])
    words = sig_words(base)
    present = sum(1 for w in words if norm(w) in flatn)
    s = present * 3
    if bn and len(bn) >= 4 and bn in name_norms:                     s += 100   # exact name/synonym
    if {norm(a) for a in abbrs if len(a) >= 2} & (gene_tokens | name_norms): s += 60  # exact abbr/gene
    if bn and len(bn) >= 5 and bn in norm(hit["pname"]):             s += 40   # base substring of name
    return s

def _pack(pick, conf, agree_kind, q, organism_specified, n, note=None):
    d = dict(status=conf, acc=pick["acc"], seq=pick["seq"],
             matched_name=recommended_and_synonyms(pick["pname"])[0], gene=pick["genes"],
             organism=pick["organism"], reviewed=pick["reviewed"], seqlen=len(pick["seq"]),
             query=q, organism_specified=organism_specified, n_candidates=n, agree=agree_kind)
    if note: d["note"] = note
    return d

# Curated overrides for famous targets the generic resolver gets wrong (viral polyprotein
# chains, allergen nomenclature, isoform-specific dimers, antibody classes). Each accession
# is fetched (and thereby verified) at run time; marked high with a "curated" note.
OVERRIDES = [   # (compiled regex on raw name, accession)  -- famous targets the generic path flubs
    (re.compile(r"(HIV-?1|immunodeficiency virus).{0,45}\brev\b|\brev\b.{0,20}(HIV-?1|immunodeficiency virus)", re.I), "P69718"),
    (re.compile(r"(HIV-?1|immunodeficiency virus).{0,45}(reverse transcriptase|\bRT\b)|(reverse transcriptase|\bRT\b).{0,20}(HIV-?1|immunodeficiency virus)", re.I), "P03366"),
    (re.compile(r"(HIV-?1|immunodeficiency virus).{0,45}integrase|integrase.{0,20}(HIV-?1|immunodeficiency virus)", re.I), "P03367"),
    (re.compile(r"\bTat\b.{0,45}(HIV|immunodeficiency)|(HIV|immunodeficiency).{0,45}\bTat\b|Tat protein", re.I), "P04608"),
    (re.compile(r"HTLV-?1|Tax protein.*lympho|T-cell.{0,30}\bTax\b", re.I), "P03409"),
    (re.compile(r"(alpha|α)[\s-]*thrombin", re.I), "P00734"),
    (re.compile(r"protein kinase C beta|PKC[\s-]*β?II|protein kinase C βII", re.I), "P05771"),
    (re.compile(r"staphylococcal enterotoxin B\b|\bSEB\b", re.I), "P01552"),  # abbr collides w/ SETBP1
    (re.compile(r"Immunoglobulin E\b|\bIgE\b", re.I), "P01854"),
    (re.compile(r"\bAra h 1\b", re.I), "P43238"),
    (re.compile(r"\bAra h 2\b", re.I), "Q6PSU2"),
    (re.compile(r"\bOle e 1\b", re.I), "P19963"),
    (re.compile(r"PDGF\)?-?BB|platelet-derived growth factor.*BB", re.I), "P01127"),
    (re.compile(r"PDGF\)?-?AA|platelet-derived growth factor.*AA", re.I), "P04085"),
    # verbose descriptive names the free-text query can't retrieve (accessions verified)
    (re.compile(r"(NS[0-9][AB]?\b[^.]{0,40}(HCV|hepatitis\s*C))|((HCV|hepatitis\s*C)[^.]{0,45}(NS[0-9][AB]?|envelope|glycoprotein\s*E[0-9]|\bcore\b|\bE[12]\b))", re.I), "P27958"),
    (re.compile(r"(secretory|nonpancreatic|non-pancreatic|hnps)[^.]{0,30}phospholipase\s*a2|phospholipase\s*a2[^.]{0,20}(secretory|hnps)", re.I), "P14555"),
    (re.compile(r"transcription factor NF-?k(appa)?B|NF-?k(appa)?B[^.]{0,20}p50|p50[^.]{0,20}NF-?kB", re.I), "P19838"),
    (re.compile(r"complement[^.]{0,12}\bC5\b|\bC5\b[^.]{0,15}(protein|component|complement)|complement\s*5\s*protein", re.I), "P01031"),
    (re.compile(r"calcitonin gene-?related peptide|\bCGRP\b", re.I), "P01258"),
    (re.compile(r"\bWT1\b", re.I), "P19544"),
    # more famous proteins the strict resolver misses (accessions verified). Specific
    # variants (ovine prion, SARS-CoV-2) precede their general forms.
    (re.compile(r"egg[\s-]*white lysozyme|hen egg[^.]{0,12}lysozyme", re.I), "P00698"),
    (re.compile(r"erythropoietin|\brHuEPO\b", re.I), "P01588"),
    (re.compile(r"carcinoembryonic antigen|\bCEA\b", re.I), "P06731"),
    (re.compile(r"(SARS[\s-]?CoV-?2|2019-nCoV)[^.]{0,35}(nucleocapsid|\bN\b(?!A))", re.I), "P0DTC9"),
    (re.compile(r"SARS[\s-]?CoV(?!-?2)[^.]{0,25}(nucleocapsid|\bN\b protein|\bN\b)", re.I), "P59595"),
    (re.compile(r"\babrin\b", re.I), "P11140"),
    (re.compile(r"β-?catenin|beta-?catenin", re.I), "P35222"),
    (re.compile(r"\bAXL\b", re.I), "P30530"),
    (re.compile(r"\bBACE\b|beta-?secretase", re.I), "P56817"),
    (re.compile(r"epididymis 4\b|epididymal secretory protein|\bHE4\b", re.I), "Q14508"),
    (re.compile(r"interleukin-?6 receptor|IL-?6[\s]?receptor|\bsIL-6R\b", re.I), "P08887"),
    (re.compile(r"golgi protein[\s-]*73|\bGP[\s-]?73\b", re.I), "Q8NBJ4"),
    (re.compile(r"\bUCH37\b|\bUCHL5\b", re.I), "Q9Y5K5"),
    (re.compile(r"lactoglobulin", re.I), "P02754"),
    (re.compile(r"(ovine|sheep)[^.]{0,12}(PrP|prion)|(PrP|prion)[^.]{0,12}(ovine|sheep)", re.I), "P23907"),
    (re.compile(r"\bprion\b|\bPrP(c|Sc|27)?\b", re.I), "P04156"),
]
def check_override(name):
    for rx, acc in OVERRIDES:
        if rx.search(name):
            return acc
    return None

def resolve(name):
    taxon, hint = detect_organism(name)
    organism_specified = (taxon is not None) or (hint is not None)
    base, abbrs = clean_base(name)

    ov = check_override(name)
    if ov:
        try:
            rows = http_tsv(f"accession:{ov}")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            return {"status": "error", "name": name, "note": f"{type(e).__name__}: {e}"}
        if rows and rows[0]["seq"]:
            return _pack(rows[0], "high", "curated", f"accession:{ov}", organism_specified,
                         1, note="curated override") | {"name": name}

    viral = organism_specified and taxon is None and hint is not None
    if viral:
        vq = re.sub(r"\s*\([^)]*\)", "", name).strip()
        query_variants = [vq, base]
        org_passes = [None]
    else:
        query_variants = [q for q in [base, " ".join(abbrs), name] if q]
        org_passes = [taxon, None] if taxon is not None else ([9606, None] if not organism_specified else [None])

    def org_ok(h):
        if taxon is not None:  return h["organism_id"] == str(taxon)
        if hint:               return hint in h["organism"].lower()
        return True

    for qtext in query_variants:
        for org in org_passes:
            broaden = (org is None) and (not organism_specified)   # unspecified-organism fallback
            best_exact = best_weak = None
            for reviewed in (True, False):
                q = sanitize_query(qtext) + (" AND reviewed:true" if reviewed else "")
                if org:
                    q += f" AND organism_id:{org}"
                try:
                    hits = [h for h in http_tsv(q) if h["seq"]]
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                    hits = []              # a bad query variant must not abort the whole resolve
                if not hits:
                    continue
                ag = {h["acc"]: agree(h, base, abbrs) for h in hits}
                exact_hits = [h for h in hits if ag[h["acc"]] == "exact"]
                weak_hits  = [h for h in hits if ag[h["acc"]] in ("exact", "weak")]
                # Prefer a hit whose name literally CONTAINS the target name (light, safe
                # signal), then organism-consistent & reviewed; otherwise KEEP UniProt's
                # relevance order (it beats crude word-count reranking). sorted() is stable.
                bn = norm(base)
                def key(h):
                    substr = bool(bn and len(bn) >= 6 and bn in norm(h["pname"]))
                    return (not substr, not org_ok(h), not h["reviewed"])
                if exact_hits and best_exact is None:
                    pick = sorted(exact_hits, key=key)[0]
                    unique = sum(1 for h in hits if org_ok(h) and ag[h["acc"]] == "exact") <= 1
                    conf = "high" if (pick["reviewed"] and org_ok(pick) and unique) else "low"
                    best_exact = _pack(pick, conf, "exact", q, organism_specified, len(hits))
                if weak_hits and best_weak is None and not broaden:   # don't trust weak on broaden
                    pick = sorted(weak_hits, key=key)[0]
                    best_weak = _pack(pick, "low", "weak", q, organism_specified, len(hits))
                if best_exact and best_exact["status"] == "high":
                    return best_exact | {"name": name}
            result = best_exact or best_weak
            if result:                    # agreement at this organism level -> use it, don't broaden
                return result | {"name": name}
    return {"status": "failed", "name": name, "note": "no agreeing UniProt hit"}

def main():
    if len(sys.argv) < 2:
        print("usage: utexas_resolve.py '[\"name1\",...]'"); return
    names = json.loads(sys.argv[1])
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    for i, nm in enumerate(names, 1):
        if nm in cache and cache[nm].get("status") in ("high", "low", "failed"):
            r = cache[nm]
        else:
            r = resolve(nm); cache[nm] = r; time.sleep(0.1)
        print(f"[{i}/{len(names)}] {r['status']:6s} {r.get('agree','-'):5} acc={r.get('acc','-') or '-':7} "
              f"org={str(r.get('organism'))[:20]:20} | {nm[:42]:42} -> {str(r.get('matched_name'))[:34]}")
    json.dump(cache, open(CACHE, "w"), indent=0)

if __name__ == "__main__":
    main()
