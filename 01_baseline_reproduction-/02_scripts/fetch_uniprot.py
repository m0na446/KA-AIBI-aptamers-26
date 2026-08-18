#!/usr/bin/env python3
"""Fetch canonical protein sequences for AptaDB protein-target UniProt accessions.

Resumable: results are cached in uniprot_results.json; re-running only fetches
accessions not yet resolved. 200-with-empty-body == obsolete/deleted entry.
"""
import csv, json, os, sys, time, urllib.request, urllib.error

HERE   = os.path.dirname(os.path.abspath(__file__))
BASE   = os.path.join(HERE, "AptaDB")
OUT    = os.path.join(HERE, "aptadb_uniprot_seqs.json")
UA     = {"User-Agent": "kaust-aptadb-adapter/1.0 (its3833r@gmail.com)"}

def unique_protein_accs():
    with open(f"{BASE}/interaction.csv", newline="", encoding="gb18030") as f:
        rows = list(csv.DictReader(f))
    seen, accs = set(), []
    for r in rows:
        if (r.get("Target chemistry") or "").strip() == "Protein":
            a = (r.get("TargetID") or "").strip()
            if a and a not in seen:
                seen.add(a); accs.append(a)
    return accs

def http_get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", "replace")

def parse_fasta(body):
    lines = body.splitlines()
    if not lines or not lines[0].startswith(">"):
        return None, None
    header = lines[0][1:]
    seq = "".join(l.strip() for l in lines[1:] if not l.startswith(">"))
    return header, seq

def fetch_reason(acc):
    try:
        _, body = http_get(f"https://rest.uniprot.org/uniprotkb/{acc}.json")
        d = json.loads(body)
        ir = d.get("inactiveReason") or {}
        return {"entryType": d.get("entryType"),
                "inactiveReasonType": ir.get("inactiveReasonType"),
                "deletedReason": ir.get("deletedReason"),
                "mergeDemergedTo": ir.get("mergeDemergedTo")}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

def resolve(acc):
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
    for attempt in range(4):
        try:
            status, body = http_get(url)
            if status == 200 and body.strip():
                header, seq = parse_fasta(body)
                if seq:
                    return {"status": "ok", "http": 200, "header": header,
                            "seqlen": len(seq), "seq": seq}
                return {"status": "error", "http": 200, "note": "200 but unparseable FASTA"}
            if status == 200:  # empty body -> obsolete/deleted
                return {"status": "obsolete", "http": 200, "reason": fetch_reason(acc)}
            if 500 <= status < 600 and attempt < 3:
                time.sleep(1.5); continue
            return {"status": "error", "http": status}
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                return {"status": "obsolete", "http": e.code, "reason": fetch_reason(acc)}
            if 500 <= e.code < 600 and attempt < 3:
                time.sleep(1.5); continue
            return {"status": "error", "http": e.code}
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < 3:
                time.sleep(2.0); continue
            return {"status": "error", "http": 0, "note": f"{type(e).__name__}: {e}"}
    return {"status": "error", "http": 0, "note": "exhausted retries"}

def main():
    accs = unique_protein_accs()
    results = {}
    if os.path.exists(OUT):
        results = json.load(open(OUT))
    todo = [a for a in accs if results.get(a, {}).get("status") not in ("ok", "obsolete")]
    print(f"unique protein accessions: {len(accs)} | already resolved: {len(accs)-len(todo)} | to fetch: {len(todo)}")
    for i, acc in enumerate(todo, 1):
        results[acc] = resolve(acc)
        st = results[acc]["status"]
        extra = results[acc].get("seqlen", results[acc].get("reason", results[acc].get("http")))
        print(f"  [{i}/{len(todo)}] {acc:10s} {st:9s} {extra}")
        if i % 20 == 0:
            json.dump(results, open(OUT, "w"))
        time.sleep(0.05)
    json.dump(results, open(OUT, "w"), indent=0)

    ok  = sum(1 for a in accs if results[a]["status"] == "ok")
    obs = sum(1 for a in accs if results[a]["status"] == "obsolete")
    err = sum(1 for a in accs if results[a]["status"] == "error")
    print(f"\nDONE  ok={ok}  obsolete={obs}  error={err}  total={len(accs)}")
    if err:
        print("ERROR accessions (need attention):",
              [a for a in accs if results[a]["status"] == "error"])

if __name__ == "__main__":
    main()
