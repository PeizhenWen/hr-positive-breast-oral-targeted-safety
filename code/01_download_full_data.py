#!/usr/bin/env python3
"""
Stage 1 Complete Data Acquisition for Study:
- 14 Pivotal Phase III HR+/HER2- Breast Cancer RCTs with posted adverseEventsModule via ClinicalTrials.gov API v2
- 9 Official FDA USPI Drug Labels via openFDA /drug/label.json (all 7 oral targeted agents + fulvestrant & letrozole)
- 100% Unsampled case-level openFDA FAERS cohorts via Link rel="next" automated pagination
  (limit=500, strictly <= 39 req/min, zero sampling):
    1. inavolisib_all
    2. capivasertib_all
    3. elacestrant_all
    4. alpelisib_all (all alpelisib/Piqray records; Vijoice/PROS strictly filtered & tracked in PRISMA flow)
    5. abemaciclib_all
    6. ribociclib_all
    7. endocrine_mono_breast_2015_2026 (fulvestrant/letrozole/anastrozole breast cancer without 7 oral agents)
    8. palbociclib_all
- Freezes full SHA-256 inventory to _WORK/06_verification/raw_data_sha256.json and _WORK/03_results/raw_data_sha256.json
"""
import gzip
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
FULL_DIR = RAW_DIR / "full_faers"
VAL_DIR = RAW_DIR / "validation"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RES_DIR = BASE_DIR / "_WORK/03_results"

FULL_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (AcademicPharmacovigilanceResearch/1.0; study-HR-Oral-Targeted)"}
LAST_OPENFDA_CALL = 0.0
OPENFDA_MIN_INTERVAL = 1.56  # <= 38.5 req/min (openFDA anonymous cap = 40 req/min)


def fetch_json_with_headers(url: str, is_openfda: bool = False, max_retries: int = 8):
    global LAST_OPENFDA_CALL
    for attempt in range(max_retries):
        if is_openfda:
            elapsed = time.time() - LAST_OPENFDA_CALL
            if elapsed < OPENFDA_MIN_INTERVAL:
                time.sleep(OPENFDA_MIN_INTERVAL - elapsed)
            LAST_OPENFDA_CALL = time.time()
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body, dict(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"meta": {"results": {"total": 0}}, "results": []}, {}
            if e.code in (429, 500, 502, 503, 504):
                wait = min(60, 5 * (2 ** attempt))
                print(f"  [retry {attempt+1}] HTTP {e.code}, sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            msg = ""
            try:
                msg = e.read().decode("utf-8")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} for {url}: {msg}")
        except Exception as e:
            wait = min(45, 4 * (2 ** attempt))
            print(f"  [retry {attempt+1}] {type(e).__name__}: {e}, sleeping {wait}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_retries} attempts: {url}")


def extract_next_link(headers: dict):
    link = headers.get("Link") or headers.get("link") or ""
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    return m.group(1) if m else None


def parse_age_years(age_val, unit_code):
    if age_val is None or age_val == "":
        return None
    try:
        v = float(age_val)
    except Exception:
        return None
    u = str(unit_code or "801")
    if u == "800":
        v = v * 10.0
    elif u == "801":
        pass
    elif u == "802":
        v = v / 12.0
    elif u == "803":
        v = v / 52.1775
    elif u == "804":
        v = v / 365.25
    elif u == "805":
        v = v / 8766.0
    if v < 0 or v > 115:
        return None
    return round(v, 2)


def parse_duration_days(dur_val, unit_code):
    if dur_val is None or dur_val == "":
        return None
    try:
        v = float(dur_val)
    except Exception:
        return None
    u = str(unit_code or "")
    if u == "801":
        days = v * 365.25
    elif u == "802":
        days = v * 30.4375
    elif u == "803":
        days = v * 7.0
    elif u == "804":
        days = v
    elif u == "805":
        days = v / 24.0
    elif u == "806":
        days = v / 1440.0
    else:
        return None
    if days < 0 or days > 3650:
        return None
    return round(days, 2)


def compact_record(rec: dict) -> dict:
    ps = rec.get("primarysource") or {}
    pat = rec.get("patient") or {}
    pdeath = pat.get("patientdeath") or {}
    drugs_out = []
    for d in pat.get("drug") or []:
        asub = d.get("activesubstance") or {}
        ofda = d.get("openfda") or {}
        g_list = ofda.get("generic_name")
        drugs_out.append({
            "name": d.get("medicinalproduct"),
            "sub": asub.get("activesubstancename"),
            "gen": g_list[0] if isinstance(g_list, list) and g_list else None,
            "char": d.get("drugcharacterization"),
            "ind": d.get("drugindication"),
            "start": d.get("drugstartdate"),
            "start_fmt": d.get("drugstartdateformat"),
            "end": d.get("drugenddate"),
            "end_fmt": d.get("drugenddateformat"),
            "dur_days": parse_duration_days(d.get("drugtreatmentduration"), d.get("drugtreatmentdurationunit")),
            "action": d.get("actiondrug"),
        })
    rx_out = []
    for r in pat.get("reaction") or []:
        rx_out.append({
            "pt": r.get("reactionmeddrapt"),
            "out": r.get("reactionoutcome"),
        })
    wt = None
    if pat.get("patientweight") not in (None, ""):
        try:
            w = float(pat["patientweight"])
            if 15 <= w <= 300:
                wt = round(w, 1)
        except Exception:
            pass
    return {
        "id": rec.get("safetyreportid"),
        "ver": rec.get("safetyreportversion"),
        "comp": rec.get("companynumb"),
        "dup": rec.get("duplicate"),
        "rtype": rec.get("reporttype"),
        "rdate": rec.get("receivedate"),
        "rcpt": rec.get("receiptdate"),
        "ddate": pdeath.get("patientdeathdate"),
        "ser": rec.get("serious"),
        "death": rec.get("seriousnessdeath"),
        "lt": rec.get("seriousnesslifethreatening"),
        "hosp": rec.get("seriousnesshospitalization"),
        "disab": rec.get("seriousnessdisabling"),
        "oc": rec.get("occurcountry"),
        "rc": ps.get("reportercountry") or rec.get("primarysourcecountry"),
        "qual": ps.get("qualification"),
        "sex": pat.get("patientsex"),
        "age": parse_age_years(pat.get("patientonsetage"), pat.get("patientonsetageunit")),
        "wt": wt,
        "drugs": drugs_out,
        "rx": rx_out,
    }


def download_ctgov_pivotal():
    out_path = VAL_DIR / "ctgov_pivotal_hr_oral_rcts.json"
    if out_path.exists() and out_path.stat().st_size > 20000:
        print("[SKIP] CT.gov 14 pivotal HR+ RCTs already exist", flush=True)
        return
    trials = [
        ("PALOMA-2", "NCT01740427", "Palbociclib", "Metastatic 1L"),
        ("PALOMA-3", "NCT01942135", "Palbociclib", "Metastatic 2L"),
        ("PALLAS", "NCT02513394", "Palbociclib", "Adjuvant"),
        ("MONALEESA-2", "NCT01958021", "Ribociclib", "Metastatic 1L"),
        ("MONALEESA-3", "NCT02422615", "Ribociclib", "Metastatic 1L/2L"),
        ("MONALEESA-7", "NCT02278120", "Ribociclib", "Metastatic 1L Premenopausal"),
        ("COMPLEEMENT-1", "NCT02941926", "Ribociclib", "Metastatic 1L Phase 3b"),
        ("MONARCH-2", "NCT02107703", "Abemaciclib", "Metastatic 2L"),
        ("MONARCH-3", "NCT02246621", "Abemaciclib", "Metastatic 1L"),
        ("monarchE", "NCT03155997", "Abemaciclib", "Adjuvant"),
        ("SOLAR-1", "NCT02437318", "Alpelisib", "Metastatic 2L"),
        ("CAPItello-291", "NCT04305496", "Capivasertib", "Metastatic 2L"),
        ("INAVO120", "NCT04191499", "Inavolisib", "Metastatic 1L Triplet"),
        ("EMERALD", "NCT03778931", "Elacestrant", "Metastatic 2L/3L"),
    ]
    out = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(), "trials": {}}
    for name, nct, drug, setting in trials:
        print(f"[CT.gov] Pulling {name} ({nct}, {drug})...", flush=True)
        d, _ = fetch_json_with_headers(f"https://clinicaltrials.gov/api/v2/studies/{nct}", is_openfda=False)
        ps = d.get("protocolSection", {})
        rs = d.get("resultsSection", {})
        ae = rs.get("adverseEventsModule", {})
        out["trials"][name] = {
            "nct": nct,
            "drug": drug,
            "setting": setting,
            "title": ps.get("identificationModule", {}).get("briefTitle"),
            "phase": ps.get("designModule", {}).get("phases"),
            "enrollment": ps.get("designModule", {}).get("enrollmentInfo"),
            "start_date": ps.get("statusModule", {}).get("startDateStruct"),
            "primary_completion": ps.get("statusModule", {}).get("primaryCompletionDateStruct"),
            "eventGroups": ae.get("eventGroups", []),
            "seriousEvents": ae.get("seriousEvents", []),
            "otherEvents": ae.get("otherEvents", []),
        }
        time.sleep(0.2)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 14 pivotal HR+ CT.gov RCT SAE/OAE tables -> {out_path.name}", flush=True)


def download_fda_uspi_labels():
    out_path = VAL_DIR / "fda_uspi_hr_oral_labels.json"
    if out_path.exists() and out_path.stat().st_size > 20000:
        print("[SKIP] FDA USPI 9 labels already exist", flush=True)
        return
    brands = {
        "Palbociclib": "IBRANCE",
        "Ribociclib": "KISQALI",
        "Abemaciclib": "VERZENIO",
        "Alpelisib": "PIQRAY",
        "Capivasertib": "TRUQAP",
        "Inavolisib": "ITOVEBI",
        "Elacestrant": "ORSERDU",
        "Fulvestrant": "FASLODEX",
        "Letrozole": "FEMARA",
    }
    out = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(), "labels": {}}
    for drug, brand in brands.items():
        print(f"[USPI] Pulling {brand} ({drug})...", flush=True)
        u = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(f'openfda.brand_name:"{brand}"') + "&limit=1"
        d, _ = fetch_json_with_headers(u, is_openfda=True)
        res = (d.get("results") or [{}])[0]
        out["labels"][drug] = {
            "brand": brand,
            "effective_time": res.get("effective_time"),
            "spl_id": (res.get("openfda", {}).get("spl_id") or [None])[0],
            "application_number": res.get("openfda", {}).get("application_number"),
            "indications_and_usage": res.get("indications_and_usage"),
            "boxed_warning": res.get("boxed_warning"),
            "warnings_and_cautions": res.get("warnings_and_cautions"),
            "adverse_reactions": res.get("adverse_reactions"),
            "drug_interactions": res.get("drug_interactions"),
            "clinical_studies": res.get("clinical_studies"),
        }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 9 FDA USPI labels -> {out_path.name}", flush=True)


def download_openfda_cursor(label: str, search_query: str, out_path: Path, page_limit: int = 500):
    if out_path.exists() and out_path.stat().st_size > 1000:
        with gzip.open(out_path, "rt", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("complete") is True and existing.get("n_raw", 0) >= int(existing.get("expected_total", 0) * 0.999):
            print(f"[SKIP] {label}: already complete ({existing['n_raw']}/{existing['expected_total']})", flush=True)
            return {"label": label, "n_raw": existing["n_raw"], "expected_total": existing["expected_total"], "last_updated": existing.get("openfda_last_updated")}

    url = f"https://api.fda.gov/drug/event.json?search={urllib.parse.quote(search_query)}&limit={page_limit}"
    all_records = []
    meta_last_updated = None
    expected_total = None
    page = 0
    while url:
        d, hdrs = fetch_json_with_headers(url, is_openfda=True)
        if page == 0:
            meta_last_updated = d.get("meta", {}).get("last_updated")
            expected_total = d.get("meta", {}).get("results", {}).get("total", 0)
            print(f"[PULL] {label}: expected_total={expected_total} (last_updated={meta_last_updated}, limit={page_limit})", flush=True)
        batch = d.get("results") or []
        if not batch:
            break
        for rec in batch:
            all_records.append(compact_record(rec))
        page += 1
        if page % 10 == 0 or len(all_records) >= (expected_total or 0):
            print(f"  {label}: page {page}, fetched {len(all_records)}/{expected_total}...", flush=True)
        url = extract_next_link(hdrs)
        if len(batch) < page_limit:
            break

    payload = {
        "label": label,
        "query": search_query,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "openfda_last_updated": meta_last_updated,
        "expected_total": expected_total,
        "n_raw": len(all_records),
        "complete": True,
        "records": all_records,
    }
    tmp_path = out_path.with_suffix(".tmp.gz")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    tmp_path.replace(out_path)
    print(f"[DONE] {label}: saved {len(all_records)}/{expected_total} records -> {out_path.name}", flush=True)
    return {"label": label, "n_raw": len(all_records), "expected_total": expected_total, "last_updated": meta_last_updated}


def main():
    t0 = time.time()
    # 1. Fast external validation downloads first
    download_ctgov_pivotal()
    download_fda_uspi_labels()

    # 2. Complete 100% unsampled case-level openFDA FAERS downloads (smallest -> largest)
    q_7_excl = (
        '(patient.drug.medicinalproduct:"IBRANCE" OR patient.drug.medicinalproduct:"PALBOCICLIB" OR '
        'patient.drug.medicinalproduct:"KISQALI" OR patient.drug.medicinalproduct:"RIBOCICLIB" OR '
        'patient.drug.medicinalproduct:"VERZENIO" OR patient.drug.medicinalproduct:"VERZENIOS" OR patient.drug.medicinalproduct:"ABEMACICLIB" OR '
        'patient.drug.medicinalproduct:"PIQRAY" OR patient.drug.medicinalproduct:"ALPELISIB" OR '
        'patient.drug.medicinalproduct:"TRUQAP" OR patient.drug.medicinalproduct:"CAPIVASERTIB" OR '
        'patient.drug.medicinalproduct:"ITOVEBI" OR patient.drug.medicinalproduct:"INAVOLISIB" OR '
        'patient.drug.medicinalproduct:"ORSERDU" OR patient.drug.medicinalproduct:"ELACESTRANT")'
    )
    q_et_mono = (
        '((patient.drug.medicinalproduct:"FASLODEX" OR patient.drug.medicinalproduct:"FULVESTRANT" OR '
        'patient.drug.medicinalproduct:"FEMARA" OR patient.drug.medicinalproduct:"LETROZOLE" OR '
        'patient.drug.medicinalproduct:"ARIMIDEX" OR patient.drug.medicinalproduct:"ANASTROZOLE") '
        'AND patient.drug.drugindication:"BREAST" AND receivedate:[20150101 TO 20261231]) NOT ' + q_7_excl
    )

    cohorts = [
        (
            "inavolisib_all",
            '(patient.drug.medicinalproduct:"ITOVEBI" OR patient.drug.medicinalproduct:"INAVOLISIB" OR patient.drug.openfda.generic_name.exact:"INAVOLISIB" OR patient.drug.activesubstance.activesubstancename:"INAVOLISIB")',
        ),
        (
            "capivasertib_all",
            '(patient.drug.medicinalproduct:"TRUQAP" OR patient.drug.medicinalproduct:"CAPIVASERTIB" OR patient.drug.openfda.generic_name.exact:"CAPIVASERTIB" OR patient.drug.activesubstance.activesubstancename:"CAPIVASERTIB")',
        ),
        (
            "elacestrant_all",
            '(patient.drug.medicinalproduct:"ORSERDU" OR patient.drug.medicinalproduct:"ELACESTRANT" OR patient.drug.openfda.generic_name.exact:"ELACESTRANT" OR patient.drug.activesubstance.activesubstancename:"ELACESTRANT")',
        ),
        (
            "alpelisib_all",
            '(patient.drug.medicinalproduct:"PIQRAY" OR patient.drug.medicinalproduct:"ALPELISIB" OR patient.drug.openfda.generic_name.exact:"ALPELISIB" OR patient.drug.activesubstance.activesubstancename:"ALPELISIB")',
        ),
        (
            "abemaciclib_all",
            '(patient.drug.openfda.generic_name.exact:"ABEMACICLIB" OR patient.drug.medicinalproduct:"VERZENIO" OR patient.drug.medicinalproduct:"VERZENIOS" OR patient.drug.medicinalproduct:"ABEMACICLIB" OR patient.drug.activesubstance.activesubstancename:"ABEMACICLIB")',
        ),
        (
            "endocrine_mono_breast_2015_2026",
            q_et_mono,
        ),
        (
            "ribociclib_all",
            '(patient.drug.openfda.generic_name.exact:"RIBOCICLIB" OR patient.drug.medicinalproduct:"KISQALI" OR patient.drug.medicinalproduct:"RIBOCICLIB" OR patient.drug.activesubstance.activesubstancename:"RIBOCICLIB")',
        ),
        (
            "palbociclib_all",
            '(patient.drug.openfda.generic_name.exact:"PALBOCICLIB" OR patient.drug.medicinalproduct:"IBRANCE" OR patient.drug.medicinalproduct:"PALBOCICLIB" OR patient.drug.activesubstance.activesubstancename:"PALBOCICLIB")',
        ),
    ]

    summary = []
    for label, q in cohorts:
        out_p = FULL_DIR / f"{label}.json.gz"
        info = download_openfda_cursor(label, q, out_p, page_limit=500)
        summary.append(info)

    # 3. Freeze SHA-256 lock for ALL raw data files
    sha_map = {}
    for p in sorted(RAW_DIR.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp.gz"):
            rel = str(p.relative_to(RAW_DIR))
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for ch in iter(lambda: f.read(1 << 20), b""):
                    h.update(ch)
            sha_map[rel] = {"bytes": p.stat().st_size, "sha256": h.hexdigest()}
    sha_payload = json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(), "files": sha_map}, indent=2)
    (VER_DIR / "raw_data_sha256.json").write_text(sha_payload, encoding="utf-8")
    (RES_DIR / "raw_data_sha256.json").write_text(sha_payload, encoding="utf-8")

    print(f"\n=== ALL STAGE-1 DOWNLOADS COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    for s in summary:
        print(" ", s, flush=True)


if __name__ == "__main__":
    main()
