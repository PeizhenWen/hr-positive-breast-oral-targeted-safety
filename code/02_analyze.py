#!/usr/bin/env python3
"""
Stage 1 Full De-Confounded Multi-Class Pharmacovigilance, Triplet Confounder
Decomposition, DDI Interaction, Empirical-Null Calibration, 32-Spec Multiverse,
Weibull TTD, International 4-Region Synthesis, and Phase III RCT / FDA USPI
Calibration Engine for Study:
  All Seven FDA-Approved HR+/HER2- Oral Targeted Breast Cancer Therapies
  (Palbociclib, Ribociclib, Abemaciclib, Alpelisib, Capivasertib, Inavolisib, Elacestrant)

Outputs:
  - _WORK/03_results/master_results.json   (frozen numeric SSOT)
  - _WORK/05_tables/*.csv                  (structured numeric tables)
  - _WORK/06_verification/python_requirements.lock
"""
import gzip
import json
import math
import re
import subprocess
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]
FULL_DIR = BASE_DIR / "_WORK/01_raw_data/full_faers"
VAL_DIR = BASE_DIR / "_WORK/01_raw_data/validation"
RES_DIR = BASE_DIR / "_WORK/03_results"
TAB_DIR = BASE_DIR / "_WORK/05_tables"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RES_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(20261211)


def r_hu(val, ndigits=2):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    out = float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))
    return 0.0 if out == 0.0 else out  # eliminate -0.0


# ---------------------------------------------------------------------------
# 1. Lexicons, Firewalls & Pre-Specified Organ-Toxicity Axes
# ---------------------------------------------------------------------------
SEVEN_DRUGS = [
    "Palbociclib", "Ribociclib", "Abemaciclib",
    "Alpelisib", "Capivasertib", "Inavolisib", "Elacestrant",
]
ALL_GROUPS = SEVEN_DRUGS + ["Endocrine_Mono"]

DRUG_CLASS_MAP = {
    "Palbociclib": "CDK4/6i",
    "Ribociclib": "CDK4/6i",
    "Abemaciclib": "CDK4/6i",
    "Alpelisib": "PI3K/AKT",
    "Capivasertib": "PI3K/AKT",
    "Inavolisib": "PI3K/AKT",
    "Elacestrant": "Oral_SERD",
    "Endocrine_Mono": "Endocrine_Mono",
}

FDA_LAUNCH_DATES = {
    "Palbociclib": (20150203, 20170203),
    "Ribociclib": (20170313, 20190313),
    "Abemaciclib": (20170928, 20190928),
    "Alpelisib": (20190524, 20210524),
    "Elacestrant": (20230127, 20250127),
    "Capivasertib": (20231116, 20251116),
    "Inavolisib": (20241010, 20261028),
}

DRUG_PATTERNS = {
    "Palbociclib": ["PALBOCICLIB", "IBRANCE", "PD-0332991", "PD0332991"],
    "Ribociclib": ["RIBOCICLIB", "KISQALI", "KRYXANA", "LEE011", "LEE-011"],
    "Abemaciclib": ["ABEMACICLIB", "VERZENIO", "VERZENIOS", "LY2835219"],
    "Alpelisib": ["ALPELISIB", "PIQRAY", "BYL719", "BYL-719"],
    "Capivasertib": ["CAPIVASERTIB", "TRUQAP", "AZD5363"],
    "Inavolisib": ["INAVOLISIB", "ITOVEBI", "GDC-0077", "GDC0077"],
    "Elacestrant": ["ELACESTRANT", "ORSERDU", "RAD1901", "RAD-1901"],
}

ET_PATTERNS = {
    "fulvestrant": ["FULVESTRANT", "FASLODEX"],
    "ai": ["LETROZOLE", "FEMARA", "ANASTROZOLE", "ARIMIDEX", "EXEMESTANE", "AROMASIN"],
    "tamoxifen": ["TAMOXIFEN", "NOLVADEX", "SOLTAMOX"],
}

CONCOM_PATTERNS = {
    "sglt2i": [
        "EMPAGLIFLOZIN", "JARDIANCE", "SYNJARDY", "GLYXAMBI", "TRIJARDY",
        "DAPAGLIFLOZIN", "FARXIGA", "FORXIGA", "XIGDUO", "QTERN",
        "CANAGLIFLOZIN", "INVOKANA", "INVOKAMET",
        "ERTUGLIFLOZIN", "STEGLATRO", "SEGLUROMET",
        "BEXAGLIFLOZIN", "BRENZAVVY", "SOTAGLIFLOZIN", "INPEFA",
        "IPRAGLIFLOZIN", "LUSEOGLIFLOZIN", "TOFOGLIFLOZIN",
    ],
    "qt_known": [
        "AMIODARONE", "SOTALOL", "DOFETILIDE", "DRONEDARONE", "IBUTILIDE",
        "PROCAINAMIDE", "QUINIDINE", "DISOPYRAMIDE", "FLECAINIDE",
        "ONDANSETRON", "ZOFRAN", "GRANISETRON",
        "HALOPERIDOL", "CHLORPROMAZINE", "THIORIDAZINE", "PIMOZIDE", "DROPERIDOL",
        "CITALOPRAM", "CELEXA", "ESCITALOPRAM", "LEXAPRO",
        "FLUCONAZOLE", "DIFLUCAN", "CLARITHROMYCIN", "AZITHROMYCIN", "ZITHROMAX",
        "ERYTHROMYCIN", "LEVOFLOXACIN", "MOXIFLOXACIN", "CIPROFLOXACIN",
        "METHADONE", "DOMPERIDONE", "HYDROXYCHLOROQUINE", "CHLOROQUINE",
        "DONEPEZIL", "ANAGRELIDE", "CILOSTAZOL", "PROPOFOL",
    ],
    "cyp3a4i": [
        "KETOCONAZOLE", "ITRACONAZOLE", "POSACONAZOLE", "VORICONAZOLE",
        "CLARITHROMYCIN", "RITONAVIR", "COBICISTAT", "PAXLOVID", "NIRMATRELVIR",
        "DILTIAZEM", "VERAPAMIL", "NEFAZODONE", "ERYTHROMYCIN", "FLUCONAZOLE",
    ],
    "steroid": [
        "DEXAMETHASONE", "PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE",
        "HYDROCORTISONE", "BETAMETHASONE",
    ],
    "metformin": ["METFORMIN", "GLUCOPHAGE", "JANUMET", "SYNJARDY", "XIGDUO", "INVOKAMET"],
    "insulin": [
        "INSULIN", "LANTUS", "HUMALOG", "NOVOLOG", "TRESIBA", "TOUJEO",
        "BASAGLAR", "LEVEMIR", "FIASP", "APIDRA",
    ],
    "anticoag": [
        "APIXABAN", "ELIQUIS", "RIVAROXABAN", "XARELTO", "ENOXAPARIN", "LOVENOX",
        "WARFARIN", "COUMADIN", "DABIGATRAN", "EDOXABAN", "HEPARIN",
        "FONDAPARINUX", "TINZAPARIN", "DALTEPARIN",
    ],
}

# integrity_guard 1: IV ADCs (Study / study exclusion)
IV_ADC_PATTERNS = [
    "ENHERTU", "TRASTUZUMAB DERUXTECAN", "FAM-TRASTUZUMAB DERUXTECAN", "DS-8201", "DS8201",
    "TRODELVY", "SACITUZUMAB GOVITECAN", "IMMU-132",
    "KADCYLA", "TRASTUZUMAB EMTANSINE", "ADO-TRASTUZUMAB EMTANSINE", "T-DM1",
    "DATROWAY", "DATOPOTAMAB DERUXTECAN", "DS-1062", "DS1062",
]

# integrity_guard 2: VIJOICE / PROS & Non-Breast Malignancies
PROS_DRUG_PATTERNS = ["VIJOICE"]
PROS_IND_RE = re.compile(
    r"OVERGROWTH|PIK3CA[\s-]*RELATED|\bPROS\b|KLIPPEL[\s-]*TRENAUNAY|CLOVES|VASCULAR MALFORMATION|"
    r"LYMPHATIC MALFORMATION|VENOUS MALFORMATION|MEGALENCEPHALY|PROTEUS SYNDROME|CAPILLARY MALFORMATION",
    re.I,
)
BREAST_IND_RE = re.compile(
    r"BREAST|MAMMARY|DUCTAL CARCINOMA|LOBULAR CARCINOMA|HORMONE RECEPTOR[\s-]*POSITIVE|"
    r"OESTROGEN RECEPTOR|ESTROGEN RECEPTOR|HER2[\s-]*NEGATIVE|PAGET'?S DISEASE OF NIPPLE",
    re.I,
)
NON_BREAST_CANCER_RE = re.compile(
    r"PROSTATE CANCER|PROSTATIC|NON-SMALL CELL LUNG|SMALL CELL LUNG|LUNG CANCER|LUNG NEOPLASM|"
    r"LUNG ADENOCARCINOMA|LUNG CARCINOMA|OVARIAN CANCER|FALLOPIAN|PERITONEAL CARCINOMA|"
    r"ENDOMETRIAL|UTERINE CANCER|CERVICAL CANCER|GASTRIC CANCER|STOMACH CANCER|OESOPHAGEAL|ESOPHAGEAL|"
    r"COLORECTAL|COLON CANCER|RECTAL CANCER|PANCREATIC|HEPATOCELLULAR|LIVER CANCER|CHOLANGIOCARCINOMA|"
    r"RENAL CELL|KIDNEY CANCER|UROTHELIAL|BLADDER CANCER|MELANOMA|GLIOBLASTOMA|GLIOMA|ASTROCYTOMA|"
    r"LIPOSARCOMA|SARCOMA|LEUKAEMIA|LEUKEMIA|LYMPHOMA|MYELOMA|THYROID CANCER|HEAD AND NECK|"
    r"SQUAMOUS CELL CARCINOMA OF HEAD|OROPHARYNGEAL|NASOPHARYNGEAL|MESOTHELIOMA|NEUROENDOCRINE TUMOUR|"
    r"MANTLE CELL|TERATOMA|ENDOMETRIOSIS|OVULATION INDUCTION|INFERTILITY|GYNAECOMASTIA|GYNECOMASTIA|SHORT STATURE",
    re.I,
)

# integrity_guard 3: MedDRA Medication Errors & Product Use Issues SMQ/HLT (Study integrity_guard)
MED_ERROR_RE = re.compile(
    r"MEDICATION ERROR|OFF LABEL|UNAPPROVED INDICATION|PRODUCT USE|INCORRECT DOSE|INAPPROPRIATE SCHEDULE|"
    r"OVERDOSE|UNDERDOSE|WRONG PRODUCT|WRONG DRUG|WRONG TECHNIQUE|WRONG ROUTE|WRONG STRENGTH|WRONG DOSE|"
    r"ADMINISTRATION ERROR|PREPARATION ERROR|PRESCRIBING ERROR|DISPENSING ERROR|STORAGE ERROR|"
    r"EXPIRED PRODUCT|INTERCEPTED|LABEL CONFUSION|DOSE OMISSION|THERAPY INTERRUPTED|NONCOMPLIANCE|"
    r"INTENTIONAL.*MISUSE|PRODUCT SUBSTITUTION|EXTRA DOSE|POOR QUALITY PRODUCT|NO ADVERSE EVENT|"
    r"PRODUCT QUALITY ISSUE|DEVICE USE ERROR|ACCIDENTAL EXPOSURE|CIRCUMSTANCE OR INFORMATION CAPABLE OF LEADING|"
    r"DRUG DOSE TITRATION NOT PERFORMED|PRODUCT PRESCRIBING|CONTRAINDICATED PRODUCT|DRUG DISPENSING|"
    r"PRODUCT COMPLAINT|PRODUCT DISTRIBUTION|INCOMPLETE COURSE OF THERAPY|THERAPY CESSATION|TREATMENT DISCONTINUED|"
    r"PRODUCT DOSE OMISSION|ACCIDENTAL UNDERDOSE|ACCIDENTAL OVERDOSE|INTENTIONAL PRODUCT USE ISSUE|"
    r"PRODUCT AVAILABILITY ISSUE|THERAPY NON-ADHERENCE|TREATMENT NONCOMPLIANCE|PRESCRIBED UNDERDOSE",
    re.I,
)

PROGRESSION_PT_SET = {
    "disease progression", "malignant neoplasm progression", "neoplasm progression",
    "breast cancer progression", "cancer progression", "tumour progression", "tumor progression",
    "metastatic neoplasm", "breast cancer metastatic", "breast cancer recurrent", "condition aggravated",
}

# Pre-Specified Clinical Organ-Toxicity Axes (exact lowercased MedDRA PTs)
TOX_AXES = {
    "QT_Arrhythmia": {
        "electrocardiogram qt prolonged", "long qt syndrome", "torsade de pointes",
        "ventricular tachycardia", "ventricular fibrillation", "ventricular arrhythmia",
        "ventricular extrasystoles", "cardiac arrest", "cardio-respiratory arrest",
        "sudden cardiac death", "sudden death", "electrocardiogram qt corrected interval prolonged",
        "electrocardiogram repolarisation abnormality", "ventricular flutter",
        "pulseless electrical activity", "arrhythmia", "tachyarrhythmia",
    },
    "Hepatotoxicity": {
        "drug-induced liver injury", "hepatotoxicity", "hepatic failure", "acute hepatic failure",
        "fulminant hepatitis", "hepatic necrosis", "hepatitis", "toxic hepatitis", "hepatitis acute",
        "hepatitis cholestatic", "hepatic function abnormal", "liver injury", "liver disorder",
        "transaminases increased", "alanine aminotransferase increased",
        "aspartate aminotransferase increased", "gamma-glutamyltransferase increased",
        "hyperbilirubinaemia", "hyperbilirubinemia", "blood bilirubin increased", "jaundice",
        "cholestasis", "hepatic enzyme increased", "hepatocellular injury", "hepatic steatosis",
        "hepatic cirrhosis", "hepatic encephalopathy", "mixed liver injury",
        "liver function test increased", "liver function test abnormal",
    },
    "ILD_Pneumonitis": {
        "interstitial lung disease", "pneumonitis", "pulmonary fibrosis", "organising pneumonia",
        "organizing pneumonia", "acute interstitial pneumonitis", "idiopathic pulmonary fibrosis",
        "alveolitis", "allergic alveolitis", "bronchiolitis obliterans", "diffuse alveolar damage",
        "eosinophilic pneumonia", "fibrosing alveolitis", "hypersensitivity pneumonitis",
        "idiopathic interstitial pneumonia", "interstitial pneumonia", "immune-mediated lung disease",
        "immune-mediated pneumonitis", "radiation pneumonitis", "acute respiratory distress syndrome",
        "pulmonary toxicity", "lung infiltration", "cryptogenic organising pneumonia",
    },
    "VTE_PE": {
        "pulmonary embolism", "deep vein thrombosis", "venous thrombosis", "venous thromboembolism",
        "embolism venous", "portal vein thrombosis", "cerebral venous sinus thrombosis",
        "cerebral venous thrombosis", "subclavian vein thrombosis", "jugular vein thrombosis",
        "mesenteric vein thrombosis", "renal vein thrombosis", "thrombophlebitis",
        "pulmonary thrombosis", "venous thrombosis limb", "vena cava thrombosis",
        "pelvic venous thrombosis", "embolism", "thrombosis", "pulmonary infarction",
        "superficial vein thrombosis", "axillary vein thrombosis", "iliac vein thrombosis",
    },
    "Hyperglycemia_DKA": {
        "diabetic ketoacidosis", "euglycaemic diabetic ketoacidosis", "euglycemic diabetic ketoacidosis",
        "ketoacidosis", "diabetic ketosis", "ketosis", "hyperglycaemia", "hyperglycemia",
        "hyperosmolar hyperglycaemic state", "hyperglycaemic hyperosmolar nonketotic syndrome",
        "blood glucose increased", "diabetes mellitus", "type 2 diabetes mellitus",
        "diabetes mellitus inadequate control", "glycosylated haemoglobin increased",
        "hyperglycaemic coma", "diabetic coma", "glucose tolerance impaired",
    },
    "SCAR_Severe_Skin": {
        "stevens-johnson syndrome", "toxic epidermal necrolysis",
        "drug reaction with eosinophilia and systemic symptoms",
        "acute generalised exanthematous pustulosis", "erythema multiforme",
        "toxic skin eruption", "exfoliative rash", "dermatitis exfoliative",
        "dermatitis exfoliative generalised", "bullous dermatitis", "dermatitis bullous",
        "pemphigoid", "skin necrosis", "epidermal necrosis", "drug eruption",
        "rash maculo-papular", "rash generalised", "rash erythematous", "rash pruritic",
        "rash papular", "rash", "severe cutaneous adverse reaction",
    },
    # Dedicated strict & mechanism sub-axes
    "DKA_Strict": {
        # Ketoacidosis only. Hyperosmolar hyperglycaemic state and unspecified coma are a different phenotype.
        "diabetic ketoacidosis", "euglycaemic diabetic ketoacidosis", "euglycemic diabetic ketoacidosis",
        "ketoacidosis", "diabetic ketosis",
    },
    "SCAR_Strict": {
        "stevens-johnson syndrome", "toxic epidermal necrolysis",
        "drug reaction with eosinophilia and systemic symptoms",
        "acute generalised exanthematous pustulosis", "erythema multiforme",
        "toxic skin eruption", "exfoliative rash", "dermatitis exfoliative",
        "dermatitis exfoliative generalised", "bullous dermatitis", "dermatitis bullous",
        "skin necrosis", "epidermal necrosis", "severe cutaneous adverse reaction",
    },
    "Colitis_Diarrhea": {
        "colitis", "enterocolitis", "ischaemic colitis", "ischemic colitis",
        "colitis ulcerative", "diarrhoea", "diarrhea", "diarrhoea haemorrhagic",
        "dehydration", "gastrointestinal perforation", "intestinal perforation",
    },
    "Stomatitis_Mucositis": {
        "stomatitis", "mucosal inflammation", "mouth ulceration", "oral mucosal blistering",
        "aphthous ulcer", "oral pain", "gingivitis", "cheilitis", "glossitis",
    },
    "Neutropenia_Febrile": {
        "neutropenia", "febrile neutropenia", "neutrophil count decreased",
        "agranulocytosis", "granulocytopenia", "pancytopenia", "neutropenic sepsis",
        "white blood cell count decreased", "leukopenia",
    },
    "Dyslipidemia": {
        "hypercholesterolaemia", "hypercholesterolemia", "hypertriglyceridaemia", "hypertriglyceridemia",
        "dyslipidaemia", "dyslipidemia", "blood cholesterol increased", "blood triglycerides increased",
        "hyperlipidaemia", "hyperlipidemia", "low density lipoprotein increased",
    },
}

PRIMARY_SIX_AXES = [
    "QT_Arrhythmia", "Hepatotoxicity", "ILD_Pneumonitis",
    "VTE_PE", "Hyperglycemia_DKA", "SCAR_Severe_Skin",
]
ALL_AXES = list(TOX_AXES.keys())

# 30 Pre-Specified Clinically Implausible, Drug-Neutral Negative-Control MedDRA PTs
# (Explicitly excluding AI-associated tenosynovitis/carpal tunnel, ribociclib-associated vitiligo,
#  and tamoxifen-associated uterine leiomyoma to prevent true-ADR contamination of the empirical null)
NEG_CONTROL_PTS = [
    "haemorrhoids", "cholelithiasis", "nephrolithiasis", "hiatus hernia",
    "inguinal hernia", "umbilical hernia", "diverticulum", "renal cyst",
    "hepatic cyst", "ovarian cyst", "dental caries", "tooth fracture",
    "toothache", "ingrowing nail", "onychomycosis", "tinea pedis",
    "plantar fasciitis", "bursitis", "rotator cuff syndrome",
    "intervertebral disc protrusion", "spinal stenosis", "scoliosis",
    "varicose vein", "otitis externa", "chronic sinusitis", "blepharitis",
    "hordeolum", "tinnitus", "meningioma", "haemangioma",
]

EU_UK_COUNTRIES = {
    "GB", "UK", "FR", "DE", "IT", "ES", "NL", "BE", "SE", "DK", "NO", "FI", "AT",
    "CH", "PL", "PT", "IE", "CZ", "GR", "HU", "RO", "SK", "SI", "HR", "BG", "LT", "LV", "EE", "LU", "CY", "MT",
}


# ---------------------------------------------------------------------------
# 2. Fast Vectorized Statistics Helpers
# ---------------------------------------------------------------------------
def compute_ror_ic(a, b, c, d):
    """Exact crude ROR (Haldane-Anscombe 0.5 continuity only if zero cell) + Norén/Bate IC & IC025."""
    a, b, c, d = int(a), int(b), int(c), int(d)
    n11 = a
    n1_ = a + b
    n_1 = a + c
    N = a + b + c + d
    # Crude ROR
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    ror = (aa * dd) / (bb * cc)
    se_log = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(ror) - 1.959964 * se_log)
    ci_hi = math.exp(math.log(ror) + 1.959964 * se_log)
    z = math.log(ror) / se_log
    p_val = 2.0 * stats.norm.sf(abs(z))
    # Norén Bayesian shrinkage IC & IC025
    E11 = (n1_ * n_1) / N if N > 0 else 0.0
    ic = math.log2((n11 + 0.5) / (E11 + 0.5))
    # Exact Norén (2013) gamma-Poisson approximate 95% credible lower bound:
    # IC025 ≈ IC - 3.3 * (n11 + 0.5)^(-0.5) - 2.0 * (n11 + 0.5)^(-1.5)
    ic025 = ic - 3.3 * ((n11 + 0.5) ** -0.5) - 2.0 * ((n11 + 0.5) ** -1.5)
    ic975 = ic + 2.4 * ((n11 + 0.5) ** -0.5) - 0.5 * ((n11 + 0.5) ** -1.5)
    return {
        "a": a, "b": b, "c": c, "d": d,
        "ror": r_hu(ror, 2), "ror_lo": r_hu(ci_lo, 2), "ror_hi": r_hu(ci_hi, 2),
        "log_ror": round(math.log(ror), 6), "se_log_ror": round(se_log, 6),
        "p_crude": p_val, "ic": r_hu(ic, 2), "ic025": r_hu(ic025, 2), "ic975": r_hu(ic975, 2),
    }


def e_value(est, ci_lo, ci_hi, common_outcome: bool = False):
    """
    VanderWeele & Ding (Ann Intern Med 2017) E-value for odds ratio / ROR.
    For rare outcomes (<15% exposed prevalence), uses RR ~= OR; for common outcomes (>=15%),
    uses the conservative square-root transformation RR ~= sqrt(OR).
    """
    if est is None or est <= 0:
        return None, None
    if common_outcome:
        rr = math.sqrt(est) if est >= 1.0 else (1.0 / math.sqrt(est))
        bnd_raw = (math.sqrt(ci_lo) if (ci_lo is not None and ci_lo > 1.0) else 1.0) if est >= 1.0 else ((1.0 / math.sqrt(ci_hi)) if (ci_hi is not None and ci_hi < 1.0) else 1.0)
    else:
        rr = est if est >= 1.0 else (1.0 / est)
        bnd_raw = (ci_lo if (ci_lo is not None and ci_lo > 1.0) else 1.0) if est >= 1.0 else ((1.0 / ci_hi) if (ci_hi is not None and ci_hi < 1.0) else 1.0)
    e_pt = rr + math.sqrt(max(0.0, rr * (rr - 1.0)))
    e_ci = 1.0 if bnd_raw <= 1.0 else (bnd_raw + math.sqrt(max(0.0, bnd_raw * (bnd_raw - 1.0))))
    return r_hu(e_pt, 2), r_hu(e_ci, 2)


def pack_2x2(a, n1, c, n2, adj):
    """Crude ROR plus an adjusted estimate only when the logistic model returns one.

    Both-zero event tables are not estimable. A failed model is not back-filled with the crude ROR.
    """
    a, n1, c, n2 = int(a), int(n1), int(c), int(n2)
    out = {
        "n_idx": a, "n1": n1, "n_ref": c, "n2": n2,
        "pct_idx": r_hu(100.0 * a / n1, 2) if n1 else None,
        "pct_ref": r_hu(100.0 * c / n2, 2) if n2 else None,
        "estimable": False,
        "estimate_source": "not_estimable",
        "ror_crude": None, "ror_lo": None, "ror_hi": None,
        "ic": None, "ic025": None, "ic975": None,
        "log_ror": None, "se_log_ror": None, "p_crude": None,
        "aror": None, "ci_lo": None, "ci_hi": None,
        "log_or": None, "se": None, "p": None,
        "e_point": None, "e_ci": None, "e_scale": None,
        "converged": False, "penalized": False,
    }
    if n1 < 1 or n2 < 1 or (a == 0 and c == 0):
        return out
    cr = compute_ror_ic(a, n1 - a, c, n2 - c)
    out.update({
        "estimable": True,
        "ror_crude": cr["ror"], "ror_lo": cr["ror_lo"], "ror_hi": cr["ror_hi"],
        "ic": cr["ic"], "ic025": cr["ic025"], "ic975": cr["ic975"],
        "log_ror": cr["log_ror"], "se_log_ror": cr["se_log_ror"], "p_crude": cr["p_crude"],
    })
    if adj is None:
        return out
    is_common = ((a / n1) >= 0.15 if n1 else False) or ((c / n2) >= 0.15 if n2 else False)
    ep, ec = e_value(adj["aror"], adj["ci_lo"], adj["ci_hi"], common_outcome=is_common)
    out.update({
        "estimate_source": "ridge_penalized" if adj.get("penalized") else "mle",
        "aror": adj["aror"], "ci_lo": adj["ci_lo"], "ci_hi": adj["ci_hi"],
        "log_or": adj["log_or"], "se": adj["se"], "p": adj["p"],
        "e_point": ep, "e_ci": ec,
        "e_scale": "sqrt_OR" if is_common else "OR",
        "converged": bool(adj.get("converged")),
        "penalized": bool(adj.get("penalized")),
    })
    return out


def fit_logit_irls(X: np.ndarray, y: np.ndarray, target_idx: int = 1, max_iter: int = 35, ridge: float = 0.0, weights=None, return_mu: bool = False):
    """
    Exact Newton-Raphson IRLS logistic regression with Fisher-information SEs.
    Automatically applies L2 ridge penalization (ridge=1e-2) ONLY if
    unpenalized MLE fails to converge, separates, or produces unstable SEs.
    Returns dict with aror, ci_lo, ci_hi, log_or, se, p, e_point, e_ci, converged, penalized.
    """
    n, p = X.shape
    y = y.astype(np.float64)
    ww = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if y.sum() < 2 or (n - y.sum()) < 2:
        return None
    # Drop zero-variance non-intercept columns (keep target_idx!)
    keep = [0]
    for j in range(1, p):
        if j == target_idx or np.std(X[:, j]) > 1e-9:
            keep.append(j)
    Xm = X[:, keep]
    t_pos = keep.index(target_idx)
    if target_idx != 0 and np.std(Xm[:, t_pos]) < 1e-9:
        return None

    def _run(reg):
        pm = Xm.shape[1]
        beta = np.zeros(pm, dtype=np.float64)
        p0 = np.clip(np.average(y, weights=ww), 1e-5, 1.0 - 1e-5)
        beta[0] = math.log(p0 / (1.0 - p0))
        pen = np.eye(pm, dtype=np.float64) * reg
        pen[0, 0] = 0.0
        converged = False
        mu = None
        for _ in range(max_iter):
            eta = np.clip(Xm @ beta, -25.0, 25.0)
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = np.clip(mu * (1.0 - mu), 1e-9, 0.25) * ww
            grad = Xm.T @ (ww * (y - mu)) - pen @ beta
            H = (Xm.T * w) @ Xm + pen
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                return None
            max_step = np.max(np.abs(step))
            if max_step > 5.0:
                step = step * (5.0 / max_step)
            beta_new = beta + step
            if np.max(np.abs(step)) < 1e-7:
                beta = beta_new
                converged = True
                break
            beta = beta_new
        eta = np.clip(Xm @ beta, -25.0, 25.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, 0.25) * ww
        H = (Xm.T * w) @ Xm + pen
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        se_t = math.sqrt(max(1e-12, float(cov[t_pos, t_pos])))
        b_t = float(beta[t_pos])
        return b_t, se_t, converged, mu

    res = _run(ridge)
    penalized = ridge > 0
    if res is None or not res[2] or abs(res[0]) > 12.0 or res[1] > 5.0:
        res = _run(1e-2)
        penalized = True
    if res is None:
        return None
    b_t, se_t, conv, mu = res
    or_v = math.exp(b_t)
    lo = math.exp(b_t - 1.959964 * se_t)
    hi = math.exp(b_t + 1.959964 * se_t)
    z = b_t / se_t if se_t > 0 else 0.0
    pv = float(2.0 * stats.norm.sf(abs(z)))
    ep, ec = e_value(or_v, lo, hi)
    out = {
        "aror": r_hu(or_v, 2), "ci_lo": r_hu(lo, 2), "ci_hi": r_hu(hi, 2),
        "log_or": round(b_t, 6), "se": round(se_t, 6), "p": pv,
        "e_point": ep, "e_ci": ec, "converged": bool(conv), "penalized": bool(penalized),
    }
    if return_mu:
        out["mu"] = mu
    return out


def build_cov_matrix(df_sub: pd.DataFrame, x_vec: np.ndarray, include_et: bool = False, include_region: bool = True, include_hcp: bool = True):
    cols = [np.ones(len(df_sub), dtype=np.float64), x_vec.astype(np.float64)]
    # Age categories (ref = 50-64)
    age_cat = df_sub["age_cat"].values
    for c in ("<50", "65-74", ">=75", "Missing"):
        cols.append((age_cat == c).astype(np.float64))
    # Sex (ref = Female)
    sex = df_sub["sex_clean"].values
    for c in ("Male", "Unknown"):
        cols.append((sex == c).astype(np.float64))
    # Reporter HCP
    if include_hcp:
        cols.append(df_sub["is_hcp"].values.astype(np.float64))
    # Region (ref = US)
    if include_region:
        reg = df_sub["region"].values
        for c in ("JP", "CA", "EU_UK", "Other"):
            cols.append((reg == c).astype(np.float64))
    # Reporting year (ref = 2022-2026)
    yr = df_sub["yr_era"].values
    for c in ("2015-2018", "2019-2021"):
        cols.append((yr == c).astype(np.float64))
    # Concomitant endocrine partner
    if include_et:
        et = df_sub["et_partner"].values
        for c in ("Fulvestrant", "Tamoxifen", "None_Other"):
            cols.append((et == c).astype(np.float64))
    return np.column_stack(cols)


def noren_omega_ddi(n000, n001, n100, n101, n010, n011, n110, n111):
    """
    Norén et al. (Stat Med 2008) Bayesian Omega shrinkage DDI measure + 95% credible lower bound Omega025.
    Cell notation: n_{d1}{d2}{event} where event=1 is target AE, event=0 is non-AE.
    """
    n00 = n000 + n001
    n10 = n100 + n101
    n01 = n010 + n011
    n11 = n110 + n111
    f00 = n001 / n00 if n00 > 0 else 0.0
    f10 = n101 / n10 if n10 > 0 else 0.0
    f01 = n011 / n01 if n01 > 0 else 0.0
    f11 = n111 / n11 if n11 > 0 else 0.0

    # Norén baseline risk expectation g11 (odds-additive risk model on probability scale)
    def _odds_ratio_term(f, f0):
        return f / (1.0 - f) if f < 1.0 else 1e6

    if f00 == 0:
        g11 = min(0.999, f10 + f01)
    else:
        denom = (
            1.0
            + 1.0 / (max(1e-9, f10 / (1.0 - min(0.9999, f10))) + max(1e-9, f01 / (1.0 - min(0.9999, f01))) - f00 / (1.0 - min(0.9999, f00)))
            if (f10 / (1.0 - min(0.9999, f10)) + f01 / (1.0 - min(0.9999, f01)) - f00 / (1.0 - min(0.9999, f00))) > 0
            else 1e9
        )
        # Standard Norén 2008 formula:
        # g11 = 1 - 1 / (max(f00/(1-f00), f10/(1-f10)) + max(f00/(1-f00), f01/(1-f01)) - f00/(1-f00) + 1)
        o00 = f00 / max(1e-9, 1.0 - f00)
        study = f10 / max(1e-9, 1.0 - f10)
        study = f01 / max(1e-9, 1.0 - f01)
        g11 = 1.0 - 1.0 / (max(o00, study) + max(o00, study) - o00 + 1.0)
    E111 = g11 * n11
    omega = math.log2((n111 + 0.5) / (E111 + 0.5))
    # Approximate 95% credible lower bound (Norén 2008 eq. 10 / φ_0.025)
    se_omega = 1.0 / (math.log(2.0) * math.sqrt(n111 + 0.5))
    omega025 = omega - 1.959964 * se_omega
    omega975 = omega + 1.959964 * se_omega

    # Additive interaction RERI, AP, S on OR scale (with 0.5 continuity only if zero)
    a00, b00 = (n001 + 0.5, n000 + 0.5) if min(n001, n000) == 0 else (float(n001), float(n000))
    a10, study = (n101 + 0.5, n100 + 0.5) if min(n101, n100) == 0 else (float(n101), float(n100))
    a01, study = (n011 + 0.5, n010 + 0.5) if min(n011, n010) == 0 else (float(n011), float(n010))
    a11, b11 = (n111 + 0.5, n110 + 0.5) if min(n111, n110) == 0 else (float(n111), float(n110))

    or10 = (a10 / study) / (a00 / b00)
    or01 = (a01 / study) / (a00 / b00)
    or11 = (a11 / b11) / (a00 / b00)
    reri = or11 - or10 - or01 + 1.0
    ap = reri / or11 if or11 > 0 else 0.0
    synergy = (or11 - 1.0) / ((or10 - 1.0) + (or01 - 1.0)) if ((or10 - 1.0) + (or01 - 1.0)) > 0 else None

    # Delta-method 95% CI for RERI (Hosmer & Lemeshow 1992)
    v00 = 1.0 / a00 + 1.0 / b00
    v10 = 1.0 / a10 + 1.0 / study
    v01 = 1.0 / a01 + 1.0 / study
    v11 = 1.0 / a11 + 1.0 / b11
    # Covariances of log(OR10), log(OR01), log(OR11) share v00
    var_reri = (
        (or11 ** 2) * (v11 + v00)
        + (or10 ** 2) * (v10 + v00)
        + (or01 ** 2) * (v01 + v00)
        - 2.0 * or11 * or10 * v00
        - 2.0 * or11 * or01 * v00
        + 2.0 * or10 * or01 * v00
    )
    se_reri = math.sqrt(max(1e-12, var_reri))
    reri_lo = reri - 1.959964 * se_reri
    reri_hi = reri + 1.959964 * se_reri

    return {
        "cells": {
            "n00_events": int(n001), "n00_total": int(n00), "rate00_pct": r_hu(100.0 * f00, 2),
            "n10_events": int(n101), "n10_total": int(n10), "rate10_pct": r_hu(100.0 * f10, 2),
            "n01_events": int(n011), "n01_total": int(n01), "rate01_pct": r_hu(100.0 * f01, 2),
            "n11_events": int(n111), "n11_total": int(n11), "rate11_pct": r_hu(100.0 * f11, 2),
        },
        "expected_E111": r_hu(E111, 2),
        "omega": r_hu(omega, 2), "omega025": r_hu(omega025, 2), "omega975": r_hu(omega975, 2),
        "or10": r_hu(or10, 2), "or01": r_hu(or01, 2), "or11": r_hu(or11, 2),
        "reri": r_hu(reri, 2), "reri_lo": r_hu(reri_lo, 2), "reri_hi": r_hu(reri_hi, 2),
        "ap": r_hu(ap, 2), "synergy_index": r_hu(synergy, 2) if synergy is not None else None,
    }


def dersimonian_laird(effects, ses):
    """DerSimonian-Laird random-effects meta-analysis on log-OR scale."""
    y = np.array(effects, dtype=np.float64)
    s2 = np.array(ses, dtype=np.float64) ** 2
    k = len(y)
    if k == 0:
        return None
    if k == 1:
        est = float(y[0])
        se = float(math.sqrt(s2[0]))
        return {
            "k": 1, "or": r_hu(math.exp(est), 2),
            "ci_lo": r_hu(math.exp(est - 1.959964 * se), 2),
            "ci_hi": r_hu(math.exp(est + 1.959964 * se), 2),
            "tau2": 0.0, "I2_pct": 0.0, "Q": 0.0, "p_het": 1.0,
            "p_overall": float(2.0 * stats.norm.sf(abs(est / se))),
        }
    w = 1.0 / s2
    mu_fe = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df_q = k - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df_q) / C) if C > 0 else 0.0
    w_re = 1.0 / (s2 + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    I2 = max(0.0, 100.0 * (Q - df_q) / Q) if Q > 0 else 0.0
    p_het = float(stats.chi2.sf(Q, df_q))
    p_ov = float(2.0 * stats.norm.sf(abs(mu_re / se_re)))
    return {
        "k": int(k), "or": r_hu(math.exp(mu_re), 2),
        "ci_lo": r_hu(math.exp(mu_re - 1.959964 * se_re), 2),
        "ci_hi": r_hu(math.exp(mu_re + 1.959964 * se_re), 2),
        "log_or": round(mu_re, 6), "se": round(se_re, 6),
        "tau2": r_hu(tau2, 4), "I2_pct": r_hu(I2, 1), "Q": r_hu(Q, 2),
        "p_het": p_het, "p_overall": p_ov,
    }


def fit_empirical_null(log_ors, ses):
    """Schuemie et al. (Stat Med 2014) random-effects empirical null MLE (mu_null, sigma_null)."""
    y = np.array(log_ors, dtype=np.float64)
    s2 = np.array(ses, dtype=np.float64) ** 2
    if len(y) < 3:
        return 0.0, 0.15
    def neg_ll(params):
        mu, log_sig = params
        sig2 = math.exp(2.0 * np.clip(log_sig, -8.0, 3.0))
        v = s2 + sig2
        return 0.5 * float(np.sum(np.log(2.0 * math.pi * v) + ((y - mu) ** 2) / v))
    res = minimize(neg_ll, [float(np.median(y)), math.log(0.2)], method="Nelder-Mead")
    mu_hat = float(res.x[0])
    sig_hat = float(math.exp(np.clip(res.x[1], -8.0, 3.0)))
    return mu_hat, sig_hat


def bh_fdr(pvals):
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(prev, pvals[idx] * m / (rank + 1))
        q[idx] = val
        prev = val
    return q.tolist()


def parse_yyyymmdd(s):
    if not s or len(str(s)) != 8 or not str(s).isdigit():
        return None
    try:
        return datetime.strptime(str(s), "%Y%m%d")
    except Exception:
        return None


def fit_weibull_boot(vals, n_boot=400):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[(arr >= 1.0) & (arr <= 1095.0)]
    n = len(arr)
    if n < 15:
        return None
    c_shape, _, scale = stats.weibull_min.fit(arr, floc=0)
    rng = np.random.default_rng(20261211 + n)
    boots_b = []
    boots_a = []
    for _ in range(n_boot):
        samp = rng.choice(arr, size=n, replace=True)
        try:
            cb, _, sb = stats.weibull_min.fit(samp, floc=0)
            boots_b.append(cb)
            boots_a.append(sb)
        except Exception:
            pass
    b_lo, b_hi = np.percentile(boots_b, [2.5, 97.5]) if boots_b else (c_shape, c_shape)
    a_lo, a_hi = np.percentile(boots_a, [2.5, 97.5]) if boots_a else (scale, scale)
    # Shape describes the recorded-duration distribution among reports that already contain the event.
    # It is not a censored hazard, and it is not labelled as early or wear-out failure.
    if b_hi < 1.0:
        ftype = "Shorter recorded durations predominate"
    elif b_lo > 1.0:
        ftype = "Longer recorded durations predominate"
    else:
        ftype = "Recorded durations are heterogeneous"
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(n),
        "median_days": r_hu(q50, 1), "iqr_lo": r_hu(q25, 1), "iqr_hi": r_hu(q75, 1),
        "mean_days": r_hu(float(np.mean(arr)), 1),
        "alpha": r_hu(scale, 1), "alpha_lo": r_hu(a_lo, 1), "alpha_hi": r_hu(a_hi, 1),
        "beta": r_hu(c_shape, 2), "beta_lo": r_hu(b_lo, 2), "beta_hi": r_hu(b_hi, 2),
        "failure_type": ftype,
        "pct_within_30d": r_hu(100.0 * np.mean(arr <= 30.0), 1),
        "pct_within_90d": r_hu(100.0 * np.mean(arr <= 90.0), 1),
        "pct_within_180d": r_hu(100.0 * np.mean(arr <= 180.0), 1),
    }


def match_any(text_upper: str, pats: list) -> bool:
    for pat in pats:
        if pat in text_upper:
            return True
    return False


# ---------------------------------------------------------------------------
# 3. Load, Deduplicate & Parse Full Unsampled Case-Level FAERS Corpus
# ---------------------------------------------------------------------------
def load_and_clean_faers(apply_fuzzy: bool = True):
    cohort_files = [
        ("inavolisib_all", FULL_DIR / "inavolisib_all.json.gz"),
        ("capivasertib_all", FULL_DIR / "capivasertib_all.json.gz"),
        ("elacestrant_all", FULL_DIR / "elacestrant_all.json.gz"),
        ("alpelisib_all", FULL_DIR / "alpelisib_all.json.gz"),
        ("abemaciclib_all", FULL_DIR / "abemaciclib_all.json.gz"),
        ("ribociclib_all", FULL_DIR / "ribociclib_all.json.gz"),
        ("palbociclib_all", FULL_DIR / "palbociclib_all.json.gz"),
        ("endocrine_mono_breast_2015_2026", FULL_DIR / "endocrine_mono_breast_2015_2026.json.gz"),
    ]
    raw_by_file = {}
    by_srid = {}
    raw_total_records = 0
    openfda_last_updated = None

    for label, fp in cohort_files:
        print(f"[LOAD] {fp.name}...", flush=True)
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        openfda_last_updated = payload.get("openfda_last_updated") or openfda_last_updated
        recs = payload["records"]
        raw_by_file[label] = len(recs)
        raw_total_records += len(recs)
        for rec in recs:
            srid = str(rec.get("id") or "")
            if not srid:
                continue
            ver = int(rec["ver"]) if str(rec.get("ver") or "").isdigit() else 0
            rdate = str(rec.get("rdate") or "")
            key = (ver, rdate)
            prev = by_srid.get(srid)
            if prev is None or key > prev[0]:
                by_srid[srid] = (key, rec)

    n_after_srid_dedup = len(by_srid)
    print(f"[DEDUP-1] Raw total={raw_total_records:,} -> Unique safetyreportid={n_after_srid_dedup:,}", flush=True)

    # Parse every unique case
    rows = []
    exclusions = Counter()
    fuzzy_seen = set()

    for srid, (_, rec) in by_srid.items():
        drugs = rec.get("drugs") or []
        rx_list = rec.get("rx") or []
        pts_raw = [str(r.get("pt") or "").strip() for r in rx_list if r.get("pt")]
        pts_lower = {p.lower() for p in pts_raw}

        # Aggregate drug names, substances, generics, indications
        drug_texts = []
        ps_texts = []
        ind_texts = []
        has_iv_adc = False
        has_vijoice = False
        drug_flags = {d: False for d in SEVEN_DRUGS}
        drug_ps = {d: False for d in SEVEN_DRUGS}
        drug_ttd = {}  # primary TTD days per drug
        drug_start_dt = {}

        et_flags = {k: False for k in ET_PATTERNS}
        concom_flags = {k: False for k in CONCOM_PATTERNS}

        for d in drugs:
            nm = " ".join(filter(None, [d.get("name"), d.get("sub"), d.get("gen")])).upper()
            ch = str(d.get("char") or "")
            ind = str(d.get("ind") or "").strip()
            if ind:
                ind_texts.append(ind)
            if match_any(nm, IV_ADC_PATTERNS):
                has_iv_adc = True
            if match_any(nm, PROS_DRUG_PATTERNS):
                has_vijoice = True
            for dn, pats in DRUG_PATTERNS.items():
                if match_any(nm, pats):
                    drug_flags[dn] = True
                    if ch == "1":
                        drug_ps[dn] = True
                    # TTD extraction
                    dur = d.get("dur_days")
                    st_dt = parse_yyyymmdd(d.get("start"))
                    en_dt = parse_yyyymmdd(d.get("end"))
                    if st_dt and dn not in drug_start_dt:
                        drug_start_dt[dn] = st_dt
                    calc_days = None
                    if dur is not None and 1.0 <= dur <= 1095.0:
                        calc_days = float(dur)
                    elif st_dt and en_dt:
                        diff = (en_dt - st_dt).days
                        if 1 <= diff <= 1095:
                            calc_days = float(diff)
                    if calc_days is not None and (dn not in drug_ttd or ch == "1"):
                        drug_ttd[dn] = calc_days
            for ek, pats in ET_PATTERNS.items():
                if match_any(nm, pats):
                    et_flags[ek] = True
            for ck, pats in CONCOM_PATTERNS.items():
                if match_any(nm, pats):
                    concom_flags[ck] = True

        # integrity_guard 1: IV ADCs (Study integrity_guard)
        if has_iv_adc:
            exclusions["iv_adc_firewall"] += 1
            continue

        # integrity_guard 2: PROS / VIJOICE & explicit non-breast malignancies
        ind_joined = " | ".join(ind_texts)
        has_breast_ind = bool(BREAST_IND_RE.search(ind_joined))
        has_pros_ind = has_vijoice or bool(PROS_IND_RE.search(ind_joined))
        has_non_breast_ind = bool(NON_BREAST_CANCER_RE.search(ind_joined))

        if has_pros_ind:
            exclusions["pros_vijoice_excluded"] += 1
            continue
        if has_non_breast_ind and not has_breast_ind:
            exclusions["non_breast_malignancy_excluded"] += 1
            continue

        # Determine 7-drug exposure profile
        active_7 = [dn for dn in SEVEN_DRUGS if drug_flags[dn]]
        has_any_et = et_flags["fulvestrant"] or et_flags["ai"] or et_flags["tamoxifen"]

        if len(active_7) == 0:
            # Pure endocrine comparator — MUST have explicit breast cancer indication & 2015-2026
            rdate = str(rec.get("rdate") or "")
            if not (has_any_et and has_breast_ind and rdate >= "20150101"):
                exclusions["no_target_exposure_or_pre2015_et"] += 1
                continue
            exp_group = "Endocrine_Mono"
            is_ps = any(
                str(d.get("char") or "") == "1"
                and match_any(" ".join(filter(None, [d.get("name"), d.get("sub"), d.get("gen")])).upper(), ET_PATTERNS["fulvestrant"] + ET_PATTERNS["ai"])
                for d in drugs
            )
            ttd_val = None
            st_dt_main = None
            for d in drugs:
                nm = " ".join(filter(None, [d.get("name"), d.get("sub"), d.get("gen")])).upper()
                if match_any(nm, ET_PATTERNS["fulvestrant"] + ET_PATTERNS["ai"]):
                    if d.get("dur_days") is not None and 1.0 <= d["dur_days"] <= 1095.0:
                        ttd_val = float(d["dur_days"])
                    st_dt_main = st_dt_main or parse_yyyymmdd(d.get("start"))
        elif "Inavolisib" in active_7:
            # Inavolisib is FDA-approved exclusively as triplet with Palbociclib + Fulvestrant.
            # Exclude only if co-exposed to OTHER targeted oral agents besides Palbociclib!
            other_non_palbo = [x for x in active_7 if x not in ("Inavolisib", "Palbociclib")]
            if other_non_palbo:
                exclusions["multi_targeted_overlap_excluded"] += 1
                continue
            exp_group = "Inavolisib"
            is_ps = drug_ps["Inavolisib"]
            ttd_val = drug_ttd.get("Inavolisib")
            st_dt_main = drug_start_dt.get("Inavolisib")
        elif len(active_7) == 1:
            exp_group = active_7[0]
            is_ps = drug_ps[exp_group]
            ttd_val = drug_ttd.get(exp_group)
            st_dt_main = drug_start_dt.get(exp_group)
        else:
            # Multiple non-inavolisib targeted agents reported simultaneously (e.g. sequential Palbo+Alpelisib)
            exclusions["multi_targeted_overlap_excluded"] += 1
            continue

        # integrity_guard 3: MedDRA Medication Error SMQ (Study integrity_guard)
        non_err_pts = {p for p in pts_lower if not MED_ERROR_RE.search(p)}
        if len(non_err_pts) == 0:
            exclusions["med_error_only_firewall"] += 1
            continue

        # Step 2: Fuzzy Demographic-Drug-Event Deduplication
        age = rec.get("age")
        sex_raw = str(rec.get("sex") or "")
        sex_clean = "Female" if sex_raw == "2" else ("Male" if sex_raw == "1" else "Unknown")
        oc = str(rec.get("oc") or rec.get("rc") or "").upper().strip()
        rdate = str(rec.get("rdate") or "")
        if apply_fuzzy and age is not None and sex_clean != "Unknown" and oc and len(rdate) >= 6:
            top_pts = tuple(sorted(non_err_pts)[:3])
            fkey = (oc, sex_clean, int(round(age)), exp_group, rdate[:6], top_pts)
            if fkey in fuzzy_seen:
                exclusions["fuzzy_duplicate_excluded"] += 1
                continue
            fuzzy_seen.add(fkey)

        # Region classification
        if oc == "US":
            region = "US"
        elif oc == "JP":
            region = "JP"
        elif oc == "CA":
            region = "CA"
        elif oc in EU_UK_COUNTRIES:
            region = "EU_UK"
        else:
            region = "Other"

        # Reporter qualification
        qual = str(rec.get("qual") or "")
        is_hcp = int(qual in ("1", "2", "3"))

        # Age category
        if age is None:
            age_cat = "Missing"
        elif age < 50:
            age_cat = "<50"
        elif age < 65:
            age_cat = "50-64"
        elif age < 75:
            age_cat = "65-74"
        else:
            age_cat = ">=75"

        yr = int(rdate[:4]) if len(rdate) >= 4 and rdate[:4].isdigit() else 2020
        if yr <= 2018:
            yr_era = "2015-2018"
        elif yr <= 2021:
            yr_era = "2019-2021"
        else:
            yr_era = "2022-2026"

        # Endocrine partner
        if et_flags["fulvestrant"]:
            et_partner = "Fulvestrant"
        elif et_flags["ai"]:
            et_partner = "AI"
        elif et_flags["tamoxifen"]:
            et_partner = "Tamoxifen"
        else:
            et_partner = "None_Other"

        # Sensitivity TTD proxies: start -> death date (fatal), start -> receivedate
        ttd_death = None
        ttd_rcpt = None
        if st_dt_main:
            dd = parse_yyyymmdd(rec.get("ddate"))
            if dd:
                diff_d = (dd - st_dt_main).days
                if 1 <= diff_d <= 1095:
                    ttd_death = float(diff_d)
            rd = parse_yyyymmdd(rdate)
            if rd:
                diff_r = (rd - st_dt_main).days
                if 1 <= diff_r <= 1095:
                    ttd_rcpt = float(diff_r)

        # Outcomes & Organ axes
        is_death = int(str(rec.get("death") or "") == "1")
        is_serious = int(str(rec.get("ser") or "") == "1")
        is_hosp = int(str(rec.get("hosp") or "") == "1")
        is_lt = int(str(rec.get("lt") or "") == "1")
        has_prog = int(bool(non_err_pts & PROGRESSION_PT_SET))

        row = {
            "srid": srid,
            "exp_group": exp_group,
            "drug_class": DRUG_CLASS_MAP[exp_group],
            "is_ps": int(is_ps),
            "has_breast_ind": int(has_breast_ind),
            "co_palbo": int(drug_flags["Palbociclib"]),
            "co_fulv": int(et_flags["fulvestrant"]),
            "co_ai": int(et_flags["ai"]),
            "co_tamox": int(et_flags["tamoxifen"]),
            "et_partner": et_partner,
            "sglt2i": int(concom_flags["sglt2i"]),
            "qt_known": int(concom_flags["qt_known"]),
            "cyp3a4i": int(concom_flags["cyp3a4i"]),
            "steroid": int(concom_flags["steroid"]),
            "metformin": int(concom_flags["metformin"]),
            "insulin": int(concom_flags["insulin"]),
            "anticoag": int(concom_flags["anticoag"]),
            "age": age,
            "age_cat": age_cat,
            "age_ge70": int(age is not None and age >= 70.0),
            "sex_clean": sex_clean,
            "region": region,
            "country": oc,
            "is_hcp": is_hcp,
            "is_spont": int(str(rec.get("rtype") or "") == "1"),
            "rdate_int": int(rdate) if rdate.isdigit() else 0,
            "year": yr,
            "yr_era": yr_era,
            "is_serious": is_serious,
            "is_death": is_death,
            "is_nonprog_death": int(is_death == 1 and has_prog == 0),
            "is_hosp": is_hosp,
            "is_lt": is_lt,
            "has_prog": has_prog,
            "ttd_days": ttd_val,
            "ttd_death": ttd_death,
            "ttd_rcpt": ttd_rcpt,
            "n_med_err_stripped": int(len(pts_lower) - len(non_err_pts)),
        }
        for ax, pt_set in TOX_AXES.items():
            row[f"ax_{ax}"] = int(bool(non_err_pts & pt_set))
        for i, npt in enumerate(NEG_CONTROL_PTS):
            row[f"nc_{i}"] = int(npt in non_err_pts)
        rows.append(row)

    df = pd.DataFrame(rows)
    flow = {
        "openfda_last_updated": openfda_last_updated,
        "raw_records_by_file": raw_by_file,
        "raw_total_records": int(raw_total_records),
        "n_unique_srid": int(n_after_srid_dedup),
        "n_srid_duplicates_removed": int(raw_total_records - n_after_srid_dedup),
        "exclusions": {k: int(v) for k, v in exclusions.items()},
        "n_final_analytic": int(len(df)),
        "n_final_7drugs": int((df["exp_group"] != "Endocrine_Mono").sum()),
        "n_final_endocrine_mono": int((df["exp_group"] == "Endocrine_Mono").sum()),
        "n_final_by_group": {g: int((df["exp_group"] == g).sum()) for g in ALL_GROUPS},
        "n_med_err_pts_stripped_cases": int((df["n_med_err_stripped"] > 0).sum()),
        "fuzzy_dedup_applied": bool(apply_fuzzy),
    }
    print(f"[FINAL] Analytic N={flow['n_final_analytic']:,} (7 oral drugs={flow['n_final_7drugs']:,}; Endocrine Mono={flow['n_final_endocrine_mono']:,})", flush=True)
    for g in ALL_GROUPS:
        print(f"   {g:16s}: {flow['n_final_by_group'][g]:,}", flush=True)
    return df, flow


# ---------------------------------------------------------------------------
# 4. Baseline Table 1
# ---------------------------------------------------------------------------
def compute_table1(df: pd.DataFrame):
    out = {}
    for g in ALL_GROUPS:
        sub = df[df["exp_group"] == g]
        n = len(sub)
        ages = sub["age"].dropna()
        out[g] = {
            "n": int(n),
            "drug_class": DRUG_CLASS_MAP[g],
            "age_known_n": int(len(ages)),
            "age_known_pct": r_hu(100.0 * len(ages) / n, 1),
            "age_median": r_hu(float(ages.median()), 1) if len(ages) else None,
            "age_iqr_lo": r_hu(float(ages.quantile(0.25)), 1) if len(ages) else None,
            "age_iqr_hi": r_hu(float(ages.quantile(0.75)), 1) if len(ages) else None,
            "age_ge70_pct_known": r_hu(100.0 * float((ages >= 70.0).mean()), 1) if len(ages) else None,
            "female_pct": r_hu(100.0 * float((sub["sex_clean"] == "Female").mean()), 1),
            "male_pct": r_hu(100.0 * float((sub["sex_clean"] == "Male").mean()), 1),
            "sex_unknown_pct": r_hu(100.0 * float((sub["sex_clean"] == "Unknown").mean()), 1),
            "hcp_pct": r_hu(100.0 * float(sub["is_hcp"].mean()), 1),
            "explicit_breast_ind_pct": r_hu(100.0 * float(sub["has_breast_ind"].mean()), 1),
            "ps_pct": r_hu(100.0 * float(sub["is_ps"].mean()), 1),
            "spontaneous_pct": r_hu(100.0 * float(sub["is_spont"].mean()), 1),
            "serious_pct": r_hu(100.0 * float(sub["is_serious"].mean()), 1),
            "death_n": int(sub["is_death"].sum()),
            "death_pct": r_hu(100.0 * float(sub["is_death"].mean()), 1),
            "nonprog_death_n": int(sub["is_nonprog_death"].sum()),
            "nonprog_death_pct": r_hu(100.0 * float(sub["is_nonprog_death"].mean()), 1),
            "hosp_pct": r_hu(100.0 * float(sub["is_hosp"].mean()), 1),
            "co_ai_pct": r_hu(100.0 * float(sub["co_ai"].mean()), 1),
            "co_fulv_pct": r_hu(100.0 * float(sub["co_fulv"].mean()), 1),
            "co_tamox_pct": r_hu(100.0 * float(sub["co_tamox"].mean()), 1),
            "co_palbo_pct": r_hu(100.0 * float(sub["co_palbo"].mean()), 1),
            "reg_US_pct": r_hu(100.0 * float((sub["region"] == "US").mean()), 1),
            "reg_JP_pct": r_hu(100.0 * float((sub["region"] == "JP").mean()), 1),
            "reg_CA_pct": r_hu(100.0 * float((sub["region"] == "CA").mean()), 1),
            "reg_EU_UK_pct": r_hu(100.0 * float((sub["region"] == "EU_UK").mean()), 1),
            "reg_Other_pct": r_hu(100.0 * float((sub["region"] == "Other").mean()), 1),
            "reg_counts": {r: int((sub["region"] == r).sum()) for r in ("US", "JP", "CA", "EU_UK", "Other")},
        }
    return out


# ---------------------------------------------------------------------------
# 5. Primary 7-Drug vs Endocrine Monotherapy + 30-PT Empirical Null Calibration
# ---------------------------------------------------------------------------
def run_primary_and_empirical_null(df: pd.DataFrame):
    et_df = df[df["exp_group"] == "Endocrine_Mono"]
    primary = {}
    emp_null_summary = {}

    for drug in SEVEN_DRUGS:
        print(f"[PRIMARY + EMP-NULL] {drug} vs Endocrine_Mono...", flush=True)
        d_df = df[df["exp_group"] == drug]
        sub = pd.concat([d_df, et_df], ignore_index=True)
        x_vec = (sub["exp_group"].values == drug).astype(np.float64)
        X = build_cov_matrix(sub, x_vec, include_et=False)

        # Negative controls use the same covariate model as the outcomes.
        # Calibration is applied only when at least 20 controls are estimable and the
        # extra-null SD is not on the boundary. Class-pooled nulls are not borrowed.
        nc_log_ors, nc_ses, nc_details = [], [], []
        n_d = len(d_df)
        n_e = len(et_df)
        for i, pt in enumerate(NEG_CONTROL_PTS):
            a_nc = int(d_df[f"nc_{i}"].sum())
            c_nc = int(et_df[f"nc_{i}"].sum())
            if a_nc >= 1 and c_nc >= 1 and (a_nc + c_nc) >= 5:
                adj_nc = fit_logit_irls(X, sub[f"nc_{i}"].values, target_idx=1)
                if adj_nc is not None and (not adj_nc["penalized"]) and adj_nc["se"] < 1.5:
                    nc_log_ors.append(adj_nc["log_or"])
                    nc_ses.append(adj_nc["se"])
                    nc_details.append({
                        "pt": pt, "a": a_nc, "c": c_nc,
                        "aror": adj_nc["aror"], "log_or": adj_nc["log_or"], "se": adj_nc["se"],
                    })

        if len(nc_log_ors) >= 3:
            mu_null, sig_null = fit_empirical_null(nc_log_ors, nc_ses)
        else:
            mu_null, sig_null = 0.0, None
        calibrate = len(nc_log_ors) >= 20 and sig_null is not None and sig_null >= 0.05
        null_mode = (
            f"drug_specific_same_model_k{len(nc_log_ors)}"
            if calibrate else
            f"uncalibrated_unstable_or_sparse_null_k{len(nc_log_ors)}"
        )
        fp_uncal = sum(1 for r in nc_details if abs(r["log_or"] / r["se"]) > 1.959964)
        if calibrate:
            fp_cal = sum(
                1 for r in nc_details
                if abs((r["log_or"] - mu_null) / math.sqrt(r["se"] ** 2 + sig_null ** 2)) > 1.959964
            )
        else:
            fp_cal = fp_uncal
        emp_null_summary[drug] = {
            "n_informative_nc": len(nc_details),
            "null_mode": null_mode,
            "calibration_applied": bool(calibrate),
            "mu_null": r_hu(mu_null, 3) if calibrate else None,
            "sigma_null": r_hu(sig_null, 3) if calibrate else None,
            "mu_null_descriptive": r_hu(mu_null, 3) if sig_null is not None else None,
            "sigma_null_descriptive": r_hu(sig_null, 3) if sig_null is not None else None,
            "fp_uncal_n": int(fp_uncal),
            "fp_uncal_pct": r_hu(100.0 * fp_uncal / len(nc_details), 1) if nc_details else 0.0,
            "fp_cal_n": int(fp_cal),
            "fp_cal_pct": r_hu(100.0 * fp_cal / len(nc_details), 1) if nc_details else 0.0,
            "nc_items": nc_details,
        }

        primary[drug] = {}
        for ax in ALL_AXES:
            y = sub[f"ax_{ax}"].values
            a = int(d_df[f"ax_{ax}"].sum())
            c = int(et_df[f"ax_{ax}"].sum())
            both_zero = (a == 0 and c == 0)
            cr = None if both_zero else compute_ror_ic(a, n_d - a, c, n_e - c)
            adj = None if both_zero else fit_logit_irls(X, y, target_idx=1)
            is_common = ((a / n_d) >= 0.15 if n_d else False) or ((c / n_e) >= 0.15 if n_e else False)
            if adj is not None:
                ep, ec = e_value(adj["aror"], adj["ci_lo"], adj["ci_hi"], common_outcome=is_common)
                adj["e_point"], adj["e_ci"] = ep, ec
                if calibrate:
                    se_cal = math.sqrt(adj["se"] ** 2 + sig_null ** 2)
                    z_cal = (adj["log_or"] - mu_null) / se_cal
                    p_cal = float(2.0 * stats.norm.sf(abs(z_cal)))
                else:
                    p_cal = adj["p"]
                estimate_source = "ridge_penalized" if adj.get("penalized") else "mle"
            else:
                p_cal = None
                estimate_source = "not_estimable"
            d_ax = d_df[d_df[f"ax_{ax}"] == 1]
            cfr_all = r_hu(100.0 * float(d_ax["is_death"].mean()), 1) if len(d_ax) else None
            cfr_nonprog = r_hu(100.0 * float(d_ax["is_nonprog_death"].mean()), 1) if len(d_ax) else None
            d_ax_hcp = d_ax[(d_ax["is_hcp"] == 1) & (d_ax["is_serious"] == 1)]
            cfr_hcp_ser = r_hu(100.0 * float(d_ax_hcp["is_death"].mean()), 1) if len(d_ax_hcp) >= 5 else None

            primary[drug][ax] = {
                "n_drug": a, "n_drug_pct": r_hu(100.0 * a / n_d, 2),
                "n_et": c, "n_et_pct": r_hu(100.0 * c / n_e, 2),
                "ror_crude": None if cr is None else cr["ror"],
                "ror_lo": None if cr is None else cr["ror_lo"],
                "ror_hi": None if cr is None else cr["ror_hi"],
                "ic": None if cr is None else cr["ic"],
                "ic025": None if cr is None else cr["ic025"],
                "ic975": None if cr is None else cr["ic975"],
                "aror": None if adj is None else adj["aror"],
                "ci_lo": None if adj is None else adj["ci_lo"],
                "ci_hi": None if adj is None else adj["ci_hi"],
                "log_or": None if adj is None else adj["log_or"],
                "se": None if adj is None else adj["se"],
                "p_uncal": None if adj is None else adj["p"],
                "p_cal": p_cal,
                "calibration_applied": bool(calibrate and adj is not None),
                "estimate_source": estimate_source,
                "e_point": None if adj is None else adj["e_point"],
                "e_ci": None if adj is None else adj["e_ci"],
                "e_scale": "sqrt_OR" if is_common else "OR",
                "cfr_all_pct": cfr_all, "cfr_nonprog_pct": cfr_nonprog,
                "cfr_hcp_ser_pct": cfr_hcp_ser, "n_hcp_ser": int(len(d_ax_hcp)),
            }

        all_p = [primary[drug][ax]["p_cal"] if primary[drug][ax]["p_cal"] is not None else 1.0 for ax in ALL_AXES]
        all_q = bh_fdr(all_p)
        for ax, qv in zip(ALL_AXES, all_q):
            primary[drug][ax]["q_cal_within_drug"] = qv

    def _bh_family(p_key, q_key, axes):
        pvals, keys = [], []
        for drug in SEVEN_DRUGS:
            for ax in axes:
                pv = primary[drug][ax][p_key]
                pvals.append(1.0 if pv is None else pv)
                keys.append((drug, ax))
        for (drug, ax), qv in zip(keys, bh_fdr(pvals)):
            primary[drug][ax][q_key] = qv

    sec_axes = [ax for ax in ALL_AXES if ax not in PRIMARY_SIX_AXES]
    # Primary multiplicity control is Benjamini-Hochberg on the model-based P values.
    _bh_family("p_uncal", "q_bh", PRIMARY_SIX_AXES)
    _bh_family("p_uncal", "q_bh", sec_axes)
    # q_cal equals q_bh unless the empirical null for that drug was stable enough to calibrate.
    _bh_family("p_cal", "q_cal", PRIMARY_SIX_AXES)
    _bh_family("p_cal", "q_cal", sec_axes)

    return primary, emp_null_summary


# ---------------------------------------------------------------------------
# 6. Head-to-Head Within-Class & Mandatory Inavolisib Triplet Decomposition
# ---------------------------------------------------------------------------
def run_head_to_head_and_triplet(df: pd.DataFrame):
    print("[H2H] Running CDK4/6i, Post-CDK4/6i, and Inavolisib Triplet Decomposition...", flush=True)
    h2h = {}

    contrasts = [
        # Contrast 1: Within-Class CDK4/6i Head-to-Head (adjusted for endocrine partner!)
        ("Ribociclib_vs_Palbociclib", "Ribociclib", "Palbociclib", True),
        ("Abemaciclib_vs_Palbociclib", "Abemaciclib", "Palbociclib", True),
        ("Ribociclib_vs_Abemaciclib", "Ribociclib", "Abemaciclib", True),
        # Contrast 2: Post-CDK4/6i Head-to-Head
        ("Alpelisib_vs_Elacestrant", "Alpelisib", "Elacestrant", False),
        ("Capivasertib_vs_Elacestrant", "Capivasertib", "Elacestrant", False),
        ("Inavolisib_vs_Elacestrant", "Inavolisib", "Elacestrant", False),
        ("Alpelisib_vs_Capivasertib", "Alpelisib", "Capivasertib", True),
        ("Inavolisib_vs_Alpelisib", "Inavolisib", "Alpelisib", False),
        ("Inavolisib_vs_Capivasertib", "Inavolisib", "Capivasertib", False),
    ]

    for cname, d1, d2, inc_et in contrasts:
        sub = df[df["exp_group"].isin([d1, d2])].copy()
        x_vec = (sub["exp_group"].values == d1).astype(np.float64)
        X = build_cov_matrix(sub, x_vec, include_et=inc_et)
        n1 = int((sub["exp_group"] == d1).sum())
        n2 = int((sub["exp_group"] == d2).sum())
        h2h[cname] = {"n_index": n1, "n_ref": n2, "axes": {}}
        for ax in ALL_AXES:
            y = sub[f"ax_{ax}"].values
            a = int(sub.loc[sub["exp_group"] == d1, f"ax_{ax}"].sum())
            c = int(sub.loc[sub["exp_group"] == d2, f"ax_{ax}"].sum())
            adj = None if (a == 0 and c == 0) else fit_logit_irls(X, y, target_idx=1)
            packed = pack_2x2(a, n1, c, n2, adj)
            h2h[cname]["axes"][ax] = {
                "n_index_ev": a, "pct_index": packed["pct_idx"],
                "n_ref_ev": c, "pct_ref": packed["pct_ref"],
                "ror_crude": packed["ror_crude"], "ror_lo": packed["ror_lo"], "ror_hi": packed["ror_hi"],
                "aror": packed["aror"], "ci_lo": packed["ci_lo"], "ci_hi": packed["ci_hi"],
                "p": packed["p"], "e_point": packed["e_point"], "e_ci": packed["e_ci"],
                "e_scale": packed["e_scale"],
                "estimate_source": packed["estimate_source"],
            }

    # Control multiplicity (Benjamini-Hochberg FDR) across all estimable head-to-head contrasts
    h2h_pvals, h2h_keys = [], []
    for cname, blk in h2h.items():
        for ax, rec in blk["axes"].items():
            if rec.get("p") is not None:
                h2h_pvals.append(rec["p"])
                h2h_keys.append((cname, ax))
            else:
                rec["q_bh"] = None
    for (cname, ax), qv in zip(h2h_keys, bh_fdr(h2h_pvals)):
        h2h[cname]["axes"][ax]["q_bh"] = qv

    # MANDATORY TRIPLET CONFOUNDER DECOMPOSITION FOR INAVOLISIB:
    # 1. Exact Triplet (Inavolisib + Palbociclib + Fulvestrant) vs Doublet (Palbociclib + Fulvestrant without Inavolisib)
    # 2. All Inavolisib + Palbociclib vs All Palbociclib (without Inavolisib)
    # 3. Unadjusted/Naive Inavolisib vs Endocrine_Mono (demonstrating the palbociclib neutropenia artifact!)
    inavo_all = df[df["exp_group"] == "Inavolisib"]
    inavo_triplet_exact = inavo_all[(inavo_all["co_palbo"] == 1) & (inavo_all["co_fulv"] == 1)]
    inavo_with_palbo = inavo_all[inavo_all["co_palbo"] == 1]
    inavo_no_palbo = inavo_all[inavo_all["co_palbo"] == 0]

    palbo_only = df[df["exp_group"] == "Palbociclib"]
    palbo_fulv_doublet = palbo_only[palbo_only["co_fulv"] == 1]

    triplet_out = {
        "inavolisib_total": int(len(inavo_all)),
        "inavolisib_co_palbo_n": int(len(inavo_with_palbo)),
        "inavolisib_co_palbo_pct": r_hu(100.0 * len(inavo_with_palbo) / len(inavo_all), 1),
        "inavolisib_co_fulv_n": int((inavo_all["co_fulv"] == 1).sum()),
        "inavolisib_co_fulv_pct": r_hu(100.0 * float((inavo_all["co_fulv"] == 1).mean()), 1),
        "inavolisib_exact_triplet_n": int(len(inavo_triplet_exact)),
        "inavolisib_exact_triplet_pct": r_hu(100.0 * len(inavo_triplet_exact) / len(inavo_all), 1),
        "inavolisib_no_palbo_n": int(len(inavo_no_palbo)),
        "palbo_fulv_doublet_n": int(len(palbo_fulv_doublet)),
        "palbo_all_n": int(len(palbo_only)),
        "triplet_vs_doublet_exact": {},
        "inavo_palbo_vs_palbo_all": {},
        "inavo_triplet_vs_inavo_nopalbo": {},
    }

    for label_t, df_idx, df_ref in [
        ("triplet_vs_doublet_exact", inavo_triplet_exact, palbo_fulv_doublet),
        ("inavo_palbo_vs_palbo_all", inavo_with_palbo, palbo_only),
        # Exact labelled triplet versus inavolisib reports without palbociclib.
        # The previous contrast used every palbociclib co-report (n = 363) as if it were the triplet.
        ("inavo_triplet_vs_inavo_nopalbo", inavo_triplet_exact, inavo_no_palbo),
    ]:
        sub_t = pd.concat([df_idx.assign(_idx=1), df_ref.assign(_idx=0)], ignore_index=True)
        X_t = build_cov_matrix(sub_t, sub_t["_idx"].values.astype(np.float64), include_et=False)
        n1, n2 = len(df_idx), len(df_ref)
        for ax in ALL_AXES:
            a = int(df_idx[f"ax_{ax}"].sum()) if n1 else 0
            c = int(df_ref[f"ax_{ax}"].sum()) if n2 else 0
            adj = None if (n1 < 2 or n2 < 2 or (a == 0 and c == 0)) else fit_logit_irls(X_t, sub_t[f"ax_{ax}"].values, target_idx=1)
            triplet_out[label_t][ax] = pack_2x2(a, n1, c, n2, adj)

    return h2h, triplet_out


# ---------------------------------------------------------------------------
# 7. High-Value Clinical Drug-Drug Interaction (DDI) Modeling
# ---------------------------------------------------------------------------
def run_ddi_models(df: pd.DataFrame):
    print("[DDI] Running SGLT2i x PI3K/AKT, QT-meds x Ribociclib, Tamoxifen x CDK4/6i, Age>=70...", flush=True)
    ddi = {}

    def _eval_ddi(sub_df, d1_mask, d2_mask, ev_col):
        d1 = d1_mask.astype(int)
        d2 = d2_mask.astype(int)
        ev = sub_df[ev_col].values.astype(int)
        n000 = int(((d1 == 0) & (d2 == 0) & (ev == 0)).sum())
        n001 = int(((d1 == 0) & (d2 == 0) & (ev == 1)).sum())
        n100 = int(((d1 == 1) & (d2 == 0) & (ev == 0)).sum())
        n101 = int(((d1 == 1) & (d2 == 0) & (ev == 1)).sum())
        n010 = int(((d1 == 0) & (d2 == 1) & (ev == 0)).sum())
        n011 = int(((d1 == 0) & (d2 == 1) & (ev == 1)).sum())
        n110 = int(((d1 == 1) & (d2 == 1) & (ev == 0)).sum())
        n111 = int(((d1 == 1) & (d2 == 1) & (ev == 1)).sum())
        res = noren_omega_ddi(n000, n001, n100, n101, n010, n011, n110, n111)

        # Multivariable multiplicative interaction model: y ~ d1 + d2 + d1*d2 + covariates
        base_X = build_cov_matrix(sub_df, d1.astype(np.float64), include_et=False)
        X_int = np.column_stack([base_X[:, 0], (d1 * d2).astype(np.float64), d1.astype(np.float64), d2.astype(np.float64), base_X[:, 2:]])
        adj_int = fit_logit_irls(X_int, ev, target_idx=1)
        # Joint effect (d1=1 & d2=1 vs d1=0 & d2=0) adjusted
        sub_joint = sub_df[(d1 == 0) & (d2 == 0) | ((d1 == 1) & (d2 == 1))].copy()
        j_mask = ((d1 == 1) & (d2 == 1))[(d1 == 0) & (d2 == 0) | ((d1 == 1) & (d2 == 1))]
        X_j = build_cov_matrix(sub_joint, j_mask.astype(np.float64), include_et=False)
        adj_joint = fit_logit_irls(X_j, sub_joint[ev_col].values, target_idx=1)
        # Within-drug co-medication effect (d1=1: d2=1 vs d2=0)
        sub_d1 = sub_df[d1 == 1].copy()
        d2_in_d1 = d2[d1 == 1]
        X_w = build_cov_matrix(sub_d1, d2_in_d1.astype(np.float64), include_et=False)
        adj_within = fit_logit_irls(X_w, sub_d1[ev_col].values, target_idx=1)
        if adj_within is not None:
            p11 = n111 / max(1, n110 + n111)
            p10 = n101 / max(1, n100 + n101)
            is_c_w = (p11 >= 0.15) or (p10 >= 0.15)
            ep_w, ec_w = e_value(adj_within["aror"], adj_within["ci_lo"], adj_within["ci_hi"], common_outcome=is_c_w)
            adj_within["e_point"], adj_within["e_ci"] = ep_w, ec_w
            adj_within["e_scale"] = "sqrt_OR" if is_c_w else "OR"

        res["multivariable_interaction"] = adj_int
        res["adjusted_joint_or"] = adj_joint
        res["within_drug_comed_aor"] = adj_within
        rate11 = res["cells"]["rate11_pct"] or 0.0
        rate10 = res["cells"]["rate10_pct"] or 0.0
        rate00 = res["cells"]["rate00_pct"] or 0.0
        res["risk_difference_both_vs_d1_only_pp"] = r_hu(rate11 - rate10, 2)
        res["risk_difference_both_vs_neither_pp"] = r_hu(rate11 - rate00, 2)
        res["interaction_scale_note"] = (
            "Omega and the reporting-proportion difference describe excess reporting on the additive scale. "
            "The multiplicative interaction odds ratio can be below 1 when both main-effect odds ratios are very large."
        )
        return res

    # DDI 1A: SGLT2i x PI3K/AKT inhibitors -> DKA_Strict (primary) & Hyperglycemia_DKA
    is_pi3k_akt = (df["drug_class"] == "PI3K/AKT").values
    is_sglt2i = (df["sglt2i"] == 1).values
    ddi["sglt2i_x_pi3k_akt_dka_strict"] = _eval_ddi(df, is_pi3k_akt, is_sglt2i, "ax_DKA_Strict")
    ddi["sglt2i_x_pi3k_akt_hyperglyc_dka"] = _eval_ddi(df, is_pi3k_akt, is_sglt2i, "ax_Hyperglycemia_DKA")
    # Per-agent SGLT2i breakdown (Alpelisib, Capivasertib, Inavolisib) & Negative control (CDK4/6i x SGLT2i)
    ddi["sglt2i_by_agent"] = {}
    for ag in ("Alpelisib", "Capivasertib", "Inavolisib", "Palbociclib", "Ribociclib", "Abemaciclib"):
        sub_a = df[df["exp_group"] == ag]
        n_s = int((sub_a["sglt2i"] == 1).sum())
        ev_s = int(((sub_a["sglt2i"] == 1) & (sub_a["ax_DKA_Strict"] == 1)).sum())
        n_ns = int((sub_a["sglt2i"] == 0).sum())
        ev_ns = int(((sub_a["sglt2i"] == 0) & (sub_a["ax_DKA_Strict"] == 1)).sum())
        cr = compute_ror_ic(ev_s, n_s - ev_s, ev_ns, n_ns - ev_ns) if n_s > 0 else None
        ev_s_all = int(((sub_a["sglt2i"] == 1) & (sub_a["ax_Hyperglycemia_DKA"] == 1)).sum())
        cfr_s = r_hu(100.0 * float(sub_a.loc[(sub_a["sglt2i"] == 1) & (sub_a["ax_DKA_Strict"] == 1), "is_death"].mean()), 1) if ev_s > 0 else None
        ddi["sglt2i_by_agent"][ag] = {
            "n_with_sglt2i": n_s, "dka_with_sglt2i": ev_s,
            "dka_rate_with_sglt2i_pct": r_hu(100.0 * ev_s / n_s, 1) if n_s else None,
            "hyperglyc_with_sglt2i": ev_s_all,
            "n_no_sglt2i": n_ns, "dka_no_sglt2i": ev_ns,
            "dka_rate_no_sglt2i_pct": r_hu(100.0 * ev_ns / n_ns, 2) if n_ns else None,
            "within_agent_crude_ror": cr["ror"] if cr else None,
            "within_agent_ror_lo": cr["ror_lo"] if cr else None,
            "within_agent_ror_hi": cr["ror_hi"] if cr else None,
            "dka_sglt2i_cfr_pct": cfr_s,
        }
    # Contrast SGLT2i vs Metformin (active antidiabetic comparator within PI3K/AKT cohort — eliminates confounding by diabetes!)
    pi3k_df = df[df["drug_class"] == "PI3K/AKT"].copy()
    pi3k_dm = pi3k_df[(pi3k_df["sglt2i"] == 1) | (pi3k_df["metformin"] == 1)].copy()
    # SGLT2i (with or without metformin) vs Metformin without SGLT2i
    sglt2_vs_met = pi3k_dm["sglt2i"].values.astype(np.float64)
    a_sm = int(((pi3k_dm["sglt2i"] == 1) & (pi3k_dm["ax_DKA_Strict"] == 1)).sum())
    n_sm1 = int((pi3k_dm["sglt2i"] == 1).sum())
    c_sm = int(((pi3k_dm["sglt2i"] == 0) & (pi3k_dm["ax_DKA_Strict"] == 1)).sum())
    n_sm0 = int((pi3k_dm["sglt2i"] == 0).sum())
    cr_sm = compute_ror_ic(a_sm, n_sm1 - a_sm, c_sm, n_sm0 - c_sm)
    X_sm = build_cov_matrix(pi3k_dm, sglt2_vs_met, include_et=False)
    adj_sm = fit_logit_irls(X_sm, pi3k_dm["ax_DKA_Strict"].values, target_idx=1)
    if adj_sm is not None:
        is_c_sm = ((a_sm / n_sm1) >= 0.15 if n_sm1 else False) or ((c_sm / n_sm0) >= 0.15 if n_sm0 else False)
        ep_sm, ec_sm = e_value(adj_sm["aror"], adj_sm["ci_lo"], adj_sm["ci_hi"], common_outcome=is_c_sm)
        adj_sm["e_point"], adj_sm["e_ci"] = ep_sm, ec_sm
        adj_sm["e_scale"] = "sqrt_OR" if is_c_sm else "OR"
    ddi["sglt2i_vs_metformin_within_pi3k_akt"] = {
        "n_sglt2i": n_sm1, "dka_sglt2i": a_sm, "dka_sglt2i_pct": r_hu(100.0 * a_sm / n_sm1, 1) if n_sm1 else None,
        "n_metformin_only": n_sm0, "dka_metformin_only": c_sm, "dka_metformin_only_pct": r_hu(100.0 * c_sm / n_sm0, 1) if n_sm0 else None,
        "reporting_proportion_diff_pp": r_hu(100.0 * a_sm / n_sm1 - 100.0 * c_sm / n_sm0, 2) if (n_sm1 and n_sm0) else None,
        "crude": cr_sm, "adjusted": adj_sm,
    }

    # DDI 2: QT-prolonging co-meds (CredibleMeds Known Risk) x Ribociclib -> QT_Arrhythmia
    is_ribo = (df["exp_group"] == "Ribociclib").values
    is_qt = (df["qt_known"] == 1).values
    ddi["qt_meds_x_ribociclib"] = _eval_ddi(df, is_ribo, is_qt, "ax_QT_Arrhythmia")
    # Negative within-class controls: Palbociclib x QT-meds, Abemaciclib x QT-meds
    ddi["qt_meds_x_palbociclib_control"] = _eval_ddi(df, (df["exp_group"] == "Palbociclib").values, is_qt, "ax_QT_Arrhythmia")
    ddi["qt_meds_x_abemaciclib_control"] = _eval_ddi(df, (df["exp_group"] == "Abemaciclib").values, is_qt, "ax_QT_Arrhythmia")
    # Ribociclib + Tamoxifen vs Ribociclib + AI/Fulvestrant (MONALEESA-7 FDA label check!)
    ribo_df = df[df["exp_group"] == "Ribociclib"].copy()
    ribo_et = ribo_df[(ribo_df["co_tamox"] == 1) | (ribo_df["co_ai"] == 1) | (ribo_df["co_fulv"] == 1)].copy()
    is_tam = (ribo_et["co_tamox"] == 1).values
    a_rt = int((is_tam & (ribo_et["ax_QT_Arrhythmia"] == 1)).sum())
    n_rt1 = int(is_tam.sum())
    c_rt = int(((~is_tam) & (ribo_et["ax_QT_Arrhythmia"] == 1)).sum())
    n_rt0 = int((~is_tam).sum())
    cr_rt = compute_ror_ic(a_rt, n_rt1 - a_rt, c_rt, n_rt0 - c_rt)
    X_rt = build_cov_matrix(ribo_et, is_tam.astype(np.float64), include_et=False)
    adj_rt = fit_logit_irls(X_rt, ribo_et["ax_QT_Arrhythmia"].values, target_idx=1)
    ddi["tamoxifen_x_ribociclib_qt"] = {
        "n_ribo_tamox": n_rt1, "qt_ribo_tamox": a_rt, "qt_ribo_tamox_pct": r_hu(100.0 * a_rt / n_rt1, 1) if n_rt1 else None,
        "n_ribo_ai_fulv": n_rt0, "qt_ribo_ai_fulv": c_rt, "qt_ribo_ai_fulv_pct": r_hu(100.0 * c_rt / n_rt0, 1) if n_rt0 else None,
        "crude": cr_rt, "adjusted": adj_rt,
    }

    # DDI 3: Tamoxifen x CDK4/6i -> VTE_PE
    cdk_df = df[df["drug_class"] == "CDK4/6i"].copy()
    ddi["tamoxifen_x_abemaciclib_vte"] = _eval_ddi(cdk_df, (cdk_df["exp_group"] == "Abemaciclib").values, (cdk_df["co_tamox"] == 1).values, "ax_VTE_PE")

    # DDI 4: Older age (>=70 vs <70) fatality & organ toxicity stratification across classes
    known_age = df[df["age"].notna()].copy()
    age_strat = {}
    for g in SEVEN_DRUGS:
        sub_g = known_age[known_age["exp_group"] == g]
        o70 = sub_g[sub_g["age_ge70"] == 1]
        u70 = sub_g[sub_g["age_ge70"] == 0]
        cr_d = compute_ror_ic(int(o70["is_death"].sum()), len(o70) - int(o70["is_death"].sum()), int(u70["is_death"].sum()), len(u70) - int(u70["is_death"].sum()))
        age_strat[g] = {
            "n_ge70": int(len(o70)), "n_lt70": int(len(u70)),
            "cfr_ge70_pct": r_hu(100.0 * float(o70["is_death"].mean()), 1) if len(o70) else None,
            "cfr_lt70_pct": r_hu(100.0 * float(u70["is_death"].mean()), 1) if len(u70) else None,
            "death_or_ge70_vs_lt70": cr_d["ror"], "or_lo": cr_d["ror_lo"], "or_hi": cr_d["ror_hi"], "p": cr_d["p_crude"],
        }
    ddi["older_age_ge70_fatality"] = age_strat
    return ddi


# ---------------------------------------------------------------------------
# 8. 6-Axis De-Confounding Scorecard + Launch-Year Weber Alignment + Adjuvant Era
# ---------------------------------------------------------------------------
def run_deconfounding_and_multiverse(df: pd.DataFrame):
    print("[DECONF + MULTIVERSE] Running 6-axis scorecard, Weber 24m alignment, adjuvant era & 32-spec multiverse...", flush=True)
    flagship_pairs = [
        ("Ribociclib", "QT_Arrhythmia"),
        ("Ribociclib", "Hepatotoxicity"),
        ("Abemaciclib", "ILD_Pneumonitis"),
        ("Abemaciclib", "VTE_PE"),
        ("Alpelisib", "Hyperglycemia_DKA"),
        ("Alpelisib", "SCAR_Severe_Skin"),
        ("Capivasertib", "Hyperglycemia_DKA"),
        ("Inavolisib", "Hyperglycemia_DKA"),
        ("Elacestrant", "Dyslipidemia"),
    ]
    et_df = df[df["exp_group"] == "Endocrine_Mono"]

    # 8A. 6-Axis De-Confounding Scorecard
    scorecard = {}
    for drug, ax in flagship_pairs:
        key = f"{drug}__{ax}"
        d_df = df[df["exp_group"] == drug]
        sub_all = pd.concat([d_df, et_df], ignore_index=True)

        def _fit_sub(s_df, inc_et=False):
            n1 = int((s_df["exp_group"] == drug).sum())
            n2 = int((s_df["exp_group"] == "Endocrine_Mono").sum())
            if n1 < 10 or n2 < 10:
                return None
            x = (s_df["exp_group"].values == drug).astype(np.float64)
            y = s_df[f"ax_{ax}"].values
            a = int(s_df.loc[s_df["exp_group"] == drug, f"ax_{ax}"].sum())
            c = int(s_df.loc[s_df["exp_group"] == "Endocrine_Mono", f"ax_{ax}"].sum())
            X = build_cov_matrix(s_df, x, include_et=inc_et)
            adj = None if (a == 0 and c == 0) else fit_logit_irls(X, y, target_idx=1)
            packed = pack_2x2(a, n1, c, n2, adj)
            return {
                "n_drug": n1, "n_et": n2, "a": a, "c": c,
                "ror_crude": packed["ror_crude"],
                "aror": packed["aror"],
                "ci_lo": packed["ci_lo"],
                "ci_hi": packed["ci_hi"],
                "p": packed["p"],
                "e_point": packed["e_point"],
                "estimate_source": packed["estimate_source"],
            }

        # Axis 1: Explicit breast-cancer indication only
        ax1 = _fit_sub(sub_all[sub_all["has_breast_ind"] == 1])
        # Axis 2: First 24 months post-FDA launch Weber-effect alignment (anchor ET in same 24m window!)
        lo_dt, hi_dt = FDA_LAUNCH_DATES[drug]
        ax2 = _fit_sub(sub_all[(sub_all["rdate_int"] >= lo_dt) & (sub_all["rdate_int"] <= hi_dt)])
        # Axis 3: Primary Suspect only + Concomitant ET partner adjusted
        ax3 = _fit_sub(sub_all[sub_all["is_ps"] == 1], inc_et=True)
        # Axis 4: HCP-only (MD/PH/HP)
        ax4 = _fit_sub(sub_all[sub_all["is_hcp"] == 1])
        # Axis 5: Older adults (>=65 yr)
        ax5 = _fit_sub(sub_all[sub_all["age_cat"].isin(["65-74", ">=75"])])
        # Axis 6: Competition/masking removal (exclude dominant competing organ axis for that drug)
        comp_map = {
            "QT_Arrhythmia": "ax_Neutropenia_Febrile",
            "Hepatotoxicity": "ax_Neutropenia_Febrile",
            "ILD_Pneumonitis": "ax_Colitis_Diarrhea",
            "VTE_PE": "ax_Colitis_Diarrhea",
            "Hyperglycemia_DKA": "ax_SCAR_Severe_Skin",
            "SCAR_Severe_Skin": "ax_Hyperglycemia_DKA",
            "Dyslipidemia": "ax_Colitis_Diarrhea",
        }
        c_col = comp_map.get(ax, "ax_Neutropenia_Febrile")
        ax6 = _fit_sub(sub_all[(sub_all[c_col] == 0) | (sub_all[f"ax_{ax}"] == 1)])

        scorecard[key] = {
            "axis1_explicit_breast": ax1,
            "axis2_weber_24m": ax2,
            "axis3_ps_et_adjusted": ax3,
            "axis4_hcp_only": ax4,
            "axis5_older_ge65": ax5,
            "axis6_demasked": ax6,
        }

    # 8B. 32-Specification Multiverse (2^5 factorial grid)
    # Factors: (1) Ind [All vs Explicit Breast], (2) Role [All vs PS Only],
    #          (3) Reporter [All vs HCP], (4) Type [All vs Spontaneous], (5) Region [Global vs US]
    multiverse = {}
    for drug, ax in flagship_pairs:
        key = f"{drug}__{ax}"
        sub_base = df[df["exp_group"].isin([drug, "Endocrine_Mono"])].copy()
        specs = []
        for f_ind in (0, 1):
            for f_ps in (0, 1):
                for f_hcp in (0, 1):
                    for f_sp in (0, 1):
                        for f_us in (0, 1):
                            m = np.ones(len(sub_base), dtype=bool)
                            if f_ind:
                                m &= (sub_base["has_breast_ind"].values == 1)
                            if f_ps:
                                m &= (sub_base["is_ps"].values == 1)
                            if f_hcp:
                                m &= (sub_base["is_hcp"].values == 1)
                            if f_sp:
                                m &= (sub_base["is_spont"].values == 1)
                            if f_us:
                                m &= (sub_base["region"].values == "US")
                            s = sub_base[m]
                            n1 = int((s["exp_group"] == drug).sum())
                            n2 = int((s["exp_group"] == "Endocrine_Mono").sum())
                            a = int(s.loc[s["exp_group"] == drug, f"ax_{ax}"].sum())
                            c = int(s.loc[s["exp_group"] == "Endocrine_Mono", f"ax_{ax}"].sum())
                            if n1 < 15 or n2 < 15 or (a + c) < 3:
                                specs.append({"spec_id": len(specs) + 1, "estimable": False, "a": a, "c": c})
                                continue
                            x = (s["exp_group"].values == drug).astype(np.float64)
                            X = build_cov_matrix(s, x, include_et=False, include_region=(not f_us), include_hcp=(not f_hcp))
                            adj = None if (a == 0 and c == 0) else fit_logit_irls(X, s[f"ax_{ax}"].values, target_idx=1)
                            if adj is None:
                                specs.append({
                                    "spec_id": len(specs) + 1, "estimable": False,
                                    "ind_strict": f_ind, "ps_only": f_ps, "hcp_only": f_hcp,
                                    "spont_only": f_sp, "us_only": f_us,
                                    "n_drug": n1, "a": a, "c": c, "estimate_source": "not_estimable",
                                })
                                continue
                            ar, lo, hi, pv = adj["aror"], adj["ci_lo"], adj["ci_hi"], adj["p"]
                            specs.append({
                                "spec_id": len(specs) + 1, "estimable": True,
                                "ind_strict": f_ind, "ps_only": f_ps, "hcp_only": f_hcp, "spont_only": f_sp, "us_only": f_us,
                                "n_drug": n1, "a": a, "c": c,
                                "aror": ar, "ci_lo": lo, "ci_hi": hi, "p": pv,
                                "estimate_source": "ridge_penalized" if adj.get("penalized") else "mle",
                                "sig_pos": bool(ar > 1.0 and lo > 1.0 and pv < 0.05),
                            })
        est_vals = [sp["aror"] for sp in specs if sp.get("estimable")]
        sig_cnt = sum(1 for sp in specs if sp.get("estimable") and sp.get("sig_pos"))
        multiverse[key] = {
            "n_total_specs": 32,
            "n_estimable": len(est_vals),
            "n_sig_positive": sig_cnt,
            "pct_sig_positive": r_hu(100.0 * sig_cnt / len(est_vals), 1) if est_vals else 0.0,
            "median_aror": r_hu(float(np.median(est_vals)), 2) if est_vals else None,
            "iqr_lo": r_hu(float(np.percentile(est_vals, 25)), 2) if est_vals else None,
            "iqr_hi": r_hu(float(np.percentile(est_vals, 75)), 2) if est_vals else None,
            "min_aror": r_hu(float(np.min(est_vals)), 2) if est_vals else None,
            "max_aror": r_hu(float(np.max(est_vals)), 2) if est_vals else None,
            "specs": specs,
        }

    # 8C. Adjuvant-Era Shift (Abemaciclib pre/post Oct 2021 monarchE; Ribociclib pre/post Sep 2024 NATALEE)
    adjuvant_shift = {}
    for drug, cut_dt, label_era in [
        ("Abemaciclib", 20211012, "monarchE_Oct2021"),
        ("Ribociclib", 20240917, "NATALEE_Sep2024"),
    ]:
        d_sub = df[df["exp_group"] == drug]
        pre = d_sub[d_sub["rdate_int"] < cut_dt]
        post = d_sub[d_sub["rdate_int"] >= cut_dt]
        adjuvant_shift[label_era] = {
            "drug": drug, "cutoff_date": cut_dt,
            "n_pre": int(len(pre)), "n_post": int(len(post)),
            "pre_cfr_pct": r_hu(100.0 * float(pre["is_death"].mean()), 1) if len(pre) else None,
            "post_cfr_pct": r_hu(100.0 * float(post["is_death"].mean()), 1) if len(post) else None,
            "pre_ai_share_pct": r_hu(100.0 * float(pre["co_ai"].mean()), 1) if len(pre) else None,
            "post_ai_share_pct": r_hu(100.0 * float(post["co_ai"].mean()), 1) if len(post) else None,
            "pre_fulv_share_pct": r_hu(100.0 * float(pre["co_fulv"].mean()), 1) if len(pre) else None,
            "post_fulv_share_pct": r_hu(100.0 * float(post["co_fulv"].mean()), 1) if len(post) else None,
            "axes": {},
        }
        for ax in ("ILD_Pneumonitis", "VTE_PE", "Hepatotoxicity", "QT_Arrhythmia", "Colitis_Diarrhea"):
            a1 = int(post[f"ax_{ax}"].sum())
            c1 = int(pre[f"ax_{ax}"].sum())
            cr = compute_ror_ic(a1, len(post) - a1, c1, len(pre) - c1)
            adjuvant_shift[label_era]["axes"][ax] = {
                "pre_pct": r_hu(100.0 * c1 / len(pre), 2) if len(pre) else None,
                "post_pct": r_hu(100.0 * a1 / len(post), 2) if len(post) else None,
                "post_vs_pre_ror": cr["ror"], "ror_lo": cr["ror_lo"], "ror_hi": cr["ror_hi"], "p": cr["p_crude"],
            }

    return scorecard, multiverse, adjuvant_shift


# ---------------------------------------------------------------------------
# 9. Weibull Failure-Type TTD Modeling
# ---------------------------------------------------------------------------
def run_weibull_ttd(df: pd.DataFrame):
    print("[WEIBULL] Modeling treatment-duration-to-event (TTD) failure types...", flush=True)
    pairs = [
        ("Ribociclib", "QT_Arrhythmia"),
        ("Ribociclib", "Hepatotoxicity"),
        ("Abemaciclib", "ILD_Pneumonitis"),
        ("Abemaciclib", "VTE_PE"),
        ("Abemaciclib", "Colitis_Diarrhea"),
        ("Palbociclib", "Neutropenia_Febrile"),
        ("Palbociclib", "ILD_Pneumonitis"),
        ("Palbociclib", "VTE_PE"),
        ("Alpelisib", "Hyperglycemia_DKA"),
        ("Alpelisib", "SCAR_Severe_Skin"),
        ("Capivasertib", "Hyperglycemia_DKA"),
        ("Capivasertib", "SCAR_Severe_Skin"),
        ("Inavolisib", "Hyperglycemia_DKA"),
        ("Inavolisib", "Stomatitis_Mucositis"),
        ("Elacestrant", "Dyslipidemia"),
    ]
    out = {"primary_ttd": {}, "sensitivity_start_to_death": {}, "sensitivity_start_to_report": {}}
    for drug, ax in pairs:
        sub = df[(df["exp_group"] == drug) & (df[f"ax_{ax}"] == 1)]
        key = f"{drug}__{ax}"
        w_p = fit_weibull_boot(sub["ttd_days"].dropna().values)
        if w_p:
            w_p["n_event_reports"] = int(len(sub))
            w_p["n_with_recorded_duration"] = int(w_p["n"])
            w_p["duration_capture_pct"] = r_hu(100.0 * w_p["n"] / len(sub), 1) if len(sub) else None
            w_p["estimand"] = "recorded_treatment_duration_among_event_reports_not_censored_time_to_onset"
            out["primary_ttd"][key] = w_p
        w_d = fit_weibull_boot(sub.loc[sub["is_death"] == 1, "ttd_death"].dropna().values, n_boot=200)
        if w_d:
            out["sensitivity_start_to_death"][key] = w_d
        w_r = fit_weibull_boot(sub["ttd_rcpt"].dropna().values, n_boot=200)
        if w_r:
            out["sensitivity_start_to_report"][key] = w_r
    return out


# ---------------------------------------------------------------------------
# 10. International 4-Region Replication (US, Japan, Canada, Europe/UK) & Fatality
# ---------------------------------------------------------------------------
def run_international_synthesis(df: pd.DataFrame):
    print("[REGIONAL] Running 4-region (US, JP, CA, EU/UK) DerSimonian-Laird synthesis & HCP CFR...", flush=True)
    regions = ["US", "JP", "CA", "EU_UK"]
    key_pairs = [
        ("Ribociclib", "QT_Arrhythmia"),
        ("Ribociclib", "Hepatotoxicity"),
        ("Abemaciclib", "ILD_Pneumonitis"),
        ("Abemaciclib", "VTE_PE"),
        ("Alpelisib", "Hyperglycemia_DKA"),
        ("Alpelisib", "SCAR_Severe_Skin"),
        ("Capivasertib", "Hyperglycemia_DKA"),
        ("Palbociclib", "Neutropenia_Febrile"),
    ]
    meta_out = {}
    for drug, ax in key_pairs:
        key = f"{drug}__{ax}"
        reg_res = {}
        effs, ses = [], []
        for r in regions:
            sub = df[(df["region"] == r) & (df["exp_group"].isin([drug, "Endocrine_Mono"]))]
            n1 = int((sub["exp_group"] == drug).sum())
            n2 = int((sub["exp_group"] == "Endocrine_Mono").sum())
            a = int(sub.loc[sub["exp_group"] == drug, f"ax_{ax}"].sum())
            c = int(sub.loc[sub["exp_group"] == "Endocrine_Mono", f"ax_{ax}"].sum())
            if n1 >= 15 and n2 >= 15 and (a + c) >= 3 and not (a == 0 and c == 0):
                X = build_cov_matrix(sub, (sub["exp_group"].values == drug).astype(np.float64), include_et=False, include_region=False)
                adj = fit_logit_irls(X, sub[f"ax_{ax}"].values, target_idx=1)
                packed = pack_2x2(a, n1, c, n2, adj)
                reg_res[r] = {
                    "n_drug": n1, "n_et": n2, "a": a, "c": c,
                    "ror_crude": packed["ror_crude"], "ror_lo": packed["ror_lo"], "ror_hi": packed["ror_hi"],
                    "aror": packed["aror"], "ci_lo": packed["ci_lo"], "ci_hi": packed["ci_hi"],
                    "estimate_source": packed["estimate_source"],
                }
                if packed["estimate_source"] in ("mle", "ridge_penalized") and packed["log_or"] is not None:
                    effs.append(packed["log_or"])
                    ses.append(packed["se"])
            else:
                reg_res[r] = {
                    "n_drug": n1, "n_et": n2, "a": a, "c": c,
                    "ror_crude": None, "aror": None, "estimate_source": "not_estimable",
                }
        pooled = dersimonian_laird(effs, ses)
        meta_out[key] = {"by_region": reg_res, "random_effects_pooled": pooled, "pooled_on": "adjusted_only"}

    # East-vs-West / Regional HCP-Serious CFR for critical organ toxicities (especially Abemaciclib ILD in JP vs West!)
    cfr_regional = {}
    for drug, ax in [
        ("Abemaciclib", "ILD_Pneumonitis"),
        ("Palbociclib", "ILD_Pneumonitis"),
        ("Ribociclib", "Hepatotoxicity"),
        ("Ribociclib", "QT_Arrhythmia"),
        ("Alpelisib", "Hyperglycemia_DKA"),
        ("Alpelisib", "DKA_Strict"),
        ("Capivasertib", "Hyperglycemia_DKA"),
    ]:
        key = f"{drug}__{ax}"
        cfr_regional[key] = {}
        for rname, rlist in [("US", ["US"]), ("JP", ["JP"]), ("CA", ["CA"]), ("EU_UK", ["EU_UK"]), ("West_Pooled", ["US", "CA", "EU_UK"])]:
            sub_hcp = df[(df["exp_group"] == drug) & (df["region"].isin(rlist)) & (df["is_hcp"] == 1) & (df["is_serious"] == 1)]
            sub_ax = sub_hcp[sub_hcp[f"ax_{ax}"] == 1]
            sub_base = sub_hcp[sub_hcp[f"ax_{ax}"] == 0]
            n_ax = len(sub_ax)
            d_ax = int(sub_ax["is_death"].sum())
            d_ax_np = int(sub_ax["is_nonprog_death"].sum())
            cfr_ax = (100.0 * d_ax / n_ax) if n_ax else None
            cfr_np = (100.0 * d_ax_np / n_ax) if n_ax else None
            cfr_base = (100.0 * float(sub_base["is_death"].mean())) if len(sub_base) else None
            rel_cfr = (cfr_ax / cfr_base) if (cfr_ax is not None and cfr_base and cfr_base > 0) else None
            cfr_regional[key][rname] = {
                "n_hcp_ser": int(n_ax), "deaths": d_ax, "nonprog_deaths": d_ax_np,
                "cfr_pct": r_hu(cfr_ax, 1) if cfr_ax is not None else None,
                "nonprog_cfr_pct": r_hu(cfr_np, 1) if cfr_np is not None else None,
                "within_region_baseline_cfr_pct": r_hu(cfr_base, 1) if cfr_base is not None else None,
                "within_region_relative_cfr": r_hu(rel_cfr, 2) if rel_cfr is not None else None,
            }

    # Formal JP vs West adjusted logistic regression for Abemaciclib ILD reporting & fatality
    abema_jpw = df[(df["exp_group"] == "Abemaciclib") & (df["region"].isin(["JP", "US", "CA", "EU_UK"]))].copy()
    abema_jpw["is_jp"] = (abema_jpw["region"] == "JP").astype(np.float64)
    X_ab_ild = build_cov_matrix(abema_jpw, abema_jpw["is_jp"].values, include_et=False, include_region=False)
    abema_jp_ild_or = fit_logit_irls(X_ab_ild, abema_jpw["ax_ILD_Pneumonitis"].values, target_idx=1)

    abema_ild_hcp = abema_jpw[(abema_jpw["ax_ILD_Pneumonitis"] == 1) & (abema_jpw["is_hcp"] == 1) & (abema_jpw["is_serious"] == 1)].copy()
    X_ab_fat = build_cov_matrix(abema_ild_hcp, abema_ild_hcp["is_jp"].values, include_et=False, include_region=False, include_hcp=False)
    abema_jp_fat_or = fit_logit_irls(X_ab_fat, abema_ild_hcp["is_death"].values, target_idx=1)
    abema_jp_fat_np_or = fit_logit_irls(X_ab_fat, abema_ild_hcp["is_nonprog_death"].values, target_idx=1)

    # Global fatality predictors across all 7 oral drugs (HCP-serious reports: all-cause & non-progression death)
    ser7 = df[(df["exp_group"] != "Endocrine_Mono") & (df["is_hcp"] == 1) & (df["is_serious"] == 1)].copy()
    fat_pred = {}
    for dep_name, dep_col in [("all_cause_death", "is_death"), ("nonprog_death", "is_nonprog_death")]:
        fat_pred[dep_name] = {}
        # Predictors: each of 6 primary organ axes + age>=70 + male sex (adjusted for drug + region + year)
        pred_cols = [
            ("ILD_Pneumonitis", "ax_ILD_Pneumonitis"),
            ("QT_Arrhythmia", "ax_QT_Arrhythmia"),
            ("Hepatotoxicity", "ax_Hepatotoxicity"),
            ("VTE_PE", "ax_VTE_PE"),
            ("DKA_Strict", "ax_DKA_Strict"),
            ("SCAR_Strict", "ax_SCAR_Strict"),
            ("Age_ge70", "age_ge70"),
        ]
        # Build joint multivariable model with all 6 organ axes + age_cat + sex + drug + region + year
        cols_m = [np.ones(len(ser7), dtype=np.float64)]
        names_m = ["intercept"]
        for pn, pc in pred_cols[:6]:
            cols_m.append(ser7[pc].values.astype(np.float64))
            names_m.append(pn)
        for c in ("<50", "65-74", ">=75", "Missing"):
            cols_m.append((ser7["age_cat"].values == c).astype(np.float64))
            names_m.append(f"age_{c}")
        cols_m.append((ser7["sex_clean"].values == "Male").astype(np.float64))
        names_m.append("Male")
        for g in SEVEN_DRUGS[1:]:
            cols_m.append((ser7["exp_group"].values == g).astype(np.float64))
            names_m.append(f"drug_{g}")
        for r in ("JP", "CA", "EU_UK", "Other"):
            cols_m.append((ser7["region"].values == r).astype(np.float64))
            names_m.append(f"reg_{r}")
        for ye in ("2015-2018", "2019-2021"):
            cols_m.append((ser7["yr_era"].values == ye).astype(np.float64))
            names_m.append(f"yr_{ye}")
        Xm = np.column_stack(cols_m)
        ym = ser7[dep_col].values.astype(np.float64)
        for j, nm in enumerate(names_m):
            if j == 0:
                continue
            if nm in [x[0] for x in pred_cols[:6]] + ["age_>=75", "age_65-74", "Male", "reg_JP"]:
                res_j = fit_logit_irls(Xm, ym, target_idx=j)
                if res_j:
                    fat_pred[dep_name][nm] = res_j

    return {
        "meta_4region": meta_out,
        "regional_hcp_cfr": cfr_regional,
        "abemaciclib_jp_vs_west": {
            "ild_reporting_aor": abema_jp_ild_or,
            "ild_fatality_all_aor": abema_jp_fat_or,
            "ild_fatality_nonprog_aor": abema_jp_fat_np_or,
        },
        "global_fatality_predictors": fat_pred,
        "n_hcp_serious_7drugs": int(len(ser7)),
    }


# ---------------------------------------------------------------------------
# 11. External Triangulation: 14 Pivotal Phase III CT.gov RCTs & 9 FDA USPIs
# ---------------------------------------------------------------------------
def run_rct_and_uspi_calibration(primary: dict):
    print("[EXTERNAL] Calibrating FAERS signals vs 14 pivotal CT.gov RCTs & 9 FDA USPI labels...", flush=True)
    rct_data = json.loads((VAL_DIR / "ctgov_pivotal_hr_oral_rcts.json").read_text(encoding="utf-8"))
    uspi_data = json.loads((VAL_DIR / "fda_uspi_hr_oral_labels.json").read_text(encoding="utf-8"))

    # Exact audited primary on-treatment experimental vs control eventGroup indices
    # (verified directly against ctgov_pivotal_hr_oral_rcts.json; excludes post-treatment survival
    # follow-up rows with atRisk=0, crossover rows, and COMPLEEMENT-1 overlapping extension phase)
    TRIAL_ARM_MAP = {
        "PALOMA-2": ([0], [1]),
        "PALOMA-3": ([0], [1]),
        "PALLAS": ([0], [1]),
        "MONALEESA-2": ([0], [1]),
        "MONALEESA-3": ([0], [2]),
        "MONALEESA-7": ([0], [1]),
        "COMPLEEMENT-1": ([0], []),
        "MONARCH-2": ([0], [1]),
        "MONARCH-3": ([0], [1]),
        "monarchE": ([0], [1]),
        "SOLAR-1": ([0], [1]),
        # Global cohort only. Adding the China event groups (indices 2 and 3) produced
        # 426 + 412 = 838 participants against an enrollment of 818.
        "CAPItello-291": ([0], [1]),
        "INAVO120": ([0], [1]),
        "EMERALD": ([0], [1]),
    }

    trial_summaries = []
    drug_rct_agg = defaultdict(lambda: {
        "at_risk_total": 0, "ctrl_at_risk_total": 0, "trials": [],
        "sae_by_ax": Counter(), "oae_by_ax": Counter(), "any_by_ax": Counter(),
        "rr_logs": defaultdict(list),
    })

    for tname, tinfo in rct_data["trials"].items():
        drug = tinfo["drug"]
        groups = tinfo.get("eventGroups") or []
        exp_indices, ctrl_indices = TRIAL_ARM_MAP[tname]

        exp_at_risk = sum(int(groups[i].get("seriousNumAtRisk") or groups[i].get("otherNumAtRisk") or 0) for i in exp_indices)
        ctrl_at_risk = sum(int(groups[i].get("seriousNumAtRisk") or groups[i].get("otherNumAtRisk") or 0) for i in ctrl_indices)
        exp_deaths = sum(int(groups[i].get("deathsNumAffected") or 0) for i in exp_indices)
        exp_sae_any = sum(int(groups[i].get("seriousNumAffected") or 0) for i in exp_indices)

        # Patient count for an organ axis is the largest single preferred term, not the sum of overlapping terms.
        sae_max_exp, sae_max_ctrl, oae_max_exp = Counter(), Counter(), Counter()
        ax_list = PRIMARY_SIX_AXES + ["Colitis_Diarrhea", "Stomatitis_Mucositis", "Neutropenia_Febrile", "Dyslipidemia", "DKA_Strict", "SCAR_Strict"]
        for ev_bucket, ev_list in [("sae", tinfo.get("seriousEvents") or []), ("oae", tinfo.get("otherEvents") or [])]:
            for ev in ev_list:
                term = str(ev.get("term") or "").strip().lower()
                stats_arr = ev.get("stats") or []
                aff_exp = sum(int(stats_arr[i].get("numAffected") or 0) for i in exp_indices if i < len(stats_arr))
                aff_ctrl = sum(int(stats_arr[i].get("numAffected") or 0) for i in ctrl_indices if i < len(stats_arr))
                for ax in ax_list:
                    if term not in TOX_AXES[ax]:
                        continue
                    if ev_bucket == "sae":
                        if aff_exp > sae_max_exp[ax]:
                            sae_max_exp[ax] = aff_exp
                        if aff_ctrl > sae_max_ctrl[ax]:
                            sae_max_ctrl[ax] = aff_ctrl
                    elif aff_exp > oae_max_exp[ax]:
                        oae_max_exp[ax] = aff_exp

        single_arm = len(ctrl_indices) == 0
        enroll_n = (tinfo.get("enrollment") or {}).get("count")
        trial_ax_rates = {}
        for ax in ax_list:
            s_cnt = min(exp_at_risk, int(sae_max_exp[ax])) if exp_at_risk else 0
            c_cnt = min(ctrl_at_risk, int(sae_max_ctrl[ax])) if ctrl_at_risk else 0
            any_cnt = min(exp_at_risk, max(s_cnt, int(oae_max_exp[ax]))) if exp_at_risk else 0
            rr_pack = None
            if (not single_arm) and exp_at_risk and ctrl_at_risk and (s_cnt + c_cnt) > 0:
                aa = s_cnt + (0.5 if min(s_cnt, c_cnt) == 0 else 0.0)
                cc = c_cnt + (0.5 if min(s_cnt, c_cnt) == 0 else 0.0)
                rr = (aa / exp_at_risk) / (cc / ctrl_at_risk)
                se = math.sqrt(max(1e-8, (1.0 / aa) - (1.0 / exp_at_risk) + (1.0 / cc) - (1.0 / ctrl_at_risk)))
                rr_pack = {
                    "exp_n": int(s_cnt), "ctrl_n": int(c_cnt),
                    "rr": r_hu(rr, 2),
                    "rr_lo": r_hu(math.exp(math.log(rr) - 1.959964 * se), 2),
                    "rr_hi": r_hu(math.exp(math.log(rr) + 1.959964 * se), 2),
                    "log_rr": round(math.log(rr), 6), "se_log_rr": round(se, 6),
                }
            if not single_arm:
                drug_rct_agg[drug]["sae_by_ax"][ax] += s_cnt
                drug_rct_agg[drug]["any_by_ax"][ax] += any_cnt
                drug_rct_agg[drug]["rr_logs"][ax].append(rr_pack)
            trial_ax_rates[ax] = {
                "sae_n": int(s_cnt), "sae_pct": r_hu(100.0 * s_cnt / exp_at_risk, 2) if exp_at_risk else 0.0,
                "ctrl_sae_n": int(c_cnt),
                "ctrl_sae_pct": r_hu(100.0 * c_cnt / ctrl_at_risk, 2) if ctrl_at_risk else None,
                "any_n": int(any_cnt), "any_pct": r_hu(100.0 * any_cnt / exp_at_risk, 2) if exp_at_risk else 0.0,
                "rr": rr_pack,
            }

        if not single_arm:
            drug_rct_agg[drug]["at_risk_total"] += exp_at_risk
            drug_rct_agg[drug]["ctrl_at_risk_total"] += ctrl_at_risk
            drug_rct_agg[drug]["trials"].append(tname)
        trial_summaries.append({
            "trial": tname, "nct": tinfo["nct"], "drug": drug, "setting": tinfo["setting"],
            "enrollment": enroll_n,
            "single_arm": bool(single_arm),
            "exp_at_risk": int(exp_at_risk), "ctrl_at_risk": int(ctrl_at_risk),
            "at_risk_within_enrollment": bool(enroll_n and (exp_at_risk + ctrl_at_risk) <= int(enroll_n)),
            "exp_sae_any_n": int(exp_sae_any),
            "exp_sae_any_pct": r_hu(100.0 * exp_sae_any / exp_at_risk, 1) if exp_at_risk else None,
            "exp_deaths_n": int(exp_deaths),
            "exp_deaths_pct": r_hu(100.0 * exp_deaths / exp_at_risk, 1) if exp_at_risk else None,
            "organ_rates": trial_ax_rates,
        })

    # Calibration across all 7 drugs × 6 primary organ axes (42 drug-organ pairs)
    cal_points = []
    for drug in SEVEN_DRUGS:
        tot_r = drug_rct_agg[drug]["at_risk_total"]
        for ax in PRIMARY_SIX_AXES:
            sae_pct = 100.0 * drug_rct_agg[drug]["sae_by_ax"][ax] / tot_r if tot_r else 0.0
            any_pct = 100.0 * drug_rct_agg[drug]["any_by_ax"][ax] / tot_r if tot_r else 0.0
            faers_share = primary[drug][ax]["n_drug_pct"]
            faers_log_aror = primary[drug][ax]["log_or"]
            cal_points.append({
                "drug": drug, "axis": ax, "rct_at_risk": int(tot_r),
                "rct_sae_n": int(drug_rct_agg[drug]["sae_by_ax"][ax]),
                "rct_sae_pct": r_hu(sae_pct, 2),
                "rct_any_pct": r_hu(any_pct, 2),
                "faers_share_pct": faers_share,
                "faers_aror": primary[drug][ax]["aror"],
                "faers_log_aror": faers_log_aror,
                "faers_q_bh": primary[drug][ax].get("q_bh"),
                "faers_q_cal": primary[drug][ax]["q_cal"],
            })

    def _spear(xs, ys):
        mask = [(x is not None and y is not None and not (isinstance(y, float) and math.isnan(y))) for x, y in zip(xs, ys)]
        xa = [x for x, m in zip(xs, mask) if m]
        ya = [y for y, m in zip(ys, mask) if m]
        if len(xa) < 5:
            return None, None
        rho, p = stats.spearmanr(xa, ya)
        return float(rho), float(p)

    x_sae = [p["rct_sae_pct"] for p in cal_points]
    x_any = [p["rct_any_pct"] for p in cal_points]
    y_share = [p["faers_share_pct"] for p in cal_points]
    y_aror = [p["faers_log_aror"] for p in cal_points]
    rho_sae_share, p_sae_share = _spear(x_sae, y_share)
    rho_any_share, p_any_share = _spear(x_any, y_share)
    rho_sae_aror, p_sae_aror = _spear(x_sae, y_aror)
    rho_any_aror, p_any_aror = _spear(x_any, y_aror)

    # Drug-block permutation: 7! reassignments of the FAERS profile across drugs.
    rct_mat = np.array([[next(p["rct_sae_pct"] for p in cal_points if p["drug"] == d and p["axis"] == ax) for ax in PRIMARY_SIX_AXES] for d in SEVEN_DRUGS], dtype=float)
    faers_mat = np.array([[next(p["faers_log_aror"] if p["faers_log_aror"] is not None else np.nan for p in cal_points if p["drug"] == d and p["axis"] == ax) for ax in PRIMARY_SIX_AXES] for d in SEVEN_DRUGS], dtype=float)
    obs_rho = float(stats.spearmanr(rct_mat.ravel(), faers_mat.ravel(), nan_policy="omit").statistic)
    n_ge = 0
    n_perm = 0
    for perm in permutations(range(len(SEVEN_DRUGS))):
        rho_p = float(stats.spearmanr(rct_mat.ravel(), faers_mat[list(perm)].ravel(), nan_policy="omit").statistic)
        n_perm += 1
        if abs(rho_p) + 1e-12 >= abs(obs_rho):
            n_ge += 1
    perm_p = n_ge / n_perm

    pooled_rr = {}
    for drug, agg in drug_rct_agg.items():
        pooled_rr[drug] = {}
        for ax, packs in agg["rr_logs"].items():
            usable = [p for p in packs if p and p.get("log_rr") is not None and p.get("se_log_rr")]
            if not usable:
                continue
            pooled_rr[drug][ax] = dersimonian_laird([p["log_rr"] for p in usable], [p["se_log_rr"] for p in usable])
            if pooled_rr[drug][ax]:
                pooled_rr[drug][ax]["n_trials"] = len(usable)

    # Parse 9 FDA USPI Labels for Warnings & Precautions organ-toxicity concordance matrix
    # (Strict word-boundary regexes matching Section 5 Warnings and Precautions headings/text)
    uspi_kw = {
        "QT_Arrhythmia": r"\b(?:qt interval prolongation|qt prolongation|torsade de pointes|qtc prolongation)\b",
        "Hepatotoxicity": r"\b(?:hepatobiliary toxicity|hepatotoxicity|drug-induced liver injury|hepatic injury)\b",
        "ILD_Pneumonitis": r"\b(?:interstitial lung disease|pneumonitis)\b",
        "VTE_PE": r"\b(?:venous thromboembolism|pulmonary embolism|deep vein thrombosis)\b",
        "Hyperglycemia_DKA": r"\b(?:hyperglycemia|ketoacidosis)\b",
        "SCAR_Severe_Skin": r"\b(?:severe cutaneous adverse reactions|cutaneous adverse reactions|stevens-johnson|toxic epidermal necrolysis|drug reaction with eosinophilia|erythema multiforme)\b",
        "SGLT2i_Mention": r"\b(?:sglt2|sodium-glucose cotransporter)\b",
        "Dyslipidemia": r"\b(?:dyslipidemia|hypercholesterolemia|hypertriglyceridemia)\b",
        "Colitis_Diarrhea": r"\b(?:severe diarrhea|diarrhea|colitis)\b",
        "Stomatitis_Mucositis": r"\bstomatitis\b",
        "Neutropenia_Febrile": r"\bneutropenia\b",
    }
    uspi_matrix = {}
    for drug, linfo in uspi_data["labels"].items():
        w_txt = " ".join(linfo.get("warnings_and_cautions") or [])
        b_txt = " ".join(linfo.get("boxed_warning") or [])
        di_txt = " ".join(linfo.get("drug_interactions") or [])
        comb_w = (w_txt + " " + b_txt).lower()
        comb_all = (comb_w + " " + di_txt).lower()
        uspi_matrix[drug] = {
            "brand": linfo["brand"],
            "effective_time": linfo["effective_time"],
            "application_number": (linfo.get("application_number") or [None])[0],
            "has_boxed_warning": bool(linfo.get("boxed_warning")),
            "warnings_flags": {k: bool(re.search(pat, comb_w if k != "SGLT2i_Mention" else comb_all)) for k, pat in uspi_kw.items()},
        }

    # Concordance between FAERS calibrated positive signals (aROR > 1.5 & q_cal < 0.05) and FDA USPI Warnings
    tp = fp = fn = tn = 0
    for drug in SEVEN_DRUGS:
        for ax in PRIMARY_SIX_AXES:
            ar = primary[drug][ax]["aror"]
            lo = primary[drug][ax]["ci_lo"]
            ic = primary[drug][ax]["ic025"]
            qb = primary[drug][ax].get("q_bh")
            f_pos = (
                ar is not None and lo is not None and ic is not None and qb is not None
                and ar >= 1.5 and lo > 1.0 and qb < 0.05 and ic > 0
            )
            u_pos = uspi_matrix[drug]["warnings_flags"][ax]
            if f_pos and u_pos:
                tp += 1
            elif f_pos and not u_pos:
                fp += 1
            elif not f_pos and u_pos:
                fn += 1
            else:
                tn += 1

    def _wilson(k, n, z=1.959964):
        if not n:
            return None, None
        p = k / n
        denom = 1.0 + z * z / n
        ctr = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
        return r_hu(100.0 * max(0.0, ctr - half), 1), r_hu(100.0 * min(1.0, ctr + half), 1)

    sens_lo, sens_hi = _wilson(tp, tp + fn)
    spec_lo, spec_hi = _wilson(tn, tn + fp)
    acc_lo, acc_hi = _wilson(tp + tn, 42)

    return {
        "n_pivotal_rcts": len(trial_summaries),
        "n_controlled_rcts": int(sum(1 for t in trial_summaries if not t["single_arm"])),
        "total_rct_exp_at_risk": int(sum(t["exp_at_risk"] for t in trial_summaries if not t["single_arm"])),
        "total_rct_ctrl_at_risk": int(sum(t["ctrl_at_risk"] for t in trial_summaries if not t["single_arm"])),
        "total_rct_all_at_risk": int(sum(t["exp_at_risk"] + t["ctrl_at_risk"] for t in trial_summaries if not t["single_arm"])),
        "single_arm_excluded": [
            {"trial": t["trial"], "exp_at_risk": t["exp_at_risk"], "reason": "no control arm; excluded from comparative calibration"}
            for t in trial_summaries if t["single_arm"]
        ],
        "capitello_rule": "Global cohort event groups only; China cohort groups were not added because 838 at-risk participants exceeded enrollment of 818.",
        "event_count_rule": "Largest single preferred term within each organ axis; preferred-term counts were not summed.",
        "trials": trial_summaries,
        "drug_rct_totals": {
            d: {"at_risk": int(v["at_risk_total"]), "ctrl_at_risk": int(v["ctrl_at_risk_total"]), "trials": v["trials"]}
            for d, v in drug_rct_agg.items()
        },
        "pooled_arm_rr": pooled_rr,
        "calibration_points_42": cal_points,
        "spearman_faers_share_vs_rct_sae": {"rho": r_hu(float(rho_sae_share), 3), "p": float(p_sae_share)},
        "spearman_faers_share_vs_rct_any": {"rho": r_hu(float(rho_any_share), 3), "p": float(p_any_share)},
        "spearman_faers_aror_vs_rct_sae": {"rho": r_hu(float(rho_sae_aror), 3), "p": float(p_sae_aror), "drug_block_permutation_p": r_hu(perm_p, 5), "n_permutations": int(n_perm)},
        "spearman_faers_aror_vs_rct_any": {"rho": r_hu(float(rho_any_aror), 3), "p": float(p_any_aror)},
        "uspi_label_matrix": uspi_matrix,
        "uspi_concordance_42": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity_pct": r_hu(100.0 * tp / (tp + fn), 1) if (tp + fn) else None,
            "sensitivity_ci_lo": sens_lo, "sensitivity_ci_hi": sens_hi,
            "specificity_pct": r_hu(100.0 * tn / (tn + fp), 1) if (tn + fp) else None,
            "specificity_ci_lo": spec_lo, "specificity_ci_hi": spec_hi,
            "accuracy_pct": r_hu(100.0 * (tp + tn) / 42.0, 1),
            "accuracy_ci_lo": acc_lo, "accuracy_ci_hi": acc_hi,
        },
    }


# ---------------------------------------------------------------------------
# 12. Cross-Check Core Models in R + Record Environment Locks
# ---------------------------------------------------------------------------
def cross_verify_r_and_save_locks(df: pd.DataFrame, primary: dict):
    print("[LOCK] Saving python_requirements.lock, r_session_info.txt & R cross-check...", flush=True)
    # Python lock
    py_freeze = subprocess.check_output(
        ["python3", "-m", "pip", "freeze"],
        text=True,
    )
    (VER_DIR / "python_requirements.lock").write_text(py_freeze, encoding="utf-8")

    # Export a compact verification CSV for R glm cross-check (Ribociclib vs Endocrine_Mono -> QT_Arrhythmia)
    sub = df[df["exp_group"].isin(["Ribociclib", "Endocrine_Mono"])][
        ["exp_group", "ax_QT_Arrhythmia", "age_cat", "sex_clean", "is_hcp", "region", "yr_era"]
    ].copy()
    sub["is_ribo"] = (sub["exp_group"] == "Ribociclib").astype(int)
    tmp_csv = RES_DIR / "_r_crosscheck_ribo_qt.csv"
    sub.to_csv(tmp_csv, index=False)

    r_code = f"""
    df <- read.csv("{tmp_csv}")
    df$age_cat <- relevel(factor(df$age_cat), ref="50-64")
    df$sex_clean <- relevel(factor(df$sex_clean), ref="Female")
    df$region <- relevel(factor(df$region), ref="US")
    df$yr_era <- relevel(factor(df$yr_era), ref="2022-2026")
    m <- glm(ax_QT_Arrhythmia ~ is_ribo + age_cat + sex_clean + is_hcp + region + yr_era, data=df, family=binomial())
    s <- summary(m)$coefficients["is_ribo", ]
    or_val <- exp(s[1])
    ci_lo <- exp(s[1] - 1.959964 * s[2])
    ci_hi <- exp(s[1] + 1.959964 * s[2])
    cat(sprintf("R_CROSSCHECK|OR=%.6f|LO=%.6f|HI=%.6f|SE=%.6f\\n", or_val, ci_lo, ci_hi, s[2]))
    sink("{VER_DIR / 'r_session_info.txt'}")
    print(sessionInfo())
    sink()
    """
    env = dict(**subprocess.os.environ)
    env["R_LIBS_USER"] = "."
    r_out = subprocess.check_output(["/opt/homebrew/bin/Rscript", "-e", r_code], text=True, env=env)
    tmp_csv.unlink(missing_ok=True)
    m = re.search(r"R_CROSSCHECK\|OR=([0-9.]+)\|LO=([0-9.]+)\|HI=([0-9.]+)\|SE=([0-9.]+)", r_out)
    r_or = float(m.group(1)) if m else None
    py_or = math.exp(primary["Ribociclib"]["QT_Arrhythmia"]["log_or"])
    diff = abs(r_or - py_or) if r_or is not None else None
    print(f"  [R vs Python glm parity] R OR={r_or:.6f} vs Python OR={py_or:.6f} (abs diff={diff:.2e})", flush=True)
    return {"r_ribo_qt_or": r_hu(r_or, 4), "py_ribo_qt_or": r_hu(py_or, 4), "abs_diff": float(f"{diff:.2e}") if diff is not None else None}


# ---------------------------------------------------------------------------
# 13. Export Clean CSV Tables & Freeze master_results.json
# ---------------------------------------------------------------------------
FLAGSHIP_PAIRS = [
    ("Ribociclib", "QT_Arrhythmia"),
    ("Ribociclib", "Hepatotoxicity"),
    ("Abemaciclib", "ILD_Pneumonitis"),
    ("Abemaciclib", "VTE_PE"),
    ("Alpelisib", "Hyperglycemia_DKA"),
    ("Alpelisib", "DKA_Strict"),
    ("Alpelisib", "SCAR_Strict"),
    ("Capivasertib", "Hyperglycemia_DKA"),
    ("Capivasertib", "DKA_Strict"),
    ("Inavolisib", "Hyperglycemia_DKA"),
    ("Inavolisib", "DKA_Strict"),
    ("Elacestrant", "Dyslipidemia"),
]


def _flagship_adjusted(df: pd.DataFrame):
    et_df = df[df["exp_group"] == "Endocrine_Mono"]
    out = {}
    for drug, ax in FLAGSHIP_PAIRS:
        d_df = df[df["exp_group"] == drug]
        sub = pd.concat([d_df, et_df], ignore_index=True)
        x_vec = (sub["exp_group"].values == drug).astype(np.float64)
        X = build_cov_matrix(sub, x_vec, include_et=False)
        a = int(d_df[f"ax_{ax}"].sum())
        c = int(et_df[f"ax_{ax}"].sum())
        adj = None if (a == 0 and c == 0) else fit_logit_irls(X, sub[f"ax_{ax}"].values, target_idx=1)
        packed = pack_2x2(a, len(d_df), c, len(et_df), adj)
        out[f"{drug}__{ax}"] = {
            "n_drug_reports": int(len(d_df)),
            "n_events": a,
            "n_et_events": c,
            "aror": packed["aror"],
            "ci_lo": packed["ci_lo"],
            "ci_hi": packed["ci_hi"],
            "p": packed["p"],
            "estimate_source": packed["estimate_source"],
        }
    return out


def run_overlap_weighted(df: pd.DataFrame):
    print("[OVERLAP] Overlap-weighted active-comparator estimates...", flush=True)
    et_df = df[df["exp_group"] == "Endocrine_Mono"]
    out = {}
    axes = list(dict.fromkeys([ax for _, ax in FLAGSHIP_PAIRS]))
    for drug in SEVEN_DRUGS:
        d_df = df[df["exp_group"] == drug]
        sub = pd.concat([d_df, et_df], ignore_index=True)
        x_vec = (sub["exp_group"].values == drug).astype(np.float64)
        X = build_cov_matrix(sub, x_vec, include_et=False)
        Xps = np.column_stack([X[:, [0]], X[:, 2:]])
        ps = fit_logit_irls(Xps, x_vec, target_idx=0, return_mu=True)
        if ps is None or ps.get("mu") is None:
            out[drug] = {"estimable": False}
            continue
        e_hat = np.clip(ps["mu"], 1e-3, 1.0 - 1e-3)
        w = np.where(x_vec == 1.0, 1.0 - e_hat, e_hat)
        out[drug] = {"estimable": True, "axes": {}}
        for ax in axes:
            a = int(d_df[f"ax_{ax}"].sum())
            c = int(et_df[f"ax_{ax}"].sum())
            adj = None if (a == 0 and c == 0) else fit_logit_irls(X, sub[f"ax_{ax}"].values, target_idx=1, weights=w)
            packed = pack_2x2(a, len(d_df), c, len(et_df), adj)
            out[drug]["axes"][ax] = {
                "aror": packed["aror"], "ci_lo": packed["ci_lo"], "ci_hi": packed["ci_hi"],
                "p": packed["p"], "estimate_source": packed["estimate_source"],
                "n_events": a,
            }
    return out


def main():
    t0 = datetime.now(timezone.utc)
    df, flow = load_and_clean_faers(apply_fuzzy=True)
    table1 = compute_table1(df)
    primary, emp_null = run_primary_and_empirical_null(df)
    h2h, triplet = run_head_to_head_and_triplet(df)
    ddi = run_ddi_models(df)
    scorecard, multiverse, adjuvant_shift = run_deconfounding_and_multiverse(df)
    weibull = run_weibull_ttd(df)
    international = run_international_synthesis(df)
    external_cal = run_rct_and_uspi_calibration(primary)
    print("[SENS] Exact safetyreportid deduplication sensitivity (no outcome-dependent fuzzy key)...", flush=True)
    df_exact, flow_exact = load_and_clean_faers(apply_fuzzy=False)
    exact_dedup = {
        "n_final_analytic": flow_exact["n_final_analytic"],
        "n_final_by_group": flow_exact["n_final_by_group"],
        "fuzzy_reports_removed": int(flow["exclusions"].get("fuzzy_duplicate_excluded", 0)),
        "primary": _flagship_adjusted(df_exact),
    }
    overlap = run_overlap_weighted(df)
    r_parity = cross_verify_r_and_save_locks(df, primary)

    master = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_flow": flow,
        "table1_baseline": table1,
        "primary_vs_endocrine": primary,
        "empirical_null_30pt": emp_null,
        "head_to_head": h2h,
        "inavolisib_triplet_decomposition": triplet,
        "ddi_models": ddi,
        "deconfounding_6axis": scorecard,
        "multiverse_32spec": multiverse,
        "adjuvant_era_shift": adjuvant_shift,
        "weibull_ttd": weibull,
        "international_4region": international,
        "external_rct_uspi": external_cal,
        "exact_id_dedup_sensitivity": exact_dedup,
        "overlap_weighted_primary": overlap,
        "r_python_parity": r_parity,
        "external_registry_access_note": (
            "Standalone PMDA JADER bulk Shift-JIS ZIP requires interactive Japanese terms acceptance and "
            "Health Canada Vigilance bulk ASCII archive is protected by Akamai automated-client WAF; "
            "respecting official access policies without bypassing controls, international replication "
            "was conducted across native FAERS geographic strata (United States, Japan, Canada, Europe/UK) "
            "triangulated with 14 pivotal ClinicalTrials.gov v2 Phase III RCTs and 9 FDA USPI drug labels."
        ),
    }

    out_json = RES_DIR / "master_results.json"
    out_json.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\n[FROZEN] Saved {out_json} ({out_json.stat().st_size:,} bytes)", flush=True)

    # Export key CSVs for audit trail
    pd.DataFrame.from_dict(table1, orient="index").to_csv(TAB_DIR / "table1_baseline.csv")
    rows_t2 = []
    for d in SEVEN_DRUGS:
        for ax in ALL_AXES:
            rec = dict(primary[d][ax])
            rec["drug"] = d
            rec["axis"] = ax
            rows_t2.append(rec)
    pd.DataFrame(rows_t2).to_csv(TAB_DIR / "table2_primary_disproportionality.csv", index=False)
    pd.DataFrame(external_cal["calibration_points_42"]).to_csv(TAB_DIR / "table_rct_calibration_42.csv", index=False)

    # Print executive summary of headline findings!
    print("\n================ EXECUTIVE HEADLINE FINDINGS ================", flush=True)
    print(f"Final Analytic N = {flow['n_final_analytic']:,} (7 oral drugs = {flow['n_final_7drugs']:,}; Endocrine Mono = {flow['n_final_endocrine_mono']:,})")
    for d, ax in [
        ("Ribociclib", "QT_Arrhythmia"), ("Ribociclib", "Hepatotoxicity"),
        ("Abemaciclib", "ILD_Pneumonitis"), ("Abemaciclib", "VTE_PE"),
        ("Alpelisib", "Hyperglycemia_DKA"), ("Alpelisib", "SCAR_Severe_Skin"),
        ("Capivasertib", "Hyperglycemia_DKA"), ("Inavolisib", "Hyperglycemia_DKA"),
        ("Elacestrant", "Dyslipidemia"),
    ]:
        r = primary[d][ax]
        mv = multiverse.get(f"{d}__{ax}")
        mv_txt = "NA" if mv is None else f"{mv['n_sig_positive']}/{mv['n_estimable']}"
        ar = "NA" if r["aror"] is None else f"{r['aror']:6.2f}"
        lo = "NA" if r["ci_lo"] is None else f"{r['ci_lo']:.2f}"
        hi = "NA" if r["ci_hi"] is None else f"{r['ci_hi']:.2f}"
        ic = "NA" if r["ic025"] is None else f"{r['ic025']:5.2f}"
        qv = r.get("q_bh")
        qtxt = "NA" if qv is None else f"{qv:.2e}"
        print(f"  {d:13s} | {ax:18s} | n={r['n_drug']:5d} | aROR={ar} ({lo}-{hi}) | IC025={ic} | q_bh={qtxt} | MV={mv_txt}")
    print("--- Inavolisib Triplet Decomposition ---")
    for ax in ("Neutropenia_Febrile", "Hyperglycemia_DKA", "Stomatitis_Mucositis", "Colitis_Diarrhea", "SCAR_Severe_Skin"):
        naive = primary["Inavolisib"][ax]
        dec = triplet["triplet_vs_doublet_exact"][ax]
        def _n(v, nd=2):
            return "NA" if v is None else f"{v:.{nd}f}"
        print(f"  {ax:22s} | Naive vs ET aROR={_n(naive['aror'])} -> Triplet vs Palbo+Fulv aROR={_n(dec['aror'])} ({_n(dec['ci_lo'])}-{_n(dec['ci_hi'])})")
    print("--- High-Value DDIs ---")
    d_sglt = ddi["sglt2i_x_pi3k_akt_dka_strict"]
    print(f"  SGLT2i x PI3K/AKT -> DKA_Strict: n11={d_sglt['cells']['n11_events']}/{d_sglt['cells']['n11_total']} ({d_sglt['cells']['rate11_pct']}%), Omega={d_sglt['omega']} (Omega025={d_sglt['omega025']}), RERI={d_sglt['reri']} ({d_sglt['reri_lo']}-{d_sglt['reri_hi']})")
    d_sm = ddi["sglt2i_vs_metformin_within_pi3k_akt"]
    print(f"  SGLT2i vs Metformin (within PI3K/AKT) -> DKA_Strict: {d_sm['dka_sglt2i']}/{d_sm['n_sglt2i']} ({d_sm['dka_sglt2i_pct']}%) vs {d_sm['dka_metformin_only']}/{d_sm['n_metformin_only']} ({d_sm['dka_metformin_only_pct']}%), aROR={d_sm['adjusted']['aror'] if d_sm['adjusted'] else d_sm['crude']['ror']}")
    d_qt = ddi["qt_meds_x_ribociclib"]
    print(f"  QT-meds x Ribociclib -> QT_Arr: n11={d_qt['cells']['n11_events']}/{d_qt['cells']['n11_total']} ({d_qt['cells']['rate11_pct']}%), Omega={d_qt['omega']} (Omega025={d_qt['omega025']}), RERI={d_qt['reri']} ({d_qt['reri_lo']}-{d_qt['reri_hi']})")
    print(f"--- External RCT Calibration (14 RCTs, N_exp={external_cal['total_rct_exp_at_risk']:,}) ---")
    print(f"  Spearman FAERS share vs RCT SAE: rho={external_cal['spearman_faers_share_vs_rct_sae']['rho']} (P={external_cal['spearman_faers_share_vs_rct_sae']['p']:.2e})")
    print(f"  Spearman FAERS aROR  vs RCT SAE: rho={external_cal['spearman_faers_aror_vs_rct_sae']['rho']} (P={external_cal['spearman_faers_aror_vs_rct_sae']['p']:.2e})")
    print(f"  USPI concordance (42 cells): TP={external_cal['uspi_concordance_42']['tp']}, FP={external_cal['uspi_concordance_42']['fp']}, FN={external_cal['uspi_concordance_42']['fn']}, TN={external_cal['uspi_concordance_42']['tn']} (Acc={external_cal['uspi_concordance_42']['accuracy_pct']}%)")
    print(f"Elapsed: {(datetime.now(timezone.utc) - t0).total_seconds():.1f}s", flush=True)


if __name__ == "__main__":
    main()
