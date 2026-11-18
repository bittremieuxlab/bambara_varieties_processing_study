"""Curated names, MS2 ions and caveats of the compounds named in the figures (input to Table S2)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "projects" / "bambara_project_noC3"
OUT = ROOT / "output" / "tables" / "tableS2_compound_annotations.csv"
NOTES = {
    1511: ("naringenin", "2d", 2, "153, 147, 119", "isomer feature 1283 (5.39 min) has a different spectrum"),
    1283: ("C15H12O5 flavonoid isomer", "", 3, "153, 123, 107, 147, 163", "GNPS and SIRIUS give naringenin, but 123, 107 and 163 are absent from naringenin 1511; elutes earlier (5.39 min) and is present in controls"),
    2057: ("3'-prenyldaidzein", "2d", 2, "267, 255, 239, 137", "neobavaisoflavone is a synonym; prenyl position not set by MS2; five other features at m/z 323.126"),
    1314: ("genistin", "2d, 4b", 2, "271, 215, 153, 243", "genistein hexoside isomers 870, 1069 and 1203 share the aglycone; dehulling response differs between them"),
    1154: ("rutin", "2d, 3, 4b", 2, "303, 449", "no 465 in 16 of 16 scans and 449 at 4-9% (GNPS rutin references: 449 at 0-1.7%); SIRIUS gives petiolaroside; isomer 1386 (5.70 min) matches the reference better but is 52x weaker"),
    522: ("catechin", "2d, 4d", 2, "139, 123, 147, 207", "catechin and epicatechin not separated by MS2; 402 and 596 are in-source fragments of hexosides; 779 (4.32 min) has the same spectrum"),
    884: ("procyanidin A2", "2d", 2, "287, 425, 437", "11-peak spectrum; A-type dimer supported, A2 specifically not proven"),
    1484: ("quercetin", "3", 2, "", "free aglycone; 1157 and 1245 are in-source fragments; brown near background"),
    1454: ("quercetin 7-O-rhamnoside", "3", 2, "303, 229, 257, 165", "sugar position from the library match only"),
    1647: ("methoxy-quercetin deoxyhexoside", "3", 2, "317, 302, 285", "isomer 1285 (5.42 min) responds differently; SIRIUS disagrees"),
    953: ("oenin (malvidin 3-glucoside)", "3", 2, "331, 315, 299", "SIRIUS disagrees; a dimethyl-quercetin hexoside would be isobaric"),
    960: ("spiro-flavan", "3", 2, "423, 395, 407, 123", "spiro-linked flavan-3-ol dimer (GNPS); SIRIUS gives vitisinol; co-isolated ion at 575.25"),
    1247: ("spiraeoside", "3, 4b", 2, "303, 151, 229, 257", "SIRIUS gives hyperin (3-O); MS2 cannot set the sugar position; isomer 1324 (5.47 min) has an added 319 ion"),
    1105: ("gossypin", "3", 2, "319, 273, 153", "SIRIUS gives isomyricitrin; gossypetin and myricetin aglycones not separated by MS2"),
    1703: ("coumestrol", "3", 2, "197, 213, 157, 241", "GNPS and SIRIUS agree"),
    179: ("raffinose", "4b", 2, "365, 203", "void-eluting [M+Na]+, rough quantitation; part of the signal may be in-source from stachyose"),
    187: ("stachyose", "4b", 2, "527, 365", "void-eluting [M+Na]+, rough quantitation"),
    761: ("daidzein diglucoside", "4b", 3, "417, 255 ions in source", "SIRIUS only; parent of in-source fragments 762 and 763"),
    858: ("daidzin", "4b", 2, "255, 227, 199", "daidzein hexoside isomers 1046 and 1200 share the aglycone; 1200 is 5x stronger"),
    1058: ("myricetin glycoside", "4b", 3, "319, 465", "class from own MS2 only; no library match"),
    2203: ("soyasaponin Ba", "4c", 2, "441, 423, 599, 585", "soyasapogenol B ions; 8.9 ppm off; soyasaponin V is a synonym"),
    273: ("epigallocatechin", "4d", 2, "", "SIRIUS gives gallocatechin (stereoisomer); 234 is a fragment of a hexoside"),
    500: ("procyanidin B2", "4d", 2, "409, 287, 139, 127", "B-type dimers 672, 805 and 1047 not separated by MS2"),
    1498: ("daidzein", "4e", 2, "", "free aglycone at 5.87 min; 763 and 1050 are in-source fragments"),
    2001: ("abyssinone II", "4e", 2, "", "GNPS and SIRIUS agree; prenylated flavanone"),
    1665: ("prenyl-chalcone glucoside", "4e", 3, "", "SIRIUS only"),
    1631: ("aflatoxin B1", "5b, 5c", 2, "", "GNPS and SIRIUS agree; 13C isotope and [M+Na]+ co-elute; no standard, not quantitative"),
    2020: ("O-methylsterigmatocystin", "5b, 5c", 2, "", "GNPS and SIRIUS agree; gap-filled in cream and brown malt, peak confirmed in raw EIC"),
    2253: ("alpha-cyclopiazonic acid", "5b, 5c", 2, "196, 182, 154, 140", "SIRIUS disagrees; gap-filled in cream malt"),
}
ann = pd.read_parquet(P / "annotations" / "merged.parquet")
ms1 = pd.read_parquet(P / "features" / "ms1_features.parquet")
gnps = pd.read_csv(ROOT / "data" / "bambara_data_noC3" / "merged_results_with_gnps.tsv", sep="\t").drop_duplicates("#Scan#").set_index("#Scan#")
rows = []
for f, (name, figs, msi, ions, note) in NOTES.items():
    rows.append({"compound": name, "feature_id": f, "figures": figs, "mz": round(ms1.at[f, "mz"], 4),
                 "rt_min": round(ms1.at[f, "rt"], 2), "height": int(ms1.at[f, "height"]), "msi_level": msi,
                 "gnps_name": gnps.Compound_Name.get(f, ""), "gnps_score": round(gnps.MQScore.get(f), 2) if f in gnps.index else "",
                 "gnps_shared_peaks": gnps.SharedPeaks.get(f, ""), "gnps_spectrum": gnps.SpectrumID.get(f, ""),
                 "sirius_name": ann.compound_name_sirius.get(f, ""), "sirius_high_confidence": ann.sirius_high_confidence.get(f, ""),
                 "gnps_sirius_agreement": ann.inchikey_agreement.get(f, ""), "npc_class": ann.npc_class.get(f, ""),
                 "ms2_ions": ions, "caveat": note})
pd.DataFrame(rows).to_csv(OUT, index=False)
print("wrote", OUT, len(rows), "compounds")
