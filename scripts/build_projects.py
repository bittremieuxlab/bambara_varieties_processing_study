"""Build the three metabproject projects from the MZmine, GNPS2 and SIRIUS exports in data/."""
import shutil
from pathlib import Path

from metabproject import MetabProject

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROJECTS = ROOT / "projects"
PROCESS = dict(min_prevalence=2, min_groups_meeting=1, prevalence_mode="detected", impute="half-min", seed=42,
               weight_normalize=True, normalize="none", transform="log2")


def build(name, data_dir, stem):
    path = PROJECTS / name
    if path.exists():
        shutil.rmtree(path)
    p = MetabProject.init(path=path, feature_table=data_dir / f"{stem}_full_feature_table.csv",
                          metadata=data_dir / "metadata.csv")
    p.process(**PROCESS)
    print(name, p.feature_table.shape)
    return p


PROJECTS.mkdir(exist_ok=True)
build("bambara_project_noC3_QC", DATA / "bambara_data_noC3_QC", "bambara_b2dedup_tuned_noC3_QC")
build("bambara_project_wC3", DATA / "bambara_data_wC3", "bambara_b2dedup_tuned_wC3")

d = DATA / "bambara_data_noC3"
p = build("bambara_project_noC3", d, "bambara_b2dedup_tuned_noC3")
shutil.copy(d / "viz.yaml", p.path / "viz.yaml")
meta = p.metadata
meta["variety_treatment"] = meta.variety.astype(str) + "_" + meta.treatment.astype(str)
meta.to_parquet(p.path / "features" / "metadata.parquet")
p._metadata = None

p.stats(contrasts=d / "contrasts.yaml", alpha=0.05)
p.stats(contrasts=d / "contrasts_malted_vs_dehulled.yaml", alpha=0.05)

(p.path / "annotations").mkdir(exist_ok=True)
shutil.copy(d / "np_classifier_cache.parquet", p.path / "annotations" / "np_classifier_cache.parquet")
p.annotate(sirius_structures=d / "structure_identifications_top-4.tsv", canopus=d / "canopus_formula_summary-4.tsv",
           gnps_library=d / "merged_results_with_gnps.tsv", gnps_suspect=d / "merged_results_with_gnps_suspects.tsv",
           sirius_min_confidence=0.64, canopus_min_probability=0.7, sirius_top_k=4, gnps_polarity="positive",
           classify_sirius_structures=True)
p.import_network(pairs=d / "7b1eb5f6cf16472482e98c2c762d7416-filtered_pairs.tsv")
p.import_spectra(mgf=d / "bambara_b2dedup_tuned_noC3_iimn_fbmn.mgf")

ext, analysis = DATA / "external", p.path / "analysis"
(analysis / "mummichog").mkdir(parents=True, exist_ok=True)
(analysis / "masst" / "reference").mkdir(parents=True, exist_ok=True)
shutil.copy(ext / "mummichog_pathways.tsv", analysis / "mummichog" / "pathways.tsv")
shutil.copy(ext / "masst_matches.tsv", analysis / "masst" / "matches.tsv")
shutil.copy(ext / "masst_all_matches_redu.tsv", analysis / "masst" / "all_matches_redu.tsv")
(analysis / "biotransformer").mkdir(exist_ok=True)
shutil.copy(ext / "biotransformer_omest_products.tsv", analysis / "biotransformer" / "omest_products.tsv")
shutil.copy(ext / "plant_masst_lineages.csv", analysis / "masst" / "reference" / "plant_masst_lineages.csv")
