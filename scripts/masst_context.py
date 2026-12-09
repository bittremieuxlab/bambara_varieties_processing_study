"""fastMASST matches of the Figure 5c features in context: each matched file classed (fungus, bacterium, plant, food,
fermented food, human / animal, environment, reference standard, other) from its microbeMASST / plantMASST taxon, pan-ReDU or
GFOP sample metadata, else its dataset's MassIVE record (CAT, classified by hand); repeat deposits of one study merged."""
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parent.parent / "projects" / "bambara_project_noC3"
t=pd.read_csv(str(P)+"/analysis/masst/all_matches_redu.tsv",sep="\t",low_memory=False)
CAT={ # datasets without MASST taxon / ReDU / GFOP sample metadata, classified from their MassIVE record
"MSV000079274":"environment","MSV000079485":"food","MSV000080492":"reference standard","MSV000080554":"reference standard",
"MSV000082796":"plant","MSV000082797":"human / animal","MSV000082969":"human / animal","MSV000083353":"other",
"MSV000083689":"human / animal","MSV000084099":"human / animal","MSV000085272":"environment","MSV000085360":"fungus",
"MSV000085519":"plant","MSV000086628":"bacterium","MSV000088469":"environment","MSV000088473":"fermented food",
"MSV000088898":"fungus","MSV000089316":"fungus","MSV000089449":"fermented food","MSV000089581":"fungus","MSV000089585":"fungus",
"MSV000090268":"fungus","MSV000090317":"plant","MSV000091663":"human / animal","MSV000091744":"plant","MSV000092823":"fungus",
"MSV000093073":"human / animal","MSV000093591":"fungus","MSV000093886":"plant","MSV000094076":"fungus","MSV000094528":"reference standard",
"MSV000094943":"fungus","MSV000096049":"human / animal","ST003542":"human / animal"}
def cat(r):
    if r.masst_kingdom=="Fungi": return "fungus"
    if r.masst=="plant": return "plant"
    if isinstance(r.masst,str): return "bacterium"
    if r.in_gfop: return "fermented food" if r.gfop_processed_method=="fermented" or "sauce" in str(r.gfop_description).lower() else "food"
    if r.in_redu:
        st=r.redu_SampleType
        return {"fungi":"fungus","culture_fungal":"fungus","bacteria":"bacterium","plant":"plant","food":"food","animal":"human / animal"}.get(st,"other")
    return CAT.get(r.dataset,"other")
t["cat"]=t.apply(cat,axis=1)
# studies deposited under several MSV IDs: datasets sharing a file name are one study (union-find over all hits),
# plus re-deposits whose file names differ (RT-shifted cheetah re-upload, "_UPDATED" Cheerios fungi, Korean
# Pharmacopeia plants deposited twice under the same title)
SAME_STUDY = [("MSV000082969", "MSV000083689"), ("MSV000088898", "MSV000089123"), ("MSV000082796", "MSV000086161")]
parent = {}
def root(d):
    while parent.setdefault(d, d) != d:
        d = parent[d]
    return d
def join(a, b):
    ra, rb = root(a), root(b)
    if ra != rb: parent[max(ra, rb)] = min(ra, rb)
for _, d in t.groupby("file").dataset:
    d = sorted(set(d))
    for x in d[1:]: join(d[0], x)
for a_, b_ in SAME_STUDY: join(a_, b_)
t["study"] = t.dataset.map(root)
