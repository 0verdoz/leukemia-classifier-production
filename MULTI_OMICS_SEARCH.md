# Multi-omics search for ALL - what exists, checked 2026-12-02

Question: is there a public dataset where the SAME ALL patients have
several omics layers each, plus healthy controls? Answer: no.

## ICGC ALL-US (Release 28, counted from the open data bucket)

The ICGC Data Portal closed in June 2024. Final release is Release
28. Open data now lives in the public bucket s3://icgc25k-open.

ALL-US has 1,267 donors, the same count as the Abbasi merged.csv.
Donors with files per data type:

- Clinical donor/specimen/sample tables: 1,267 donors
- exp_array (gene expression, microarray): 206 donors
- cnsm (copy number somatic mutation): 431 donors
- ssm_open (simple somatic mutation, open tier): 150 donors
- Methylation: 0 donors, no files at all
- miRNA: 0 donors, no files at all
- Structural variants: 0 donors, no files at all
- exp_seq (RNA-seq): 0 donors

Matched overlaps, same donors with several layers:

- Expression + mutation: 13 donors
- Expression + copy number: 159 donors
- Donors with 2 or more molecular layers: 168
- Donors with 3 or more layers: 0. Impossible here, because there
  is no methylation, miRNA or structural variant layer at all.

Caveat: ssm_open is the open tier only. Controlled-tier mutation
data exists for more donors behind DACO approval, so the true
mutation overlap could be higher than 13. That changes nothing
about the verdict, because ALL-US has no methylation and no miRNA
layer at all, so a three-layer integration is impossible from
ICGC ALL-US regardless.

## Does ICGC have any normal or healthy controls? No.

ICGC has no healthy donors anywhere: all 24,289 donors are cancer
patients by design. The "Normal" specimens in ICGC are matched
normals from the same patient (remission blood or bone marrow),
kept for somatic calling. Checked by joining the expression files
to the specimen table:

- ALL-US has 1,283 normal specimens (666 normal bone marrow +
  617 normal blood derived). All 3,757,028 expression rows were
  joined to the specimen table: every expression row comes from a
  primary tumour specimen. Zero expression rows come from a normal
  specimen. The 206 expression specimens are all tumour.
- LAML-US: all 197 expression-array specimens and all 173 RNA-seq
  specimens are primary tumour peripheral blood. Zero normal
  expression.
- CLLE-ES and MALY-DE also list normal specimens, but the
  expression-to-normal join was not run there (CLLE-ES expression
  files total 596 MB and were not downloaded). Not verified, not
  assumed.

## Other ICGC leukaemia projects, same counting method

- CLLE-ES (chronic lymphocytic leukaemia, Spain), 551 donors:
  expression array 487, RNA-seq 304 (expression union 492),
  mutations 510, methylation array 159, copy number 395,
  structural variants 92. Overlaps: expression + mutation 471;
  expression + methylation 139; expression + mutation +
  methylation 131; expression + mutation + methylation + copy
  number 102 donors. The only ICGC leukaemia project with real
  four-layer matched data. But it is CLL, not ALL.
- LAML-US (the TCGA mirror), 200 donors: expression array 197,
  RNA-seq 173, methylation array 194, miRNA-seq 188, copy number
  198, mutations 139. Overlaps: expression + mutation 139;
  expression + methylation 192; all five layers (expression +
  mutation + methylation + copy number + miRNA) 130 donors.
- AML-US (TARGET AML), 358 donors: no expression at all.
  Mutations 166, copy number 198, overlap 93. No multi-omics
  with expression.
- CMDI-UK, 138 donors: mutations only. LAML-CN, 89 donors:
  mutations only. LAML-KR, 205 donors: mutations only.
- MALY-DE (malignant lymphoma, Germany), 274 donors: RNA-seq
  105, mutations 241, methylation 26, miRNA 52, structural
  variants 26. Expression + mutation + methylation: 22 donors.
  Lymphoma, not leukaemia.

## TCGA-LAML multi-omics per patient: confirmed

From the GDC portal project page for TCGA-LAML: 200 cases,
8,839 files. Cases per data category: Copy Number Variation 200,
DNA Methylation 194, Sequencing Reads 200, Simple Nucleotide
Variation 200, Structural Variation 151, Transcriptome Profiling
194. By experimental strategy: Expression Array 183, Genotyping
Array 200, Methylation Array 194, miRNA-Seq 188, RNA-Seq 151,
WGS 50, WXS 150. Cross-checks: LinkedOmics lists RNA-seq 173
samples, methylation 194, miRNA 188, mutation 192, copy number
191. A 2025 PLOS ONE multi-omics paper found 83 TCGA-LAML
patients with complete multi-omics (methylation 450K + RNA +
miRNA + mutations) after requiring survival follow-up. The ICGC
mirror count of 130 donors with all five layers is consistent
with this.

The normal-controls gap is confirmed and exact: the Broad GDAC
Firehose TCGA-LAML samples report shows the matched-normal sample
type (NT, 197 samples) with 0 mRNA, 0 miRNA, 0 mutation,
0 methylation. Those 197 normals have only clinical, biospecimen
and copy number data (germline SNP arrays used for somatic
calling). They were never assayed for RNA, miRNA or methylation.
If TCGA-LAML had normal blood controls with expression data, it
would have been the perfect dataset. The normals exist as DNA
only.

Note on the RNA-seq counts: GDC harmonised RNA-Seq says 151
cases, Xena Toil says 173 samples, and the old expression array
says 183 cases. The numbers differ by platform and pipeline,
not by error. The project already uses the Xena figure of 173
LAML RNA-seq samples.

## TARGET paediatric ALL: real matched multi-omics, still no controls

From the GDC open-access tables (Data Release 46.0, August 2026):

- TARGET-ALL-P2: 1,587 cases. RNA-Seq 532 aliquots (532 tumour,
  0 normal). Somatic calls for 739 tumours. miRNA counts for 231
  aliquots. Gene-level copy number for 294 aliquots.
- TARGET-ALL-P3: 191 cases. RNA-Seq 135 aliquots (135 tumour,
  0 normal). Somatic mutations for 123 tumour aliquots. miRNA
  for 39 aliquots.

Legacy data (GDC publication pages) adds more layers for P2:
copy number array, gene expression array, methylation array,
mRNA-seq, miRNA-seq, WGS and WXS. dbGaP phs000464 (Phase 2)
describes 175 fully characterised relapsed precursor B-cell ALL
cases, each with gene expression, tumour and paired normal copy
number, WGS, mRNA-seq and miRNA-seq, with subsets also having
methylation and/or WXS. A 2024 paper using TARGET ALL-P2 reports
111 primary BCP-ALL samples with both miRNA-seq and mRNA-seq,
105 with SNP array data and 53 with methylation data.

The big cohort behind this is Mullighan et al. 2022, Nature
Genetics: 2,754 childhood ALL patients with whole-genome, exome
and transcriptome sequencing. Its Extended Data Fig. 4 caption
gives WGS 768 samples and WES 1,729 samples (sample counts that
include germline and cancer samples per patient) and copy number
for 1,630 samples. The exact Venn overlap counts are printed
inside the figure image only, not in extractable text, so they
could not be verified.

Access: raw sequence and BAMs are controlled access through
dbGaP phs000218 authorisation. Open-tier files (STAR counts,
masked mutation calls, methylation beta values, miRNA counts)
come from the GDC with no account. The dbGaP study page itself
was blocked by a reCAPTCHA, so the phs000464 description above
comes from the search-result text, not a live page read.

## Verdict

Is there a real matched multi-omics ALL dataset with healthy
controls anywhere? No. The honest answer is still no.

What does exist:

- Matched multi-omics ALL without controls: yes, TARGET ALL is
  genuine. The cleanest citable numbers are 111 P2 cases with
  mRNA-seq + miRNA-seq (105 with SNP array, 53 with methylation)
  and 175 fully characterised Phase 2 cases with expression +
  copy number + WGS + mRNA-seq + miRNA-seq. That dataset can
  support a multi-omics paper on ALL biology, subtypes and
  drivers. It cannot train a leukaemia yes/no classifier,
  because every RNA-seq aliquot is tumour: 0 normal in P2 and
  0 normal in P3.
- ICGC ALL-US cannot do it either: 206 expression + 150 open
  mutations + 431 copy number, only 13 donors with expression +
  mutation, zero methylation, zero miRNA, zero normal expression.
- The only ICGC leukaemia project with four-layer matched data
  is CLLE-ES (102 donors), but it is CLL, not ALL, and it also
  has no healthy controls.
- TCGA-LAML is the closest thing to a complete multi-omics
  leukaemia dataset (130 donors with all five layers; 83 complete
  cases in a published paper), but it is AML, not ALL, and its
  197 matched normals are DNA only, with zero expression, miRNA,
  methylation or mutation data.

The closest option for the paper is to combine TARGET ALL
multi-omics (tumour side) with an external healthy control set,
which is exactly what the current project already does with Rahi
(228 ALL + 30 healthy controls, expression only). But then the
controls come from a different study and platform, which is the
same batch trap as TCGA + GTEx. The missing piece everywhere is
healthy-control expression or methylation measured on the same
platform and in the same study as the ALL cases. No public
dataset has that for ALL.

What would make the paper title real: either a multi-omics ALL
cohort with controls, which does not exist publicly, or a reframe
to what the data supports: ML + DL integration of multi-omics
for ALL subtyping and driver discovery on TARGET (no classifier),
or the current single-omics ALL vs normal classifier on Rahi, or
AML multi-omics with the GTEx caveat stated plainly.

## URLs checked

- https://dcc.icgc.org/releases/current/Projects/ALL-US (portal retirement notice)
- https://docs.icgc-argo.org/docs/data-access/icgc-25k-data (ICGC 25K access docs; open bucket s3://icgc25k-open; Release 28)
- https://portal.gdc.cancer.gov/projects/TCGA-LAML (GDC portal project page)
- https://www.linkedomics.org/data_download/TCGA-LAML/ (cross-check counts)
- https://gdac.broadinstitute.org/runs/gdc/report_2020_03_02/TCGA-LAML.html (Firehose samples report, normal sample data types)
- https://gdc.cancer.gov/about-data/publications/TARGET-ALLP2-2022 (TARGET ALL P2 data types)
- http://scigantic.com/archive/689e0671-ad4f-5e49-bc4c-6adc7d9be64c (TARGET-ALL-P2 GDC open tables, 1,587 cases)
- https://scigantic.com/archive/135e028b-a85a-58bc-b876-aea778c70d62 (TARGET-ALL-P3 GDC open tables, 191 cases)
- https://www.nature.com/articles/s41588-022-01159-z (Mullighan et al. 2022, 2,754 patients)
- https://pmc.ncbi.nlm.nih.gov/articles/PMC10918494/ (TARGET ALL-P2 miRNA + mRNA paper, 111 cases)
- https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0324380 (TCGA-LAML 83 complete multi-omics cases)
- https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000464.v23.p8 (blocked by reCAPTCHA; description taken from search results)

## Numbers not verified

- Exact WGS/WES/RNA-seq Venn overlap counts in the Mullighan 2,754-patient cohort (figure image only).
- CLLE-ES expression-to-normal join (596 MB of expression files not downloaded).
- Controlled-tier mutation donor counts in ICGC ALL-US (behind DACO approval); open-tier counts are a floor.
- TARGET ALL P3 legacy per-data-type case counts beyond the GDC open tables.
