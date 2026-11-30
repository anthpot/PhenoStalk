# PhenoStalk

**PhenoStalk: A deep learning framework for organ-resolved phenotyping of wheat main-shoot architecture from RGB images**

## Abstract

Dissecting wheat shoot architecture into individual internodes and nodes remains a bottleneck at population scale. We present PhenoStalk, a deep learning framework and mobile application extracting 28 heritable main-shoot traits from a single RGB image within seconds. Its lightweight network (PhenoStalkNet, 2.84 million parameters) couples a spatial detail branch with an axial node prior and outperformed seven benchmark models (mIoU, 0.945), and the extracted traits closely matched manual measurements (*r* = 0.90–0.99). Applied to 205 cultivars spanning nearly a century of breeding under two water regimes, PhenoStalk resolved shoot architecture into four dimensions (stoutness, length, spike, and leaf angle), with stoutness and length varying nearly independently. Internode profiling revealed two shortening modes masked by main shoot length: breeding shortened every internode without reducing diameter, whereas drought shortened and thinned most internodes. Grain yield associations were position-specific: yield was associated with the second internode from the top rather than the longest uppermost one, and a relatively longer uppermost internode tended to accompany lower yield. GWAS of the four dimension scores identified 531 significant SNPs, including five length-dimension loci detected under both water regimes. Among these, a chromosome 6D locus resides within a 302-kb LD block harboring *TraesCS6D03G0919100*, an eIF4A-III homolog whose rice orthologs are implicated in internode elongation. In line with breeding-driven shortening, a haplotype at this locus associated with longer internodes but unchanged diameter declined from 41.4% to 3.3% across release eras. PhenoStalk thus bridges scalable organ-level phenomics and genetic discovery to accelerate ideotype breeding in wheat.

## Code availability

The manuscript is currently under submission. The source code will be made publicly available in this repository upon acceptance.
