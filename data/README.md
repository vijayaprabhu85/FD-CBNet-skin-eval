# Datasets

No images are included in this repository. Download each dataset from its official source, accept its licence, and place
it as shown. Then run `python scripts/prepare_fdcb_data.py`.

| Dataset | Source | Folder | Needed files |
|---|---|---|---|
| ISIC 2019 | https://challenge.isic-archive.com/data/ (training images, ground truth, metadata) | `data/isic2019/` | `images/`, `ISIC_2019_Training_GroundTruth.csv`, `ISIC_2019_Training_Metadata.csv` |
| Derm7pt | https://derm.cs.sfu.ca (registration required) | `data/derm7pt/` | `images/`, `meta/meta.csv`, `meta/{train,valid,test}_indexes.csv` |
| PH2 | https://www.fc.up.pt/addi/ph2%20database.html | `data/ph2/` | `images/`, labels CSV |
| PAD-UFES-20 | https://data.mendeley.com/datasets/zr7vgbcyr2/1 | `data/pad_ufes20/` | `images/`, `metadata.csv` |
| Fitzpatrick17k | https://github.com/mattgroh/fitzpatrick17k | `data/fitzpatrick17k/` | `fitzpatrick17k.csv`, `images/` (downloaded from the listed URLs) |
| SkinCon | https://skincon-dataset.github.io | `data/skincon/` | `annotations_fitzpatrick17k.csv` |
| DDI | https://ddi-dataset.github.io (research-use agreement — do not redistribute) | `data/ddi/` | `images/`, `ddi_metadata.csv` |

Only 3,887 of the 16,577 Fitzpatrick17k image URLs could be retrieved at the time of the study; the exact image list is
recorded in the per-run results.
