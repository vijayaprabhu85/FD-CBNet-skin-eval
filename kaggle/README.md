# Running on Kaggle

1. Upload this repository (without `results/`) as a private Kaggle dataset named `fdcbnet-code`.
2. Create a private dataset with the downloaded raw datasets (`skin-lesion-data`); keep DDI private.
3. Import `FDCBNet_v2_Kaggle.ipynb`, add both datasets as inputs, set Accelerator = GPU T4 × 2 and Internet = On.
4. Set `PHASE = "1"` and run (Save & Run All). For later phases set `PHASE` to `2`, `3`, `4`, attach the output of the
   previous version as an input, and run again. Each session stops after ~11.3 h and resumes where it stopped.
5. Download `results_bundle.zip` (results + predictions) from the Output tab.
