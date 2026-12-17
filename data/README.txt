DATA
====

This folder holds lists only. The images and model weights are downloaded from
their owners, and Git ignores the folders they go to (archive/ and external/).


1. WHAT IS IN THIS FOLDER
-------------------------

aml_hehr_patients.csv       189 patients with class and number of images
mll23_classes.csv           18 cell classes with number of images, and the size
                            and MD5 of each zip file on Zenodo
jhh_patients.csv            106 patient folders with number of images
splits/                     the splits the experiments used, as patient lists
  experiment22_folds.csv        benchmark splits, 5 repeats x 5 folds
  experiment23_cv_folds.csv     5-fold split that sets C and the number of
                                epochs of the models tested on Johns Hopkins
                                (experiments 23, 24, 25, 27 and 30)
  experiment28_folds.csv        confirmation splits, 5 repeats x 5 folds
  mll23_validation_images.csv   the 4,163 MLL23 images held out while the
                                encoder is adapted; the other 37,458 train it

The experiments do not read the split files. They compute the same splits from
their seeds, and tools/make_splits.py --check confirms that your scikit-learn
version does too. Not listed here: the Johns Hopkins cross-validation inside
experiments 23, 24, 25 and 27, which is computed from the diagnosis labels at
run time, and the folds of experiment 29 that come with the GenBloom code.


2. DATASETS
-----------

AML-Hehr: five classes, training and internal testing
  Patients   189: PML::RARA 24, NPM1 36, CBFB::MYH11 37, RUNX1::RUNX1T1 32,
             healthy controls 60
  Images     81,214 single white cells, 144 x 144 pixels, 8-bit RGB
  Source     The Cancer Imaging Archive, AML-Cytomorphology_MLL_Helmholtz,
             https://doi.org/10.7937/6PPE-4020
  Copy used  https://www.kaggle.com/datasets/gchan357/human-aml-cytomorphology-dataset
  Licence    CC BY 4.0 for the dataset on The Cancer Imaging Archive. The Kaggle
             page gives the licence as "Other (specified in description)".
  Paper      Hehr et al. 2023, https://doi.org/10.1371/journal.pdig.0000187
  Note       Use the Kaggle copy to match the paper. The release on The Cancer
             Imaging Archive is larger (13.3 GB against 5.1 GB), so its image
             files are stored differently. We did not run the experiments on it.

MLL23: 18 cell classes, used only to adapt the encoder
  Images     41,621 single cells
  Source     https://doi.org/10.5281/zenodo.14277609 (18 zip files, 9.7 GB)
  Licence    CC BY 4.0
  Paper      https://doi.org/10.1038/s41597-025-06223-x

Johns Hopkins (JHH, "DeepAPL"): external test, never used for training
  Patients   106: 34 with acute promyelocytic leukemia (APL), 72 with other AML
  Images     25,724 JPG files
  Source     https://github.com/sidhomj/DeepAPL, folder Data
  Licence    none. The LICENSE file of that repository is a copyright line of
             The Johns Hopkins University and grants no rights. This repository
             therefore contains no image and no label file from it. Ask the
             authors before you redistribute any of it.
  Paper      Sidhom et al. 2021, https://doi.org/10.1038/s41698-021-00179-y


3. MODELS
---------

Model               Source (Hugging Face)                      Licence
DINOv2-Base         facebook/dinov2-base                       Apache-2.0
DinoBloom-S/B/L/G   1aurent/vit_{small,base,large,giant}_      Apache-2.0
                    patch14_224.dinobloom
GenBloom-V, -G      MarrLab/GenBloom, code on                  Apache-2.0
                    github.com/marrlab/GenBloom
DinoBloom-B cell    MarrLab/DinoBloom_hemato_embeddings        Apache-2.0
embeddings

The original DinoBloom weights are on Zenodo under CC BY 4.0
(https://doi.org/10.5281/zenodo.10908163). The files above are a conversion of
them for the timm library.

tools/download_data.py pins every model to the revision used for the paper and
checks the SHA-256 of the weights. This matters: the four DinoBloom
repositories received a new commit on 23 November 2026, after our runs. It
changes one preprocessing hint ("crop_mode") that our scripts do not read, and
leaves the weights as they were.


4. DOWNLOAD
-----------

Run these in the repository folder with the Python environment active.

a) AML-Hehr. Open the Kaggle page above and press Download. You get archive.zip
   (3.4 GB). Then:

     python tools/download_data.py aml-hehr --zip ~/Downloads/archive.zip

b) Everything else:

     python tools/download_data.py mll23 jhh models genbloom

c) Check the result:

     python tools/check_setup.py

Disk space: 5.1 GB AML-Hehr, 9.9 GB MLL23 (plus 9.7 GB for its zip files, which
can be deleted afterwards), 0.5 GB Johns Hopkins, 2.2 GB GenBloom, and 6.5 GB
model weights in the Hugging Face cache. The experiments write another 17 GB.


5. FOLDER LAYOUT THE SCRIPTS EXPECT
-----------------------------------

archive/aml_data/<class>/<patient>/image_<n>.tif
archive/mll23/<class>/<class>/<class>_<n>.TIF
external/DeepAPL/Data/master.csv
external/DeepAPL/Data/All/Patient_<nn>/...
external/GenBloom/
external/genbloom_checkpoints/checkpoints/genbloom_v/genbloom_v.pth
external/genbloom_checkpoints/checkpoints/genbloom_g/genbloom_g_fold<0-4>.pth
external/genbloom_embeddings/patient_embeddings/aml_hehr/<patient>.h5
external/genbloom_embeddings/patient_embeddings/apl_aml/Patient_<nn>.h5

If your data are somewhere else, link the two folders before you start
run_all.sh:

  ln -s /path/to/your/archive archive
  ln -s /path/to/your/external external

or pass the locations to the single scripts with --aml-dir, --mll23-dir,
--jhh-root, --genbloom-repo, --genbloom-checkpoints or --released-dir. Every
script lists its options with --help.
