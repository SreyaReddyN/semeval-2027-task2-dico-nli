# GCP versions of the two-stage notebooks

The GCP runs used the Colab notebooks in `../../notebooks/` with only the paths changed (no Drive mount). Every other line of code is identical.

| GCP notebook | Based on |
|---|---|
| `SemEval_2027_DeBERTa_v3_Base_Two_Stage_CE_JS_GCP.ipynb` | `../../notebooks/SemEval_2027_DeBERTa_v3_Base_Two_Stage_CE_JS_T4_Colab.ipynb` |
| `SemEval_2027_DeBERTa_v3_Base_CE_Control_Fixed_Checkpoint_GCP.ipynb` | `../../notebooks/SemEval_2027_DeBERTa_v3_Base_CE_Control_Fixed_Checkpoint_Colab.ipynb` |

Changes, in both notebooks:

```diff
-from google.colab import drive
-drive.mount('/content/drive')
-OUT = Path('/content/drive/MyDrive/DeBERTaV3Base_TwoStage_DiCoNLI')
+# (Colab Drive mount removed: outputs are written to ~/dico_runs on the GCP VM)
+OUT = Path.home()/'dico_runs'/'DeBERTaV3Base_TwoStage_DiCoNLI'
-ROOT = Path('/content/SemEval-2027-Task-2-DiCo-NLI')
+ROOT = Path.home()/'SemEval-2027-Task-2-DiCo-NLI'
```

Additionally, in the CE-control notebook only:

```diff
-LOCAL_BEST = Path('/content/ce_only_control_verified_best')
+LOCAL_BEST = Path.home()/'dico_runs'/'local_tmp'/'ce_only_control_verified_best'
```
