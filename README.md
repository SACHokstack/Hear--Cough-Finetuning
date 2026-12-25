# HeAR-TB: TB Cough Screening with Google HeAR

**Domain-Aware Dual Heads Model**  
🏆 **2nd place, Agentic Workflow Prize** in the [Google MedGemma Impact Challenge](https://blog.google/innovation-and-ai/technology/health/med-gemma-impact-challenge/), as part of BigTB6.

This project uses Google's **HeAR** model (frozen) to detect tuberculosis from cough sounds.
### Demo
The live link for the project can be found here https://big-tb6.vercel.app/
The video demo can be found here https://youtu.be/ubBDRxCwaeE
The live working app can be found here https://big-tb6.vercel.app/

### What we did (the novel part)

Instead of training one model on all coughs, we made two separate "experts":

- One expert only learns from **natural coughs** (passive, everyday coughing)
- One expert only learns from **forced coughs** (when people are asked to cough hard)

Then we average their opinions for each patient.

This makes the model understand that natural and forced coughs sound different — and still gives one final TB risk score per person.

### Results (patient-level, repeated 5-fold CV)

| Metric            | Value              |
|-------------------|--------------------|
| Patient AUC       | **0.7476 ± 0.0932** |
| Sensitivity       | ~0.78–0.83         |
| Accuracy          | 0.728 ± 0.060      |

### Model
The final trained model can be found here https://huggingface.co/sach3v/Domain_aware_dual_head_HEar
### Dataset 
The model was trained on 27,343 coughs (passive and forced) from 123 patients. The dataset can be found here https://zenodo.org/records/10431329 (Sharma et al., "TBscreen: A Passive Cough Classifier for Tuberculosis Screening with a Controlled Dataset", Science Advances, 2024).

### Quick start (how to use it)

Both models are gated on Hugging Face. While logged in, accept the terms for [google/hear](https://huggingface.co/google/hear) and [the trained classifiers](https://huggingface.co/sach3v/Domain_aware_dual_head_HEar) first.

```bash
# 1. Clone the repo
git clone https://github.com/SACHokstack/Hear--Cough-Finetuning.git
cd Hear--Cough-Finetuning

# 2. Install requirements
pip install -r requirements.txt

# 3. Log in to Hugging Face
hf auth login

# 4. Score a cough recording (downloads both models on first run)
python demo.py path/to/cough.wav
```

Use a short clip of a single cough: the demo only reads the first 2 seconds. This is a research demo, not a medical device.

### Training

`domain_aware_dual_heads.py` runs the cross-validation and trains the final classifiers. It needs `ffmpeg`, the dataset in `data/`, HeAR saved in `hear_model/`, and passive cough embeddings (`passive_*.npy`), which this repo does not generate.
