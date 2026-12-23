# Phishing Email Detection Using TF-IDF, Bi-LSTM, and DistilBERT

## Project Description
Phishing emails trick people into giving away data or money. This project classifies an email
as legitimate or phishing and serves the models in a Streamlit web app.

**Dataset:** AVN Phishing Email Classification Dataset by AVN Bluefox (CC BY 4.0),
https://www.kaggle.com/datasets/avnbluefox/avn-phishing-email-classification-dataset
(59436 rows, 45367 after cleaning).

## Installation
    git clone https://github.com/USERNAME/phishing-email-detection-bilstm-distilbert
    cd phishing-email-detection-bilstm-distilbert
    pip install pdm
    pdm install
    pdm run streamlit run app.py

Without PDM: `pip install -r requirements.txt` then `streamlit run app.py`.

## Models
- **TF-IDF + Logistic Regression**: baseline on word and bigram weights.
- **Bi-LSTM**: trainable embedding, bidirectional LSTM, mean and max pooling.
- **DistilBERT**: fine-tuned pretrained transformer.
- **Ensemble**: weighted average, DistilBERT weight 0.50 (chosen on validation).

## Results (test set, 6806 emails)
| Model | accuracy | precision | recall | f1 | roc_auc | train_seconds |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.9874 | 0.9899 | 0.9821 | 0.9860 | 0.9991 | 56.3573 |
| Bi-LSTM | 0.9853 | 0.9853 | 0.9821 | 0.9837 | 0.9981 | 316.1073 |
| DistilBERT | 0.9940 | 0.9938 | 0.9929 | 0.9933 | 0.9997 | 447.5079 |
| Ensemble | 0.9928 | 0.9922 | 0.9919 | 0.9920 | 0.9996 | - |

![Comparison](assets/comparison.png)
![ROC](assets/roc.png)
![Bi-LSTM confusion matrix](assets/cm_bi-lstm.png)
![DistilBERT confusion matrix](assets/cm_distilbert.png)

Best deep learning model by F1: **DistilBERT**.

## Limitations
Older English emails, the positive class includes spam, and the classes come from different
sources, so real-world performance is likely lower.

## Live Demo
https://YOUR-APP.streamlit.app
