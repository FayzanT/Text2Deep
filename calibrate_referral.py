"""Select an illustrative human-referral threshold on validation data, then assess it on test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from predict import load_predictor
from train import DATA

if __name__=="__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("run",type=Path)
    a=parser.parse_args()
    torch.set_num_threads(2)
    _,predict=load_predictor(a.run)
    dealer=pd.read_csv(DATA/"dealer.csv")
    clinc=json.loads((DATA/"clinc.json").read_text())
    def scores(split):
        known=dealer[dealer.split==split].text.tolist()
        external=[text for text,_ in clinc["oos_"+split]]
        uncertainty=1-predict(known+external).max(1)
        return np.r_[np.zeros(len(known)),np.ones(len(external))],uncertainty
    labels,u=scores("val")
    fpr,tpr,thresholds=roc_curve(labels,u)
    # Maximize sensitivity + specificity on validation; earlier ROC points have smaller FPR.
    i=int(np.argmax((tpr-fpr)[1:])+1)
    threshold=float(thresholds[i])
    y_test,u_test=scores("test")
    referred=u_test>=threshold
    result=dict(uncertainty_threshold=threshold,criterion="validation Youden J",validation_id=int((labels==0).sum()),
                validation_oos=int(labels.sum()),test_oos_recall=float(referred[y_test==1].mean()),
                test_dealer_referral_rate=float(referred[y_test==0].mean()))
    (a.run/"referral.json").write_text(json.dumps(result,indent=2))
    print(result)
