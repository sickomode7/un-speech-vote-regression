"""Fine-tune roberta-base as a scalar regressor; validation selects checkpoint."""
import json
import argparse
import numpy as np
from datasets import Dataset
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from common import ROOT, load_panel, metrics, country_mean

MODEL_NAME = "FacebookAI/roberta-base"
MAX_LENGTH = 384

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--eval-only",action="store_true"); parser.add_argument("--checkpoint",default=None); opts=parser.parse_args()
    d=load_panel(); train=d[d.split.eq("train")].copy(); val=d[d.split.eq("validation")].copy(); test=d[d.split.eq("test")].copy()
    tokenizer=AutoTokenizer.from_pretrained(opts.checkpoint if opts.eval_only and opts.checkpoint else MODEL_NAME)
    def dataset(frame):
        ds=Dataset.from_dict({"text":frame.text.tolist(),"labels":frame.alignment.astype(float).tolist()})
        ds=ds.map(lambda x: tokenizer(x["text"], truncation=True, max_length=MAX_LENGTH), batched=True, remove_columns=["text"])
        return ds
    train_ds,val_ds,test_ds=dataset(train),dataset(val),dataset(test)
    model_source=opts.checkpoint if opts.eval_only and opts.checkpoint else MODEL_NAME
    model=AutoModelForSequenceClassification.from_pretrained(model_source, num_labels=1, problem_type="regression")
    args=TrainingArguments(output_dir=str(ROOT/"results"/"roberta_checkpoints"), eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, num_train_epochs=4, learning_rate=2e-5, per_device_train_batch_size=4,
        per_device_eval_batch_size=8, gradient_accumulation_steps=4, weight_decay=0.01, warmup_ratio=0.06, fp16=torch.cuda.is_available(),
        logging_strategy="epoch", save_total_limit=1, seed=17, report_to="none")
    trainer=Trainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,processing_class=tokenizer)
    if not opts.eval_only: trainer.train()
    results={"model":MODEL_NAME,"max_length":MAX_LENGTH,"epochs":4,"learning_rate":2e-5,"seed":17,"split":{"train":"1-60","validation":"61-68","test_planned":"69-77","test_observed":"69-74 (vote source ends at session 74)"},"baseline":{},"roberta":{}}
    for name, frame, ds in [("validation",val,val_ds),("test",test,test_ds)]:
        pred=trainer.predict(ds).predictions.reshape(-1)
        pred=np.clip(pred,0,1)
        results["roberta"][name]=metrics(frame.alignment.to_numpy(),pred)
        results["baseline"][name]=metrics(frame.alignment.to_numpy(),country_mean(train,frame))
    results["roberta"]["test"]["rho_gain_vs_country_mean"] = results["roberta"]["test"]["spearman_rho"] - results["baseline"]["test"]["spearman_rho"]
    trainer.save_model(str(ROOT/"results"/"roberta_best")); tokenizer.save_pretrained(str(ROOT/"results"/"roberta_best"))
    with open(ROOT/"results"/"roberta_metrics.json","w") as f: json.dump(results,f,indent=2,allow_nan=True)
    print(json.dumps(results,indent=2,allow_nan=True))
if __name__ == "__main__": main()
