"""Local, centralized, and FedAvg experiments for N-BaIoT."""
from __future__ import annotations
import argparse, json, time, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import flwr

from ae_core import (Autoencoder, StandardScaler, TrainingConfig, load_split,
                     train_autoencoder, reconstruction_scores, calibrate_threshold,
                     classification_metrics, set_seed)


def history_plot(history, path, title):
    plt.figure(figsize=(8,5)); plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="benign validation")
    plt.xlabel("epoch"); plt.ylabel("MSE"); plt.title(title); plt.legend(); plt.grid(alpha=.2)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def score_plot(scores, y, path, title):
    bins=np.histogram(np.concatenate([scores[y==0],scores[y==1]]),bins=60)[1]
    plt.figure(figsize=(8,5)); plt.hist(scores[y==0],bins=bins,density=True,alpha=.55,label="benign")
    plt.hist(scores[y==1],bins=bins,density=True,alpha=.55,label="attack")
    plt.xlabel("reconstruction error"); plt.ylabel("density"); plt.title(title)
    plt.legend(); plt.grid(alpha=.2); plt.tight_layout(); plt.savefig(path,dpi=150); plt.close()


def save_curves(metrics, out_dir, prefix):
    if "roc_curve" not in metrics: return
    roc=metrics["roc_curve"]
    plt.figure(figsize=(5,5)); plt.plot(roc["fpr"],roc["tpr"],label=f"AUC={metrics['roc_auc']:.4f}")
    plt.plot([0,1],[0,1],"k--",alpha=.5); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend()
    plt.tight_layout(); plt.savefig(out_dir/f"{prefix}_roc.png",dpi=150); plt.close()
    pr=metrics["pr_curve"]
    plt.figure(figsize=(5,5)); plt.plot(pr["recall"],pr["precision"],label=f"AP={metrics['pr_auc']:.4f}")
    plt.xlabel("recall"); plt.ylabel("precision"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir/f"{prefix}_pr.png",dpi=150); plt.close()


def arrays(model):
    return {key:value.detach().cpu().numpy().astype(np.float32)
            for key,value in model.state_dict().items()}


def set_arrays(model, values):
    model_keys=set(model.state_dict().keys())
    update_keys=set(values.keys())
    if model_keys != update_keys:
        raise RuntimeError(f"FedAvg parameter-key mismatch: missing={sorted(model_keys-update_keys)}, unexpected={sorted(update_keys-model_keys)}")
    state={}
    for key, tensor in model.state_dict().items():
        value=np.asarray(values[key],dtype=np.float32)
        if value.shape != tuple(tensor.shape):
            raise RuntimeError(f"FedAvg shape mismatch for {key}: got {value.shape}, expected {tuple(tensor.shape)}")
        if not np.isfinite(value).all():
            raise RuntimeError(f"FedAvg produced non-finite values for {key}")
        state[key]=torch.from_numpy(value)
    result=model.load_state_dict(state,strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Strict state_dict load failed: missing={result.missing_keys}, unexpected={result.unexpected_keys}")


def preflight_splits(processed_dir):
    missing=[]
    for company in ("company_a","company_b"):
        for split in ("train","val","test"):
            path=processed_dir/f"{company}_{split}.csv"
            if not path.exists(): missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing required split files: "+", ".join(missing)+
                                ". Run python scripts/prepare_fast_raw.py before training.")

    for company in ("company_a","company_b"):
        frames={split:pd.read_csv(processed_dir/f"{company}_{split}.csv") for split in ("train","val","test")}
        feature_names=[c for c in frames["train"].columns if c not in {"label","attack_category","_source_file","_source_row"}]
        for left in ("train","val","test"):
            for right in ("train","val","test"):
                if left>=right: continue
                lh=set(pd.util.hash_pandas_object(frames[left][feature_names],index=False).astype("uint64"))
                rh=set(pd.util.hash_pandas_object(frames[right][feature_names],index=False).astype("uint64"))
                overlap=len(lh&rh)
                if overlap:
                    raise RuntimeError(f"Leakage preflight failed: {overlap} exact feature-vector overlaps between {company} {left}/{right}")


def load_data(processed_dir):
    preflight_splits(processed_dir)
    manifest_path=processed_dir/"dataset_manifest.json"
    if not manifest_path.exists(): raise FileNotFoundError("Run prepare_data.py first")
    manifest=json.loads(manifest_path.read_text())
    features=manifest["companies"]["company_a"]["feature_names"]
    clients={}
    for company in ("company_a","company_b"):
        tx,ty,_=load_split(str(processed_dir/f"{company}_train.csv"),features)
        vx,vy,vdf=load_split(str(processed_dir/f"{company}_val.csv"),features)
        xx,xy,xdf=load_split(str(processed_dir/f"{company}_test.csv"),features)
        if not np.all(ty==0): raise ValueError(f"attack in training data: {company}")
        clients[company]={"train_x":tx,"train_y":ty,"val_x":vx,"val_y":vy,"val_df":vdf,
                          "test_x":xx,"test_y":xy,"test_df":xdf}
    return manifest,features,clients


def train_local(features,clients,cfg,out_dir,prefix):
    models,scalers,thresholds,histories={}, {}, {}, {}
    for company,data in clients.items():
        scaler=StandardScaler().fit(data["train_x"]); train=scaler.transform(data["train_x"])
        val=scaler.transform(data["val_x"])
        model=Autoencoder(len(features),cfg.hidden_dim,cfg.latent_dim)
        trained=train_autoencoder(model,train,val[data["val_y"]==0],cfg); model=trained["model"]
        val_scores=reconstruction_scores(model,val)
        thresholds[company]=calibrate_threshold(data["val_y"],val_scores,"f1")
        models[company]=model; scalers[company]=scaler; histories[company]=trained["history"]
        history_plot(trained["history"],out_dir/f"{prefix}_{company}_loss.png",f"{company} local")
        torch.save(model.state_dict(),out_dir/f"{prefix}_{company}.pt")
    py=np.concatenate([clients[c]["val_y"] for c in clients])
    ps=np.concatenate([reconstruction_scores(models[c],scalers[c].transform(clients[c]["val_x"])) for c in clients])
    thresholds["_global"]=calibrate_threshold(py,ps,"f1")
    return models,scalers,thresholds,histories


def train_central(features,clients,cfg,out_dir,prefix):
    pooled=np.concatenate([clients[c]["train_x"] for c in clients])
    scaler=StandardScaler().fit(pooled); train=scaler.transform(pooled)
    benign=np.concatenate([scaler.transform(clients[c]["val_x"])[clients[c]["val_y"]==0] for c in clients])
    model=Autoencoder(len(features),cfg.hidden_dim,cfg.latent_dim)
    trained=train_autoencoder(model,train,benign,cfg); model=trained["model"]
    thresholds={}
    for c in clients:
        scores=reconstruction_scores(model,scaler.transform(clients[c]["val_x"]))
        thresholds[c]=calibrate_threshold(clients[c]["val_y"],scores,"f1")
    py=np.concatenate([clients[c]["val_y"] for c in clients])
    ps=np.concatenate([reconstruction_scores(model,scaler.transform(clients[c]["val_x"])) for c in clients])
    thresholds["_global"]=calibrate_threshold(py,ps,"f1")
    history_plot(trained["history"],out_dir/f"{prefix}_loss.png","centralized")
    torch.save(model.state_dict(),out_dir/f"{prefix}.pt")
    return model,scaler,thresholds,trained


class FlowerFedAvgClient:
    """Flower NumPyClient-compatible in-process client; only parameters and metrics cross the boundary."""
    def __init__(self,cid,model,train_x,val_x,val_y,cfg,local_epochs):
        self.cid=cid; self.model=copy.deepcopy(model); self.train_x=train_x
        self.val_x=val_x; self.val_y=val_y; self.cfg=cfg; self.local_epochs=local_epochs
    def get_parameters(self): return arrays(self.model)
    def fit(self,parameters):
        set_arrays(self.model,parameters)
        cfg=TrainingConfig(seed=self.cfg.seed,hidden_dim=self.cfg.hidden_dim,latent_dim=self.cfg.latent_dim,
                           learning_rate=self.cfg.learning_rate,weight_decay=self.cfg.weight_decay,
                           batch_size=self.cfg.batch_size,epochs=self.local_epochs,patience=self.cfg.patience)
        trained=train_autoencoder(self.model,self.train_x,self.val_x[self.val_y==0],cfg)
        self.model=trained["model"]
        return arrays(self.model),len(self.train_x),trained["history"]


def train_federated(features,clients,cfg,rounds,local_epochs,out_dir,prefix,scaler_mode="shared"):
    set_seed(cfg.seed)
    if scaler_mode=="shared":
        pooled=np.concatenate([clients[c]["train_x"] for c in clients])
        scalers={c:StandardScaler().fit(pooled) for c in clients}
    else:
        scalers={c:StandardScaler().fit(clients[c]["train_x"]) for c in clients}
    scaled={c:(scalers[c].transform(clients[c]["train_x"]),scalers[c].transform(clients[c]["val_x"]),clients[c]["val_y"])
             for c in clients}
    global_model=Autoencoder(len(features),cfg.hidden_dim,cfg.latent_dim); global_arrays=arrays(global_model)
    round_metrics={}; start=time.perf_counter()
    for rid in range(1,rounds+1):
        results=[]
        for c in clients:
            tx,vx,vy=scaled[c]
            client=FlowerFedAvgClient(c,global_model,tx,vx,vy,cfg,local_epochs)
            ca,n,h=client.fit(global_arrays); results.append((ca,n,h))
        total=sum(n for _,n,_ in results)
        global_arrays={key:sum(ca[key]*n for ca,n,_ in results)/total
                       for key in results[0][0].keys()}
        set_arrays(global_model,global_arrays)
        round_metrics[str(rid)]={"participating_clients":len(clients),
                                 "mean_client_train_loss":float(np.mean([h["train_loss"][-1] for _,_,h in results])),
                                 "failures":0}
    duration=time.perf_counter()-start
    torch.save(global_model.state_dict(),out_dir/f"{prefix}.pt")
    thresholds={}
    for c in clients:
        scores=reconstruction_scores(global_model,scalers[c].transform(clients[c]["val_x"]))
        thresholds[c]=calibrate_threshold(clients[c]["val_y"],scores,"f1")
    py=np.concatenate([clients[c]["val_y"] for c in clients])
    ps=np.concatenate([reconstruction_scores(global_model,scalers[c].transform(clients[c]["val_x"])) for c in clients])
    thresholds["_global"]=calibrate_threshold(py,ps,"f1")
    info={"training_seconds":duration,"rounds":rounds,"local_epochs":local_epochs,
          "participation":len(clients),"round_metrics":round_metrics,"scaler_mode":scaler_mode,
          "flower_strategy":"FedAvg","flower_version":getattr(flwr,"__version__","unknown"),
          "raw_data_exchanged":False}
    return global_model,scalers,thresholds,info


def evaluate(model,scaler,data,threshold,out_dir,prefix):
    scores=reconstruction_scores(model,scaler.transform(data["test_x"])); pred=(scores>=threshold).astype(np.int64)
    metrics=classification_metrics(data["test_y"],pred,scores)
    score_plot(scores,data["test_y"],out_dir/f"{prefix}_errors.png",prefix); save_curves(metrics,out_dir,prefix)
    categories={}
    for category in sorted(data["test_df"]["attack_category"].dropna().unique()):
        if category=="benign": continue
        mask=data["test_df"]["attack_category"].eq(category).to_numpy()
        if mask.sum(): categories[str(category)]=classification_metrics(data["test_y"][mask],pred[mask],scores[mask])
    return metrics|{"per_attack_category":categories}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--processed-dir",type=Path,default=Path("data/processed"))
    parser.add_argument("--output-dir",type=Path,default=Path("experiments")); parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=30); parser.add_argument("--rounds",type=int,default=5); args=parser.parse_args()
    manifest,features,clients=load_data(args.processed_dir); stamp=time.strftime("%Y%m%d-%H%M%S")
    exp=args.output_dir/f"run-{stamp}-seed-{args.seed}"; exp.mkdir(parents=True,exist_ok=True)
    configs=[TrainingConfig(seed=args.seed,epochs=args.epochs),
             TrainingConfig(seed=args.seed,hidden_dim=128,latent_dim=32,learning_rate=5e-4,
                            weight_decay=1e-4,batch_size=128,epochs=min(args.epochs+10,40),patience=7)]
    local_runs=[]; central_runs=[]
    for i,cfg in enumerate(configs):
        d=exp/f"candidate_{i}"; d.mkdir(parents=True)
        lm,ls,lt,lh=train_local(features,clients,cfg,d,"local")
        lf=np.mean([lt[c]["validation_metrics"]["f1"] for c in ("company_a","company_b")]); local_runs.append((lf,i,cfg,lm,ls,lt))
        cm,cs,ct,ch=train_central(features,clients,cfg,d,"central")
        cf=np.mean([ct[c]["validation_metrics"]["f1"] for c in ("company_a","company_b")]); central_runs.append((cf,i,cfg,cm,cs,ct))
    fed_runs=[]
    for i,(ep,cfg) in enumerate([(1,TrainingConfig(seed=args.seed,epochs=1)),
                                  (2,TrainingConfig(seed=args.seed,hidden_dim=128,latent_dim=32,learning_rate=5e-4,
                                                    weight_decay=1e-4,batch_size=128,epochs=2,patience=3))]):
        d=exp/f"federated_candidate_{i}"; d.mkdir(parents=True)
        fm,fs,ft,fi=train_federated(features,clients,cfg,args.rounds,ep,d,"federated")
        ff=np.mean([ft[c]["validation_metrics"]["f1"] for c in ("company_a","company_b")]); fed_runs.append((ff,i,cfg,fm,fs,ft,fi))
    bl=max(local_runs,key=lambda r:r[0]); bc=max(central_runs,key=lambda r:r[0]); bf=max(fed_runs,key=lambda r:r[0])
    _,li,lc,lm,ls,lt=bl; _,ci,cc,cm,cs,ct=bc; _,fi,fc,fm,fs,ft,fiinfo=bf
    report={"experiment_id":exp.name,"timestamp":stamp,"seed":args.seed,"dataset_manifest":manifest,
            "feature_count":len(features),"selection":{"local_f1":[r[0] for r in local_runs],
            "central_f1":[r[0] for r in central_runs],"federated_f1":[r[0] for r in fed_runs]},
            "models":{"local":{"candidate":li,"config":lc.__dict__},"central":{"candidate":ci,"config":cc.__dict__},
                       "federated":{"candidate":fi,"config":fc.__dict__,"flower":fiinfo}},"test_results":{}}
    rows=[]
    for c in ("company_a","company_b"):
        data=clients[c]
        methods={"local_only":evaluate(lm[c],ls[c],data,lt[c]["threshold"],exp,f"local_{c}"),
                 "centralized":evaluate(cm,cs,data,ct[c]["threshold"],exp,f"centralized_{c}"),
                 "federated_fedavg":evaluate(fm,fs[c],data,ft[c]["threshold"],exp,f"federated_{c}")}
        report["test_results"][c]={}
        for method,metrics in methods.items():
            report["test_results"][c][method]=metrics
            row={"company":c,"method":method}
            for key in ("accuracy","precision","recall","f1","specificity","false_positive_rate","false_negative_rate","balanced_accuracy","roc_auc","pr_auc"):
                row[key]=metrics.get(key)
            rows.append(row)
    pd.DataFrame(rows).to_csv(exp/"comparative_metrics.csv",index=False)
    (exp/"experiment_report.json").write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps(report,indent=2,default=str)); print("Experiment directory:",exp)

if __name__=="__main__": main()
