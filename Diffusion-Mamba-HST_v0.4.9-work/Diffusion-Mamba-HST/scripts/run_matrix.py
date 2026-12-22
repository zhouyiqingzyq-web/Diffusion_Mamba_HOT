"""Dry-run by default. Official manifests use independent per-epoch validation; legacy DEV supported."""
from pathlib import Path
import argparse,json,shlex,subprocess,sys
from lib.config import load
A=["A0","A1","A2","A3"]
B=["B1d","B1","B3d","B3","B4d","B4","B5d","B5","B6"]
H=["H0","H1","H2","H3"]
K=["K0","K1","K2","K3"]
KT=["KT0","KT1","KT2","KT3"]
KP=["KP0","KP1","KP2","KP3"]
KPA=["KT3","KP3","KP3_no_group_prompt","KP3_no_group_state","KP3_no_current","KP3_old_target","KP3_uniform"]
KPX=["KP3","KP3_gffn","KP3_spec","KP3_balanced","KP3_moe","KP3_sc"]
KR=["K0_refine","K1_refine"]
KB=["K"+v for v in B]+["KBPd","KBP"]
KJ=["K3_legacy_decoder","K3_raster","K3_no_local","K3_no_entropy","K3_no_time","K3_spec","K3_moe","K3_sc","K3_balanced"]
J=["H3_no_group","H3_no_sensor","H3_no_time","H3_no_multiscale","H3_shallow","H3_field","H3_moe","H3_legacy"]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True);p.add_argument("--config");p.add_argument("--out",required=True);p.add_argument("--stage",choices=["A","B","C","D","S","E","H","HB","J","K","KT","KP","KPA","KPX","KR","KB","KJ"],default="A");p.add_argument("--variants",nargs="+");p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2]);p.add_argument("--nfe",nargs="+",type=int,default=[1,2,4,8]);p.add_argument("--codec");p.add_argument("--prior-weights");p.add_argument("--device",default="cuda");p.add_argument("--backend",choices=["native","reference"],default="native");p.add_argument("--execute",action="store_true");p.add_argument("--breakdown",action="store_true");p.add_argument("--profile-bands",type=int);p.add_argument("--flops",action="store_true",help="partial torch profiler operator counts");p.add_argument("--eval-device");p.add_argument("--primary-nfe",type=int,default=4);p.add_argument("--epochs",type=int);p.add_argument("--batch-size",type=int);p.add_argument("--workers",type=int);p.add_argument("--synthetic",action="store_true");p.add_argument("--allow-same-device",action="store_true");a=p.parse_args()
    official=json.loads(Path(a.manifest).read_text()).get("protocol")=="training_validation"
    if official and not a.eval_device:raise ValueError("official matrix requires explicit --eval-device")
    if official and a.device=="cuda":raise ValueError("official matrix requires explicit CUDA index")
    py=sys.executable
    def call(cmd):
        print(shlex.join(cmd),flush=True)
        if a.execute:subprocess.run(cmd,check=True)
    for variant in a.variants or ({"A":A,"B":B,"H":H,"HB":["H"+x for x in B],"J":J,"K":K,"KT":KT,"KP":KP,"KPA":KPA,"KPX":KPX,"KR":KR,"KB":KB,"KJ":KJ,"C":["C_add","C_concat","C_film","C_cross","C_token"],"D":[f"D{i}" for i in range(8)],"S":["S_raster","S_zigzag","S_forward"],"E":["E_x0","E_eps","E_v","E_flow"]}[a.stage]):
        full=load(a.config,variant);c=full["model"]
        for seed in a.seeds:
            run=Path(a.out)/variant/f"seed_{seed}"
            train=[py,"-m","tracking.train","--manifest",a.manifest,"--variant",variant,"--out",str(run),"--seed",str(seed),"--device",a.device,"--backend",a.backend]
            if a.config:train+=["--config",a.config]
            if c["object"]=="latent":
                if not a.codec:raise ValueError("B3 requires --codec fitted on training manifest (or select variants without B3)")
                train+=["--codec",a.codec]
            if c.get("rgb_prior"):
                if not a.prior_weights: raise ValueError("prior variant requires --prior-weights")
                train+=["--prior-weights",a.prior_weights]
            direct=c["mode"] not in ("diffusion","refine")
            ns=[1] if direct else a.nfe
            if c["mode"]=="refine":ns=[n for n in ns if n<=c["refine_steps"]]
            if not ns:raise ValueError("no NFE within trained refinement budget")
            if official:
                if full["train"].get("sampling")!="uniform":raise ValueError("official matrix prohibits replacement-based balanced sampling; specify eligible variants")
                primary=1 if direct else a.primary_nfe
                if c["mode"]=="refine" and primary>c["refine_steps"]:raise ValueError("primary NFE exceeds trained refinement budget")
                epochs=a.epochs or full["train"]["epochs"]
                train=[py,"-m","scripts.train_and_watch","--manifest",a.manifest,"--variant",variant,"--out",str(run),"--seed",str(seed),"--train-device",a.device,"--eval-device",a.eval_device,"--backend",a.backend,
                       "--epochs",str(epochs),"--batch-size",str(a.batch_size or full["train"]["batch_size"]),"--workers",str(a.workers if a.workers is not None else full["train"]["workers"]),"--nfe",str(primary)]
                for key,val in (("config",a.config),("codec",a.codec if c["object"]=="latent" else None),("prior-weights",a.prior_weights if c.get("rgb_prior") else None)):
                    if val:train+=["--"+key,val]
                if a.synthetic:train+=["--synthetic"]
                if a.allow_same_device:train+=["--allow-same-device"]
                call(train)
                ck=run/"checkpoints"/f"epoch_{epochs:03}.pt"
                for n in sorted(set(ns+[primary])):
                    if n!=primary:
                        call([py,"-m","tracking.test","--manifest",a.manifest,"--checkpoint",str(ck),"--out",str(run/f"validation_nfe_{n}"),"--split","validation","--nfe",str(n),"--seed",str(seed),"--device",a.eval_device])
                    call([py,"-m","tracking.profile","--checkpoint",str(ck),"--out",str(run/f"profile_nfe_{n}.json"),"--nfe",str(n),"--device",a.eval_device]+(["--flops"] if a.flops else [])+(["--breakdown"] if a.breakdown else [])+(["--bands",str(a.profile_bands)] if a.profile_bands else []))
                continue
            call(train)
            for n in ns:
                call([py,"-m","tracking.test","--manifest",a.manifest,"--checkpoint",str(run/"last.pt"),"--out",str(run/f"dev_nfe_{n}"),"--split","dev","--nfe",str(n),"--seed",str(seed),"--device",a.device])
                call([py,"-m","tracking.profile","--checkpoint",str(run/"last.pt"),"--out",str(run/f"profile_nfe_{n}.json"),"--nfe",str(n),"--device",a.device]+(["--flops"] if a.flops else [])+(["--breakdown"] if a.breakdown else [])+(["--bands",str(a.profile_bands)] if a.profile_bands else []))
if __name__=="__main__":main()
