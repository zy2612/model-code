#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NEW350 grouped-source reproduction launcher: one entry and one A3 mother.

model=all executes A1 Pure U-Net 60 epochs, A2 RGBR 60 epochs,
A3 RGBR+AGCS 60 epochs with Oct20 paper loss monitoring,
then A4 freezes the BEST A3 checkpoint and fits/calibrates CCBR Gate.

The A2 model is the original RGBR geometry-primary model; A3 adds APR-DSPR.
Grouping filenames never changes which modules each ablation uses.
There is no second A3/mother training for A4.

Scientific model/loss/calibration bodies are preserved from verified Oct20 code.
This is an organizational and orchestration change, NOT a byte-identical
replay of Oct20 A4's independent-mother training protocol.

Historical data SHA are enforced; changed image bytes invalidate exact reproduction.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
EXPECTED_TRAIN_SHA="a2d910eea8c3266e4859080acd6b6d671d14ccd3291334ab73ac06e8ac827b55"
EXPECTED_VAL_SHA="7017664533f13588ab00c5600a3ab712daf7ea8f7ccff8554b66902cc582ed8b"
EXPECTED_INIT_SHA="fa6e2b04d6c433108e5b18c01982205e4d8bc0c84fec3c95f781bc34889a18ab"

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def ids_sha(xs):return hashlib.sha256('\n'.join(xs).encode('utf-8')).hexdigest()

def read_ids(name):return [s.strip() for s in (HERE/name).read_text(encoding='utf-8-sig').splitlines() if s.strip()]

def check_local_source_bytes():
    report=json.loads((HERE/'PROVENANCE_SHA256.json').read_text(encoding='utf-8'))
    for name,info in report['components'].items():
        p=HERE/name
        if not p.is_file() or file_sha(p)!=info['output_sha256']:
            raise RuntimeError('Local integrated source changed: '+str(p))
    if file_sha(HERE/'brc_sair_shared_init_seed3407.pth')!=EXPECTED_INIT_SHA:
        raise RuntimeError('Original shared initialization SHA mismatch')
    print('[SOURCE PASS] All integrated component bytes and original shared initialization verified.',flush=True)

def list_data_files(directory):
    out={}
    for p in directory.iterdir():
        if p.suffix.lower() not in ('.png','.jpg','.jpeg','.tif','.tiff','.bmp') or not p.is_file():continue
        k=p.stem.casefold()
        if k in out:raise RuntimeError(f'Ambiguous filename IDs: {out[k]} and {p}')
        out[k]=p
    return out

def verify_historical_data(root):
    m=json.loads((HERE/'fixed_split_new350_manifest.json').read_text(encoding='utf-8'))
    tr=read_ids('fixed_train_ids_280_new350.txt');va=read_ids('fixed_val_ids_70_new350.txt')
    if (len(tr),len(va))!=(280,70) or len(set(tr+va))!=350 or set(tr)&set(va):
        raise RuntimeError('NEW350 split membership invalid')
    if (ids_sha(tr),ids_sha(va))!=(EXPECTED_TRAIN_SHA,EXPECTED_VAL_SHA):
        raise RuntimeError('NEW350 split ordering SHA mismatch')
    if (m['train_ids'],m['val_ids'])!=(tr,va):
        raise RuntimeError('Fixed manifest ID order mismatch')
    if len(m['paired_records'])!=350:raise RuntimeError('Original manifest not 350 pairs')
    xdir=root/'images';ydir=root/'masks'
    if not xdir.is_dir() or not ydir.is_dir():raise FileNotFoundError('Expected D:/MTLUnet/images and masks')
    images=list_data_files(xdir);masks=list_data_files(ydir)
    rows=[]
    for i,r in enumerate(m['paired_records'],1):
        name=str(r['id']).casefold()
        if name not in images or name not in masks:
            raise RuntimeError('Original data ID missing: '+str(r['id']))
        ip,mp=images[name],masks[name]
        if ip.name!=Path(r['image'].replace('\\','/')).name or mp.name!=Path(r['mask'].replace('\\','/')).name:
            raise RuntimeError('Historical file basename/extension differs: '+str(r['id']))
        ih,mh=file_sha(ip),file_sha(mp)
        if (ih,mh)!=(r['image_sha256'],r['mask_sha256']):
            raise RuntimeError('HISTORICAL DATA BYTE MISMATCH at ID '+str(r['id'])+
                               '. Restore 2026-10-20 images/masks before exact reproduction. '
                               'This program will not train on a silently modified dataset.')
        rows.append((r['id'],ip,mp,ih,mh))
        if i%100==0:print(f'[DATA SHA] {i}/350',flush=True)
    print('[DATA PASS] Original 350 pairs; fixed Train280/Val70; matching Oct20 bytes.',flush=True)
    return rows,tr,va

def copy_or_link(src,target):
    # Historical run used hard links where possible, with copied-file fallback.
    try: os.link(src,target)
    except OSError:shutil.copy2(src,target)

def make_workspace(dest,rows,tr,va):
    ws=dest/'NEW350_WORKSPACE'
    ws.mkdir(parents=True,exist_ok=False)
    (ws/'images').mkdir();(ws/'masks').mkdir()
    for _,im,ma,ih,mh in rows:
        ti=ws/'images'/im.name;tm=ws/'masks'/ma.name
        copy_or_link(im,ti);copy_or_link(ma,tm)
        if file_sha(ti)!=ih or file_sha(tm)!=mh:
            raise RuntimeError('Staged data mismatch: '+str(im.name))
    for fn in ['fixed_train_ids_280_new350.txt','fixed_val_ids_70_new350.txt','fixed_split_new350_manifest.json']:
        shutil.copy2(HERE/fn,ws/fn)
    copy_or_link(HERE/'brc_sair_shared_init_seed3407.pth',ws/'brc_sair_shared_init_seed3407.pth')
    return ws

@contextlib.contextmanager
def argv_of(args):
    old=sys.argv[:]
    sys.argv=[str(x) for x in args]
    try:yield
    finally:sys.argv=old

class _TeeStdout:
    def __init__(self, terminal, logfile):self.terminal=terminal;self.logfile=logfile
    def write(self, text):
        self.terminal.write(text);self.logfile.write(text)
    def flush(self):
        self.terminal.flush();self.logfile.flush()
    def isatty(self):return self.terminal.isatty()
    def fileno(self):return self.terminal.fileno()

@contextlib.contextmanager
def save_stdout(path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    old=sys.stdout
    with p.open('w',encoding='utf-8',newline='\n') as f:
        sys.stdout=_TeeStdout(old,f)
        try:yield
        finally:sys.stdout=old

def modules():
    # Two physical grouped files preserve four distinct internal namespaces.
    # No path-based dynamic loader or other training-script subprocesses.
    from brc_geometry import brc, geometry
    from rgbr_agcs import rgbr, agcs
    import ccbr, pure_unet
    return brc,geometry,rgbr,agcs,ccbr,pure_unet

def create_args(kind,ws,mods):
    brc,geo,rgbr,agcs,ccbr,pure=mods
    if kind=='rgbr':
        with argv_of(['rgbr']):a=rgbr.parse_args()
        a.root=str(ws);a.run_until=60;a.core_ep1_tolerance=1.0
        a.shared_initial_state=str(ws/'brc_sair_shared_init_seed3407.pth')
        a.parent_source=str(HERE/'brc_geometry.py');a.base_source=str(HERE/'brc_geometry.py')
    elif kind=='agcs':
        with argv_of(['agcs']):a=agcs.parse_args()
        a.root=str(ws);a.run_until=60;a.core_ep1_tolerance=1.0
        a.shared_initial_state=str(ws/'brc_sair_shared_init_seed3407.pth')
        a.gp_source=str(HERE/'rgbr_agcs.py');a.parent_source=str(HERE/'brc_geometry.py');a.base_source=str(HERE/'brc_geometry.py')
    elif kind=='gate':
        with argv_of(['ccbr']):a=ccbr.parse_args()
        a.root=str(ws)
        a.apr_source=str(HERE/'rgbr_agcs.py');a.gp_source=str(HERE/'rgbr_agcs.py')
        a.parent_source=str(HERE/'brc_geometry.py');a.base_source=str(HERE/'brc_geometry.py')
    else:raise ValueError(kind)
    return a

def new_run(before,folder,prefix):
    after=[p for p in folder.glob(prefix+'*') if p.is_dir() and str(p.resolve()) not in before]
    if len(after)!=1:raise RuntimeError('Expected exactly one newly created run: '+str(after))
    return after[0]

def model_run_folders(ws,prefix):
    return {str(p.resolve()) for p in ws.glob(prefix) if p.is_dir()}

def run_a1(ws,mods):
    *_,pure=mods
    args=['pure_unet.py','--stage','full','--data_root',str(ws),
          '--fixed_train_ids_path',str(ws/'fixed_train_ids_280_new350.txt'),
          '--fixed_val_ids_path',str(ws/'fixed_val_ids_70_new350.txt'),
          '--shared_initial_state',str(ws/'brc_sair_shared_init_seed3407.pth'),
          '--epochs','60','--schedule_epochs','60','--warmup_epochs','3',
          '--batch_size','3','--num_workers','0','--seed','3407','--lr','2e-4',
          '--min_lr','1e-6','--weight_decay','3e-4','--grad_clip_norm','5.0',
          '--primary_threshold','0.45','--activation_checkpointing','--amp',
          '--output_dir',str(ws/'unet_pure_new296_full_runs')]
    print('[RUN A1] Exact pure U-Net main(), direct function call.',flush=True)
    with argv_of(args): pure.main()

def run_a2(ws,mods):
    base,parent,gp,*_=mods
    a=create_args('rgbr',ws,mods)
    print('[RUN A2] RGBR original run_formal(), no AGCS supervision.',flush=True)
    with save_stdout(ws/'A2_FULL60.train.log'):
        gp.run_formal(a,base,parent)

def run_agcs(ws,mods):
    base,parent,gp,apr,*_=mods
    a=create_args('agcs',ws,mods)
    previous=model_run_folders(ws,'unet_brc_geometry_primary_apr_dspr_runs/apr_dspr_full60_*')
    print('[RUN A3] RGBR + AGCS, 60 epochs, paper Train/Val Loss monitoring.',flush=True)
    # Preserve the original Oct20 real-smoke and training computation.
    with save_stdout(ws/'A3_FULL60.train.log'):
        apr.real_smoke(a,gp,parent,base)
        apr.run_formal(a,gp,parent,base)
    mother=new_run(previous,ws/'unet_brc_geometry_primary_apr_dspr_runs','apr_dspr_full60_')
    ckpt=mother/'best_ari_model.pth'
    if not ckpt.is_file():raise FileNotFoundError('A3 best checkpoint missing: '+str(ckpt))
    verify_60_loss_csv(mother/'paper_epoch_losses.csv')
    return mother

def run_gate(ws,mods,mother):
    base,parent,gp,apr,gate,_pure=mods
    ckpt=mother/'best_ari_model.pth'
    if not ckpt.is_file():raise FileNotFoundError(ckpt)
    payload=torch.load(ckpt,map_location='cpu',weights_only=False)
    gate.EXPECTED_APR_BEST=float(payload['best'])
    gate.EXPECTED_APR_BEST_EPOCH=int(payload['best_epoch'])
    a=create_args('gate',ws,mods)
    a.apr_checkpoint=str(ckpt)
    gate.locked_guard(a)
    print('[RUN A4] Frozen A3 best checkpoint only; Gate Fit224/Cal56, 18 epochs, Val70.',flush=True)
    with save_stdout(ws/'Gate.preflight.log'):
        gate.preflight(a,apr,gp,parent,base)
    before=model_run_folders(ws,'apr_frozen_conditional_gate_runs/frozen_gate_*')
    with save_stdout(ws/'Gate.fit224_cal56_val70.log'):
        gate.main_run(a,apr,gp,parent,base)
    return new_run(before,ws/'apr_frozen_conditional_gate_runs','frozen_gate_')



# === OCT20 EXACT CURVE GENERATION FUNCTIONS ===

def verify_60_loss_csv(path):
    if not path.is_file():raise FileNotFoundError('Monitoring loss CSV missing: '+str(path))
    with path.open('r',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=60 or [int(r['epoch']) for r in rows]!=list(range(1,61)):
        raise RuntimeError('Monitoring CSV does not contain exactly Ep1..60')
    for r in rows:
        if int(r['train_samples'])!=280 or int(r['val_samples'])!=70:
            raise RuntimeError('Wrong training/validation monitored sample count at epoch '+r['epoch'])
    return rows

def make_plots(suite,mother_dir,gate_log=None):
    # Plotting occurs only AFTER optimizer and Gate processes completed.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    csvpath=mother_dir/'paper_epoch_losses.csv'
    rows=verify_60_loss_csv(csvpath)
    epochs=[int(x['epoch']) for x in rows]
    tr=[float(x['train_loss']) for x in rows]
    va=[float(x['val_loss']) for x in rows]
    ar=[float(x['val_final_ari']) for x in rows]
    dst=suite/'PAPER_CURVES'
    dst.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.linewidth':.9,
                         'savefig.dpi':300})
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    ax.plot(epochs,tr,lw=1.7,label='Training loss')
    ax.plot(epochs,va,lw=1.7,label='Validation loss')
    ax.set_xlabel('Epoch');ax.set_ylabel('BCE + Soft Dice loss')
    ax.set_xlim(1,60);ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
    ax.legend(loc='upper right',frameon=False)
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(dst/'A3_train_validation_loss.png',dpi=400,bbox_inches='tight')
    fig.savefig(dst/'A3_train_validation_loss.svg',bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    ax.plot(epochs,ar,lw=1.8,label='Validation Boundary ARI')
    ax.set_xlabel('Epoch');ax.set_ylabel('Boundary ARI');ax.set_xlim(1,60)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(dst/'A3_val_boundary_ARI.png',dpi=400,bbox_inches='tight')
    fig.savefig(dst/'A3_val_boundary_ARI.svg',bbox_inches='tight')
    plt.close(fig)
    if gate_log and Path(gate_log).is_file():
        s=Path(gate_log).read_text(encoding='utf-8',errors='replace').replace('\r','\n')
        vals={}
        for m in re.finditer(r'\[GATE FIT\]\s*Ep(\d{1,2})/18\s*L=([0-9.]+)',s):
            vals[int(m.group(1))]=float(m.group(2))
        if vals:
            fig,ax=plt.subplots(figsize=(6.7,4.2))
            ax.plot(sorted(vals),[vals[k] for k in sorted(vals)],marker='o',ms=3,lw=1.5)
            ax.set_xlabel('Gate fit epoch');ax.set_ylabel('Gate training loss (BCE)')
            ax.set_xlim(1,18)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            fig.tight_layout();fig.savefig(dst/'Gate_fit_loss_recorded_epochs.png',dpi=400,bbox_inches='tight')
            plt.close(fig)
    shutil.copy2(csvpath,dst/'A3_epoch_losses.csv')
    (dst/'curve_definition.txt').write_text(
        'A3 mother loss=mean over individual images of BCEWithLogits(final seg_logits,GT)+soft Dice(final seg_logits,GT).\n'
        'Train measured on augmented training minibatches during optimizer updates; Val measured\n'
        'on the immutable unaugmented Val70 by a separate read-only no-grad pass after each epoch.\n'
        'This is a matched monitoring objective, NOT the full Core+Geometry+DSPR+APR optimization loss,\n'
        'and not loss of the separately trained A4 Gate.\n',encoding='utf-8')
    print('[PAPER FIGURES] '+str(dst),flush=True)
    return dst



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',default=r'D:\MTLUnet',help='Path with original images and masks')
    parser.add_argument('--output-root',default=None,help='Separate experiment output root')
    parser.add_argument('--mode',choices=['self-test','dry-run','train','plot'],default='dry-run')
    parser.add_argument('--model',choices=['a1','a2','a3','a4','all'],default='all')
    parser.add_argument('--a3-run',default=None,help='Existing A3 apr_dspr_full60_* directory; required for standalone A4')
    parser.add_argument('--suite',default=None,help='Existing suite for plot mode')
    p=parser.parse_args()
    if p.model=='a4' and p.mode=='train' and not p.a3_run:
        parser.error('Standalone A4 only freezes an existing A3: supply --a3-run PATH. Use --model all for A1->A2->A3->A4.')
    check_local_source_bytes()
    mods=modules()
    base,parent,gp,apr,gate,pure=mods
    assert str(apr.VERSION)=='GEOMETRY-PRIMARY-APR-DSPR-FULL60-NEW350-FINAL-20260920'
    if p.mode=='self-test':
        # No dataset or optimizer here. Run the real original AGCS analytic test.
        apr.synthetic_self_test()
        print('[SELF-TEST PASS] Scientific component modules imported; APR-DSPR synthetic test passed.')
        return
    if p.mode=='plot':
        if not p.suite:raise ValueError('--suite required')
        suite=Path(p.suite)
        state=json.loads((suite/'run_report.json').read_text(encoding='utf-8'))
        make_plots(suite,Path(state['a3_run']),Path(state['workspace'])/'Gate.fit224_cal56_val70.log')
        return
    data_root=Path(p.data_root).resolve()
    rows,tr,va=verify_historical_data(data_root)
    print('[TRAIN CONTRACT] NEW350 Oct20 fixed; seed=3407, Train280/Val70; model='+p.model)
    if p.mode=='dry-run':
        print('[DRY-RUN PASS] No training started. Local modules are directly imported; no old source adapter.')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Original A2/A3/A4 training protocol requires CUDA. No CPU experiment substituted.')
    output_root=Path(p.output_root) if p.output_root else data_root/'NEW350_CLEAN_RUNS'
    output_root.mkdir(parents=True,exist_ok=True)
    suite=output_root/('run_'+p.model+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    suite.mkdir(exist_ok=False)
    state={'status':'prepared','mode':p.model,'root':str(data_root),'suite':str(suite),
           'scientific_source_sha':'see PROVENANCE_SHA256.json','seed':3407,'train':280,'val':70,
           'input_data_matched_oct20':True,'source_snapshot':str(HERE)}
    def save_state():
        (suite/'run_report.json').write_text(json.dumps(state,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    save_state()
    try:
        ws=make_workspace(suite,rows,tr,va);state['workspace']=str(ws);save_state()
        if p.model in ('a1','all'):
            print('[SEQUENCE 1/4] A1 Pure U-Net Full60',flush=True)
            run_a1(ws,mods);state['a1_complete']=True;save_state()
        if p.model in ('a2','all'):
            print('[SEQUENCE 2/4] A2 RGBR Full60',flush=True)
            run_a2(ws,mods);state['a2_complete']=True;save_state()
        mother=None
        if p.model in ('a3','all'):
            print('[SEQUENCE 3/4] A3 RGBR+AGCS Full60; Train/Val curve',flush=True)
            mother=run_agcs(ws,mods);state['a3_run']=str(mother);save_state()
        if p.model=='a4':
            # Standalone A4 performs NO mother training. It requires an A3 checkpoint.
            mother=Path(p.a3_run).resolve()
            state['a3_run']=str(mother);save_state()
            if not (mother/'best_ari_model.pth').is_file():
                raise FileNotFoundError('Cannot freeze A3: missing '+str(mother/'best_ari_model.pth'))
        if p.model in ('a4','all'):
            print('[SEQUENCE 4/4] A4 frozen A3 -> Gate Fit18 -> Cal56 -> Val70',flush=True)
            gate_run=run_gate(ws,mods,mother);state['gate_run']=str(gate_run)
            summ=json.loads((gate_run/'summary.json').read_text(encoding='utf-8'))
            state['gate_val70_ari']=float(summ['val']['arms']['Union']['BoundaryARI'])
            if (mother/'paper_epoch_losses.csv').is_file():
                make_plots(suite,mother,ws/"Gate.fit224_cal56_val70.log")
            else:
                print('[NOTE] A3 loss CSV absent in external run; no fabricated curves.',flush=True)
        state['status']='completed';save_state()
        print('[COMPLETE] '+str(suite),flush=True)
    except BaseException as e:
        import traceback
        state['status']='failed';state['error']=repr(e);state['traceback']=traceback.format_exc();save_state()
        raise

if __name__=='__main__': main()
