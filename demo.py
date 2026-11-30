"""Small, portable entry point; core network and loss are unchanged."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

IMPLEMENTATION = 'query_dynamic_exact_v1_exp_decay'

def metrics(tp, fp, fn, tn):
    def ratio(a, b, empty=0.): return a / b if b else empty
    ci = ratio(tp, tp + fp + fn, 1.)
    return dict(precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                F1=ratio(2*tp,2*tp+fp+fn,1.), crack_IoU=ci,
                mIoU_micro=(ci+ratio(tn,tn+fp+fn,1.))/2)

def run(args):
    import copy
    import random
    import time
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from datasets.crack_dataset import CrackDataset
    from models import build_model
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Training at 512 requires an NVIDIA GPU and a matching CUDA toolkit (nvcc).')
    if args.size < 32 or args.size % 32:
        raise SystemExit('--size must be a positive multiple of 32, at least 32')
    if args.device == 'cpu' and args.size > 64:
        raise SystemExit('CPU reference is for tiny smoke checks only: use --size 64. Normal experiments use CUDA at 512.')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    options=SimpleNamespace(device=args.device,BCELoss_ratio=.25,DiceLoss_ratio=.75,
        dataset_path=str(Path(args.data).resolve()) if args.data else '',load_width=args.size,load_height=args.size,
        phase='train',batch_size=1,Norm_Type='GN')
    model, criterion=build_model(options);model.to(args.device)
    def loader(phase, shuffle=False):
        opts=copy.deepcopy(options);opts.phase=phase
        dataset=CrackDataset(opts)
        if not len(dataset):raise ValueError('No paired data in '+str(Path(args.data)/f'{phase}_img'))
        return DataLoader(dataset,batch_size=1,shuffle=shuffle,num_workers=0)
    @torch.no_grad()
    def evaluate(dl):
        model.eval();counts=np.zeros(4,dtype=np.int64);individual=[]
        for batch in dl:
            pred=model(batch['image'].to(args.device)).sigmoid()>=.5
            truth=batch['label'].to(args.device)>0.5
            c=[int((pred&truth).sum()),int((pred&~truth).sum()),int((~pred&truth).sum()),int((~pred&~truth).sum())]
            counts+=c;individual.append(metrics(*c)['mIoU_micro'])
        result=metrics(*map(int,counts));result.update(mIoU_image_mean=float(np.mean(individual)),images=len(individual),threshold=.5)
        return result
    def load_checkpoint():
        ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        if ckpt.get('implementation')!=IMPLEMENTATION:raise ValueError('Expected a checkpoint from this experimental implementation')
        model.load_state_dict(ckpt['model'],strict=True);model.eval()
        return ckpt
    if args.command=='train':
        if args.epochs<1:raise ValueError('--epochs must be >= 1')
        output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
        train,val,test=loader('train',True),loader('val'),loader('test')
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
        from mmengine.optim.scheduler.lr_scheduler import PolyLR
        scheduler=PolyLR(optimizer,eta_min=1e-6,begin=0,end=args.epochs)
        best=-float('inf');started=time.perf_counter()
        (output/'config.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
        for epoch in range(args.epochs):
            model.train();losses=[]
            for batch in train:
                optimizer.zero_grad(set_to_none=True)
                loss=criterion(model(batch['image'].to(args.device)),batch['label'].float().to(args.device))
                if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
                loss.backward();optimizer.step();losses.append(float(loss.detach()))
            scheduler.step();validation=evaluate(val)
            record=dict(epoch=epoch,train_loss=float(np.mean(losses)),validation=validation,lr=optimizer.param_groups[0]['lr'])
            with (output/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
            ckpt=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),lr_scheduler=scheduler.state_dict(),
                epoch=epoch,args=options,validation=validation,implementation=IMPLEMENTATION)
            torch.save(ckpt,output/'checkpoint_last.pth')
            if validation['mIoU_image_mean']>best:
                best=validation['mIoU_image_mean'];torch.save(ckpt,output/'checkpoint_best.pth')
            print(json.dumps(record),flush=True)
        ckpt=torch.load(output/'checkpoint_best.pth',map_location='cpu',weights_only=False)
        model.load_state_dict(ckpt['model'],strict=True)
        purpose='small framework smoke test; not a benchmark reproduction' if (Path(args.data)/'sample_manifest.json').exists() else 'custom explicit-split experiment; not the historical benchmark run'
        final=dict(purpose=purpose,implementation=IMPLEMENTATION,
            best_epoch=ckpt['epoch'],validation=ckpt['validation'],test=evaluate(test),total_seconds=time.perf_counter()-started)
        (output/'final.json').write_text(json.dumps(final,indent=2),encoding='utf-8');print(json.dumps(final),flush=True)
    elif args.command=='evaluate':
        load_checkpoint();result=evaluate(loader('test'));print(json.dumps(result,indent=2))
        if args.output:
            target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    else:
        import cv2
        from PIL import Image
        load_checkpoint()
        original=Image.open(args.image).convert('RGB');rgb=np.array(original)
        small=cv2.resize(rgb,(args.size,args.size),interpolation=cv2.INTER_CUBIC)
        tensor=torch.from_numpy(small.transpose(2,0,1).copy()).float()[None]/255
        tensor=(tensor-.5)/.5
        with torch.no_grad():prob=model(tensor.to(args.device)).sigmoid()[0,0].cpu().numpy()
        mask=Image.fromarray((prob>=.5).astype(np.uint8)*255).resize(original.size,Image.Resampling.NEAREST)
        output=Path(args.output);output.mkdir(parents=True,exist_ok=False);mask.save(output/'mask.png')
        overlay=np.array(original).astype(float);selected=np.array(mask)>0
        overlay[selected]=overlay[selected]*.5+np.array([255,0,0])*.5
        Image.fromarray(overlay.astype(np.uint8)).save(output/'overlay.png')
        (output/'prediction.json').write_text(json.dumps(dict(checkpoint=Path(args.checkpoint).name,threshold=.5,size=args.size,ground_truth=None),indent=2),encoding='utf-8')
        print('Saved mask.png and overlay.png to',output)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ['train','evaluate','predict']:
        s=sub.add_parser(name);s.add_argument('--device',choices=['cuda','cpu'],default='cuda')
        s.add_argument('--size',type=int,default=512);s.add_argument('--seed',type=int,default=42)
        s.add_argument('--data',required=name!='predict')
        s.add_argument('--output',required=name!='evaluate')
        if name!='train':s.add_argument('--checkpoint',required=True)
        if name=='predict':s.add_argument('--image',required=True)
        if name=='train':
            s.add_argument('--epochs',type=int,default=1);s.add_argument('--lr',type=float,default=5e-4)
    run(p.parse_args())
if __name__=='__main__':main()
