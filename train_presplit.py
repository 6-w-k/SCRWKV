"""TUT/CRACK500 experiments using the archive-supplied, audited splits."""
import argparse
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from datasets.crack_dataset import CrackDataset
from main import get_args_parser
from models import build_model

IMPLEMENTATION = 'query_dynamic_exact_v1_exp_decay'

def group_split(paths, seed, fraction=0.2):
    groups={}
    for i,path in enumerate(paths):
        # Keep same-stem numbered crop families together, e.g. IMG33-1/IMG33-2.
        stem=Path(path).stem
        prefix,sep,last=stem.rpartition('-')
        group=prefix if sep and last.isdigit() else stem
        groups.setdefault(group,[]).append(i)
    names=sorted(groups)
    if len(names)<2:raise ValueError('Need at least two independent training groups')
    random.Random(seed).shuffle(names)
    selected=[]
    for name in names[:-1]:
        selected.append(name)
        if sum(len(groups[n]) for n in selected)>=len(paths)*fraction:break
    selected=set(selected)
    val=[i for name in names if name in selected for i in groups[name]]
    train=[i for name in names if name not in selected for i in groups[name]]
    return train,val

def confusion_metrics(tp,fp,fn,tn):
    def ratio(a,b,empty=0.0):return a/b if b else empty
    crack_iou=ratio(tp,tp+fp+fn,1.0)
    background_iou=ratio(tn,tn+fp+fn,1.0)
    return {'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),
            'F1':ratio(2*tp,2*tp+fp+fn,1.0),'crack_IoU':crack_iou,
            'mIoU_micro':(crack_iou+background_iou)/2}

@torch.no_grad()
def evaluate(model,loader):
    model.eval();totals=np.zeros(4,dtype=np.int64);image_ious=[]
    for data in loader:
        logits=model(data['image'].cuda())
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite prediction')
        pred=logits.sigmoid()>=0.5
        gt=data['label'].cuda()>0.5
        counts=[int((pred & gt).sum()),int((pred & ~gt).sum()),
                int((~pred & gt).sum()),int((~pred & ~gt).sum())]
        totals+=counts
        image_ious.append(confusion_metrics(*counts)['mIoU_micro'])
    result=confusion_metrics(*map(int,totals))
    result.update(mIoU_image_mean=float(np.mean(image_ious)),images=len(image_ious),threshold=0.5)
    return result

def main():
    parser=argparse.ArgumentParser(parents=[get_args_parser()])
    parser.add_argument('--run_dir',required=True)
    args=parser.parse_args()
    run=Path(args.run_dir)
    run.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.batch_size=1;args.phase='train'
    dataset=CrackDataset(args)
    args_val=copy.deepcopy(args);args_val.phase='val'
    val_dataset=CrackDataset(args_val)
    train_indices=list(range(len(dataset)));val_indices=list(range(len(val_dataset)))
    args_test=copy.deepcopy(args);args_test.phase='test'
    test_dataset=CrackDataset(args_test)
    protocol_path=Path(args.dataset_path)/'dataset_manifest.json'
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if protocol['dataset'] not in ['TUT','CRACK500'] or protocol['seed']!=args.seed:
        raise ValueError('Unexpected dataset protocol or split seed')
    dataset_name=protocol['dataset']
    for phase,part in [('train',dataset),('val',val_dataset),('test',test_dataset)]:
        if set(map(lambda p:Path(p).stem,part.img_paths))!=set(protocol['splits'][phase]):
            raise ValueError('File list does not match protocol: '+phase)
    if protocol.get('enforce_group_disjoint',True):
        for a,b in [('train','val'),('train','test'),('val','test')]:
            if set(protocol['groups'][a]) & set(protocol['groups'][b]):
                raise ValueError('Source group leakage')
    manifest={'implementation':IMPLEMENTATION,'dataset':dataset_name,'seed':args.seed,
              'split_rule':protocol['split_rule'],'source_protocol':str(protocol_path),
              'archive_name_overlaps':protocol.get('archive_name_overlaps',{}),
              'source_groups':protocol['groups'],
              'train':[dataset.img_paths[i] for i in train_indices],
              'validation':[val_dataset.img_paths[i] for i in val_indices],
              'test':test_dataset.img_paths}
    (run/'split.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    loader_kwargs=dict(batch_size=1,num_workers=args.num_threads,pin_memory=True)
    train_dl=DataLoader(Subset(dataset,train_indices),shuffle=True,**loader_kwargs)
    val_dl=DataLoader(Subset(val_dataset,val_indices),shuffle=False,**loader_kwargs)
    test_dl=DataLoader(test_dataset,shuffle=False,**loader_kwargs)
    model,criterion=build_model(args);model.cuda()
    print('EXPERIMENT',json.dumps(dict(dataset=dataset_name,implementation=IMPLEMENTATION,
        seed=args.seed,epochs=args.epochs,lr=args.lr,weight_decay=args.weight_decay,
        BCE=args.BCELoss_ratio,Dice=args.DiceLoss_ratio,split_rule=protocol['split_rule'])),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    from mmengine.optim.scheduler.lr_scheduler import PolyLR
    scheduler=PolyLR(optimizer,eta_min=args.min_lr,begin=0,end=args.epochs)
    best=-float('inf');started=time.perf_counter()
    print('SPLIT_COUNTS',len(train_indices),len(val_indices),len(test_dataset),flush=True)
    print('ARCHIVE_NAME_OVERLAPS',json.dumps(protocol.get('archive_name_overlaps',{})),flush=True)
    for epoch in range(args.epochs):
        model.train();epoch_start=time.perf_counter();loss_sum=0.0
        for step,data in enumerate(train_dl,1):
            optimizer.zero_grad(set_to_none=True)
            logits=model(data['image'].cuda())
            loss=criterion(logits,data['label'].cuda().float())
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward();optimizer.step();loss_sum+=float(loss.detach())
            if step==1 or step%25==0 or step==len(train_dl):
                print('TRAIN_PROGRESS',json.dumps(dict(epoch=epoch,step=step,
                    total_steps=len(train_dl),loss=float(loss.detach()),
                    mean_loss=loss_sum/step,seconds=time.perf_counter()-epoch_start)),flush=True)
        scheduler.step()
        metrics=evaluate(model,val_dl)
        record=dict(epoch=epoch,train_loss=loss_sum/len(train_dl),validation=metrics,
                    seconds=time.perf_counter()-epoch_start,lr=optimizer.param_groups[0]['lr'])
        with (run/'metrics.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps(record)+'\n')
        improved=metrics['mIoU_image_mean']>best
        if improved:best=metrics['mIoU_image_mean']
        checkpoint=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        lr_scheduler=scheduler.state_dict(),epoch=epoch,args=args,
                        validation=metrics,implementation=IMPLEMENTATION,dataset=dataset_name)
        torch.save(checkpoint,run/'checkpoint_last.pth')
        if improved:torch.save(checkpoint,run/'checkpoint_best.pth')
        print('EPOCH',json.dumps(record),'best',best,flush=True)
    checkpoint=torch.load(run/'checkpoint_best.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'],strict=True)
    test_metrics=evaluate(model,test_dl)
    final=dict(implementation=IMPLEMENTATION,dataset=dataset_name,best_epoch=checkpoint['epoch'],
               validation=checkpoint['validation'],test=test_metrics,
               total_seconds=time.perf_counter()-started)
    (run/'final.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    print('FINAL',json.dumps(final),flush=True)

if __name__=='__main__':main()
