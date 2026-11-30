"""Read-only inference of a saved checkpoint; may be used during training."""
import argparse
import copy
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from datasets.crack_dataset import CrackDataset
from models import build_model
from train_fixed import evaluate, IMPLEMENTATION

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    options=parser.parse_args()
    started=time.perf_counter()
    checkpoint=torch.load(options.checkpoint,map_location='cpu',weights_only=False)
    if checkpoint.get('implementation')!=IMPLEMENTATION:
        raise ValueError('This runner requires a checkpoint trained with the corrected operator')
    args=copy.deepcopy(checkpoint['args'])
    args.device='cuda';args.phase='test';args.batch_size=1
    model,_=build_model(args)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.cuda().eval()
    dataset=CrackDataset(args)
    loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=2,pin_memory=True)
    metrics=evaluate(model,loader)
    result=dict(checkpoint=options.checkpoint,implementation=IMPLEMENTATION,
                best_epoch_zero_based=checkpoint['epoch'],
                validation=checkpoint['validation'],test=metrics,
                elapsed_seconds=time.perf_counter()-started,
                purpose='user-requested interim test; not used to select or update training model')
    output=Path(options.output)
    with output.open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2)
    print('CHECKPOINT_TEST_RESULT',json.dumps(result),flush=True)

if __name__=='__main__':main()
