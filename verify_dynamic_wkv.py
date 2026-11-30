"""Run from repository root using the isolated SCRWKV environment."""
import argparse
import json
import time
import torch
from models.dynamic_wkv import dynamic_wkv, reference

def verify():
    torch.manual_seed(732)
    for dtype in (torch.float64, torch.float32):
        for b,t,c in ((1,1,3),(2,2,5),(2,17,7),(1,64,32),(2,33,64)):
            w=(torch.randn(b,t,c,device='cuda',dtype=dtype)*0.03).requires_grad_()
            u=torch.randn(c,device='cuda',dtype=dtype,requires_grad=True)
            k=torch.randn(b,t,c,device='cuda',dtype=dtype,requires_grad=True)
            v=torch.randn_like(k,requires_grad=True)
            inputs=(w,u,k,v)
            expected=reference(*inputs)
            actual=dynamic_wkv(*inputs)
            upstream=torch.randn_like(actual)
            grad_expected=torch.autograd.grad(expected,inputs,upstream,retain_graph=True)
            grad_actual=torch.autograd.grad(actual,inputs,upstream)
            tolerance=2e-9 if dtype==torch.float64 else 5e-5
            torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
            errors=[]
            for got,want in zip(grad_actual,grad_expected):
                torch.testing.assert_close(got,want,atol=tolerance,rtol=tolerance)
                errors.append(float((got-want).abs().max()))
            if t>2:
                assert bool((grad_actual[0][:,1:,:].abs().sum(dim=2)>0).all())
            print('REFERENCE_PASS',str(dtype),(b,t,c),'forward_error',float((actual-expected).abs().max()),'gradient_errors',errors,flush=True)
    xs=[(torch.randn(1,3,2,device='cuda',dtype=torch.float64)*0.1).requires_grad_(),
        torch.randn(2,device='cuda',dtype=torch.float64,requires_grad=True),
        torch.randn(1,3,2,device='cuda',dtype=torch.float64,requires_grad=True),
        torch.randn(1,3,2,device='cuda',dtype=torch.float64,requires_grad=True)]
    assert torch.autograd.gradcheck(dynamic_wkv,tuple(xs),atol=1e-5,rtol=1e-4)
    print('FINITE_DIFFERENCE_GRADCHECK_PASS',flush=True)
    w=torch.full((2,17,7),0.02,device='cuda');u=torch.randn(7,device='cuda')
    k=torch.randn_like(w);v=torch.randn_like(w)
    before=dynamic_wkv(w,u,k,v)
    changed=w.clone();changed[1,8,:]+=0.05
    after=dynamic_wkv(changed,u,k,v)
    torch.testing.assert_close(before[0],after[0],atol=0,rtol=0)
    torch.testing.assert_close(before[1,:8],after[1,:8],atol=0,rtol=0)
    assert float((before[1,8]-after[1,8]).abs().max())>1e-5
    print('NONFIRST_POSITION_AND_BATCH_ISOLATION_PASS',flush=True)
    # High-magnitude keys exercise log-sum-exp stabilization.
    large=reference(w,u,k*1000,v)
    stable=dynamic_wkv(w,u,k*1000,v)
    assert torch.isfinite(stable).all()
    torch.testing.assert_close(stable,large,atol=1e-4,rtol=1e-4)
    print('STABILITY_PASS',flush=True)

def benchmark(dataset_path):
    from main import get_args_parser
    from models import build_model
    from datasets import create_dataset
    args=get_args_parser().parse_args([])
    args.dataset_path=dataset_path
    args.phase='train';args.batch_size=1;args.num_threads=0
    torch.manual_seed(42)
    model,criterion=build_model(args)
    model.cuda().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    batch=next(iter(create_dataset(args)))
    x=batch['image'].cuda();target=batch['label'].cuda().float()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    prediction=model(x)
    torch.cuda.synchronize();forward_seconds=time.perf_counter()-started
    loss=criterion(prediction,target)
    assert torch.isfinite(loss)
    loss.backward()
    nonzero=[]
    for name,p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(),name
        if 'dynamic_w_conv.weight' in name:
            assert p.grad is not None,name
            # Stochastic-depth paths may legitimately have zero gradient for
            # this batch. Tensor-level tests above verify every decay position.
            if p.grad.abs().sum()>0:
                nonzero.append(name)
    assert nonzero, 'No dynamic-decay projection received a gradient'
    optimizer.step();torch.cuda.synchronize()
    result={'real_image':batch['A_paths'],'shape':list(prediction.shape),'loss':float(loss.detach()),
            'forward_seconds':forward_seconds,'step_seconds':time.perf_counter()-started,
            'peak_MiB':torch.cuda.max_memory_allocated()/1024**2,'dynamic_projections_with_gradients':nonzero}
    print('FULL_MODEL_BENCHMARK',json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--dataset-path',default='sample_data/DeepCrack')
    args=parser.parse_args()
    verify()
    if args.benchmark:benchmark(args.dataset_path)
