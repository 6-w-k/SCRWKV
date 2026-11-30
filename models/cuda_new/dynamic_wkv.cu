#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <vector>

// One thread per output/query/channel. Softmax is evaluated stably.
template <typename S> __global__ void forward_kernel(
    int64_t N, int T, int C, const S* w, const S* u, const S* k,
    const S* v, S* y, S* logz) {
    int64_t q = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (q >= N) return;
    int c=q%C, t=(q/C)%T;
    int64_t base=(q/(int64_t(T)*C))*T*C+c;
    S m=k[q]+u[c];
    for(int i=0;i<T;++i) {
        if(i==t) continue;
        S score=k[base+int64_t(i)*C]-S(abs(t-i)-1)*w[q];
        m=score>m?score:m;
    }
    S denominator=0, numerator=0;
    for(int i=0;i<T;++i) {
        int64_t p=base+int64_t(i)*C;
        S score=i==t?k[p]+u[c]:k[p]-S(abs(t-i)-1)*w[q];
        S weight=exp(score-m);
        denominator+=weight; numerator+=weight*v[p];
    }
    y[q]=numerator/denominator;
    logz[q]=m+log(denominator);
}

// w is query-specific: no scatter/atomics and no first-token special case.
template <typename S> __global__ void decay_backward_kernel(
    int64_t N,int T,int C,const S* w,const S* u,const S* k,const S* v,
    const S* y,const S* logz,const S* gy,S* gw,S* gu) {
    int64_t q=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(q>=N) return;
    int c=q%C,t=(q/C)%T;
    int64_t base=(q/(int64_t(T)*C))*T*C+c;
    S sum=0;
    for(int i=0;i<T;++i) {
        int64_t p=base+int64_t(i)*C;
        if(i==t) continue;
        S distance=S(abs(t-i)-1);
        S probability=exp(k[p]-distance*w[q]-logz[q]);
        sum-=distance*gy[q]*probability*(v[p]-y[q]);
    }
    gw[q]=sum;
    gu[q]=gy[q]*exp(k[q]+u[c]-logz[q])*(v[q]-y[q]);
}

// Each source i sums over all queries t, including other batch-local positions.
template <typename S> __global__ void kv_backward_kernel(
    int64_t N,int T,int C,const S* w,const S* u,const S* k,const S* v,
    const S* y,const S* logz,const S* gy,S* gk,S* gv) {
    int64_t p=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(p>=N) return;
    int c=p%C,i=(p/C)%T;
    int64_t base=(p/(int64_t(T)*C))*T*C+c;
    S sk=0,sv=0;
    for(int t=0;t<T;++t) {
        int64_t q=base+int64_t(t)*C;
        S score=t==i?k[p]+u[c]:k[p]-S(abs(t-i)-1)*w[q];
        S factor=gy[q]*exp(score-logz[q]);
        sk+=factor*(v[p]-y[q]); sv+=factor;
    }
    gk[p]=sk; gv[p]=sv;
}

void validate(torch::Tensor w,torch::Tensor u,torch::Tensor k,torch::Tensor v) {
    TORCH_CHECK(k.is_cuda() && k.dim()==3 && k.numel()>0,"k must be nonempty CUDA [B,T,C]");
    TORCH_CHECK(w.sizes()==k.sizes() && v.sizes()==k.sizes(),"w,k,v shape mismatch");
    TORCH_CHECK(u.dim()==1 && u.size(0)==k.size(2),"u shape mismatch");
    for(auto x:{w,u,k,v}) {
        TORCH_CHECK(x.device()==k.device() && x.scalar_type()==k.scalar_type(),"device/dtype mismatch");
        TORCH_CHECK(x.is_contiguous(),"contiguous inputs required");
    }
}
std::vector<torch::Tensor> forward(torch::Tensor w,torch::Tensor u,torch::Tensor k,torch::Tensor v) {
    validate(w,u,k,v);
    c10::cuda::CUDAGuard guard(k.device());
    auto y=torch::empty_like(k),logz=torch::empty_like(k);
    int64_t n=k.numel(); int threads=128; int blocks=(n+threads-1)/threads;
    auto stream=at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(k.scalar_type(),"dynamic_wkv_forward",[&] {
        forward_kernel<scalar_t><<<blocks,threads,0,stream>>>(n,k.size(1),k.size(2),
            w.data_ptr<scalar_t>(),u.data_ptr<scalar_t>(),k.data_ptr<scalar_t>(),v.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),logz.data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y,logz};
}
std::vector<torch::Tensor> backward(torch::Tensor w,torch::Tensor u,torch::Tensor k,torch::Tensor v,
    torch::Tensor y,torch::Tensor logz,torch::Tensor gy) {
    validate(w,u,k,v);
    for(auto x:{y,logz,gy}) {
        TORCH_CHECK(x.sizes()==k.sizes() && x.device()==k.device() &&
            x.scalar_type()==k.scalar_type() && x.is_contiguous(),"invalid saved/output gradient tensor");
    }
    c10::cuda::CUDAGuard guard(k.device());
    auto gw=torch::empty_like(w),gu=torch::empty_like(k),gk=torch::empty_like(k),gv=torch::empty_like(v);
    int64_t n=k.numel();int threads=128;int blocks=(n+threads-1)/threads;
    auto stream=at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(k.scalar_type(),"dynamic_wkv_backward",[&] {
        decay_backward_kernel<scalar_t><<<blocks,threads,0,stream>>>(n,k.size(1),k.size(2),
            w.data_ptr<scalar_t>(),u.data_ptr<scalar_t>(),k.data_ptr<scalar_t>(),v.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),logz.data_ptr<scalar_t>(),gy.data_ptr<scalar_t>(),gw.data_ptr<scalar_t>(),gu.data_ptr<scalar_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        kv_backward_kernel<scalar_t><<<blocks,threads,0,stream>>>(n,k.size(1),k.size(2),
            w.data_ptr<scalar_t>(),u.data_ptr<scalar_t>(),k.data_ptr<scalar_t>(),v.data_ptr<scalar_t>(),
            y.data_ptr<scalar_t>(),logz.data_ptr<scalar_t>(),gy.data_ptr<scalar_t>(),gk.data_ptr<scalar_t>(),gv.data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gw,gu,gk,gv};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("forward",&forward);m.def("backward",&backward);
}
