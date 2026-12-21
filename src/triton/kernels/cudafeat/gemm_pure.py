import triton
import triton.language as tl


@triton.jit(do_not_specialize=['ldb'])
def transpose_weight(B,Y,ldb,N:tl.constexpr,K:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    k=i//N;n=i%N
    v=tl.load(B+n*ldb+k,i<N*K,other=0.)
    tl.store(Y+i,v,i<N*K)


@triton.jit(do_not_specialize=['M','lda','ldb','ldc','alpha','beta'])
def gemm_specialized(A,B,C,M,lda,ldb,ldc,alpha,beta,
                     N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,
                     BK:tl.constexpr,GROUP:tl.constexpr,NN:tl.constexpr,EVEN_M:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM);nn=tl.cdiv(N,BN)
    first=(pid//(GROUP*nn))*GROUP
    size=tl.minimum(nm-first,GROUP)
    rm=(first+(pid%(GROUP*nn))%size)*BM+tl.arange(0,BM)
    rn=((pid%(GROUP*nn))//size)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),tl.float32)
    for start in range(tl.cdiv(K,BK)):
        k=start*BK+kk
        a=tl.load(A+rm[:,None]*lda+k[None,:],
                  (True if EVEN_M else rm[:,None]<M)&(True if K%BK==0 else k[None,:]<K),other=0.)
        if NN:
            bp=B+k[:,None]*ldb+rn[None,:]
        else:
            bp=B+rn[None,:]*ldb+k[:,None]
        b=tl.load(bp,(True if N%BN==0 else rn[None,:]<N)&(True if K%BK==0 else k[:,None]<K),other=0.)
        acc+=tl.dot(a,b,input_precision='ieee')
    mask=(True if EVEN_M else rm[:,None]<M)&(True if N%BN==0 else rn[None,:]<N)
    old=tl.load(C+rm[:,None]*ldc+rn[None,:],mask,other=0.)
    tl.store(C+rm[:,None]*ldc+rn[None,:],alpha*acc+beta*old,mask)
