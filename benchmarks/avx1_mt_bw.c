#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>
#include <immintrin.h>
#include <sched.h>

#define CHUNK_MB 64
#define REPS     20
#define MAXT     256
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}

static float *bufs[MAXT];
static volatile float g_sink = 0.f;   /* volatile: prevents loop elimination */
static double bws[MAXT];
static int nthreads, numa_bind;

static void stream_read(const float *a,long n){
    __m128 v0=_mm_setzero_ps(),v1=_mm_setzero_ps(),v2=_mm_setzero_ps(),v3=_mm_setzero_ps();
    for(long i=0;i<n;i+=16){
        v0=_mm_add_ps(v0,_mm_load_ps(a+i));
        v1=_mm_add_ps(v1,_mm_load_ps(a+i+4));
        v2=_mm_add_ps(v2,_mm_load_ps(a+i+8));
        v3=_mm_add_ps(v3,_mm_load_ps(a+i+12));
    }
    __m128 v=_mm_add_ps(_mm_add_ps(v0,v1),_mm_add_ps(v2,v3));
    float tmp[4] __attribute__((aligned(16))); _mm_store_ps(tmp,v);
    g_sink = tmp[0]+tmp[1]+tmp[2]+tmp[3];   /* volatile store -> work cannot be elided */
}

static void* worker(void *arg){
    long tid=(long)arg;
    if(numa_bind){ cpu_set_t set; CPU_ZERO(&set);
        int base=(tid<nthreads/2)?0:10; CPU_SET(base+(int)(tid%10),&set);
        pthread_setaffinity_np(pthread_self(),sizeof(set),&set); }
    long n=CHUNK_MB*1024*1024/(long)sizeof(float);
    double best=1e9;
    for(int r=0;r<REPS;r++){ double t=now(); stream_read(bufs[tid],n);
        double d=now()-t; if(d>0 && d<best) best=d; }
    bws[tid]=(double)n*sizeof(float)/best/1e9;
    return NULL;
}

int main(int argc,char**argv){
    nthreads=(argc>1)?atoi(argv[1]):40; numa_bind=(argc>2)?atoi(argv[2]):0;
    if(nthreads>MAXT)nthreads=MAXT;
    long n=CHUNK_MB*1024*1024/(long)sizeof(float);
    for(int i=0;i<nthreads;i++){ bufs[i]=aligned_alloc(64,(size_t)n*sizeof(float));
        for(long j=0;j<n;j++) bufs[i][j]=1.0f; }
    pthread_t th[MAXT];
    for(long i=0;i<nthreads;i++) pthread_create(&th[i],NULL,worker,(void*)i);
    for(int i=0;i<nthreads;i++) pthread_join(th[i],NULL);
    double total=0,mn=1e9; for(int i=0;i<nthreads;i++){total+=bws[i]; if(bws[i]<mn)mn=bws[i];}
    printf("threads=%-4d bind=%d  aggregate=%7.2f GB/s   per-thread avg=%6.2f  min=%6.2f\n",
           nthreads,numa_bind,total,total/nthreads,mn);
    return 0;
}
