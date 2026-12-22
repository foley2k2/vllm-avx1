#include <stdio.h>
#include <time.h>
#include <immintrin.h>
#include <stdlib.h>
#define N (1<<24)  /* 64MB working set -> exceeds L3, measures DRAM */
static float a[N] __attribute__((aligned(64)));
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}

/* streaming read: SSE 8-way unrolled (AVX1-safe) */
static void k_stream(float*out){
  __m128 v0=_mm_setzero_ps(),v1=_mm_setzero_ps(),v2=_mm_setzero_ps(),v3=_mm_setzero_ps();
  for(int i=0;i<N;i+=16){
    v0=_mm_add_ps(v0,_mm_load_ps(a+i));
    v1=_mm_add_ps(v1,_mm_load_ps(a+i+4));
    v2=_mm_add_ps(v2,_mm_load_ps(a+i+8));
    v3=_mm_add_ps(v3,_mm_load_ps(a+i+12));
  }
  __m128 v=_mm_add_ps(_mm_add_ps(v0,v1),_mm_add_ps(v2,v3));
  __attribute__((aligned(16))) float t[4];_mm_store_ps(t,v);
  *out=t[0]+t[1]+t[2]+t[3];
}
int main(void){
  for(int i=0;i<N;i++)a[i]=1.0f;
  float o; const int R=40; double best=1e9;
  for(int r=0;r<R;r++){double t=now();k_stream(&o);double d=now()-t;if(d<best)best=d;}
  double bytes=(double)N*sizeof(float);
  printf("working set : %.1f MB\n",bytes/1048576.0);
  printf("time        : %.3f ms\n",best*1e3);
  printf("read BW     : %.2f GB/s (SSE 8-way unrolled, AVX1-safe)\n",bytes/best/1e9);
  printf("sink=%g\n",o);
  return 0;
}
