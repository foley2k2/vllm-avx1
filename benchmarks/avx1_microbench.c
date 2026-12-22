#include <stdio.h>
#include <time.h>
#include <immintrin.h>
#define N (1<<20)
static float a[N] __attribute__((aligned(64)));
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}

/* scalar */
static void k_scalar(float*out){float s=0;for(int i=0;i<N;i++)s+=a[i];*out=s;}
/* SSE 4-way (AVX1-safe) */
static void k_sse(float*out){__m128 v=_mm_setzero_ps();
  for(int i=0;i<N;i+=4)v=_mm_add_ps(v,_mm_load_ps(a+i));
  __attribute__((aligned(16))) float tmp[4];_mm_store_ps(tmp,v);
  *out=tmp[0]+tmp[1]+tmp[2]+tmp[3];}
/* SSE 8-way unrolled (better ILP) */
static void k_sse8(float*out){__m128 v0=_mm_setzero_ps(),v1=_mm_setzero_ps();
  for(int i=0;i<N;i+=8){v0=_mm_add_ps(v0,_mm_load_ps(a+i));v1=_mm_add_ps(v1,_mm_load_ps(a+i+4));}
  __m128 v=_mm_add_ps(v0,v1);
  __attribute__((aligned(16))) float tmp[4];_mm_store_ps(tmp,v);
  *out=tmp[0]+tmp[1]+tmp[2]+tmp[3];}

static double bench(void(*fn)(float*),const char*name){
  float o; const int R=300; double best=1e9;
  for(int r=0;r<R;r++){double t=now();fn(&o);double d=now()-t;if(d<best)best=d;}
  printf("%-22s %8.4f ms   %6.2f M elem/ms\n",name,best*1e3,(N/1e6)/(best*1e-3));
  return best;
}
int main(void){
  for(int i=0;i<N;i++)a[i]=1.0f+i*1e-6f;
  double s=bench(k_scalar,"scalar (baseline)");
  double e=bench(k_sse,   "SSE 4-way");
  double e8=bench(k_sse8, "SSE 8-way unrolled");
  printf("\nSSE 4-way  speedup: %.2fx\n",s/e);
  printf("SSE 8-way  speedup: %.2fx\n",s/e8);
  return 0;
}
