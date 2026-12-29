// Speed of the delta net kernel on its own, with its results and how far they are from a plain step-by-step calculation in double.
#include "../sweep.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace hyper;
template<class T> T* put(const std::vector<T>& h){T* p;cu(cudaMalloc(&p,h.size()*sizeof(T)));cu(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
template<class T> std::vector<T> get(const T* p,size_t n){std::vector<T> h(n);cu(cudaMemcpy(h.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return h;}
unsigned long long sumOf(const std::vector<float>& h){unsigned long long s=1469598103934665603ull;for(float f:h){unsigned v;memcpy(&v,&f,4);s=(s^v)*1099511628211ull;}return s;}
float noise(){return (rand()%20001-10000)*1e-4f;}
int main(int argc,char** argv){
 const int n=argc>1?atoi(argv[1]):512;srand(1);
 std::vector<float> x(size_t(n)*8192),al(n*32),be(n*32),bias(32),a(32),mem(32*16384);
 for(int t=0;t<n;t++)for(int g=0;g<32;g++){float s=0,*k=&x[size_t(t)*8192+128*g];for(int j=0;j<128;j++){k[j]=noise();s+=k[j]*k[j];}for(int j=0;j<128;j++)k[j]/=sqrtf(s);} // queries and keys have length 1
 for(size_t t=0;t<size_t(n);t++)for(int k=4096;k<8192;k++)x[t*8192+k]=noise();
 for(auto& v:al)v=noise()*2;for(auto& v:be)v=noise()*3;for(int h=0;h<32;h++){bias[h]=noise()-2;a[h]=-expf(noise());}for(auto& v:mem)v=noise()*.5f;
 float *dx=put(x),*da=put(al),*db=put(be),*dc=put(bias),*dd=put(a),*m=put(mem),*y=put(std::vector<float>(size_t(n)*4096));
 cudaEvent_t e,f;cudaEventCreate(&e);cudaEventCreate(&f);float best=1e9;
 for(int r=0;r<25;r++){cu(cudaMemcpy(m,mem.data(),mem.size()*4,cudaMemcpyHostToDevice));cu(cudaEventRecord(e));sweep<<<dim3(4,32),128>>>(dx,da,db,dc,dd,y,n,m);cu(cudaEventRecord(f));cu(cudaEventSynchronize(f));float t;cu(cudaEventElapsedTime(&t,e,f));best=std::min(best,t);}
 const auto o=get(y,size_t(n)*4096),s=get(m,mem.size());double worst=0,err=0,all=0;
 #pragma omp parallel for
 for(int h=0;h<32;h++){std::vector<double> S(16384);for(int k=0;k<16384;k++)S[k]=mem[h*16384+k];double er=0,al2=0;
  for(int t=0;t<n;t++){const float *p=&x[size_t(t)*8192],*q=p+128*(h&15),*k=p+2048+128*(h&15),*v=p+4096+128*h;const double u=double(al[32*t+h])+bias[h],d=exp(a[h]*log1p(exp(u))),b=1/(1+exp(-double(be[32*t+h])));
   std::vector<double> w(128);for(int c=0;c<128;c++){double z=0;for(int r=0;r<128;r++)z+=double(k[r])*S[r*128+c];w[c]=(v[c]-d*z)*b;}
   for(int r=0;r<128;r++)for(int c=0;c<128;c++)S[r*128+c]=d*S[r*128+c]+double(k[r])*w[c];
   for(int c=0;c<128;c++){double z=0;for(int r=0;r<128;r++)z+=double(q[r])*S[r*128+c];z*=.08838834765;const double g=o[size_t(t)*4096+128*h+c]-z;er+=g*g;al2+=z*z;}}
  for(int k=0;k<16384;k++){const double g=s[h*16384+k]-S[k];worst=std::max(worst,fabs(g));}
  #pragma omp critical
  {err+=er;all+=al2;}}
 cudaFuncAttributes at;cudaFuncGetAttributes(&at,(const void*)sweep);
 printf("%.3f ms, relative error %.2e, state off by at most %.2e, sums %016llx %016llx, registers %d, shared %zu\n",best,sqrt(err/all),worst,sumOf(o),sumOf(s),at.numRegs,at.sharedSizeBytes);
}
