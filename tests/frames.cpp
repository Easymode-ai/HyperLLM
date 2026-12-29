// frames.exe <seconds> : time between frames of the Windows desktop while something else runs.
// Every window, the monitor app included, is drawn through the same compositor.
#include <windows.h>
#include <dwmapi.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#pragma comment(lib,"dwmapi.lib")
int main(int c,char** v){
 const double seconds=c>1?atof(v[1]):10;LARGE_INTEGER f,a,b,t0;QueryPerformanceFrequency(&f);std::vector<double> d;
 DwmFlush();QueryPerformanceCounter(&a);t0=a;
 do{DwmFlush();QueryPerformanceCounter(&b);d.push_back((b.QuadPart-a.QuadPart)*1000./f.QuadPart);a=b;}while((a.QuadPart-t0.QuadPart)/double(f.QuadPart)<seconds);
 std::sort(d.begin(),d.end());auto q=[&](double p){return d[size_t(p*(d.size()-1))];};int slow=0;for(double x:d)slow+=x>50;
 printf("%zu frames, median %.1f ms, 99%% %.1f ms, worst %.0f ms, over 50 ms: %d\n",d.size(),q(.5),q(.99),d.back(),slow);
}
