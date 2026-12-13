#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

// Same 273 local features and 29 analogue distances as the monthly Forecast model.
// Output is station-major to keep reads from the station history contiguous.
extern "C" void encode(const float* z,const uint8_t* valid,int N,int T,int first,int count,
                      _Float16* out,int threads) {
  auto compute=[&](int worker){
    const int history=2880;
    std::vector<double> prefix(history+count+1);
    std::vector<int> observed(history+count+1);
    std::vector<float> mean12(history+count);
    for(int n=worker;n<N;n+=threads){
      const float* base=z+static_cast<size_t>(n)*T+first-history;
      const auto* seen=valid+static_cast<size_t>(n)*T+first-history;
      prefix[0]=0;observed[0]=0;
      for(int j=0;j<history+count;j++){
        prefix[j+1]=prefix[j]+base[j];
        observed[j+1]=observed[j]+seen[j];
        if(j>=11)mean12[j]=(prefix[j+1]-prefix[j-11])/12.;
      }
      for(int b=0;b<count;b++){
        int t=history+b;
        const float* x=base+t;
        _Float16* f=out+(static_cast<size_t>(n)*count+b)*302;
        bool known=observed[t]-observed[t-8]==8;
        float distance[29],best=1e30f,bestw=1e30f;
        int good=0,weekly=0;
        for(int d=0;d<29;d++){
          int age=29-d,j=t-age*96;
          const float* p=base+j;
          bool ok=observed[j+4]-observed[j-8]==12;
          float cost=0;
          if(ok){
            for(int k=-8;k<0;k++){float v=x[k]-p[k];cost+=v*v;}
            cost*=.125f;
            best=std::min(best,cost);good++;
            if(age%7==0){bestw=std::min(bestw,cost);weekly++;}
          }
          distance[d]=ok?cost:-1;
          f[273+d]=ok&&known?std::min(100.f,cost):-1;
          int k=69+4*d;
          f[k]=p[-1];f[k+1]=p[0];f[k+2]=p[1];f[k+3]=p[0]-p[-1];
        }
        float sum[12]={},sim[12]={},ws[12]={},den=0,denw=0;
        for(int d=0;d<29;d++)if(distance[d]>=0){
          int age=29-d;const float* p=x-age*96-8;
          float a=std::exp((best-distance[d])/.04f);
          den+=a;
          for(int k=0;k<12;k++)sim[k]+=a*p[k];
          if(age%7==0){
            float w=std::exp((bestw-distance[d])/.08f);
            denw+=w;
            for(int k=0;k<12;k++){sum[k]+=p[k];ws[k]+=w*p[k];}
          }
        }
        for(int k=0;k<8;k++)f[k]=x[k-8];
        for(int k=0;k<12;k++){
          float w=weekly?sum[k]/weekly:x[std::min(-1,k-8)];
          f[k+8]=w;f[k+21]=good?sim[k]/den:w;f[k+33]=weekly?ws[k]/denw:w;
        }
        f[20]=f[29];
        for(int k=0;k<24;k++)f[45+k]=x[k-24];
        for(int group=0;group<7;group++)for(int k=0;k<8;k++){
          float acc=0;int days=0;
          for(int age=group?group:7;age<=30;age+=7){
            acc+=mean12[t-age*96+12*k+11];days++;
          }
          f[185+group*8+k]=acc/days;
        }
        for(int j=0;j<30;j++){
          int end=t-(29-j)*96;f[241+j]=(observed[end]-observed[end-96])/96.f;
        }
        f[271]=weekly*.25f;f[272]=good/29.f;
      }
    }
  };
  std::vector<std::thread> pool;
  for(int w=1;w<threads;w++)pool.emplace_back(compute,w);
  compute(0);for(auto& th:pool)th.join();
}
