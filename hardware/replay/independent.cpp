/* Independent recurrence for an archived SpikeEEGNet trial. No HLS source included.
   Preserve per-output float32 reduction order and the device IP exponential. */
#include <cmath>
#include <algorithm>
#include <cstring>
extern "C" int xip_fpo_exp_flt(float*,float);
static float logistic(float arg){
 float x; xip_fpo_exp_flt(&x,-arg);return 1.0f/(1.0f+x);
}
struct Unit{
 float voltage[401],den[401],sp[401];
 template<int N,int T> void compute(const float* w,const float* pre,float scale,float bias,float leak){
  std::fill_n(voltage,T,0.0f);
  for(int i=0;i<N;i++)for(int u=0;u<T;u++)voltage[u]+=pre[i*T+u]*w[i];
  float prev=0;
  for(int u=0;u<T;u++){
   float v=prev*leak+(scale*voltage[u]+bias);
   voltage[u]=v;
   sp[u]=float(v>1);
   prev=sp[u]?0:v;
   float h=v-1;den[u]=1+4*h*h;
  }
 }
 template<int N,int T> void eligibility(float *dw,const float* pre,float leak,float mod)const{
  float tr[N]={};
  for(int u=0;u<T;u++){
   float ps=1.0f/den[u];
   for(int i=0;i<N;i++){
    tr[i]=pre[i*T+u]+leak*tr[i];
    dw[i]+=tr[i]*ps;
   }
  }
  for(int i=0;i<N;i++)dw[i]*=mod;
 }
 template<int N,int T> void adjoint(float* dw,const float* pre,const float* upstream,float gain,float leak,float* dx)const{
  float prev=0;
  for(int u=T-1;u>=0;--u){
   float delta=upstream[u]/den[u]+(sp[u]?0:leak*prev);
   prev=delta;dx[u]=delta*gain;
  }
  for(int u=T-1;u>=0;--u)for(int i=0;i<N;i++)dw[i]+=dx[u]*pre[i*T+u];
 }
};
static void apply(float *state,const float *G){
 for(int i=0;i<1280;i++){
  float a=state[3046+(i>=992)+(i>=1248)];
  int sum=int(state[1280+i])-int(std::floor(G[i]*(2.56f/a)+.5f));
  int k=(i<1248)?int(std::trunc(sum/256.0)):int(std::floor(sum/256.0+.5));
  int next=std::max(-127,std::min(127,int(state[i])+k));
  if(next!=int(state[i]))state[i]=float(next);
  if(sum-256*k!=int(state[1280+i]))state[1280+i]=float(sum-256*k);
 }
}
static void trial(float *s,const unsigned char *packed,int y){
 float X[198896],W[1280],G[1280]={},pool[16][100]={},Z[16*101]={},H[16]={};
 for(int i=0;i<198896;i++)X[i]=(packed[i/8]>>(i%8))&1;
 for(int i=0;i<1280;i++)W[i]=s[i]*s[3046+(i>=992)+(i>=1248)];
 const float *Q=s+2560,*K=Q+96;
 Unit a[16],b[16];
 for(int j=0;j<16;j++){
  a[j].compute<62,401>(W+j*62,X+(j/2)*62*401,Q[j],Q[16+j],Q[32+j]);
  for(int u=0;u<400;u++)pool[j][u/4]+=a[j].sp[u]*.25f;
  for(int k=0;k<16;k++)for(int u=0;u<100;u++){
   int t=u+8-k;if(t>=0&&t<101)Z[j*101+t]+=K[j*16+k]*pool[j][u];
  }
 }
 for(int j=0;j<16;j++){
  b[j].compute<16,101>(W+992+16*j,Z,Q[48+j],Q[64+j],Q[80+j]);
  for(int t=0;t<96;t++)H[j]+=b[j].sp[t];
  H[j]/=96;
 }
 for(int c=0;c<2;c++){
  float z=Q[352+c];for(int i=0;i<16;i++)z+=W[1248+16*c+i]*H[i];
  s[3044+c]=z;
 }
 float dW[16];
 for(int j=0;j<16;j++)dW[j]=W[1264+j]-W[1248+j];
#ifdef PULSE
 float d=s[3045-y]-s[3044+y];
 float dq=std::max(-8.f,std::min(8.f,std::floor(64*d+.5f)/64));
 float &mass=s[3042+y];
 mass+=std::floor(256*logistic(dq)+.5f);
 if(mass<256)return;
 mass-=256;
 float spatial[16],rateSum=0;
 for(int i=0;i<16;i++){
  float proj=0,gain=0;
  for(int j=0;j<16;j++){
   proj+=dW[j]*Q[48+j]*W[992+16*j+i];
   gain+=K[16*i+j];
  }
  spatial[i]=proj*gain;rateSum+=H[i];
 }
 float dir=float(1-2*y);
 for(int layer=0;layer<2;layer++){
  float* vec=layer?dW:spatial;
  float mag=0,amp=0;
  for(int j=0;j<16;j++){mag+=std::abs(vec[j]);amp+=std::abs(Q[354+32*layer+2*j]);}
  for(int j=0;j<16;j++){
   float f=vec[j]/std::max(1e-8f,mag/16);
   float factor=dir*(layer?1:4)*(amp/16)*std::max(-3.f,std::min(3.f,f))/(layer?101:401);
   if(layer)b[j].eligibility<16,101>(G+992+j*16,Z,Q[80+j],factor);
   else a[j].eligibility<62,401>(G+j*62,X+(j/2)*62*401,Q[32+j],factor);
  }
 }
 for(int j=0;j<16;j++)G[1264+j]=dir*(H[j]-rateSum/16);
#else
 float err=logistic(s[3045]-s[3044])-y;
 float gradZ[16][101]={};
 for(int j=0;j<16;j++){
  G[1264+j]=err*H[j];
  float input[101]={},tmp[101];
  std::fill_n(input,96,err*dW[j]/96);
  b[j].adjoint<16,101>(G+992+16*j,Z,input,Q[48+j],Q[80+j],tmp);
  for(int i=0;i<16;i++)for(int u=0;u<101;u++)gradZ[i][u]+=tmp[u]*W[992+16*j+i];
 }
 for(int i=0;i<16;i++){
  float upstream[401]={},dp[100]={},tmp[401];
  for(int u=0;u<100;u++){
   for(int k=0;k<16;k++){
    int t=u+8-k;if(t>=0&&t<101)dp[u]+=gradZ[i][t]*K[i*16+k];
   }
   std::fill_n(upstream+u*4,4,dp[u]*.25f);
  }
  a[i].adjoint<62,401>(G+i*62,X+(i/2)*62*401,upstream,Q[i],Q[32+i],tmp);
 }
#endif
 for(int i=0;i<16;i++)G[1248+i]=-G[1264+i];
 apply(s,G);
}
extern "C" __declspec(dllexport) void runblock(float* state, unsigned char *bits, int *index, int *label, int pos, int n, float *out){
 float before[2560];
 for(int t=pos;t<pos+n;t++,out+=6){
  std::memcpy(before,state,sizeof(before));
  trial(state,bits+24862*index[t],label[index[t]]);
  out[0]=state[3044];out[1]=state[3045];out[2]=out[3]=0;
  for(int i=0;i<2560;i++)if(before[i]!=state[i])out[2+(i>=1280)]++;
  out[4]=state[3042];out[5]=state[3043];
 }
}
