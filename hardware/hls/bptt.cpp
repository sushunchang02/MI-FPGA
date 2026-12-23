#include <cmath>
#include <cstdio>
#ifndef BPTT
#define LOCAL
#endif
#ifdef PPPROP
#define TRACE(v) .5f
#else
#define TRACE(v) (v)
#endif
#ifdef OPZO
#define perturb(j) (label==2?0.f:noise[j]*.05f)
#else
#define perturb(j) 0.f
#endif
extern "C" void train(const unsigned char x[198896], float state[3072],int label,unsigned sample){
#pragma HLS INTERFACE mode=ap_memory port=x storage_type=rom_1p latency=1
#pragma HLS INTERFACE mode=ap_memory port=state storage_type=ram_1p latency=1
#pragma HLS INTERFACE mode=ap_none port=label
#pragma HLS INTERFACE mode=ap_none port=sample
 int offset=0;
 float w[1280],q[418],sc[3],noise[32],logits[2];
 for(int j=0;j<3;j++)sc[j]=state[3046+j];
 for(int j=0;j<418;j++)q[j]=state[2560+j];
 for(int i=0;i<1280;i++)w[i]=state[i]*sc[i<992?0:i<1248?1:2];
 unsigned rnd=(sample+1)*2654435761u;
 for(int j=0;j<32;j++){
  rnd^=rnd<<13;rnd^=rnd>>17;rnd^=rnd<<5;
  noise[j]=(rnd&1)?1.f:-1.f;
 }

 unsigned char local_x[62];
 float pool[16][100]={},dw[16][101],rates[16]={},g[1280]={};
#ifdef LOCAL
 float tr[992]={};
#else
 float mem2[16][401],mem3[16][101];
#endif
 for(int j=0;j<16;j++){
  float m=0.f,post=0;bool reset=false;
  for(int t=0;t<401;t++){
   float a=0.f;
   for(int i=0;i<62;i++){
#pragma HLS PIPELINE II=9
    local_x[i]=x[offset+(j/2*62+i)*401+t];a+=local_x[i]*w[j*62+i];
   }
   m=m*q[32+j]+(a*q[j]+q[16+j]);
#ifdef LOCAL
   float v=m-1.f,psi=1.f/(1.f+4.f*v*v);
#ifdef PPPROP
   post=.5f*(q[0+j]+(reset?0.f:q[32+j]*post));psi*=post;reset=m>1.f;
#elif defined(OPZO)
   psi*=q[0+j];
#endif
   for(int i=0;i<62;i++){
#pragma HLS PIPELINE II=1
    int k=j*62+i;
    tr[k]=TRACE(q[32+j])*tr[k]+local_x[i];
    g[k]+=psi*tr[k];
   }
#else
   mem2[j][t]=m;
#endif
   if(m>1.f){if(t<400)pool[j][t/4]+=0.25f;m=0.f;}
  }
 }
 for(int j=0;j<16;j++)for(int t=0;t<101;t++){
  float a=0.f;
  for(int k=0;k<16;k++){int s=t+k-8;if(s>=0&&s<100)a+=(pool[j][s]+perturb(j))*q[96+j*16+k];}
  dw[j][t]=a;
 }
#ifdef LOCAL
 for(int i=0;i<256;i++)tr[i]=0;
#endif
 for(int j=0;j<16;j++){
  float m=0.f,post=0;bool reset=false;
  for(int t=0;t<101;t++){
   float a=0.f;
   for(int i=0;i<16;i++){
#pragma HLS PIPELINE II=9
    a+=dw[i][t]*w[992+j*16+i];
   }
   m=m*q[80+j]+(a*q[48+j]+q[64+j]);
#ifdef LOCAL
   float v=m-1.f,psi=1.f/(1.f+4.f*v*v);
#ifdef PPPROP
   post=.5f*(q[48+j]+(reset?0.f:q[80+j]*post));psi*=post;reset=m>1.f;
#elif defined(OPZO)
   psi*=q[48+j];
#endif
   for(int i=0;i<16;i++){
#pragma HLS PIPELINE II=1
    int k=j*16+i;
    tr[k]=TRACE(q[80+j])*tr[k]+dw[i][t];
    g[992+k]+=psi*tr[k];
   }
#else
   mem3[j][t]=m;
#endif
   if(m>1.f){if(t<96)rates[j]+=1.f;m=0.f;}
  }
  rates[j]=rates[j]/96.f+perturb(16+j);
 }
 float z[2];
 for(int k=0;k<2;k++){
  float a=q[352+k];for(int j=0;j<16;j++)a+=w[1248+16*k+j]*rates[j];
  logits[k]=a;z[k]=a;
 }
 float e1=1.f/(1.f+expf(z[0]-z[1]))-label;
 state[3044]=z[0];state[3045]=z[1];
 if(label==2)return;
#ifdef OPZO
 float feedback[64];
 for(int i=0;i<64;i++){
  feedback[i]=.99999f*state[2978+i]+.0002f*(noise[i/2]*z[i%2]);
  state[2978+i]=feedback[i];
 }
#elif defined(PPPROP)
 float feedback[64];for(int i=0;i<64;i++)feedback[i]=q[354+i];
#elif defined(PULSE)
 float sign=label?-1.f:1.f;
 float index=floorf((z[1]-z[0])*sign*64.f+.5f);
 int mass=(int)state[3042+label]+(int)floorf(256.f/(1.f+expf(-(index>512?512:index< -512?-512:index)/64.f))+.5f);
 state[3042+label]=mass%256;
 if(mass<256)return;
 float live[16],project[16],l1=0,l2=0,amp1=0,amp2=0;
 for(int j=0;j<16;j++){
  live[j]=w[1264+j]-w[1248+j];
  l2+=fabsf(live[j]);amp1+=fabsf(q[354+2*j]);amp2+=fabsf(q[386+2*j]);
 }
 for(int j=0;j<16;j++){
  float gain=0,r=0;
  for(int k=0;k<16;k++){
   gain+=q[96+j*16+k];r+=live[k]*q[48+k]*w[992+k*16+j];
  }
  project[j]=gain*r;l1+=fabsf(project[j]);
 }
 float center=0;
 for(int j=0;j<16;j++)center+=rates[j];
 for(int j=0;j<16;j++){
  float p=project[j]/fmaxf(l1/16.f,1e-8f),h=live[j]/fmaxf(l2/16.f,1e-8f);
  float a=sign*4.f*(amp1/16.f)*fminf(3.f,fmaxf(-3.f,p))/401.f;
  float b=sign*(amp2/16.f)*fminf(3.f,fmaxf(-3.f,h))/101.f;
  for(int i=0;i<62;i++)g[j*62+i]*=a;
  for(int i=0;i<16;i++)g[992+j*16+i]*=b;
  g[1264+j]=sign*(rates[j]-center/16.f);g[1248+j]=-g[1264+j];
 }
#endif

#ifndef PULSE
 for(int j=0;j<16;j++){g[1248+j]=-e1*rates[j];g[1264+j]=e1*rates[j];}
#ifdef LOCAL
 for(int j=0;j<16;j++){
  float a=e1*(feedback[1+2*j]-feedback[2*j])/401.f;
  float b=e1*(feedback[33+2*j]-feedback[32+2*j])/101.f;
  for(int i=0;i<62;i++)g[j*62+i]*=a;
  for(int i=0;i<16;i++)g[992+j*16+i]*=b;
 }
#else
 float dpool[16][100]={},carry[16]={};
 for(int t=100;t>=0;t--){
  float ddw[16]={};
  for(int j=0;j<16;j++){
   float v=mem3[j][t]-1.f;
   float dr=e1*(w[1264+j]-w[1248+j]);
   float d=(t<96?dr/96.f:0.f)/(1.f+4.f*v*v)+(v>0?0.f:carry[j]);
   carry[j]=q[80+j]*d;
   for(int i=0;i<16;i++){
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=g inter false
#pragma HLS DEPENDENCE variable=ddw inter false
    g[992+j*16+i]+=d*q[48+j]*dw[i][t];
    ddw[i]+=d*q[48+j]*w[992+j*16+i];
   }
  }
  for(int i=0;i<16;i++)for(int k=0;k<16;k++){
   int s=t+k-8;if(s>=0&&s<100)dpool[i][s]+=ddw[i]*q[96+i*16+k];
  }
 }
 for(int j=0;j<16;j++){
  float c=0.f;
  for(int t=400;t>=0;t--){
   float v=mem2[j][t]-1.f;
   float d=(t<400?dpool[j][t/4]*.25f:0.f)/(1.f+4.f*v*v)+(v>0?0.f:c);
   c=q[32+j]*d;
   for(int i=0;i<62;i++){
#pragma HLS PIPELINE II=1
    g[62*j+i]+=d*q[j]*x[offset+(j/2*62+i)*401+t];
   }
  }
 }
#endif

#endif
 for(int i=0;i<1280;i++){
  int old=(int)state[i],r=(int)state[1280+i];
  int a=r-(int)floorf(g[i]*(2.56f/sc[i<992?0:i<1248?1:2])+.5f);
  int carry=i<1248?a/256:(a+128)>>8;
  int v=old+carry;v=v>127?127:v< -127?-127:v;
  if(old!=v)state[i]=v;
  if(r!=a-256*carry)state[1280+i]=a-256*carry;
 }
}
#ifndef __SYNTHESIS__
int main(){
 static unsigned char x[596688];float state[3072];int labels[3];
 FILE*f=fopen("fixture.bin","rb");if(!f)return 1;
 if(fread(x,1,sizeof(x),f)!=sizeof(x)||fread(state,4,3072,f)!=3072||fread(labels,4,3,f)!=3)return 2;
 fclose(f);
 FILE*y=fopen("oracle.bin","wb");if(!y)return 3;
 for(unsigned t=0;t<12;t++){
  train(x+(t%3)*198896,state,labels[t%3],t);
  for(int i=0;i<3072;i++)if(!std::isfinite(state[i]))return 4;
  fwrite(state,sizeof(state),1,y);
 }
 float prev[3072];for(int i=0;i<3072;i++)prev[i]=state[i];
 train(x,state,2,12);
 for(int i=0;i<3072;i++)if(i!=3044 && i!=3045 && prev[i]!=state[i])return 9;
 fwrite(state,sizeof(state),1,y);
 fclose(y);puts("PASS_12");return 0;
}
#endif
