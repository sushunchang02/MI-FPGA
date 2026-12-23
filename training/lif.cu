extern "C" __global__ void lif(const float*x,const float*t,float*s,float*p,int n,int T,int F,int C){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float a=t[(i/C)%F],m=0;
 for(int j=i*T;j<(i+1)*T;j++){
  m=__fadd_rn(__fmul_rn(a,m),x[j]);float d=m-1.f;
  p[j]=1.f/(1.f+4.f*d*d);s[j]=d>0.f;if(d>0)m=0.f;
 }
}
extern "C" __global__ void back(const float*g,const float*t,const float*s,const float*p,float*dx,int n,int T,int F,int C){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float a=t[(i/C)%F],m=0;
 for(int j=(i+1)*T-1;j>=i*T;j--){m=g[j]*p[j]+a*m*(1.f-s[j]);dx[j]=m;}
}
extern "C" __global__ void elig(const float*x,const float*t,const float*p,float*out,int n,int T,int C,int spatial,int super){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int o=i/C%16,b=i/C/16,k=i%C;
 int src=spatial?((b*8+o/2)*C+k):b*C+k;
 float a=t[o],m=0,h=0,y=0;
 for(int j=0;j<T;j++){
  m=a*m+x[src*T+j];float v=p[(b*16+o)*T+j]*m;
  h=super?0.9f*h+0.1f*v:v;y+=h;
 }
 out[i]=y/T;
}
