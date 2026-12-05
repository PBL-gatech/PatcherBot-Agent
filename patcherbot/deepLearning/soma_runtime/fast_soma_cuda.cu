// Fixed-shape kernels for the native 1280-square microscope image and 256-square network ROI.
// No camera interface or C++ extension ABI. NVRTC compiles this source for the installed GPU.
typedef unsigned char u8;
__device__ int reflect101(int x,int n) {return x<0 ? -x : (x>=n ? 2*n-2-x : x);}
__device__ float unit(float x) {return fminf(1.f,fmaxf(0.f,x));}
__device__ float lerp32(float a,float b,float w) {return a+(b-a)*w;}

extern "C" __global__ void blur_x(const u8* img,const float* k,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=1280*1280)return;
    int x=i%1280, base=i-x;float total=0;
    for(int j=-6;j<=6;j++)total+=img[base+reflect101(x+j,1280)]*k[j+6];
    out[i]=total;
}
extern "C" __global__ void blur_y(const float* src,const float* k,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=1280*1280)return;
    int y=i/1280,x=i%1280;float total=0;
    for(int j=-6;j<=6;j++)total+=src[1280*reflect101(y+j,1280)+x]*k[j+6];
    out[i]=total;
}
extern "C" __global__ void coarse_x(const float* fine,const float* k,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=320*320)return;
    int y=i/320,x=i%320;float total=0;
    for(int j=-12;j<=12;j++)total+=fine[(4*y)*1280+4*reflect101(x+j,320)]*k[j+12];
    out[i]=total;
}
extern "C" __global__ void coarse_y(const float* mid,const float* fine,const float* k,float* broad,float* bands) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=320*320)return;
    int y=i/320,x=i%320;float total=0;
    for(int j=-12;j<=12;j++)total+=mid[320*reflect101(y+j,320)+x]*k[j+12];
    broad[i]=total;
    int tile=(y/64)*5+x/64;
    bands[tile*4096+(y%64)*64+x%64]=fine[(4*y)*1280+4*x]-total;
}
extern "C" __global__ void tile_hist(const u8* img,int* partial) {
    __shared__ int h[256];int lane=threadIdx.x,tile=blockIdx.x,strip=blockIdx.y;
    int i=((tile/5)*256+strip*8)*1280+(tile%5)*256+lane;
    h[lane]=0;__syncthreads();
    for(int y=0;y<8;y++)atomicAdd(&h[img[i+y*1280]],1);
    __syncthreads();partial[(tile*32+strip)*256+lane]=h[lane];
}
extern "C" __global__ void tile_limits(const int* partial,const float* sorted,float* bounds) {
    __shared__ int h[256];int lane=threadIdx.x,tile=blockIdx.x;int count=0;
    for(int i=0;i<32;i++)count+=partial[(tile*32+i)*256+lane];
    h[lane]=count;__syncthreads();
    if(lane==0){
        int ranks[4]={655,656,64879,64880};int values[4];int j=0,total=0;
        for(int i=0;i<256&&j<4;i++){
            total+=h[i];while(j<4&&total>ranks[j])values[j++]=i;
        }
        bounds[tile*4]=float(values[0]+.35*(values[1]-values[0]));
        bounds[tile*4+1]=float(values[2]+.65*(values[3]-values[2]));
        const float* a=sorted+tile*4096;
        bounds[tile*4+2]=float(a[41]-.05*double(a[41]-a[40]));
        bounds[tile*4+3]=float(a[4054]+.05*double(a[4055]-a[4054]));
    }
}
extern "C" __global__ void local_planes(const u8* img,const float* fine,const float* broad,const float* bounds,
                                        const double* prompt,float* intensity,float* detail) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=258*258)return;
    int x=reflect101(int(prompt[4])+i%258-1,1280),y=reflect101(int(prompt[5])+i/258-1,1280);
    float gx=fminf(4,fmaxf(0,(x+.5f)/256.f-.5f)),gy=fminf(4,fmaxf(0,(y+.5f)/256.f-.5f));
    int l=int(gx),t=int(gy),r=min(l+1,4),b=min(t+1,4);float f[4];
    for(int c=0;c<4;c++){
        float top=lerp32(bounds[(t*5+l)*4+c],bounds[(t*5+r)*4+c],gx-l);
        float bot=lerp32(bounds[(b*5+l)*4+c],bounds[(b*5+r)*4+c],gx-l);
        f[c]=lerp32(top,bot,gy-t);
    }
    int cx=x/4,cy=y/4,cx1=reflect101(cx+1,320),cy1=reflect101(cy+1,320);
    float wx=float(x%4)*.25f,wy=float(y%4)*.25f;
    float v=lerp32(lerp32(broad[cy*320+cx],broad[cy*320+cx1],wx),
                   lerp32(broad[cy1*320+cx],broad[cy1*320+cx1],wx),wy);
    intensity[i]=unit((img[y*1280+x]-f[0])/fmaxf(.001f,f[1]-f[0]));
    detail[i]=unit((fine[y*1280+x]-v-f[2])/fmaxf(.001f,f[3]-f[2]));
}
extern "C" __global__ void pack_native(const float* a,const float* d,u8* rgb) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=256*256)return;
    int k=(i/256+1)*258+i%256+1;
    float dx=(a[k-257]-a[k-259])+2.f*(a[k+1]-a[k-1])+(a[k+259]-a[k+257]);
    float dy=(a[k+257]+2.f*a[k+258]+a[k+259])-(a[k-259]+2.f*a[k-258]+a[k-257]);
    rgb[i]=u8(__float2int_rn(a[k]*255.f));rgb[256*256+i]=u8(__float2int_rn(d[k]*255.f));
    rgb[2*256*256+i]=u8(__float2int_rn(unit(sqrtf(dx*dx+dy*dy)*.1767766952966369f)*255.f));
}
extern "C" __global__ void downsample(const u8* rgb,const double* box,u8* planes) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=160*160)return;
    int x=i%160,y=i/160,xlo=x*8,ylo=y*8;
    for(int c=0;c<3;c++){
        int total=0;
        for(int sy=ylo/5;sy<=(ylo+7)/5;sy++){
            int wy=min(ylo+8,(sy+1)*5)-max(ylo,sy*5);
            for(int sx=xlo/5;sx<=(xlo+7)/5;sx++){
                int wx=min(xlo+8,(sx+1)*5)-max(xlo,sx*5);
                total+=wx*wy*rgb[c*65536+sy*256+sx];
            }
        }
        planes[c*25600+i]=u8(__float2int_rn(float(total)/64.f));
    }
    double ix=box[4]+(x+.5)*256./160.,iy=box[5]+(y+.5)*256./160.;
    planes[3*25600+i]=(ix>=box[0]&&ix<box[2]&&iy>=box[1]&&iy<box[3])?255:0;
}
