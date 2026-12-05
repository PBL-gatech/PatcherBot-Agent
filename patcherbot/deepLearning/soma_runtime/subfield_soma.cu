// Compiled after fast_soma_cuda.cu for reflect101, lerp32, unit and the two packing kernels.
// SIDE and GRID denote the physical camera frame and its percentile lattice, not a padded image.
#define COARSE (SIDE/4)
__device__ int edge(int index) {return index*(SIDE/GRID)+min(index,SIDE%GRID);}
__device__ int tile_index(int pixel) {
    int k=0;while(k+1<GRID && pixel>=edge(k+1))k++;
    return k;
}
extern "C" __global__ void sf_blur_x(const u8* img,const float* k,float* out) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=SIDE*SIDE)return;
    int x=i%SIDE,base=i-x;float v=0;
    for(int j=-6;j<=6;j++)v+=img[base+reflect101(x+j,SIDE)]*k[j+6];
    out[i]=v;
}
extern "C" __global__ void sf_blur_y(const float* a,const float* k,float* out) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=SIDE*SIDE)return;
    int x=i%SIDE,y=i/SIDE;float v=0;
    for(int j=-6;j<=6;j++)v+=a[x+SIDE*reflect101(y+j,SIDE)]*k[j+6];
    out[i]=v;
}
extern "C" __global__ void sf_coarse_x(const float* a,const float* k,float* out) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=COARSE*COARSE)return;
    int x=i%COARSE,y=i/COARSE;float v=0;
    for(int j=-12;j<=12;j++)v+=a[4*y*SIDE+4*reflect101(x+j,COARSE)]*k[j+12];
    out[i]=v;
}
extern "C" __global__ void sf_coarse_y(const float* mid,const float* fine,const float* k,float* broad,float* bands) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=COARSE*COARSE)return;
    int x=i%COARSE,y=i/COARSE;float v=0;
    for(int j=-12;j<=12;j++)v+=mid[COARSE*reflect101(y+j,COARSE)+x]*k[j+12];
    broad[i]=v;int tx=tile_index(4*x),ty=tile_index(4*y);
    int x0=(edge(tx)+3)/4,y0=(edge(ty)+3)/4,x1=(edge(tx+1)+3)/4;
    bands[(ty*GRID+tx)*4096+(y-y0)*(x1-x0)+x-x0]=fine[4*y*SIDE+4*x]-v;
}
extern "C" __global__ void sf_hist(const u8* img,int* partial) {
    __shared__ int counts[256];int lane=threadIdx.x,tile=blockIdx.x,strip=blockIdx.y;
    int tx=tile%GRID,ty=tile/GRID,x=edge(tx)+lane,top=edge(ty)+8*strip;
    counts[lane]=0;__syncthreads();
    if(x<edge(tx+1))for(int y=top;y<min(top+8,edge(ty+1));y++)atomicAdd(&counts[img[y*SIDE+x]],1);
    __syncthreads();partial[(tile*32+strip)*256+lane]=counts[lane];
}
extern "C" __global__ void sf_limits(const int* partial,const float* sorted,float* limits) {
    __shared__ int hist[256];int lane=threadIdx.x,tile=blockIdx.x;
    int n=0;for(int s=0;s<32;s++)n+=partial[(tile*32+s)*256+lane];
    hist[lane]=n;__syncthreads();if(lane)return;
    int tx=tile%GRID,ty=tile/GRID,l=edge(tx),r=edge(tx+1),t=edge(ty),b=edge(ty+1);
    int pixels=(r-l)*(b-t),samples=((r+3)/4-(l+3)/4)*((b+3)/4-(t+3)/4);
    for(int j=0;j<2;j++){
        double q=j?.99:.01,where=(pixels-1)*q;int lo=int(where),hi=int(ceil(where));
        int count=0,vlo=-1,vhi=-1;
        for(int v=0;v<256;v++){count+=hist[v];if(vlo<0&&count>lo)vlo=v;if(count>hi){vhi=v;break;}}
        limits[4*tile+j]=float(vlo+(where-lo)*(vhi-vlo));
        where=(samples-1)*q;lo=int(where);hi=int(ceil(where));const float* seq=sorted+tile*4096;
        double f=where-lo;float delta=seq[hi]-seq[lo];
        limits[4*tile+j+2]=float(f<.5?seq[lo]+f*delta:seq[hi]-(1-f)*delta);
    }
}
extern "C" __global__ void sf_planes(const u8* img,const float* fine,const float* broad,const float* limits,
                                     const double* prompt,float* intensity,float* detail) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=258*258)return;
    int x=reflect101(int(prompt[4])+i%258-1,SIDE),y=reflect101(int(prompt[5])+i/258-1,SIDE);
    double gx=fmin(double(GRID-1),fmax(0.,(x+.5)*GRID/SIDE-.5)),gy=fmin(double(GRID-1),fmax(0.,(y+.5)*GRID/SIDE-.5));
    int l=int(gx),t=int(gy),r=min(l+1,GRID-1),b=min(t+1,GRID-1);float vals[4];
    for(int c=0;c<4;c++){
        float top=lerp32(limits[(t*GRID+l)*4+c],limits[(t*GRID+r)*4+c],float(gx-l));
        float bot=lerp32(limits[(b*GRID+l)*4+c],limits[(b*GRID+r)*4+c],float(gx-l));
        vals[c]=lerp32(top,bot,float(gy-t));
    }
    int cx=x/4,cy=y/4,cx1=reflect101(cx+1,COARSE),cy1=reflect101(cy+1,COARSE);
    float wx=(x%4)*.25f,wy=(y%4)*.25f;
    float bg=lerp32(lerp32(broad[cy*COARSE+cx],broad[cy*COARSE+cx1],wx),
                    lerp32(broad[cy1*COARSE+cx],broad[cy1*COARSE+cx1],wx),wy);
    intensity[i]=unit((img[y*SIDE+x]-vals[0])/fmaxf(vals[1]-vals[0],.001f));
    detail[i]=unit((fine[y*SIDE+x]-bg-vals[2])/fmaxf(vals[3]-vals[2],.001f));
}

// OpenCV's uint8 2-by-2 INTER_AREA path rounds each .5 up, including at even quotient.
extern "C" __global__ void direct_128(const u8* rgb,const double* box,u8* planes) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=128*128)return;
    int x=i%128,y=i/128,source=2*y*256+2*x;
    for(int c=0;c<3;c++){
        const u8* v=rgb+c*65536+source;
        planes[c*16384+i]=(int(v[0])+int(v[1])+int(v[256])+int(v[257])+2)/4;
    }
    double px=box[4]+2*x+1,py=box[5]+2*y+1;
    planes[3*16384+i]=(box[0]<=px && px<box[2] && box[1]<=py && py<box[3])?255:0;
}
