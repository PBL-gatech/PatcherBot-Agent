// Evaluate the same separable sigma-1.5 blur only at locations consumed by the two later branches.
// The complete source field still contributes to the 25 absolute-coordinate percentile/statistic tiles.
extern "C" __global__ void sparse_fine_x(const u8* img,const float* k,float* mid) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=320*1280)return;
    int x=4*(i%320),y=i/320;float v=0;
    for(int j=-6;j<=6;j++)v+=img[y*1280+reflect101(x+j,1280)]*k[j+6];
    mid[i]=v;
}
extern "C" __global__ void sparse_fine_y(const float* mid,const float* k,float* fine) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=320*320)return;
    int x=i%320,y=4*(i/320);float v=0;
    for(int j=-6;j<=6;j++)v+=mid[reflect101(y+j,1280)*320+x]*k[j+6];
    fine[y*1280+4*x]=v;
}
extern "C" __global__ void roi_fine_x(const u8* img,const float* k,const double* box,float* mid) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=258*270)return;
    int x=reflect101(int(box[4])+i%258-1,1280);
    int y=min(1279,max(0,int(box[5])-7)+i/258);float v=0;
    for(int j=-6;j<=6;j++)v+=img[y*1280+reflect101(x+j,1280)]*k[j+6];
    mid[i]=v;
}
extern "C" __global__ void roi_fine_y(const float* mid,const float* k,const double* box,float* fine) {
    int i=blockIdx.x*256+threadIdx.x;if(i>=258*258)return;
    int column=i%258,x=int(box[4])+column-1,y=int(box[5])+i/258-1;
    if(x<0||y<0||x>=1280||y>=1280)return;
    int begin=max(0,int(box[5])-7);float v=0;
    for(int j=-6;j<=6;j++)v+=mid[(reflect101(y+j,1280)-begin)*258+column]*k[j+6];
    fine[y*1280+x]=v;
}
