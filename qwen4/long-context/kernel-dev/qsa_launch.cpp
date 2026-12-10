#include "xpu/runtime.h"
namespace xmlir_rt { void *getCurrentStream(); }
__attribute__((global)) void qwen4_qsa_reduce(const float*,const long long*,float*,int,int);
extern "C" int qwen4_qsa_launch(const float* raw,const long long* slots,float* out,int rows,int groups) {
    return qwen4_qsa_reduce<<<8,64,xmlir_rt::getCurrentStream()>>>(raw,slots,out,rows,groups);
}
extern "C" int qwen4_qsa_launch_stream(const float* raw,const long long* slots,float* out,int rows,int groups,void *stream) {
    return qwen4_qsa_reduce<<<8,64,stream>>>(raw,slots,out,rows,groups);
}
__attribute__((global)) void qwen4_hc_mix(const unsigned short*,const unsigned short*,unsigned short*,int);
__attribute__((global)) void qwen4_hc_add(const unsigned short*,const unsigned short*,const unsigned short*,unsigned short*,int);
extern "C" int qwen4_mix_launch(const unsigned short* x,const unsigned short* gate,unsigned short* out,int rows,void* stream) {
    return qwen4_hc_mix<<<8,64,stream>>>(x,gate,out,rows);
}
extern "C" int qwen4_add_launch(const unsigned short* x,const unsigned short* v,const unsigned short* gain,unsigned short* out,int rows,void* stream) {
    return qwen4_hc_add<<<8,64,stream>>>(x,v,gain,out,rows);
}
__attribute__((global)) void qwen4_rms(const unsigned short*,const float*,const unsigned short*,unsigned short*,int,int,int,float,int);
__attribute__((global)) void qwen4_rms_wide(const unsigned short*,const float*,unsigned short*,int,int,int,float);
extern "C" int qwen4_rms_launch(const unsigned short* x,const float* w,const unsigned short* gate,unsigned short* out,
                               int dim,int group,int rows,float eps,int mode,void* stream) {
    if(mode==0 && group>=1024 && group<=8192 && group%32==0)
        return qwen4_rms_wide<<<8,64,stream>>>(x,w,out,dim,group,rows,eps);
    return qwen4_rms<<<8,64,stream>>>(x,w,gate,out,dim,group,rows,eps,mode);
}
