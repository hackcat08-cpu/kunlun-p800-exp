#include "xpu/runtime.h"
__attribute__((global)) void qwen4_merge_moe(const unsigned short*,const unsigned short*,const unsigned short*,unsigned short*,int);
extern "C" int qwen4_merge_launch(const unsigned short* parts,const unsigned short* shared,const unsigned short* gate,
                                  unsigned short* out,int rows,void* stream) {
    return qwen4_merge_moe<<<8,64,stream>>>(parts,shared,gate,out,rows);
}
