#include "xpu/runtime.h"
__attribute__((global)) void qwen4_gdn_pack(const unsigned short*,unsigned short*,unsigned short*,unsigned short*,int);
extern "C" int qwen4_gdn_pack_launch(const unsigned short* raw,unsigned short* q,unsigned short* k,unsigned short* v,int rows,void* stream) {
    return qwen4_gdn_pack<<<8,64,stream>>>(raw,q,k,v,rows);
}
