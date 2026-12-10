set -eu
cd /work
cc=/work/xtdk-llvm15-ubuntu2004_x86_64/bin/clang++
rt=/opt/vllm_kunlun/lib/python3.10/site-packages/torch_xmlir
"$cc" --version | head -3
"$cc" -std=c++11 -O3 -c gdn_pack.xpu -D__XPU3__ --target=x86_64-linux-gnu --basename gdn_pack -fno-builtin --xpu-arch=xpu3 -fPIC -mllvm --xpu-inline-cost -mllvm --xpu-inline-hot-call -I"$rt/xhpc/xdnn/include" -I/usr/local/xcudart/include -fxpu-launch-return
"$cc" -std=c++11 -O3 -x xpu -I/usr/local/xcudart/include -c gdn_launch.cpp -o gdn_launch.o -fPIC -fxpu-launch-return --xpu-host-only --xpu-arch=xpu3
g++ -shared gdn_pack.o gdn_pack.device.bin.o gdn_launch.o -L"$rt" -lXMLIRRuntime -L/lib/x86_64-linux-gnu -l:libxpurt.so.2 -o libqwen4_gdn.so
