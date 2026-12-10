import os,runpy
import qwen4_xpu_inference as engine
import serving_long
load_original=engine.load_model
def load():
    model,tokenizer=load_original()
    if os.getenv("QSA_NATIVE_CONV")=="1":
        from native_conv import install
        install()
    if os.getenv("QSA_DEVICE_PLE")=="1":
        from device_ple import install
        install(model)
    if os.getenv("QSA_HC")=="1":
        from hc_fusion import install
        install(model)
        install(model.speculative.drafter.model)
    return model,tokenizer
engine.load_model=load
serving_long.install()
runpy.run_path("/bench/api_service.py",run_name="__main__")
