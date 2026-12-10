from sweep_variants import bench,subprocess
subprocess.run(["docker","wait","qwen4-real256k-tp-graph"])
with open("tp-graph.log","w") as f:subprocess.run(["docker","logs","qwen4-real256k-tp-graph"],stdout=f,stderr=subprocess.STDOUT)
bench("qwen4-real256k-tp-shard",{"TP_DRAFT_SHARD":"1","TP_DRAFT_QUANT":"1","TP_OVERLAP_COMMIT":"1","TP_PIN_NUMA":"1",
      "TP_SWEEP":"[[2,512],[2,512],[3,512],[3,512],[4,512],[4,512]]"})
