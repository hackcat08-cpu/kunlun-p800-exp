FROM vllm-kunlun:0.25.1

RUN set -eux; \
    site=/opt/vllm_kunlun/lib/python3.10/site-packages; \
    mkdir -p /tmp/kunlun-triton; \
    cp -a "$site/triton" "$site/triton-3.8.0.dist-info" /tmp/kunlun-triton/; \
    /root/.local/bin/uv pip install \
      --python /opt/vllm_kunlun/bin/python \
      --no-cache \
      jupyterlab \
      ipywidgets \
      matplotlib \
      seaborn \
      pandas \
      datasets \
      accelerate \
      sentencepiece \
      scikit-learn; \
    rm -rf "$site/triton" "$site"/triton-*.dist-info; \
    cp -a /tmp/kunlun-triton/triton /tmp/kunlun-triton/triton-3.8.0.dist-info "$site/"; \
    rm -rf /tmp/kunlun-triton; \
    /opt/vllm_kunlun/bin/python -c "import triton; assert triton.__version__ == '3.8.0', triton.__version__"

WORKDIR /workspace
EXPOSE 8888

CMD ["/bin/bash"]
