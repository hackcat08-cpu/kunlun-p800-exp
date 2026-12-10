# P800 Transformer Lab

This image provides PyTorch, Transformers, JupyterLab, Datasets, Accelerate,
matplotlib, pandas, and common notebook dependencies on one Kunlun P800 card.

Persistent host data:

- Notebooks: `/srv/p800/transformer-lab/workspace`
- Hugging Face cache: `/srv/p800/transformer-lab/hf_cache`
- Jupyter token: `/srv/p800/transformer-lab/.jupyter_token`

Run on the P800 host:

```bash
/srv/p800/transformer-lab/run_transformer_lab.sh
```
