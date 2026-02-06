# SAE MVP (Small LLM, Local, CPU/MPS)

This project trains a Sparse Autoencoder (SAE) on LLM hidden states (residual stream proxy) from a chosen layer, then produces an interpretation report with top-activating text snippets.

Start with the residual post stream interpretation.

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
