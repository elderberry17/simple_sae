import os
import subprocess
import yaml
import argparse

def run(cmd):
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", default="configs/mps_fast.yaml")
    ap.add_argument("--layers", default="0-23", help='e.g. "0-23" or "1,2,3"')
    ap.add_argument("--use_block_index", action="store_true",
                    help="Interpret layers as transformer blocks and map block->hidden_states[block+1].")
    args = ap.parse_args()

    # parse layers
    if "-" in args.layers:
        a, b = args.layers.split("-")
        layers = list(range(int(a), int(b) + 1))
    else:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]

    with open(args.base_config, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)

    for layer in layers:
        run_dir = os.path.join("runs", f"layer_{layer}")
        os.makedirs(run_dir, exist_ok=True)

        cfg = dict(base)
        cfg["run_dir"] = run_dir

        # If user says 0..23, they probably mean transformer blocks.
        # Map to HF hidden_states index as block+1, unless you disable this.
        if args.use_block_index:
            cfg["layer_idx"] = layer + 1
        else:
            cfg["layer_idx"] = layer

        tmp_cfg_path = os.path.join(run_dir, "config.yaml")
        with open(tmp_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        # Train
        run(["python", "-m", "sae_mvp.train", "--config", tmp_cfg_path])

        # Interpret
        ckpt = os.path.join(run_dir, "sae.pt")
        run(["python", "-m", "sae_mvp.interpret", "--config", tmp_cfg_path, "--ckpt", ckpt])

if __name__ == "__main__":
    main()
