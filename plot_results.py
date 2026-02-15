#!/usr/bin/env python3
"""
Generate Figure 1: Left = Reproduction vs Original, Right = Ablation Study.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACTION_REPEAT = 8  # 100K env steps = 12500 agent steps

def load_eval_log(path):
    steps, means = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            steps.append(d["step"])
            means.append(d["mean_episode_reward"])
    return np.array(steps), np.array(means)

def main():
    base = "tmp"

    # Load data: (steps in agent steps, mean_episode_reward)
    flip_steps, flip_means = load_eval_log(f"{base}/finger-flip/finger-spin-02-14-im84-b128-s23-pixel/eval.log")
    crop_rotate_steps, crop_rotate_means = load_eval_log(f"{base}/finger-crop-rotate-flip/finger-spin-02-14-im84-b128-s23-pixel/eval.log")
    crop_translate_steps, crop_translate_means = load_eval_log(f"{base}/finger-crop-translate-flip/finger-spin-02-14-im84-b128-s23-pixel/eval.log")
    translate_steps, translate_means = load_eval_log(f"{base}/finger-translate/finger-spin-02-14-im84-b128-s23-pixel/eval.log")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 4))

    # ----- Left: Reproduction vs Original -----
    ax_left.plot(flip_steps, flip_means, "b-o", label="Ours (flip)", markersize=4, linewidth=1.5)
    # Paper: 856 ± 73 at 100K env steps = 12500 agent steps
    ax_left.errorbar(12500, 856, yerr=73, fmt="r^", capsize=5, label="Paper (100K env steps)")
    ax_left.set_xlabel("Agent steps")
    ax_left.set_ylabel("Mean episode reward")
    ax_left.set_title("Reproduction vs. Original")
    ax_left.legend()
    ax_left.grid(True, alpha=0.3)
    ax_left.set_xlim(left=0)

    # ----- Right: Ablation -----
    ax_right.plot(flip_steps, flip_means, "b-o", label="flip (baseline)", markersize=4, linewidth=1.5)
    ax_right.plot(crop_rotate_steps, crop_rotate_means, "g-s", label="crop-rotate-flip", markersize=4, linewidth=1.5)
    ax_right.plot(crop_translate_steps, crop_translate_means, "m-^", label="crop-translate-flip", markersize=4, linewidth=1.5)
    ax_right.plot(translate_steps, translate_means, "c-D", label="translate", markersize=4, linewidth=1.5)
    ax_right.set_xlabel("Agent steps")
    ax_right.set_ylabel("Mean episode reward")
    ax_right.set_title("Ablation: Data augmentation")
    ax_right.legend()
    ax_right.grid(True, alpha=0.3)
    ax_right.set_xlim(left=0)

    plt.tight_layout()
    plt.savefig("figure1_reproduction_and_ablation.pdf", bbox_inches="tight")
    plt.savefig("figure1_reproduction_and_ablation.png", bbox_inches="tight", dpi=150)
    print("Saved figure1_reproduction_and_ablation.pdf and .png")

if __name__ == "__main__":
    main()
