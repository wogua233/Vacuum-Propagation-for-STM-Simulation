"""Command-line interface for vpstm (Q screening and real-space VP)."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import __version__
from .q import Q_THRESHOLD, classify_q, score


def load_cfg(path):
    import yaml

    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {cfg_path} must contain a YAML mapping.")
    return cfg, cfg_path.resolve().parent


def _resolve_input(path_val, cfg_dir):
    p = Path(path_val)
    if p.exists() or p.is_absolute():
        return p
    alt = cfg_dir / p
    return alt if alt.exists() else p


def _resolve_output(path_val, default_name):
    return Path(path_val) if path_val else Path(default_name)


def q_main(c, cfg_dir):
    data_path = c.get("source_npz", c.get("data"))
    if not data_path:
        raise ValueError("Q config requires 'source_npz' (or 'data').")
    resolved = _resolve_input(data_path, cfg_dir)
    d = np.load(resolved, allow_pickle=False)
    keys = ["F", "Fz", "Fzz", "A", "Az", "Azz", "weights", "region", "energies"]
    missing = [k for k in keys if k not in d]
    if missing:
        raise ValueError("Q data missing keys: " + ", ".join(missing))

    val, detail = score(
        d["F"],
        d["Fz"],
        d["Fzz"],
        d["A"],
        d["Az"],
        d["Azz"],
        d["weights"],
        d["region"],
        d["energies"],
        c["vacuum_reference_eV"],
        c["distance_A"],
        c.get("length_A"),
        attenuate=c.get("attenuate", True),
    )
    threshold = float(c.get("threshold", Q_THRESHOLD))
    out = {
        "Q": float(val),
        "threshold": threshold,
        "recommendation": classify_q(val, threshold=threshold),
        "distance_A": float(c["distance_A"]),
        "length_A": float(detail["length_A"]),
        "vacuum_reference_eV": float(c["vacuum_reference_eV"]),
        "source_npz": str(data_path),
        "components": detail["component_rms"],
    }
    if c.get("cp2k_outputs") is not None:
        out["cp2k_outputs"] = c["cp2k_outputs"]
    out_path = _resolve_output(c.get("output"), "q_result.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Q = {val:.4f} (threshold {threshold:.2f} -> {out['recommendation']}) -> {out_path}")


def vp_main(c, cfg_dir):
    from .propagation import height_slices, propagate

    b = np.load(_resolve_input(c["boundary_npy"], cfg_dir))
    u = np.load(_resolve_input(c["potential_npy"], cfg_dir))
    z = np.load(_resolve_input(c["z_npy"], cfg_dir))
    psi, meta = propagate(
        b,
        u,
        c["energy_eV"],
        c["spacing_A"],
        c.get("tolerance", 1e-8),
        c.get("maxiter", 1000),
        c.get("allow_allowed", False),
    )
    slices = height_slices(psi, z, c["heights_A"])
    out_npz = _resolve_output(c.get("output_npz"), "vp_result.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        heights_A=np.asarray(c["heights_A"], dtype=float),
        psi=slices,
        intensity=np.abs(slices) ** 2,
    )
    meta = dict(meta)
    meta.update(
        {
            "mode": "vp",
            "energy_eV": float(c["energy_eV"]),
            "spacing_A": list(c["spacing_A"]),
            "heights_A": list(c["heights_A"]),
        }
    )
    if c.get("cp2k_outputs") is not None:
        meta["cp2k_outputs"] = c["cp2k_outputs"]
    meta_path = _resolve_output(c.get("metadata_json"), "vp_metadata.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"VP converged ({meta['solver']}, {meta['iterations']} iters, res={meta['relative_residual']:.2e}) -> {out_npz}"
    )


def vp_region_main(c, cfg_dir):
    from .propagation import height_slices, propagate_region

    known = np.load(_resolve_input(c["known_npy"], cfg_dir))
    fixed = np.load(_resolve_input(c["fixed_npy"], cfg_dir))
    u = np.load(_resolve_input(c["potential_npy"], cfg_dir))
    z = np.load(_resolve_input(c["z_npy"], cfg_dir))
    psi, meta = propagate_region(
        known,
        fixed,
        u,
        c["energy_eV"],
        c["spacing_A"],
        c.get("tolerance", 1e-8),
        c.get("maxiter", 1000),
    )
    slices = height_slices(psi, z, c["heights_A"])
    out_npz = _resolve_output(c.get("output_npz"), "vp_region_result.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        heights_A=np.asarray(c["heights_A"], dtype=float),
        psi=slices,
        intensity=np.abs(slices) ** 2,
    )
    meta = dict(meta)
    meta.update(
        {
            "mode": "vp_region",
            "energy_eV": float(c["energy_eV"]),
            "spacing_A": list(c["spacing_A"]),
            "heights_A": list(c["heights_A"]),
        }
    )
    if c.get("cp2k_outputs") is not None:
        meta["cp2k_outputs"] = c["cp2k_outputs"]
    meta_path = _resolve_output(c.get("metadata_json"), "vp_region_metadata.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"VP (corrugated region) converged ({meta['solver']}, {meta['iterations']} iters, "
        f"res={meta['relative_residual']:.2e}) -> {out_npz}"
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="vpstm",
        description="Near-molecular Q screening and real-space vacuum propagation (VP) for STM wavefunctions.",
    )
    p.add_argument("config", help="Path to YAML configuration file (mode: q, vp, or vp_region).")
    p.add_argument("--version", action="version", version=f"vpstm {__version__}")
    a = p.parse_args(argv)
    c, cfg_dir = load_cfg(a.config)
    mode = c.get("mode")
    if mode == "q":
        q_main(c, cfg_dir)
    elif mode == "vp":
        vp_main(c, cfg_dir)
    elif mode == "vp_region":
        vp_region_main(c, cfg_dir)
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'q', 'vp', or 'vp_region'.")


if __name__ == "__main__":
    main()
