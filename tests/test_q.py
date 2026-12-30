import json
import numpy as np
import vpstm
from vpstm.cli import main as cli_main
from vpstm.q import HARMONIC_ORDER, Q_THRESHOLD, ansatz_jet, classify_q, evaluate_plane_derivatives, score


def test_q_zero_for_identical_source_and_ansatz():
    rng = np.random.default_rng(3)
    f = rng.normal(size=(20, 4)) + 1j * rng.normal(size=(20, 4))
    fz = rng.normal(size=(20, 4)) + 1j * rng.normal(size=(20, 4))
    fzz = rng.normal(size=(20, 4)) + 1j * rng.normal(size=(20, 4))
    q, detail = score(
        f, fz, fzz, f, fz, fzz,
        np.ones(4), np.ones(20), np.array([-1.0, -0.5, 0.0, 0.5]),
        vacuum_reference=5.0, distance=2.75,
    )
    assert q < 1e-12
    assert classify_q(q) == "avta_acceptable"
    assert detail["component_rms"]["residual"] < 1e-12


def test_ansatz_jet_matches_finite_differences_for_all_9_harmonics():
    assert len(HARMONIC_ORDER) == 9
    centres = np.array([[0.1, -0.2, 0.0], [1.3, 0.4, -0.1]])
    pts = np.array([[0.3, 0.5, 3.25], [-0.4, 0.2, 3.25], [1.1, -0.3, 3.50]])
    rng = np.random.default_rng(11)
    C = rng.normal(size=(2, 9, 2))
    k = 1.15
    h = 1e-4

    A, Az, Azz = ansatz_jet(pts, centres, C, k)
    pts_p = pts.copy()
    pts_p[:, 2] += h
    pts_m = pts.copy()
    pts_m[:, 2] -= h
    Ap, _, _ = ansatz_jet(pts_p, centres, C, k)
    Am, _, _ = ansatz_jet(pts_m, centres, C, k)

    fd_z = (Ap - Am) / (2.0 * h)
    fd_zz = (Ap - 2.0 * A + Am) / (h * h)
    assert np.allclose(Az, fd_z, rtol=1e-5, atol=1e-6)
    assert np.allclose(Azz, fd_zz, rtol=1e-4, atol=1e-5)


def test_evaluate_plane_derivatives_and_classify():
    dz = 0.05
    z = np.arange(11) * dz
    # psi(z) = exp(-1.2 * z)
    psi_3d = np.exp(-1.2 * z)[:, None, None] * np.ones((1, 4, 4))
    f, fz, fzz = evaluate_plane_derivatives(psi_3d, z_index=5, dz_A=dz)
    expected = np.exp(-1.2 * z[5])
    assert np.allclose(f, expected)
    assert np.allclose(fz, -1.2 * expected, rtol=1e-3)
    assert np.allclose(fzz, 1.44 * expected, rtol=1e-3)
    assert classify_q(Q_THRESHOLD - 0.01) == "avta_acceptable"
    assert classify_q(Q_THRESHOLD) == "vp_recommended"
    assert classify_q(Q_THRESHOLD + 0.01) == "vp_recommended"


def test_cli_q_end_to_end(tmp_path):
    centres = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    pts = np.array([[-1.0, 0.0, 3.25], [1.0, 0.0, 3.25], [0.0, 0.5, 3.25]])
    C1 = np.zeros((2, 9, 1))
    C1[0, 2, 0] = 1.0
    C1[1, 2, 0] = -1.0
    A, Az, Azz = ansatz_jet(pts, centres, C1, k=1.15)
    # Deliberately perturb site 1 decay to produce nonzero Q
    C2 = C1.copy()
    C2[1, 2, 0] = -0.3
    F, Fz, Fzz = ansatz_jet(pts, centres, C2, k=1.35)

    npz_path = tmp_path / "jet.npz"
    np.savez(
        npz_path,
        F=F, Fz=Fz, Fzz=Fzz, A=A, Az=Az, Azz=Azz,
        weights=np.array([1.0]), region=np.array([0.5, 0.25, 0.25]), energies=np.array([-0.2]),
    )
    out_json = tmp_path / "out.json"
    cfg_path = tmp_path / "q.yaml"
    cfg_path.write_text(
        f"mode: q\nsource_npz: {npz_path.name}\nvacuum_reference_eV: 5.0\n"
        f"distance_A: 2.75\nlength_A: 1.375\noutput: {out_json}\n",
        encoding="utf-8",
    )
    cli_main([str(cfg_path)])
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["Q"] > 0.0
    assert res["threshold"] == Q_THRESHOLD
    assert abs(res["components"]["residual"] - res["Q"]) < 1e-12
    assert res["recommendation"] in ("avta_acceptable", "vp_recommended")
