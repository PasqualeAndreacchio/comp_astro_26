"""TauREx 3 transmission forward model for exoplanet atmospheres."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..detection.data_process import resolve_file_path
from ..utils import deep_merge, setup_logging

try:
    from daneel.parameters import Parameters
except ImportError:
    from ..parameters import Parameters

logger = logging.getLogger(__name__)

DEFAULT_FORWARD_MODEL_CONFIG: dict[str, Any] = {
    "opacity": {
        "xsec_path": None,
        "cia_path": None,
    },
    "star": {
        "temperature": 5778.0,
        "radius": 1.0,
    },
    "planet": {
        "planet_radius": 1.0,
        "planet_mass": 1.0,
    },
    "temperature": {
        "profile": "isothermal",
        "T": 1500.0,
    },
    "chemistry": {
        "fill_gases": ["H2", "He"],
        "ratio": 0.172,
        "gases": {},
    },
    "pressure": {
        "atm_min_pressure": 1e-2,
        "atm_max_pressure": 1e6,
        "nlayers": 100,
    },
    "contributions": {
        "absorption": True,
        "cia_pairs": ["H2-H2", "H2-He"],
        "rayleigh": True,
        "clouds_pressure": None,
    },
    "binning": None,
    "output": {
        "spectrum_file": "spectrum.dat",
        "plot_file": None,
        "uncertainty": 1e-5,  # 10 ppm in fractional transit depth (Rp/Rs)^2
    },
    "logging": {
        "level": "INFO",
    },
}

WRAPPER_KEYS = ("atmosphere", "forward_model", "model")


class ForwardModel:
    """Reusable TauREx 3 transmission forward model configured via YAML or dict.

    Parameters
    ----------
    params : dict, str, Path, or Parameters, optional
        Configuration dictionary, path to YAML parameter file, or Parameters instance.
    **kwargs : Any
        Additional overrides merged on top of the loaded configuration.
    """

    def __init__(
        self,
        params: dict[str, Any] | str | Path | Parameters | None = None,
        **kwargs: Any,
    ):
        self.config_path: Path | None = None
        raw_config: dict[str, Any] = {}

        # Load parameters from YAML path, Parameters object, or dict
        if isinstance(params, (str, Path)):
            path = Path(params)
            if not path.is_file():
                path = resolve_file_path(path)
            self.config_path = path
            raw_config = Parameters(path).params
        elif isinstance(params, Parameters):
            raw_config = copy.deepcopy(params.params)
        elif isinstance(params, dict):
            raw_config = copy.deepcopy(params)

        # Merge user overrides with defaults and configure logging
        user_config = self._unwrap_config(raw_config)
        if kwargs:
            user_config = deep_merge(user_config, kwargs)

        self.config: dict[str, Any] = deep_merge(DEFAULT_FORWARD_MODEL_CONFIG, user_config)
        log_cfg = self.config.get("logging", {})
        log_level = log_cfg.get("level", "INFO") if isinstance(log_cfg, dict) else str(log_cfg)
        setup_logging(log_level)

        # Model and output spectrum holders
        self.model: Any = None
        self.wavelength: np.ndarray | None = None
        self.transit_depth: np.ndarray | None = None
        self.uncertainty: np.ndarray | None = None

    @staticmethod
    def _unwrap_config(raw_config: dict[str, Any]) -> dict[str, Any]:
        """Extract nested wrapper section if present, preserving top-level output/logging."""
        for key in WRAPPER_KEYS:
            if key in raw_config and isinstance(raw_config[key], dict):
                section = copy.deepcopy(raw_config[key])
                for shared_key in ("output", "logging", "opacity"):
                    if shared_key in raw_config and shared_key not in section:
                        section[shared_key] = copy.deepcopy(raw_config[shared_key])
                return section
        return copy.deepcopy(raw_config)

    def _resolve_optional_path(self, path_value: str | Path | None) -> str | None:
        """Resolve an optional file/directory path relative to the config file or repo."""
        if not path_value:
            return None
        path = Path(path_value).expanduser()
        if path.exists():
            return str(path.resolve())
        base_dir = self.config_path.parent if self.config_path else None
        if base_dir and (base_dir / path).exists():
            return str((base_dir / path).resolve())
        return str(resolve_file_path(path, base_dir=base_dir))

    def _build_temperature_profile(self) -> Any:
        """Instantiate the configured TauREx temperature profile."""
        from taurex.temperature import Guillot2010, Isothermal

        temp_cfg = copy.deepcopy(self.config.get("temperature", {}))
        profile = str(temp_cfg.pop("profile", "isothermal")).lower()
        if profile == "isothermal":
            return Isothermal(**temp_cfg)
        if profile in ("guillot", "guillot2010"):
            return Guillot2010(**temp_cfg)
        raise ValueError(f"Unsupported temperature profile '{profile}'. Use 'isothermal' or 'guillot2010'.")

    def _build_chemistry(self) -> Any:
        """Instantiate TauREx free chemistry with constant gas mixing ratios."""
        from taurex.chemistry import ConstantGas, TaurexChemistry

        chem_cfg = self.config.get("chemistry", {})
        chemistry = TaurexChemistry(
            fill_gases=chem_cfg.get("fill_gases", ["H2", "He"]),
            ratio=float(chem_cfg.get("ratio", 0.172)),
        )
        add_gas = getattr(chemistry, "addGas", None) or chemistry.add_gas
        for molecule, abundance in (chem_cfg.get("gases") or {}).items():
            if abundance is None:
                continue
            add_gas(ConstantGas(molecule_name=str(molecule), mix_ratio=float(abundance)))
        return chemistry

    def build_model(self) -> Any:
        """Configure TauREx caches and build the TransmissionModel."""
        from taurex.cache import CIACache, OpacityCache
        from taurex.contributions import (
            AbsorptionContribution,
            CIAContribution,
            RayleighContribution,
            SimpleCloudsContribution,
        )
        from taurex.model import TransmissionModel
        from taurex.planet import Planet
        from taurex.stellar import BlackbodyStar

        # Configure opacity and CIA caches
        opacity_cfg = self.config.get("opacity", {})
        xsec_path = self._resolve_optional_path(opacity_cfg.get("xsec_path"))
        cia_path = self._resolve_optional_path(opacity_cfg.get("cia_path"))

        if xsec_path:
            OpacityCache().clear_cache()
            OpacityCache().set_opacity_path(xsec_path)
            logger.info("TauREx opacity path set to: %s", xsec_path)
        if cia_path:
            CIACache().set_cia_path(cia_path)
            logger.info("TauREx CIA path set to: %s", cia_path)

        # Build stellar, planetary, thermal, and chemical components
        star = BlackbodyStar(**self.config.get("star", {}))
        planet = Planet(**self.config.get("planet", {}))
        temperature = self._build_temperature_profile()
        chemistry = self._build_chemistry()
        pressure_cfg = self.config.get("pressure", {})

        # Assemble transmission model
        tm = TransmissionModel(
            planet=planet,
            temperature_profile=temperature,
            chemistry=chemistry,
            star=star,
            atm_min_pressure=float(pressure_cfg.get("atm_min_pressure", 1e-2)),
            atm_max_pressure=float(pressure_cfg.get("atm_max_pressure", 1e6)),
            nlayers=int(pressure_cfg.get("nlayers", 100)),
        )

        # Add radiative contributions
        contrib_cfg = self.config.get("contributions", {})
        if contrib_cfg.get("absorption", True):
            tm.add_contribution(AbsorptionContribution())
        cia_pairs = contrib_cfg.get("cia_pairs")
        if cia_pairs:
            tm.add_contribution(CIAContribution(cia_pairs=list(cia_pairs)))
        if contrib_cfg.get("rayleigh", True):
            tm.add_contribution(RayleighContribution())
        clouds_pressure = contrib_cfg.get("clouds_pressure")
        if clouds_pressure is not None:
            tm.add_contribution(SimpleCloudsContribution(clouds_pressure=float(clouds_pressure)))

        # Build model physics and grids
        tm.build()
        self.model = tm
        return self.model

    def _bin_spectrum(
        self,
        wngrid: np.ndarray,
        transit_depth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optionally bin native wavenumber spectrum with TauREx FluxBinner."""
        bin_cfg = self.config.get("binning")
        if not bin_cfg:
            return wngrid, transit_depth

        from taurex.binning import FluxBinner

        wl_min = float(bin_cfg["wavelength_min"])
        wl_max = float(bin_cfg["wavelength_max"])
        if wl_min <= 0 or wl_max <= wl_min:
            raise ValueError("binning requires 0 < wavelength_min < wavelength_max")

        if "n_bins" in bin_cfg and bin_cfg["n_bins"] is not None:
            target_wngrid = np.sort(np.linspace(1e4 / wl_max, 1e4 / wl_min, int(bin_cfg["n_bins"])))
        elif "resolution" in bin_cfg and bin_cfg["resolution"] is not None:
            from taurex.util.util import create_grid_res

            target_wngrid = np.sort(create_grid_res(float(bin_cfg["resolution"]), wl_min, wl_max)[:, 0])
        else:
            raise ValueError("binning requires either 'n_bins' or 'resolution'")

        binner = FluxBinner(wngrid=target_wngrid)
        binned = binner.bindown(wngrid, transit_depth)
        return np.asarray(binned[0], dtype=float), np.asarray(binned[1], dtype=float)

    def compute_spectrum(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the forward model and return (wavelength_um, transit_depth, uncertainty)."""
        if self.model is None:
            self.build_model()

        # Run forward model and apply optional binning
        result = self.model.model()
        wngrid = np.asarray(result[0], dtype=float)
        transit_depth = np.asarray(result[1], dtype=float)

        wngrid, transit_depth = self._bin_spectrum(wngrid, transit_depth)

        # Convert wavenumber (cm^-1) to ascending wavelength (um)
        wavelength_um = 1e4 / wngrid
        order = np.argsort(wavelength_um)
        wavelength_um = wavelength_um[order]
        transit_depth = transit_depth[order]

        # Attach constant uncertainty (default 10 ppm = 1e-5)
        uncertainty_val = float(self.config.get("output", {}).get("uncertainty", 1e-5))
        uncertainty = np.full_like(transit_depth, uncertainty_val, dtype=float)

        self.wavelength = wavelength_um
        self.transit_depth = transit_depth
        self.uncertainty = uncertainty
        return wavelength_um, transit_depth, uncertainty

    def _resolve_output_path(self, output_file: str | Path | None = None) -> Path:
        """Determine destination path from override or YAML output configuration."""
        if output_file is not None:
            return Path(output_file)
        out_cfg = self.config.get("output", {})
        target = (
            out_cfg.get("spectrum_file")
            or out_cfg.get("output_file")
            or out_cfg.get("filename")
            or self.config.get("output_file")
            or "spectrum.dat"
        )
        return Path(target)

    def save_spectrum(self, output_file: str | Path | None = None) -> Path:
        """Save 3-column spectrum (wavelength_um, transit_depth, uncertainty) to disk."""
        if self.wavelength is None or self.transit_depth is None or self.uncertainty is None:
            self.compute_spectrum()

        dest = self._resolve_output_path(output_file)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = np.column_stack([self.wavelength, self.transit_depth, self.uncertainty])
        np.savetxt(dest, data, header="wavelength_um transit_depth uncertainty")
        logger.info("Forward model spectrum saved to: %s (%d points)", dest, len(data))
        return dest

    def plot_spectrum(
        self,
        output_file: str | Path | None = None,
        show: bool = False,
    ) -> Path:
        """Plot and save the computed transmission spectrum with uncertainty band."""
        import matplotlib.pyplot as plt

        if self.wavelength is None or self.transit_depth is None or self.uncertainty is None:
            self.compute_spectrum()

        # Resolve plot destination (explicit arg > YAML output.plot_file > spectrum path .png)
        out_cfg = self.config.get("output", {})
        target = output_file or out_cfg.get("plot_file") or self._resolve_output_path().with_suffix(".png")
        dest = Path(target)
        dest.parent.mkdir(parents=True, exist_ok=True)

        # Plot transit depth (%) vs log-wavelength with +/- 1 sigma band
        fig, ax = plt.subplots(figsize=(10, 5.5), dpi=180, facecolor="#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        depth_pct = self.transit_depth * 100.0
        err_pct = self.uncertainty * 100.0
        err_ppm = float(np.median(self.uncertainty) * 1e6)

        ax.fill_between(
            self.wavelength,
            depth_pct - err_pct,
            depth_pct + err_pct,
            color="#0A9396",
            alpha=0.25,
            label=rf"$\pm {err_ppm:.0f}$ ppm uncertainty",
        )
        ax.plot(self.wavelength, depth_pct, color="#005F73", lw=0.9, label="TauREx forward model")
        ax.set_xscale("log")
        wl_min, wl_max = float(self.wavelength.min()), float(self.wavelength.max())
        ticks = [t for t in (0.5, 1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 14, 20) if wl_min <= t <= wl_max]
        if len(ticks) > 9:
            ticks = [t for t in (0.5, 1, 2, 3, 5, 8, 10, 14, 20) if wl_min <= t <= wl_max]
        if ticks:
            ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(plt.ScalarFormatter())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(r"Wavelength ($\mu$m)", fontsize=11, color="#1E293B")
        ax.set_ylabel(r"Transit Depth $(R_p / R_s)^2$ (%)", fontsize=11, color="#1E293B")
        ax.set_title("Transmission Spectrum (TauREx 3)", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
        ax.tick_params(colors="#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")
        ax.grid(True, which="both", ls="--", color="#E2E8F0", alpha=0.8)

        # Dynamically pick the two emptiest corners for legend and parameter box
        log_wl = np.log10(self.wavelength)
        x_norm = (log_wl - log_wl.min()) / max(log_wl.max() - log_wl.min(), 1e-12)
        y_lo, y_hi = ax.get_ylim()
        y_norm = (depth_pct - y_lo) / max(y_hi - y_lo, 1e-12)
        corners = [
            ("upper left", (0.0, 0.32, 0.72, 1.0), (0.02, 0.96, "left", "top")),
            ("upper right", (0.68, 1.0, 0.72, 1.0), (0.98, 0.96, "right", "top")),
            ("lower right", (0.68, 1.0, 0.0, 0.28), (0.98, 0.04, "right", "bottom")),
            ("lower left", (0.0, 0.32, 0.0, 0.28), (0.02, 0.04, "left", "bottom")),
        ]
        scored = []
        for loc, (x0, x1, y0, y1), anchor in corners:
            in_box = int(np.sum((x_norm >= x0) & (x_norm <= x1) & (y_norm >= y0) & (y_norm <= y1)))
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            min_dist = float(np.min(np.hypot(x_norm - cx, y_norm - cy)))
            scored.append((in_box, -min_dist, loc, anchor))
        scored.sort()
        legend_loc = scored[0][2]
        box_x, box_y, box_ha, box_va = scored[1][3]

        ax.legend(loc=legend_loc, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

        # Annotate temperature and active gas abundances in the second emptiest corner
        temp_cfg = self.config.get("temperature", {})
        gases = self.config.get("chemistry", {}).get("gases") or {}
        lines = []
        if "T" in temp_cfg:
            lines.append(f"T = {temp_cfg['T']} K ({temp_cfg.get('profile', 'isothermal')})")
        for mol, val in gases.items():
            if val is not None:
                lines.append(f"{mol} = {float(val):.2e}")
        if lines:
            ax.text(
                box_x,
                box_y,
                "\n".join(lines),
                transform=ax.transAxes,
                ha=box_ha,
                va=box_va,
                fontsize=9,
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.95},
            )

        fig.tight_layout()
        fig.savefig(dest, dpi=180)
        if show:
            plt.show()
        plt.close(fig)
        logger.info("Forward model spectrum plot saved to: %s", dest)
        return dest

    def run(
        self,
        output_file: str | Path | None = None,
        plot: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute, save, and optionally plot the transmission spectrum."""
        spectrum = self.compute_spectrum()
        self.save_spectrum(output_file=output_file)
        should_plot = plot if plot is not None else bool(self.config.get("output", {}).get("plot_file"))
        if should_plot:
            self.plot_spectrum()
        return spectrum
