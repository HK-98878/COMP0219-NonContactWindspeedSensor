"""Generate calibration CSV and plot; requires matplotlib for the plot only."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import math
from wind_model import load_config, angle_to_speed, centre_displacement_mm, reynolds_number


def generate(cfg, output, plot=True):
    output.mkdir(parents=True, exist_ok=True)
    constant = replace(cfg, drag_model='constant')
    variable = replace(cfg, drag_model='reynolds')
    # Illustrative extremes, NOT a statistical confidence interval.
    low = replace(cfg, ball_mass_g=cfg.sensitivity_mass_range_g[0],
                  drag_coefficient_scale=cfg.drag_coefficient_scale*cfg.sensitivity_drag_scale_range[1])
    high = replace(cfg, ball_mass_g=cfg.sensitivity_mass_range_g[1],
                   drag_coefficient_scale=cfg.drag_coefficient_scale*cfg.sensitivity_drag_scale_range[0])
    n = math.floor(cfg.max_calibration_angle_deg/cfg.calibration_step_deg)
    angles = [i*cfg.calibration_step_deg for i in range(n+1)]
    if not math.isclose(angles[-1], cfg.max_calibration_angle_deg):
        angles.append(cfg.max_calibration_angle_deg)
    rows = []
    for theta in angles:
        a = min(theta, cfg.max_calibration_angle_deg) + cfg.zero_angle_deg
        x, rise = centre_displacement_mm(a, cfg)
        nominal = angle_to_speed(a, cfg)
        rows.append((theta, a, nominal, angle_to_speed(a, constant), angle_to_speed(a, variable),
                     angle_to_speed(a, low), angle_to_speed(a, high), x, rise, reynolds_number(nominal, cfg)))
    with (output/'calibration.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['deflection_deg', 'camera_angle_deg', 'nominal_speed_m_s', 'constant_cd_speed_m_s',
                         'reynolds_speed_m_s', 'sensitivity_low_m_s', 'sensitivity_high_m_s',
                         'centre_displacement_mm', 'centre_rise_mm', 'nominal_reynolds_number'])
        writer.writerows([[f'{v:.8f}' for v in row] for row in rows])
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        ax.fill_between(angles, [r[5] for r in rows], [r[6] for r in rows], alpha=.18,
                        label='Illustrative mass / drag sensitivity')
        ax.plot(angles, [r[2] for r in rows], lw=2, label=f'Nominal ({cfg.drag_model} drag)')
        other = 3 if cfg.drag_model == 'reynolds' else 4
        ax.plot(angles, [r[other] for r in rows], '--', lw=1.5,
                label=f'Constant Cd = {cfg.constant_drag_coefficient:g}' if other == 3 else 'Reynolds-dependent drag')
        ax.set(xlabel='Deflection from zero-flow vertical (degrees)', ylabel='Estimated wind speed (m/s)',
               title='Theoretical wind sensor calibration')
        ax.set_xlim(0, cfg.max_calibration_angle_deg)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
        ax.legend(loc='upper left', fontsize=9)
        fig.text(.5, .002, f'Assumed mass {cfg.ball_mass_g:g} g | diameter {cfg.ball_diameter_mm:g} mm | No experimental validation', ha='center', fontsize=8)
        fig.savefig(output/'calibration.png', dpi=200)
        plt.close(fig)
    print(f'Generated {len(rows)} theoretical calibration points in {output.resolve()}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=None)
    p.add_argument('--output', type=Path, default=Path(__file__).parent)
    p.add_argument('--no-plot', action='store_true')
    args = p.parse_args()
    generate(load_config(args.config), args.output, not args.no_plot)
