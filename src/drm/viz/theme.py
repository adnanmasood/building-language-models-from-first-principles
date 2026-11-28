"""Shared light-canvas DRM visual grammar for measured figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager

COLORS = {'paper': '#F8F9FA', 'white': '#FFFFFF', 'ink': '#212121', 'teal': '#006E74',
          'flow': '#0097AC', 'warning': '#D95F02', 'history': '#9AA5B1', 'grid': '#E4E7EB'}


def apply_drm_theme():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    sans = 'Inter' if 'Inter' in installed else 'DejaVu Sans'
    mono = 'JetBrains Mono' if 'JetBrains Mono' in installed else 'DejaVu Sans Mono'
    plt.rcParams.update({'figure.facecolor': COLORS['paper'], 'axes.facecolor': COLORS['paper'],
                         'font.family': sans, 'font.size': 11, 'text.color': COLORS['ink'],
                         'axes.labelcolor': COLORS['ink'], 'axes.edgecolor': COLORS['ink'],
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
                         'axes.grid': True, 'axes.axisbelow': True, 'grid.color': COLORS['grid'],
                         'grid.linestyle': '--', 'grid.alpha': .8, 'savefig.dpi': 180,
                         'svg.fonttype': 'none', 'axes.prop_cycle': plt.cycler(color=[COLORS['teal'], COLORS['flow'], COLORS['history'], COLORS['warning']])})
    return {'sans': sans, 'mono': mono}


def stamp_figure(fig, part, figure, run_id, commit='uncommitted', heldout_sha256='not-applicable', tier='smoke'):
    fonts = apply_drm_theme()
    fig.text(.02, .065, f'run_id: {run_id} · commit: {commit[:12]} · heldout: {heldout_sha256[:12]}',
             fontsize=6.5, fontfamily=fonts['mono'], color=COLORS['ink'])
    fig.text(.98, .025, f'DRM · PART {part:02d} · FIG {figure} · @AdnanMasood', ha='right',
             fontsize=6.5, fontfamily=fonts['mono'], color=COLORS['ink'])
    if tier == 'smoke':
        fig.text(.02, .975, 'SMOKE FIXTURE — NOT A PUBLICATION BENCHMARK', va='top',
                 color=COLORS['warning'], fontsize=9, weight='bold')
    fig.subplots_adjust(bottom=.20, top=.86)


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix('.svg'))
    plt.close(fig)

