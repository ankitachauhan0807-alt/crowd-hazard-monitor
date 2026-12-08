import cv2
import numpy as np
from config import GRID_ROWS, GRID_COLS, HIGH_DENSITY_CELL_THRESHOLD


class DensityHeatmapGenerator:
    def __init__(self):
        self.rows = GRID_ROWS
        self.cols = GRID_COLS
        self.prev_max_density = 0

    def compute(self, frame, active_tracks):
        h, w, _ = frame.shape
        cell_h = h // self.rows
        cell_w = w // self.cols

        grid_counts = np.zeros((self.rows, self.cols), dtype=np.int32)

        for t in active_tracks:
            cx, cy = t["center"]
            col = min(int(cx // cell_w), self.cols - 1)
            row = min(int(cy // cell_h), self.rows - 1)
            if row >= 0 and col >= 0:
                grid_counts[row, col] += 1

        max_cell_count = int(np.max(grid_counts))
        high_risk_cells = int(np.sum(grid_counts >= HIGH_DENSITY_CELL_THRESHOLD))
        density_spike = max_cell_count - self.prev_max_density
        self.prev_max_density = max_cell_count

        norm_grid = np.clip((grid_counts / max(HIGH_DENSITY_CELL_THRESHOLD, 1)) * 255, 0, 255).astype(np.uint8)
        upscaled = cv2.resize(norm_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_color = cv2.applyColorMap(upscaled, cv2.COLORMAP_JET)
        blended_heatmap = cv2.addWeighted(frame, 0.55, heatmap_color, 0.45, 0)

        density_stats = {
            "total_count": len(active_tracks),
            "max_cell_count": max_cell_count,
            "high_risk_cells": high_risk_cells,
            "density_spike": density_spike,
            "density_std": float(np.std(grid_counts)),
        }
        return blended_heatmap, density_stats
