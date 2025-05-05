import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
import ipywidgets as widgets
from IPython.display import display
from matplotlib.patches import PathPatch

from graintools.utils.scan import mesh_points

from .grain import Grain, draw_contour
from .pattern import simulate_pattern



def rotation_matrix(alpha, beta, gamma):
    cosa = np.cos(alpha); sina = np.sin(alpha)
    cosb = np.cos(beta);  sinb = np.sin(beta)
    cosg = np.cos(gamma); sing = np.sin(gamma)

    # Rotation matrix is Rz(gamma) * Ry(beta) * Rx(alpha)
    return np.array([[cosb * cosg, sina * sinb*cosg - cosa * sing, cosa*sinb*cosg + sina*sing],
                     [cosb * sing, sina * sinb*sing + cosa * cosg, cosa*sinb*sing - sina*cosg],
                     [  - sinb   , sina * cosb                   , cosa*cosb                 ]])

class Dataset:
    def __init__(self, scan_start: tuple, scan_end: tuple, scan_step: tuple):
        
        self.scan_start  = scan_start
        self.scan_end    = scan_end
        self.scan_step   = scan_step
        self.scan_points = mesh_points(scan_start, scan_end, scan_step)
        self.length      = len(self.scan_points)
        self.scan_shape  = (int((scan_end[0] - scan_start[0]) / scan_step[0] + 1),
                            int((scan_end[1] - scan_start[1]) / scan_step[1] + 1))
        
        self.grains  = []
        self.orientations_ = []
        self.spots = []
    
        
    def generate_grains(self, centers, r_range=(2,4), **kwargs):
        self.grains = []
        self.orientations_ = []
        
        if len(centers) > self.length:
            raise ValueError("I can't have more grains than scan points")
               
        for center in centers:
            grain  = Grain()
            grain.center = center
            grain.radius = np.random.uniform(*r_range)
            grain.contour = draw_contour(center, grain.radius, **kwargs)
            grain.euler_angles = np.random.uniform(0, 2*np.pi, size=(3,))
            
            # Each grain will have this average orientation
            self.orientations_.append(rotation_matrix(*grain.euler_angles))
            
            self.grains.append(grain)
            
    def simulate(self, material, calibration_parameters, orientation_noise=0.001, **kwargs):
        if self.grains == []:
            raise ValueError("You must first generate some grains")
        
        self.spots = []
        for point in self.scan_points:
            simulations = []
            
            for grain in self.grains:
                if not grain.contour.contains_point(point):
                    continue # point is not inside a grain, skip it
                
                euler_angles = grain.euler_angles + np.random.uniform(0, orientation_noise, 3)
                orientation = rotation_matrix(*euler_angles)
                
                simulations.append(simulate_pattern(material, orientation, calibration_parameters, **kwargs))
                
            if simulations == []:
                to_append = np.empty((0,4))
            else:
                to_append = np.vstack(simulations)
                
            self.spots.append(to_append)
            
    
    def plot(self):
        """
        Plots the entire scanned area along with the generated grain contours.
        """
        fig, ax = plt.subplots(figsize=(5, 5))
        # Optional: visualize the scan grid points.
        #ax.plot(self.scan_points[:, 0], self.scan_points[:, 1], 'k.', markersize=2, alpha=0.3)
        
        # Plot each grain's contour.
        for grain in self.grains:
            # Draw the distorted contour.
            patch = PathPatch(grain.contour, facecolor='none', edgecolor='blue', lw=1.2)
            ax.add_patch(patch)
        
        ax.set_xlim(self.scan_start[0], self.scan_end[0])
        ax.set_ylim(self.scan_start[1], self.scan_end[1])
        ax.set_aspect('equal')
        ax.set_title("Simulated Dataset with Grain Contours")

    def navigate(self):
        """
        Interactive navigator for Dataset using ipywidgets.
        """
        # grid dims and total points
        nx, ny = self.scan_shape
        n_total = self.length

        # --- Widgets ---
        btn_left  = widgets.Button(description="← Left",  layout=widgets.Layout(width="75px"))
        btn_right = widgets.Button(description="Right →", layout=widgets.Layout(width="75px"))
        btn_up    = widgets.Button(description="↑ Up",    layout=widgets.Layout(width="75px"))
        btn_down  = widgets.Button(description="Down ↓",  layout=widgets.Layout(width="75px"))
        idx_box   = widgets.BoundedIntText(
            value=0, min=0, max=n_total-1, step=1, layout=widgets.Layout(width="75px")
        )
        
        grid = widgets.GridspecLayout(3, 3, width='300px', height='150px')
        grid[0, 1] = btn_up
        grid[1, 0] = btn_left
        grid[1, 1] = idx_box
        grid[1, 2] = btn_right
        grid[2, 1] = btn_down

        controls = widgets.VBox([grid])

        output = widgets.Output()

        # --- Create the figure & axes once ---
        with output:
            fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 5))
            plt.show()

        # --- Drawing helper ---
        def draw_index(i):
            """Clear both axes and redraw for scan-point i."""
            # Left subplot: scan grid + grain contours
            axL.clear()
            
            for g in self.grains:
                axL.add_patch(PathPatch(g.contour, facecolor='none',edgecolor='blue', lw=1.2))
                
            pt = self.scan_points[i]
            axL.plot(pt[0], pt[1], 'ro', ms=5)
            
            for g in self.grains:
                if g.contour.contains_point(pt):
                    axL.add_patch(PathPatch(g.contour, facecolor='none',edgecolor='red', lw=2))
                    
            axL.set_xlim(self.scan_start[0], self.scan_end[0])
            axL.set_ylim(self.scan_start[1], self.scan_end[1])
            axL.set_aspect('equal')
            axL.set_title(f"Scan Grid (pt={i})")
            axL.set_xlabel("Position [µm]")
            axL.set_ylabel("Position [µm]")

            # Right subplot: Laue pattern
            axR.clear()
            spots = self.spots[i]
            axR.scatter(spots[:,0], spots[:,1], s=5, c='purple')
            axR.set_title("Simulated Pattern")
            axR.set_xlim(0, 2018)
            axR.set_ylim(0, 2018)
            axR.invert_yaxis()
            axR.set_aspect('equal')
            axR.set_xlabel("X pixel")
            axR.set_ylabel("Y pixel")

            # Trigger a redraw
            fig.tight_layout()
            fig.canvas.draw_idle()

        # --- Button callbacks ---
        def go_left(_):
            if idx_box.value % nx > 0:
                idx_box.value -= 1

        def go_right(_):
            if idx_box.value % nx < nx - 1:
                idx_box.value += 1

        def go_up(_):
            row = idx_box.value // nx
            if row < ny - 1:
                idx_box.value += nx

        def go_down(_):
            row = idx_box.value // nx
            if row > 0:
                idx_box.value -= nx
                
        def on_index_change(change):
            draw_index(change['new'])

        btn_left.on_click(go_left)
        btn_right.on_click(go_right)
        btn_up.on_click(go_up)
        btn_down.on_click(go_down)
        idx_box.observe(on_index_change, names='value')

        # --- Display ---
        display(controls, output)
        draw_index(0)