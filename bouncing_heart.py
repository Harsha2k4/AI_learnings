import tkinter as tk
import math

class BouncingHeartApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bouncing Red Heart")
        
        # Set window size and center it
        self.width = 800
        self.height = 600
        self.root.geometry(f"{self.width}x{self.height}")
        self.root.resizable(False, False)
        
        # Create canvas for drawing the heart
        # Background is set to a sleek dark gray/black to make the red heart pop
        self.canvas = tk.Canvas(self.root, width=self.width, height=self.height, bg="#1a1a1a", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        # --- HEART PROPERTIES ---
        # Initial position (center of the window)
        self.x = self.width / 2
        self.y = self.height / 2
        
        # Size scale factor for the heart
        self.scale = 3.0
        
        # Bounding box dimensions of our heart based on the formula:
        # Width is approx 32 * scale (from -16*scale to +16*scale)
        # Height is approx 24 * scale (from -17*scale to +7*scale)
        self.heart_width = 32 * self.scale
        self.heart_height = 24 * self.scale
        
        # Speed/Velocity (pixels per frame)
        self.dx = 4.0
        self.dy = 3.0
        
        # Generate the relative coordinates of a perfect heart shape
        self.heart_points = self.generate_heart_coordinates()
        
        # Create the polygon on the canvas
        # Filled with vibrant red (#FF2E63) and a smooth outline
        self.heart_id = self.canvas.create_polygon(
            self.get_absolute_coordinates(),
            fill="#FF2E63",
            outline="#FF577F",
            width=2,
            smooth=True
        )
        
        # Start the animation loop
        self.animate()

    def generate_heart_coordinates(self):
        """
        Generates relative (x, y) coordinate points for a mathematically
        perfect heart shape using the parametric equations:
        x = 16 * sin^3(t)
        y = 13 * cos(t) - 5 * cos(2t) - 2 * cos(3t) - cos(4t)
        """
        points = []
        # t runs from 0 to 2*pi to draw the full shape
        steps = 100
        for i in range(steps):
            t = (i / steps) * 2 * math.pi
            
            # Parametric calculations
            x_rel = 16 * (math.sin(t) ** 3)
            
            # In Tkinter, y increase downwards, so we negate the formula
            # to point the heart tip down.
            y_rel = -(13 * math.cos(t) - 5 * math.cos(2.0 * t) - 2 * math.cos(3.0 * t) - math.cos(4.0 * t))
            
            # Scale the heart size
            points.append((x_rel * self.scale, y_rel * self.scale))
        return points

    def get_absolute_coordinates(self):
        """
        Translates the relative heart coordinates to the current absolute (x, y) center.
        Flattens the list of coordinates to [x1, y1, x2, y2, ...] for Tkinter compatibility.
        """
        flat_coords = []
        for x_rel, y_rel in self.heart_points:
            flat_coords.append(self.x + x_rel)
            flat_coords.append(self.y + y_rel)
        return flat_coords

    def animate(self):
        """
        Updates the heart's position, checks for wall collisions, 
        and updates the canvas at 60 FPS.
        """
        # Update current center position
        self.x += self.dx
        self.y += self.dy
        
        # --- WALL COLLISION DETECTION ---
        # 1. Left and Right wall collision
        # We offset by half-width to prevent the heart from clipping into the boundary.
        half_w = self.heart_width / 2
        if self.x - half_w < 0:
            self.x = half_w
            self.dx = -self.dx  # Bounce back
        elif self.x + half_w > self.width:
            self.x = self.width - half_w
            self.dx = -self.dx  # Bounce back
            
        # 2. Top and Bottom wall collision
        # The heart's formula vertical spread is from roughly -17*scale to +7*scale.
        top_offset = 17 * self.scale
        bottom_offset = 7 * self.scale
        
        if self.y - top_offset < 0:
            self.y = top_offset
            self.dy = -self.dy  # Bounce back
        elif self.y + bottom_offset > self.height:
            self.y = self.height - bottom_offset
            self.dy = -self.dy  # Bounce back

        # Update the heart coordinates on the canvas
        self.canvas.coords(self.heart_id, *self.get_absolute_coordinates())
        
        # Schedule the next frame in 16 milliseconds (approx 60 Frames Per Second)
        self.root.after(16, self.animate)

if __name__ == "__main__":
    root = tk.Tk()
    app = BouncingHeartApp(root)
    root.mainloop()
