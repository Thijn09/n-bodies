import numpy as np
import taichi as ti
import argparse



ti.init(arch=ti.gpu)

@ti.data_oriented
class Universe:
    def __init__(self, G: float, n: int, softening: float = 0.5):
        self.G = G
        self.n = n
        self.epsilon2 = softening ** 2

        self.position1 = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.velocity1 = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.mass = ti.field(dtype=ti.f32, shape=n)

        self.position2 = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.velocity2 = ti.Vector.field(2, dtype=ti.f32, shape=n)

        self.current_pos = self.position1
        self.current_vel = self.velocity1

        self.new_pos = self.position2
        self.new_vel = self.velocity2


    @ti.func
    def get_acceleration(
        self,
        i: int,
        dt: ti.f32,
        current_pos: ti.template(),
        current_vel: ti.template(),
        new_pos: ti.template(),
        new_vel: ti.template(),
    ):
        acceleration = ti.Vector([0.0, 0.0])

        for j in range(self.n):
            if j == i:
                continue
            delta_position = current_pos[j] - current_pos[i]
            inverse_distance = ti.rsqrt(delta_position.norm_sqr() + self.epsilon2) # ti.rsqrt(x) is 1/√(x)

            inverse_distance3 = inverse_distance * inverse_distance * inverse_distance
            acceleration += self.G * self.mass[j] * inverse_distance3 * delta_position
            
        return acceleration

    @ti.kernel
    def integrate(
        self,
        dt: ti.f32,
        current_pos: ti.template(),
        current_vel: ti.template(),
        new_pos: ti.template(),
        new_vel: ti.template(),
    ):
        for i in range(self.n):
            acceleration = self.get_acceleration(i, dt, current_pos, current_vel, new_pos, new_vel)

            velocity = current_vel[i] + acceleration * dt
            new_vel[i] = velocity
            new_pos[i] = current_pos[i] + velocity * dt

    
    def step(self, dt: ti.f32):
        self.integrate(
            dt, self.current_pos, self.current_vel, self.new_pos, self.new_vel
        )
        self.current_pos, self.new_pos = self.new_pos, self.current_pos
        self.current_vel, self.new_vel = self.new_vel, self.current_vel


parser = argparse.ArgumentParser(description="N-Body Simulation")
parser.add_argument(
    "--to-file",
    type=int,
    metavar="FRAMES",
    help="Export the given number of frames to a video instead of opening the GUI",
)
args = parser.parse_args()

N = 30000
universe = Universe(G=6.67430e-11, n=N)

rng = np.random.default_rng()
universe.current_pos.from_numpy(rng.uniform(-1000.0, 1000.0, size=(N, 2)).astype(np.float32))
universe.current_vel.from_numpy(rng.uniform(0.0, 0.0, size=(N, 2)).astype(np.float32))
universe.mass.from_numpy(rng.uniform(1e9, 1e9, size=N).astype(np.float32))



if args.to_file is not None:
    gui = ti.GUI(f"{N}-Body Simulation", res=(800, 800), show_gui=False)
    video_manager = ti.tools.VideoManager(
        output_dir="./results", framerate=30, automatic_build=False
    )

    for frame in range(args.to_file):
        for _ in range(5):
            universe.step(dt=0.5)

        pos_np = universe.current_pos.to_numpy()
        screen_pos = (pos_np + 1000.0) / 2000.0

        gui.circles(screen_pos, radius=1.5, color=0x66CCFF)
        video_manager.write_frame(gui.get_image())
        gui.clear()

        if (frame + 1) % 30 == 0 or frame + 1 == args.to_file:
            print(f"Rendered frame {frame + 1}/{args.to_file}")

    print("Exporting video...")
    video_manager.make_video(gif=False, mp4=True)
    print(f"Done! Saved to {video_manager.get_output_filename('.mp4')}")
else:
    gui = ti.GUI(f"{N}-Body Simulation", res=(800, 800))

    while gui.running:
        for _ in range(5):
            universe.step(dt=0.5)

        pos_np = universe.current_pos.to_numpy()
        screen_pos = (pos_np + 1000.0) / 2000.0

        gui.circles(screen_pos, radius=1.5, color=0x66CCFF)
        gui.show()